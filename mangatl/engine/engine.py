"""The engine: one per process. Owns the loaded models, the GPU slot and the job queue; the
pipeline reaches models only through it.

    engine = Engine("models")
    models = engine.models(Priority.INTERACTIVE)      # what a job's pipeline calls carry
    with models.use(Model.HAYAI) as ocr:              # the slot is held inside the block only
        texts = ocr.read(crops)

Models load on first use and stay loaded. Before a load (and before each call) the engine
checks the device's free memory, which counts what other processes hold (a local LLM, a game),
and unloads idle models until the call fits: the lowest `keep` first, then the least recently
used. A model is reachable only inside `use`, so an unloaded model is really gone (no caller
still holds it) and is never unloaded while it runs.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from mangatl.common.log import log_message
from mangatl.engine.gpu import GpuSlot, Priority
from mangatl.engine.jobs import JobQueue
from mangatl.engine.models import SPECS, Fetcher, LoadContext, Model, Spec

MB = 1024 * 1024
RESERVE_MB = 512  # kept free beyond a call's estimate (fragmentation, CUDA context growth)


@dataclass
class _Loaded:
    obj: Any
    weights_mb: float
    work_mb: float
    last_used: float = field(default_factory=time.monotonic)
    users: int = 0


class _Device:
    """The torch device's memory figures (the engine's tests substitute their own)."""

    def __init__(self) -> None:
        import torch

        self.cuda = torch.cuda
        self.gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.gpu else "cpu")

    def free_mb(self) -> float:
        """Free for this process: unused device memory plus torch's reserved-but-unused cache."""
        unused_cache = self.cuda.memory_reserved() - self.cuda.memory_allocated()
        return (self.cuda.mem_get_info()[0] + unused_cache) / MB

    def total_mb(self) -> float:
        return self.cuda.mem_get_info()[1] / MB

    def allocated_mb(self) -> float:
        return self.cuda.memory_allocated() / MB

    def start_peak(self) -> float:
        self.cuda.reset_peak_memory_stats()
        return self.allocated_mb()

    def peak_mb(self) -> float:
        return self.cuda.max_memory_allocated() / MB

    def release(self) -> None:
        gc.collect()
        if self.gpu:
            self.cuda.empty_cache()


def _hf_token() -> str | None:
    """The Hugging Face token for gated downloads: HF_TOKEN, or the one `hf auth login` stored."""
    if token := os.environ.get("HF_TOKEN"):
        return token
    file = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    return file.read_text().strip() if file.is_file() else None


class Engine:
    def __init__(
        self,
        models_dir: Path | str = "models",
        *,
        offline: bool = False,
        reserve_mb: float = RESERVE_MB,
        budget_mb: float | None = None,
        specs: dict[Model, Spec] | None = None,
        memory: Any = None,
    ):
        """budget_mb caps the VRAM this engine's models may hold (default: whatever is free).
        specs / memory: substitutes for tests."""
        self.fetch = Fetcher(Path(models_dir), _hf_token(), offline)
        self.specs = specs or SPECS
        self.memory = memory or _Device()
        self.device = self.memory.device
        self.reserve_mb = reserve_mb
        self.budget_mb = budget_mb
        self.slot = GpuSlot()
        self._lock = threading.RLock()  # the registry below (loads run under the slot)
        self._loaded: dict[Model, _Loaded] = {}
        self._measured: dict[Model, tuple[float, float]] = {}  # survives unloads
        self._warned: set[Model] = set()
        self._missing: set[Model] = set()  # what couldn't be downloaded
        self.loads = 0  # counters for status / tests
        self.unloads = 0
        log_message(f"Engine on {self.device}", show=True)

    # ------------------------------------------------------------------ model access
    def models(self, priority: Priority = Priority.BATCH) -> Models:
        return Models(self, priority)

    def has(self, model: Model) -> bool:
        """Whether a model can be used: its weights are here, or can be downloaded (a gated one
        needs a token whose account accepted its terms)."""
        if (self.fetch.models_dir / self.specs[model].path).exists():
            return True
        if model not in self._missing:
            try:
                with self.use(model):
                    return True
            except Exception as e:
                self._missing.add(model)
                log_message(f"{model.value} can't be downloaded, going on without it: {e}", show=True)
        return False

    @contextmanager
    def use(self, model: Model, priority: Priority = Priority.BATCH) -> Iterator[Any]:
        spec = self.specs[model]
        if not spec.gpu:
            entry = self._entry(model, spec)
            entry.last_used = time.monotonic()
            yield entry.obj
            return
        with self.slot.hold(priority):
            outermost = self.slot.outermost()
            if self.memory.gpu:
                self._fit(model, spec)
            entry = self._entry(model, spec)
            entry.users += 1
            base = self.memory.start_peak() if outermost and self.memory.gpu else None
            try:
                yield entry.obj
            except Exception as e:
                if "out of memory" in str(e).lower():  # give a retry the whole device
                    self._evict(model, need_mb=float("inf"))
                raise
            finally:
                entry.users -= 1
                entry.last_used = time.monotonic()
                if base is not None:  # a call's own peak (nested calls share theirs)
                    entry.work_mb = max(entry.work_mb, self.memory.peak_mb() - base)
                    self._measured[model] = (entry.weights_mb, entry.work_mb)

    def _estimate(self, model: Model, spec: Spec) -> tuple[float, float]:
        return self._measured.get(model, (spec.weights_mb, spec.work_mb))

    def _entry(self, model: Model, spec: Spec) -> _Loaded:
        with self._lock:
            entry = self._loaded.get(model)
            if entry is not None:
                return entry
            t0 = time.monotonic()
            measured = spec.gpu and self.memory.gpu
            before = self.memory.allocated_mb() if measured else 0.0
            obj = spec.load(LoadContext(self.device, self.fetch))
            weights = self.memory.allocated_mb() - before if measured else 0.0
            _, work = self._estimate(model, spec)
            entry = self._loaded[model] = _Loaded(obj, weights or spec.weights_mb, work)
            self._measured[model] = (entry.weights_mb, entry.work_mb)
            self.loads += 1
            log_message(f"Loaded {model.value} in {time.monotonic() - t0:.1f}s ({weights:.0f} MB of VRAM)")
            return entry

    def _fit(self, model: Model, spec: Spec) -> None:
        """Make room for a call of `model`: its working memory (and its weights, when it isn't
        loaded) must fit in free memory, and its weights within the budget."""
        weights, work = self._estimate(model, spec)
        with self._lock:
            new = 0 if model in self._loaded else weights
            self._evict(model, need_mb=work + self.reserve_mb + new, budget_mb=new)

    def _evict(self, keep: Model, need_mb: float, budget_mb: float = 0) -> None:
        """Unload idle models until `need_mb` is free on the device and `budget_mb` more fits in
        the budget."""
        with self._lock:
            while self.memory.free_mb() < need_mb or self._over_budget(budget_mb):
                idle = [
                    m for m, e in self._loaded.items() if m != keep and e.users == 0 and self.specs[m].gpu
                ]
                if not idle:
                    if need_mb != float("inf") and keep not in self._warned:
                        self._warned.add(keep)
                        free = self.memory.free_mb()
                        log_message(
                            f"VRAM tight: {free:.0f} MB free for {keep.value} (wants {need_mb:.0f} MB)",
                            show=True,
                        )
                    return
                self._unload(min(idle, key=lambda m: (self.specs[m].keep, self._loaded[m].last_used)))

    def _over_budget(self, more_mb: float) -> bool:
        if self.budget_mb is None:
            return False
        held = sum(e.weights_mb for m, e in self._loaded.items() if self.specs[m].gpu)
        return held + more_mb > self.budget_mb

    def _unload(self, model: Model) -> None:
        del self._loaded[model].obj
        del self._loaded[model]
        self.unloads += 1
        self.memory.release()
        log_message(f"Unloaded {model.value} (VRAM)", show=True)

    def status(self) -> dict:
        """What is loaded and how much memory it holds (for the UI and the tests)."""
        with self._lock:
            models = {
                m.value: {"weights_mb": round(e.weights_mb), "work_mb": round(e.work_mb)}
                for m, e in self._loaded.items()
            }
        out = {"device": str(self.device), "models": models, "loads": self.loads, "unloads": self.unloads}
        if self.memory.gpu:
            out.update(
                free_mb=round(self.memory.free_mb()),
                total_mb=round(self.memory.total_mb()),
                allocated_mb=round(self.memory.allocated_mb()),
            )
        return out

    # ------------------------------------------------------------------ jobs
    @cached_property
    def jobs(self) -> JobQueue:
        return JobQueue()

    def close(self) -> None:
        """Stop the jobs, then unload every model."""
        self.jobs.close()
        self.release()

    def release(self) -> None:
        """Unload every idle model: the device is for something else now."""
        with self._lock:
            for m in [m for m, e in self._loaded.items() if e.users == 0]:
                self._unload(m)


@dataclass(frozen=True)
class Models:
    """An engine's models, called at one priority: what a job's pipeline calls carry."""

    engine: Engine
    priority: Priority

    def use(self, model: Model):
        return self.engine.use(model, self.priority)

    def has(self, model: Model) -> bool:
        return self.engine.has(model)
