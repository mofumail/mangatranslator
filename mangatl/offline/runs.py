"""The offline runs, a folder each in offline_data/: what a run was asked for (run.json) and all it has done
so far (the studio project, what the model wrote). Every start is a new run with a name of its own, so a
folder can be translated again from nothing; one that was stopped is gone on with by its name, and needs
to be told nothing else."""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mangatl.common.log import log_message
from mangatl.settings import ROOT

RUNS = ROOT / "offline_data"
LETTERS, RANDOM = (
    "abcdefghjkmnpqrstuvwxyz23456789",
    4,
)  # after the folder's name: none to be taken for another
NAME_MOST = 30  # letters of the folder's name


class RunError(ValueError):
    """There is no such run to go on with."""


def keep(path: Path, data: dict[str, Any]) -> None:
    """Write data so that it is there whole, or as it was before, whenever the computer stops."""
    part = path.with_suffix(".tmp")
    with open(part, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)


@dataclass
class Run:
    id: str
    input: str
    output: str
    model: str
    llm_url: str | None = None
    retries: int = 3
    settings: list[str] = field(default_factory=list)  # --set
    known: dict[str, Any] | None = None  # the --glossary's names and terms, as they were then
    started: float = field(default_factory=time.time)
    step: str = ""  # the last that began
    far: float = 0.0  # how much was done then (0 to 1)
    finished: float | None = None

    @property
    def dir(self) -> Path:
        return RUNS / self.id

    def save(self) -> None:
        keep(self.dir / "run.json", asdict(self))

    def at(self, step: str, far: float) -> None:
        self.step, self.far = step, far
        self.save()

    def finish(self) -> None:
        self.finished, self.far = time.time(), 1.0
        self.save()

    def discard(self) -> None:
        """Remove a run that did nothing."""
        shutil.rmtree(self.dir)

    @contextmanager
    def held(self) -> Iterator[None]:
        """Keep the run from being gone on with twice at once. However its process ends, it is free then."""
        with open(self.dir / "lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RunError(f"{self.id} is running already") from None
            yield

    @property
    def running(self) -> bool:
        try:
            with self.held():
                return False
        except RunError:
            return True

    def __str__(self) -> str:
        """The run as --runs lists it."""
        state = (
            "finished" if self.finished else f"{self.far:.0%} done, stopped at: {self.step or 'the start'}"
        )
        if self.running:
            state = f"running: {self.step}"
        size = sum(f.stat().st_size for f in self.dir.rglob("*") if f.is_file()) / 1e6
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.started))
        return f"{self.id}  {when}  {state}  ({size:.0f} MB)\n    {self.input} → {self.output}"


def new(source: Path, output: Path, **asked: Any) -> Run:
    """A run of its own for these folders."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", source.name).strip("-")[:NAME_MOST].rstrip("-") or "run"
    while True:
        run = Run(
            f"{name}-{''.join(secrets.choice(LETTERS) for _ in range(RANDOM))}",
            str(source),
            str(output),
            **asked,
        )
        try:
            run.dir.mkdir(parents=True)
        except FileExistsError:
            continue
        run.save()
        return run


def every() -> list[Run]:
    """All runs there are, the newest first."""
    runs = []
    for file in RUNS.glob("*/run.json"):
        try:
            runs.append(Run(**json.loads(file.read_text())))
        except (OSError, TypeError, ValueError) as e:  # (of an older version: in nobody's way)
            log_message(f"Offline run {file.parent.name} can't be read: {e!r}")
    return sorted(runs, key=lambda run: run.started, reverse=True)


def find(name: str) -> Run:
    """The run of this name, or of the only one that begins like it; "": the newest that isn't finished."""
    runs = every()
    if name:
        found = [run for run in runs if run.id == name] or [run for run in runs if run.id.startswith(name)]
        if len(found) > 1:
            raise RunError(f"{name} may be {', '.join(run.id for run in found)}")
    else:
        found = [run for run in runs if not run.finished and not run.running][:1]
    if not found:
        raise RunError(f"no run {name}" if name else "no run that isn't finished")
    if found[0].running:
        raise RunError(f"{found[0].id} is running already")
    return found[0]
