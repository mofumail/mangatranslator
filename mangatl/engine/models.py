"""Every model the pipeline runs: where its weights live, how to fetch them, how to load them.

Weights are looked up locally first; the network is used only for files that are missing
(never to re-check files already on disk, which stalled every load when the Hub was
unreachable). A pinned Hugging Face revision is checked against the download metadata the Hub
client writes next to the files.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from mangatl.common.log import log_message


class ModelError(RuntimeError):
    """A model that can't be fetched or loaded."""


class Model(StrEnum):
    UPSCALE = "upscale"  # 2x-AnimeSharpV4's fast variant (small OCR crops)
    BUBBLES = "bubbles"  # Manga109 bubble segmentation (YOLO)
    CONJOINED = "conjoined"  # RT-DETR-v2 comic text and bubble detector (conjoined bubbles)
    OUTSIDE_TEXT = "outside_text"  # AnimeText YOLOv12x (text on the art)
    PANELS = "panels"  # Manga109 YOLOv11 panels (reading order)
    MANGA_OCR = "manga_ocr"
    HAYAI = "hayai"  # Hayai OCR v2.5 Nova
    TEXT_LINES = "text_lines"  # comic-text-detector (ONNX, CPU)
    LAMA = "lama"  # LaMa manga inpainting
    TEXT_SAM = "text_sam"  # SAM-TS-L text segmentation (glyph masks)


HAYAI_REVISION = "2803d0dc005fa4396ab1e7c5a472d2c450a247f7"  # matches vendor/hayai
CTD_URL = (
    "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx"
)
CTD_SHA256 = "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f"
_COMMIT = re.compile(r"[0-9a-f]{40}")


class Fetcher:
    """Finds a model's files under models_dir, downloading only what is missing."""

    def __init__(self, models_dir: Path, token: str | None, offline: bool):
        self.models_dir = Path(models_dir).resolve()
        self.token = token
        self.offline = offline

    def _need_network(self, what: str) -> None:
        if self.offline:
            raise ModelError(f"{what} is not downloaded (offline)")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        log_message(f"Downloading {what}...", show=True)

    def hf_file(self, repo: str, filename: str, target: Path) -> Path:
        if target.exists():
            return target
        self._need_network(target.name)
        from huggingface_hub import hf_hub_download

        folder = target.parent
        folder.mkdir(parents=True, exist_ok=True)
        downloaded = Path(hf_hub_download(repo, filename, local_dir=str(folder), token=self.token))
        if downloaded != target:  # the repo keeps it in a subfolder / under another name
            downloaded.replace(target)
            for d in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
                with contextlib.suppress(OSError):  # not empty
                    d.rmdir()
        return target

    def hf_repo(
        self, repo: str, target: Path, revision: str | None = None, files: tuple[str, ...] | None = None
    ) -> Path:
        """A repository snapshot (only `files`, when given). With a commit `revision`, local
        files from another revision count as missing."""
        if _complete(target, revision, files):
            return target
        self._need_network(repo)
        from huggingface_hub import snapshot_download

        target.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo,
                local_dir=str(target),
                token=self.token,
                revision=revision,
                allow_patterns=list(files) if files else None,
            )
        except Exception as e:
            shutil.rmtree(target, ignore_errors=True)
            raise ModelError(f"Failed to download repository {repo}: {e}") from e
        return target

    def url(self, url: str, target: Path, sha256: str) -> Path:
        if not target.exists():
            self._need_network(target.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            try:
                urllib.request.urlretrieve(url, part)
                part.replace(target)
            finally:
                part.unlink(missing_ok=True)
        if hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
            raise ModelError(f"checksum mismatch for {target}")
        return target


def _complete(target: Path, revision: str | None, files: tuple[str, ...] | None) -> bool:
    if files is None:  # a transformers checkpoint
        return any((target / f).exists() for f in ("model.safetensors", "pytorch_model.bin"))
    if not all((target / f).exists() for f in files):
        return False
    if revision is None or not _COMMIT.fullmatch(revision):
        return True
    meta = [target / ".cache" / "huggingface" / "download" / f"{f}.metadata" for f in files]
    return all(m.exists() and m.read_text().split("\n", 1)[0].strip() == revision for m in meta)


# --------------------------------------------------------------------------- loaders


@dataclass(frozen=True)
class LoadContext:
    device: Any  # torch.device
    fetch: Fetcher

    def path(self, model: Model) -> Path:
        return self.fetch.models_dir / SPECS[model].path

    def hf_file(self, model: Model, repo: str, filename: str) -> Path:
        return self.fetch.hf_file(repo, filename, self.path(model))


@contextlib.contextmanager
def _quiet_transformers():
    from transformers import logging

    previous = logging.get_verbosity()
    logging.set_verbosity_error()  # position_ids mismatch warnings (transformers v5)
    try:
        yield
    finally:
        logging.set_verbosity(previous)


def _state_dict(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path), device="cpu")


def _spandrel(state: dict, device) -> Any:
    from spandrel import ModelLoader

    return ModelLoader().load_from_state_dict(state).to(device).eval()


def _yolo(model: Model, repo: str, filename: str) -> Callable[[LoadContext], Any]:
    def load(ctx: LoadContext):
        from ultralytics import YOLO

        return YOLO(str(ctx.hf_file(model, repo, filename)))

    return load


def _upscale(ctx: LoadContext):
    path = ctx.path(Model.UPSCALE)
    return _spandrel(
        _state_dict(ctx.hf_file(Model.UPSCALE, "Kim2091/2x-AnimeSharpV4", path.name)), ctx.device
    )


def _lama(ctx: LoadContext):
    path = ctx.hf_file(Model.LAMA, "mayocream/lama-manga", "lama-manga.safetensors")
    # the checkpoint dropped the "generator." prefix spandrel recognises LaMa by
    return _spandrel({f"generator.{k}": v for k, v in _state_dict(path).items()}, ctx.device)


def _conjoined(ctx: LoadContext):
    from mangatl.ml.rtdetr import RTDetr

    repo = "ogkalu/comic-text-and-bubble-detector"
    return RTDetr(ctx.fetch.hf_repo(repo, ctx.path(Model.CONJOINED)), ctx.device)


def _manga_ocr(ctx: LoadContext):
    with contextlib.suppress(ImportError):  # MeCab (fugashi) needs to find its dictionary
        import unidic_lite

        os.environ["MECABRC"] = os.path.join(unidic_lite.DICDIR, "mecabrc")
    from manga_ocr import MangaOcr

    path = ctx.fetch.hf_repo("kha-white/manga-ocr-base", ctx.path(Model.MANGA_OCR), revision="refs/pr/4")
    with _quiet_transformers():
        return MangaOcr(pretrained_model_name_or_path=str(path), force_cpu=ctx.device.type == "cpu")


def _hayai(ctx: LoadContext):
    from mangatl.ocr.hayai import HayaiOCR

    weights = ctx.fetch.hf_repo(
        "JustANormalTinkerer/hayai-ocr-v2.5-nova",
        ctx.path(Model.HAYAI),
        revision=HAYAI_REVISION,
        files=("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"),
    )
    siglip = ctx.fetch.hf_repo(
        "google/siglip2-base-patch16-naflex",
        weights.with_name("siglip2-naflex"),
        files=("config.json", "preprocessor_config.json"),
    )
    return HayaiOCR(weights, siglip, str(ctx.device))


def _text_lines(ctx: LoadContext):
    from mangatl.ml.text_lines import LineDetector

    return LineDetector(ctx.fetch.url(CTD_URL, ctx.path(Model.TEXT_LINES), CTD_SHA256))


def _text_sam(ctx: LoadContext):
    from mangatl.ml.hi_sam import load_text_sam

    path = ctx.hf_file(Model.TEXT_SAM, "mayocream/koharu-text-sam-ts-l", "model.safetensors")
    return load_text_sam(_state_dict(path), ctx.device)


@dataclass(frozen=True)
class Spec:
    path: str  # weights, relative to models_dir
    load: Callable[[LoadContext], Any]
    weights_mb: int  # VRAM estimates, replaced by measurements once loaded / used
    work_mb: int  # memory a call needs beyond the weights
    keep: int  # under memory pressure the lowest goes first (then the least recently used)
    gpu: bool = True  # False: runs on the CPU (needs neither the GPU slot nor VRAM)


_Y = "detection/yolo"
SPECS: dict[Model, Spec] = {
    Model.UPSCALE: Spec("upscale/2x-AnimeSharpV4_Fast_RCAN_PU.safetensors", _upscale, 20, 400, 0),
    Model.BUBBLES: Spec(
        f"{_Y}/manga109-segmentation-bubble.pt",
        _yolo(Model.BUBBLES, "huyvux3005/manga109-segmentation-bubble", "best.pt"),
        120,
        900,
        5,
    ),
    Model.CONJOINED: Spec("detection/rtdetr/comic-text-and-bubble-detector", _conjoined, 180, 500, 5),
    Model.OUTSIDE_TEXT: Spec(
        f"{_Y}/animetext_yolov12x.pt",
        _yolo(Model.OUTSIDE_TEXT, "deepghs/AnimeText_yolo", "yolo12x_animetext/model.pt"),
        250,
        600,
        5,
    ),
    Model.PANELS: Spec(
        f"{_Y}/manga109_v2023.12.07_l_yolov11.pt",
        _yolo(Model.PANELS, "deepghs/manga109_yolo", "v2023.12.07_l_yv11/model.pt"),
        110,
        500,
        5,
    ),
    Model.MANGA_OCR: Spec("ocr/manga-ocr-base", _manga_ocr, 450, 200, 4),
    Model.HAYAI: Spec("ocr/hayai-ocr-v2.5-nova", _hayai, 650, 400, 4),
    Model.TEXT_LINES: Spec("detection/ctd/comictextdetector.pt.onnx", _text_lines, 0, 0, 9, gpu=False),
    Model.LAMA: Spec("inpainting/lama/lama-manga.safetensors", _lama, 200, 1500, 2),
    Model.TEXT_SAM: Spec("detection/text_sam/koharu-text-sam-ts-l.safetensors", _text_sam, 700, 1500, 3),
}
