"""Drafting: an image file made ready for an agent to translate. The text is detected, cleaned
away and read, and the page's lettering size measured; nothing is translated yet.

A long strip (a webtoon chapter as one tall image) is cut at text-free rows into sections, each
drafted as a page of its own ("<page id>#<n>"); the strip's page document lists them, and its
output is their renders stitched together. Sections share one processing scale and one
lettering size, so the text stays the same size along the strip.

    drafted = draft_file(project, "001.png", Path("ch1/001.png"), config, Path("out/001.png"))
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from mangatl.common.cancellation import CancellationManager
from mangatl.common.image_utils import convert_image_to_target_mode, upscale_image
from mangatl.common.log import log_message
from mangatl.pipeline import stages
from mangatl.pipeline.strip import TARGET_RATIO, detect_strip_text_rows, find_cut_rows
from mangatl.project import capture
from mangatl.project.store import Project
from mangatl.settings import Settings


@dataclass
class Drafted:
    """One drafted page (or strip section) and its render, with no text yet."""

    page_id: str
    work: stages.WorkPage
    image: Image.Image
    outcomes: dict = field(default_factory=dict)


def target_mode(config: Settings, output_path: Path | None, source: Path) -> str:
    """RGB for JPEG output, RGBA for PNG and other formats in auto mode."""
    fmt = config.output.format
    ext = (output_path or source).suffix.lower()
    return "RGB" if fmt == "jpeg" or (fmt == "auto" and ext in (".jpg", ".jpeg")) else "RGBA"


def _pre_upscale(image: Image.Image, config: Settings) -> Image.Image:
    pre = config.preprocessing
    if not pre.upscale or pre.upscale_factor <= 1.01:
        return image
    return upscale_image(image, pre.upscale_factor, config.models, model_type=pre.upscale_model)


def processing_scale(image: Image.Image, config: Settings) -> float:
    """Kernels and font sizes scale with the page, relative to 1 MP (preprocessing.auto_scale)."""
    if not config.preprocessing.auto_scale:
        return config.preprocessing.processing_scale
    width, height = image.size
    return math.sqrt(width * height / 1_000_000)


def work_page(
    image: Image.Image,
    image_format: str | None,
    mode: str,
    config: Settings,
    source: Path,
    cancel: CancellationManager | None = None,
) -> stages.WorkPage:
    """A working page for the stages, from an image already in `mode`."""
    image = _pre_upscale(image, config)
    mime_type, cv2_ext = stages.get_image_encoding_params(image_format)
    return stages.WorkPage(
        config=config,
        image=image,
        processing_scale=processing_scale(image, config),
        target_mode=mode,
        mime_type=mime_type,
        cv2_ext=cv2_ext,
        image_format=image_format,
        source_path=source,
        original=image.copy(),
        cancel=cancel,
    )


def draft(w: stages.WorkPage, strip_glyph_size: list[float] | None = None) -> stages.WorkPage:
    """Detect, clean, read and size the page; every region's translation is empty."""
    stages.detect(w)
    if w.bubbles or w.outside:
        stages.clean(w)
        stages.prepare(w, refine_masks=True)
        if w.ordered:
            stages.ocr(w)
            w.translations = [""] * len(w.ordered)
            stages.typeset(w, strip_glyph_size)
    return w


def _render(w: stages.WorkPage) -> tuple[Image.Image, dict]:
    outcomes: dict = {}
    image = stages.render(w, outcomes=outcomes) if w.typeset_done else stages.result(w)
    return (image if image.mode == w.target_mode else image.convert(w.target_mode)), outcomes


def draft_file(
    project: Project,
    page_id: str,
    path: Path,
    config: Settings,
    output_path: Path,
    section_output: Callable[[str], Path] | None = None,
    cancel: CancellationManager | None = None,
) -> list[Drafted]:
    """Draft one image file and record it in the project: one page, or a long strip's sections
    (then also the strip's own document). `section_output(section_id)`: where a section's render
    is written (recorded as its output); the strip's output is `output_path`. Returns the drafted
    pages (the caller writes their images)."""
    with Image.open(path) as opened:
        image_format = opened.format
        mode = target_mode(config, output_path, path)
        image = convert_image_to_target_mode(opened, mode)
    cuts = (
        find_cut_rows(image, lambda crop: detect_strip_text_rows(crop, path, config))
        if config.preprocessing.split_long_strips
        else []
    )
    if not cuts:
        w = draft(work_page(image, image_format, mode, config, path, cancel))
        capture.capture(project, page_id, work=w, source_path=path, output_path=output_path)
        rendered, outcomes = _render(w)
        return [Drafted(page_id, w, rendered, outcomes)]

    width, height = image.size
    bounds = [0, *cuts, height]
    log_message(f"Long strip {page_id} ({width}x{height}): {len(bounds) - 1} sections", always_print=True)
    section_config = config
    if config.preprocessing.auto_scale:  # one scale for all sections, from a nominal section
        pre = config.preprocessing
        upscale = pre.upscale_factor if pre.upscale and pre.upscale_factor > 1.01 else 1.0
        section_config = config.updated(
            **{
                "preprocessing.processing_scale": math.sqrt(TARGET_RATIO) * width * upscale / 1000,
                "preprocessing.auto_scale": False,
            }
        )
    glyph_size: list[float] = []  # the first section with lettering sets the strip's size
    drafted = []
    for n, (top, bottom) in enumerate(zip(bounds, bounds[1:]), 1):
        sid = f"{page_id}#{n}"
        box = (0, top, width, bottom)
        w = draft(work_page(image.crop(box), "PNG", mode, section_config, path, cancel), glyph_size)
        out = section_output(sid) if section_output is not None else None
        capture.capture(project, sid, work=w, source_path=path, source_crop=(mode, box), output_path=out)
        rendered, outcomes = _render(w)
        drafted.append(Drafted(sid, w, rendered, outcomes))
    capture.capture_strip(
        project,
        page_id,
        source_path=path,
        target_mode=mode,
        strip=image,
        sections=[d.page_id for d in drafted],
        config=config,
        output_path=output_path,
    )
    return drafted


def stitch(images: list[Image.Image], mode: str) -> Image.Image:
    """A strip's sections, top to bottom."""
    out = Image.new(mode, (images[0].width, sum(im.height for im in images)))
    y = 0
    for im in images:
        out.paste(im if im.mode == mode else im.convert(mode), (0, y))
        y += im.height
    return out
