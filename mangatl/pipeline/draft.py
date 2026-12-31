"""Drafting: an image file made ready for an agent to translate. The text is detected, cleaned
away and read, and the page's lettering size measured; nothing is translated yet.

A long strip (a webtoon chapter as one tall image) is cut at text-free rows into sections, each
drafted as a page of its own ("<page id>#<n>"); the strip's document lists them, and its output is
their renders stitched together.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path
from threading import Event

from PIL import Image

from mangatl.clean.bubbles import clean
from mangatl.clean.outside_text import bubble_mask, erase
from mangatl.common.log import log_message
from mangatl.detect.bubbles import detect_bubbles, detect_panels
from mangatl.detect.outside_text import find_text
from mangatl.detect.reading_order import in_reading_order
from mangatl.engine import Model, Models
from mangatl.engine.jobs import check
from mangatl.ocr.read import read
from mangatl.pipeline.strip import find_cut_rows
from mangatl.pipeline.work import WorkPage, opened, save
from mangatl.project.model import Page, Source
from mangatl.project.store import Project
from mangatl.settings import Settings
from mangatl.typeset.page import measure, measure_on_art


def detect(w: WorkPage) -> None:
    """The bubbles, the panels, and the text on the art, which is erased from w.image. Without the
    outside-text model (it is gated) only bubbles are found."""
    with_text = w.models.has(Model.OUTSIDE_TEXT)
    bubbles, text_free = detect_bubbles(w.image, w.models, with_text)
    w.page.panels = detect_panels(w.image, w.models)
    w.add(bubbles)
    if with_text:
        found = find_text(w.image, bubbles, text_free, w.glyphs, w.models)
        keep_out = bubble_mask(bubbles, w.image.size)
        w.image, on_art = erase(w.image, found, bubbles, keep_out, w.page.panels, w.glyphs, w.models)
        w.add(on_art)


def draft(w: WorkPage, glyph_size: float | None = None, cancel: Event | None = None) -> None:
    """Detect, clean, read and size the page. `glyph_size`: its lettering's, when it is known."""
    detect(w)
    check(cancel)
    clean(w, w.regions)
    w.page.regions = in_reading_order(w.regions, w.page.panels)
    check(cancel)
    read(w, w.regions)
    measure(w, glyph_size)
    measure_on_art(w, w.regions)


def draft_file(
    project: Project,
    page_id: str,
    path: Path,
    config: Settings,
    output: Callable[[str], Path],
    models: Models,
    cancel: Event | None = None,
) -> list[WorkPage]:
    """Draft one image file into the project: one page, or a long strip's sections (then also the
    strip's own document). `output(page_id)`: where a page's render is written, by the caller."""
    data = path.read_bytes()

    def new(pid: str, crop: tuple[int, int, int, int] | None = None) -> Page:
        source = Source(str(path), project.put_blob(data), crop)
        return Page(pid, source, config, output=str(output(pid)))

    def text_rows(crop: Image.Image) -> list[tuple[int, int]]:
        bubbles, outside = detect_bubbles(crop, models, with_text=False)
        return [(int(b[1]), int(b[3])) for b in [*(b.bbox for b in bubbles), *outside]]

    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        cuts = find_cut_rows(image.convert("RGBA"), text_rows)
    if not cuts:
        pages = [new(page_id)]
    else:
        rows = [0, *cuts, height]
        log_message(f"Long strip {page_id} ({width}x{height}): {len(rows) - 1} sections", show=True)
        pages = [
            new(f"{page_id}#{n}", (0, top, width, bottom))
            for n, (top, bottom) in enumerate(zip(rows, rows[1:]), 1)
        ]
    drafted: list[WorkPage] = []
    for page in pages:
        w = opened(page, data, models)
        # the first section with lettering sets the strip's size
        draft(w, next((d.page.glyph_size for d in drafted if d.page.glyph_size), None), cancel)
        save(project, w)
        drafted.append(w)
    if cuts:
        strip = new(page_id)
        strip.sections = [page.id for page in pages]
        project.save_page(strip)
    return drafted
