"""The page document holds everything typesetting reads: what capture stores, render_inputs gives
back, equal to the live values (and of the same types: boxes are looked up as tuple keys).

`checking_captures()` wraps capture so every typeset page captured inside it is checked against
the live working page (test_studio_gpu drafts and edits a page with it on); READ_KEYS is the list
test_project keeps in step with the code typesetting reads.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
from PIL import Image

# The region keys typesetting reads (typeset.page, typeset.sfx_labels,
# clean.outside_text's fills); test_project checks this list against the code.
READ_KEYS = (
    "bbox",
    "style",
    "dismissed",
    "is_outside_text",
    "mt_skip",
    "ocr_text",
    "original_crop_pil",
    "pending_fill",
    "is_dark_text",
    "text_color_rgb",
    "needs_text_background",
    "tilt_deg",
    "tilt_conf",
)
INFO_KEYS = ("color", "mask", "base_mask", "is_seg", "is_colored", "text_bbox", "text_color_bgr")


@contextmanager
def checking_captures(monkeypatch) -> Iterator[list[str]]:
    """Check every typeset page captured inside; yields the ids checked."""
    from mangatl.pipeline import stored
    from mangatl.project import capture

    checked: list[str] = []
    original = capture.page_document

    def page_document(project, page_id, *, work, **kwargs):
        page = original(project, page_id, work=work, **kwargs)
        if work.typeset_done:
            check_round_trip(project, page, work)
            checked.append(page_id)
        return page

    monkeypatch.setattr(capture, "page_document", page_document)
    monkeypatch.setattr(stored, "page_document", page_document)
    yield checked


def check_round_trip(project, page, w) -> None:
    from mangatl.project.capture import render_inputs

    back = render_inputs(project, page)
    assert back.translated_texts == list(w.translations), f"{page.id}: translations"
    assert tuple(back.sizes) == tuple(w.sizes), f"{page.id}: sizes {tuple(w.sizes)} -> {tuple(back.sizes)}"
    assert [type(v) for v in back.sizes] == [type(v) for v in w.sizes], f"{page.id}: size types"
    assert back.processing_scale == w.processing_scale, f"{page.id}: processing scale"
    assert back.page_glyphs == w.glyphs, f"{page.id}: glyph sizes"
    for live, rebuilt in zip(w.ordered, back.sorted_bubble_data, strict=True):
        for key in READ_KEYS:
            if (live.get(key), rebuilt.get(key)) == (False, None):
                continue
            assert (key in live) == (key in rebuilt), f"{page.id}: {key} in only one of live/rebuilt"
            if key in rebuilt:
                assert _equal(live[key], rebuilt[key]), f"{page.id}: {key}: {live[key]!r} -> {rebuilt[key]!r}"
    live_info, back_info = _render_info(w.cleaning), _render_info(back.processed_bubbles_info)
    for item in w.ordered:
        if not item.get("is_outside_text"):
            a, b = live_info.get(tuple(item["bbox"])), back_info.get(tuple(item["bbox"]))
            assert (a is None) == (b is None), f"{page.id}: cleaning of {item['bbox']}"
            assert a is None or _equal(a, b), f"{page.id}: cleaning of {item['bbox']}"


def _render_info(processed: list[dict]) -> dict:
    """typeset.page's lookup of cleaning results by box, with the fields it reads."""
    return {
        tuple(info["bbox"]): {k: info.get(k) for k in INFO_KEYS}
        for info in processed
        if "bbox" in info and "color" in info and "mask" in info
    }


def _equal(a: Any, b: Any) -> bool:
    """Equal in value and in the types that matter (arrays: dtype too; images: mode too; an int
    is not a float). NumPy scalars count as their Python values."""
    a = a.item() if isinstance(a, np.generic) else a
    b = b.item() if isinstance(b, np.generic) else b
    if isinstance(a, Image.Image) or isinstance(b, Image.Image):
        return (
            isinstance(a, Image.Image)
            and isinstance(b, Image.Image)
            and a.mode == b.mode
            and a.size == b.size
            and np.array_equal(np.asarray(a), np.asarray(b))
        )
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (
            isinstance(a, np.ndarray)
            and isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and np.array_equal(a, b)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if dataclasses.is_dataclass(a) and type(a) is type(b):
        return all(_equal(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b and (isinstance(a, (int, np.integer)) == isinstance(b, (int, np.integer)) or a is None)
