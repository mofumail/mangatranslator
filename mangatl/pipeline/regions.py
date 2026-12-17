"""Editing a drafted page's regions by hand (the agent or a person): text on the art the detector
missed, a detection to split or merge, and leftover lettering to clean up.

    ids = add_text(w, [(820, 40, 990, 410)])              # a sound effect the detector missed
    ids = add_text(w, [box_a, box_b], remove=["r7"])      # r7 was two texts: split it
    ids = add_text(w, [union], remove=["r3", "r4"])       # r3 and r4 are one text: merge them
    clean_up(w, [(400, 1210, 440, 1236)])                 # a stroke cleaning left behind

Added text goes through what drafting does to text on the art (mangatl.detect.outside_text,
mangatl.clean.outside_text): its box is tightened to the letters in it, its letters are erased
from the work image (a solid fill under a plain background, else inpainting), it is read, and it
renders like any other text on the art. Nothing else on the page changes: no re-detection, no
re-sorting of the reading order.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from PIL import Image

from mangatl.common.image_utils import pil_to_cv2
from mangatl.pipeline.stages import WorkPage, _sort_text_elements, ocr

Box = tuple[int, int, int, int]
MIN_SIDE = 6  # px: a box smaller than this has nothing to read
MIN_INK = 20  # glyph pixels in a box for its letters to set its bounds
INK_PAD = 3  # px around the letters


def _clip(box: Iterable, size: tuple[int, int]) -> Box:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    w, h = size
    x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
    y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
    return x1, y1, x2, y2


def check_box(box: Iterable, size: tuple[int, int]) -> Box:
    """`box` clipped to the page; ValueError when it isn't [x1, y1, x2, y2] or is too small."""
    values = list(box)
    if len(values) != 4:
        raise ValueError(f"a box is [x1, y1, x2, y2] in page pixels, not {values}")
    x1, y1, x2, y2 = _clip(values, size)
    if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
        raise ValueError(f"box {values} is outside the page ({size[0]}x{size[1]}) or too small")
    return x1, y1, x2, y2


def _glyph_map(w: WorkPage):
    """The original page's text probability map (shared, built once per loaded page)."""
    from mangatl.clean.page_glyph_map import PageGlyphMap

    if w.glyph_map is None:
        w.glyph_map = PageGlyphMap.for_page(w.original, w.config, False)
    return w.glyph_map


def _restored(w: WorkPage, boxes: list[Box]) -> Image.Image:
    """The work image with the original lettering back inside `boxes` (text a split or merge
    takes over was erased at drafting; it has to be found and erased again)."""
    image = w.image.copy()
    original = w.original if w.original.mode == image.mode else w.original.convert(image.mode)
    for box in boxes:
        image.paste(original.crop(box), box[:2])
    return image


def _tight(box: Box, prob: np.ndarray | None, exclude: np.ndarray, size: tuple[int, int]) -> Box:
    """The box shrunk to the letters inside it (the text probability map, outside bubbles), so a
    loosely drawn box reads and erases like a detection; the box itself without enough ink."""
    from mangatl.clean.glyph_mask import THRESHOLD

    if prob is None:
        return box
    x1, y1, x2, y2 = box
    ink = (prob[y1:y2, x1:x2] > THRESHOLD) & ~exclude[y1:y2, x1:x2]
    if int(ink.sum()) < MIN_INK:
        return box
    ys, xs = np.nonzero(ink)
    tight = _clip(
        (
            x1 + xs.min() - INK_PAD,
            y1 + ys.min() - INK_PAD,
            x1 + xs.max() + 1 + INK_PAD,
            y1 + ys.max() + 1 + INK_PAD,
        ),
        size,
    )
    return tight if tight[2] - tight[0] >= MIN_SIDE and tight[3] - tight[1] >= MIN_SIDE else box


def _bubble_mask(w: WorkPage, boxes: list[Box]) -> np.ndarray:
    """The bubbles (dilated) that erasing text on the art must not touch: every bubble except
    one a box is centred in (text inside a bubble the detector didn't see as one)."""
    from mangatl.detect.outside_text import _build_total_bubble_mask

    def holds(bubble: dict) -> bool:
        bx1, by1, bx2, by2 = bubble["bbox"]
        return any(bx1 <= (b[0] + b[2]) / 2 <= bx2 and by1 <= (b[1] + b[3]) / 2 <= by2 for b in boxes)

    W, H = w.image.size
    return _build_total_bubble_mask([b for b in w.bubbles if not holds(b)], W, H, False)


def _paste_changes(w: WorkPage, image: Image.Image) -> None:
    """Make `image` the work image; the canvas (cleaned bubbles over the work image) takes the
    pixels that changed."""
    old = np.asarray(w.image.convert("RGB"))
    new = np.asarray(image.convert("RGB"))
    changed = (old != new).any(axis=2)
    if w.canvas is not None and changed.any():
        canvas = np.array(w.canvas)
        canvas[changed] = np.asarray(image.convert(w.canvas.mode))[changed]
        w.canvas = Image.fromarray(canvas, w.canvas.mode)
    w.image = image
    w.page_cv = pil_to_cv2(image)


def _panel_of(box: Box, panels: list | None) -> int | None:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for i, (px1, py1, px2, py2) in enumerate(panels or []):
        if px1 <= cx <= px2 and py1 <= cy <= py2:
            return i
    return None


def _insert(w: WorkPage, new: list[dict], at: int | None) -> None:
    """Put the new regions in reading order: at position `at` (where the regions they replace
    were), else each after its nearest predecessor in the automatic order. The rest of the order
    (a translator's fixes included) stays as it is."""
    if at is not None:
        auto = _sort_text_elements([], [dict(i) for i in new], w.config, w.panels)
        ids = [i["region_id"] for i in auto]
        by_id = {i["region_id"]: i for i in new}
        for k, rid in enumerate(ids):
            w.ordered.insert(at + k, by_id[rid])
            w.translations.insert(at + k, "")
            w.ocr_texts.insert(at + k, "")
        return
    for item in new:
        current = [i["region_id"] for i in w.ordered]
        auto = [
            i["region_id"]
            for i in _sort_text_elements([], [dict(i) for i in [*w.ordered, item]], w.config, w.panels)
        ]
        before = auto[: auto.index(item["region_id"])]
        prev = next((rid for rid in reversed(before) if rid in current), None)
        k = current.index(prev) + 1 if prev is not None else 0
        w.ordered.insert(k, item)
        w.translations.insert(k, "")
        w.ocr_texts.insert(k, "")


def add_text(w: WorkPage, boxes: list[Box], remove: Iterable[str] = ()) -> list[str]:
    """Text on the art at `boxes` (page px, clipped with check_box), replacing the text-on-art
    regions `remove` (a split: several boxes for one region; a merge: one box for several).
    Each box becomes a region: tightened to its letters, erased, read. Returns the new ids in
    reading order. The regions it replaces take their translations with them; links to them
    are undone."""
    from mangatl.clean.outside_text import finish_outside_text_work
    from mangatl.detect.outside_text import (
        OutsideTextWork,
        _build_outside_text_data,
        _expand_osb_bboxes,
        _is_color_page,
        _probe_original_text_colors,
    )
    from mangatl.detect.outside_text_detector import OutsideTextDetector
    from mangatl.ocr import line_ocr

    config = w.config
    size = w.image.size
    remove = set(remove)
    n = len(w.ordered)
    if len(w.translations) != n:
        w.translations = [""] * n
    if len(w.ocr_texts) != n:
        w.ocr_texts = [item.get("ocr_text") or "" for item in w.ordered]
    old_at = [k for k, item in enumerate(w.ordered) if item["region_id"] in remove]
    # the original lettering back inside the new boxes only: what a replaced region erased
    # outside them stays erased
    image = _restored(w, boxes)
    glyphs = _glyph_map(w)
    bubbles = _bubble_mask(w, boxes)
    raw = [(_tight(b, glyphs.get(), bubbles, size), 1.0) for b in boxes]
    expanded = _expand_osb_bboxes(raw, config, size[0], size[1], w.bubbles, w.panels, False)
    colors = _probe_original_text_colors(image, raw, False)
    detector = OutsideTextDetector(config.models)
    osb = config.detection.outside_text
    groups, _ = detector.get_text_masks(
        str(w.source_path),
        bbox_expansion_percent_width=osb.bbox_expansion_width,
        bbox_expansion_percent_height=osb.bbox_expansion_height,
        text_box_proximity_ratio=osb.text_box_proximity_ratio,
        image_override=image,
        existing_results=raw,
    )
    png = (w.image_format or "").upper() == "PNG"
    mime, ext = ("image/png", ".png") if png else ("image/jpeg", ".jpg")
    items = _build_outside_text_data(
        image, expanded, raw, colors, {}, set(), mime, ext, config, False, glyphs
    )
    work = OutsideTextWork(
        pil_image=image,
        config=config,
        image_path=w.source_path,
        image_format=w.image_format,
        verbose=False,
        outside_text_results=expanded,
        raw_outside_text_results=raw,
        original_text_colors=colors,
        total_bubble_mask=bubbles,
        outside_detector=detector,
        mask_groups=groups or [],
        img_w=size[0],
        img_h=size[1],
        mime_type=mime,
        cv2_ext=ext,
        outside_text_data=items,
        is_color_page=_is_color_page(w.original),
        glyph_map=glyphs,
    )
    image, items = finish_outside_text_work(work)
    _paste_changes(w, image)

    # the regions replaced leave the page (and any sentence links to them)
    keep = [k for k, item in enumerate(w.ordered) if item["region_id"] not in remove]
    w.ordered = [w.ordered[k] for k in keep]
    w.translations = [w.translations[k] for k in keep]
    w.ocr_texts = [w.ocr_texts[k] for k in keep]
    w.outside = [i for i in w.outside if i["region_id"] not in remove]
    for item in w.ordered:
        if item.get("link") and set(item["link"].split("+")) & remove:
            item.pop("link")

    pages = [i["mt_page"] for i in w.outside if isinstance(i.get("mt_page"), line_ocr.PageLines)]
    page_lines = pages[0] if pages else line_ocr.PageLines(w.original)
    for item in items:
        item["mt_page"] = page_lines  # read like drafting reads text on the art
        item["confidence"] = 1.0
        panel = _panel_of(item["bbox"], w.panels)
        if panel is not None:
            item["panel_id"] = panel
    w.new_ids(items)
    w.outside.extend(items)  # painted after the page's other fills, as detected last
    _insert(w, items, min(old_at) if old_at else None)
    new_ids = [i["region_id"] for i in items]
    ocr(w, new_ids)
    order = [i["region_id"] for i in w.ordered]
    return sorted(new_ids, key=order.index)


VISIBLE_CHANGE = 8  # a pixel changed by cleaning: some channel by more than this (of 255)


def _changed_share(before: Image.Image, after: Image.Image) -> float:
    """The share of pixels that visibly differ between two crops of one size."""
    a, b = (np.asarray(im.convert("RGB")).astype(np.int16) for im in (before, after))
    return float((np.abs(a - b).max(axis=2) > VISIBLE_CHANGE).mean())


def clean_up(w: WorkPage, boxes: list[Box]) -> list[float]:
    """Erase what cleaning left inside `boxes` (page px, clipped with check_box) on the canvas:
    the letters the text map finds in a box (the whole box when it finds none), filled with the
    surrounding colour when that is plain, else inpainted. Returns the share of each box's pixels
    that visibly changed (0: nothing did; a rule or a frame beside letters stays, as the text
    map doesn't take it for one)."""
    import cv2

    from mangatl.clean.glyph_mask import THRESHOLD, glyph_dilation_radius
    from mangatl.clean.outside_text import OSB_SOLID_RATIO_THRESHOLD, _border_pixels, _create_osb_inpainter
    from mangatl.detect.outside_text import border_color, paint_mask

    assert w.canvas is not None
    size = w.canvas.size
    prob = _glyph_map(w).get()
    radius = glyph_dilation_radius(size)
    inpainter = None
    canvas = w.canvas
    changed = []
    for box in boxes:
        x1, y1, x2, y2 = box
        before = canvas.crop(box)
        mask = np.zeros((size[1], size[0]), bool)
        ink = prob[y1:y2, x1:x2] > THRESHOLD if prob is not None else None
        if ink is not None and int(ink.sum()) >= 4:
            grown = cv2.dilate(ink.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)) > 0
            mask[y1:y2, x1:x2] = grown
        else:
            mask[y1:y2, x1:x2] = True
        border = _border_pixels(canvas, box, size[0], size[1])
        color, solid = (
            border_color(border) if border is not None and len(border) >= 20 else ((255, 255, 255), 0.0)
        )
        if solid >= OSB_SOLID_RATIO_THRESHOLD:
            canvas = paint_mask(canvas, mask, color)
        else:
            if inpainter is None:
                inpainter = _create_osb_inpainter(w.config, False) or False
            if inpainter:
                mode = canvas.mode
                canvas = inpainter.inpaint_mask(
                    canvas.convert("RGB"), mask, seed=max(1, w.config.cleaning.seed), composite_clip_bbox=box
                )
                canvas = canvas if canvas.mode == mode else canvas.convert(mode)
            else:
                canvas = paint_mask(canvas, mask, color)
        changed.append(_changed_share(before, canvas.crop(box)))
    w.canvas = canvas
    return changed
