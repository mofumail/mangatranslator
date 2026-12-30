"""Editing a drafted page's regions by hand (the agent or a person): text on the art the detector
missed, a detection to split or merge, and leftover lettering to clean up.

    ids = add_text(w, [(820, 40, 990, 410)])              # a sound effect the detector missed
    ids = add_text(w, [box_a, box_b], remove=["r7"])      # r7 was two texts: split it
    ids = add_text(w, [union], remove=["r3", "r4"])       # r3 and r4 are one text: merge them
    clean_up(w, [(400, 1210, 440, 1236)])                 # a stroke cleaning left behind

Added text goes through what drafting does to text on the art. Nothing else on the page changes: no
re-detection, no re-sorting of the reading order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image

from mangatl.clean.lama import inpaint
from mangatl.clean.outside_text import background_color, bubble_mask, erase, paint
from mangatl.common.boxes import Box, clip, holds_center
from mangatl.detect.glyphs import THRESHOLD
from mangatl.detect.outside_text import Found
from mangatl.detect.reading_order import in_reading_order
from mangatl.ocr.read import read
from mangatl.pipeline.work import WorkPage
from mangatl.project.model import Region

MIN_SIDE = 6  # px: a box smaller than this has nothing to read
MIN_INK = 20  # letter pixels in a box for its letters to set its bounds
INK_PAD = 3  # px around the letters
VISIBLE_CHANGE = 8  # a pixel changed by cleaning: some channel by more than this (of 255)


def check_box(box: Iterable[float], size: tuple[int, int]) -> Box:
    """`box` clipped to the page; ValueError when it isn't [x1, y1, x2, y2] or is too small."""
    values = list(box)
    if len(values) != 4:
        raise ValueError(f"a box is [x1, y1, x2, y2] in page pixels, not {values}")
    xs, ys = sorted((round(values[0]), round(values[2]))), sorted((round(values[1]), round(values[3])))
    x1, y1, x2, y2 = clip((xs[0], ys[0], xs[1], ys[1]), size)
    if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
        raise ValueError(f"box {values} is outside the page ({size[0]}x{size[1]}) or too small")
    return x1, y1, x2, y2


def _tight(w: WorkPage, box: Box, keep_out: np.ndarray | None) -> Box:
    """The box shrunk to the letters in it (outside bubbles), so a loosely drawn one reads and erases
    like a detection; the box itself without enough of them."""
    x1, y1, x2, y2 = box
    ink = w.glyphs.prob[y1:y2, x1:x2] > THRESHOLD
    if keep_out is not None:
        ink &= keep_out[y1:y2, x1:x2] == 0
    if np.count_nonzero(ink) < MIN_INK:
        return box
    x, y, iw, ih = cv2.boundingRect(ink.astype(np.uint8))
    try:
        pad = INK_PAD
        return check_box((x1 + x - pad, y1 + y - pad, x1 + x + iw + pad, y1 + y + ih + pad), w.image.size)
    except ValueError:
        return box


def add_text(w: WorkPage, boxes: list[Box], remove: Iterable[str] = ()) -> list[str]:
    """Text on the art at `boxes` (from check_box), replacing the text-on-art regions `remove` (a
    split: several boxes for one region; a merge: one box for several). Each box becomes a region:
    tightened to its letters, erased, read. Returns the new ids in reading order. The regions it
    replaces take their translations with them; links to them are undone."""
    remove, panels = set(remove), w.page.panels
    # the original lettering back inside the new boxes only: what a replaced region erased outside
    # them stays erased
    image = w.image.copy()
    for box in boxes:
        image.paste(w.original.crop(box), box[:2])
    bubbles = [r for r in w.regions if not r.art]
    # text inside a bubble the detector didn't see as one may be erased there
    others = [b for b in bubbles if not any(holds_center(b.bbox, box) for box in boxes)]
    keep_out = bubble_mask(others, image.size)
    found: list[Found] = [(_tight(w, box, keep_out), 1.0) for box in boxes]
    image, new = erase(image, found, bubbles, keep_out, panels, w.glyphs, w.models)
    changed = (np.asarray(w.image) != np.asarray(image)).any(axis=2)
    # what a cleaning touch-up took of the art comes back too: only the canvas has those
    again = np.zeros_like(changed)
    for x1, y1, x2, y2 in boxes:
        again[y1:y2, x1:x2] = True
    in_bubble = bubble_mask(bubbles, image.size)
    changed |= again if in_bubble is None else again & (in_bubble == 0)
    w.image = image
    if w.canvas is not None:
        canvas = np.array(w.canvas)
        canvas[changed] = np.asarray(image)[changed]
        w.canvas = Image.fromarray(canvas)

    at = next((i for i, r in enumerate(w.regions) if r.id in remove), None)
    regions = [r for r in w.regions if r.id not in remove]
    for r in regions:
        if r.link and set(r.link.split("+")) & remove:
            r.link = None
    w.add(new)
    for r in new:
        r.panel = next((i for i, panel in enumerate(panels) if holds_center(panel, r.bbox)), None)

    def automatic(some: list[Region]) -> list[str]:
        return [r.id for r in in_reading_order([replace(r) for r in some], panels)]

    # Where the regions they replace were, else each after its predecessor in the automatic order;
    # the rest of the order (a translator's fixes included) stays as it is
    if at is not None:
        regions[at:at] = sorted(new, key=lambda r: automatic(new).index(r.id))
    else:
        for r in new:
            order, current = automatic([*regions, r]), [other.id for other in regions]
            k = order.index(r.id)
            regions.insert(current.index(order[k - 1]) + 1 if k else 0, r)
    w.page.regions = regions
    read(w, new)
    return [r.id for r in regions if r in new]


def clean_up(w: WorkPage, boxes: list[Box]) -> list[float]:
    """Erase what cleaning left inside `boxes` (from check_box) on the canvas: the letters found in a
    box (the whole box when there are none), filled with the surrounding color when that is plain,
    else inpainted. Returns the share of each box's pixels that visibly changed (0: nothing did; a
    rule or a frame beside letters stays, as it isn't taken for one)."""
    assert w.canvas is not None
    grow = np.ones((2 * w.glyphs.radius + 1,) * 2, np.uint8)
    changed = []
    for box in boxes:
        x1, y1, x2, y2 = box
        ink = (w.glyphs.prob[y1:y2, x1:x2] > THRESHOLD).astype(np.uint8)
        mask = np.zeros((w.canvas.height, w.canvas.width), bool)
        mask[y1:y2, x1:x2] = cv2.dilate(ink, grow) > 0 if np.count_nonzero(ink) >= 4 else True
        color, plain = background_color(w.canvas, box)
        if color is not None and plain:
            after = paint(w.canvas, mask, color)
        else:
            after = inpaint(w.canvas.convert("RGB"), mask, w.models, seam=box).convert("RGBA")
        a, b = (np.asarray(im.crop(box)).astype(np.int16)[..., :3] for im in (w.canvas, after))
        changed.append(float((np.abs(a - b).max(axis=2) > VISIBLE_CHANGE).mean()))
        w.canvas = after
    return changed
