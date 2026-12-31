"""Editing a drafted page's regions by hand (the agent or a person): text on the art the detector
missed, a detection to split or merge, and leftover lettering to clean up.

    ids = add_text(w, [(820, 40, 990, 410)])              # a sound effect the detector missed
    ids = add_text(w, [box_a, box_b], remove=["r7"])      # r7 was two texts: split it
    ids = add_text(w, [union], remove=["r3", "r4"])       # r3 and r4 are one text: merge them
    restore(w, [(420, 60, 560, 140)])                     # art cleaning took: the original again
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

from mangatl.clean.outside_text import TOLERANCE, background_color, bubble_mask, erase, paint, without
from mangatl.common.boxes import Box, clip, holds_center, overlap
from mangatl.common.images import components, to_bgr
from mangatl.detect.glyphs import MIN_DILATION, ellipse
from mangatl.detect.outside_text import Found
from mangatl.detect.reading_order import in_reading_order
from mangatl.ocr.read import read
from mangatl.pipeline.work import WorkPage
from mangatl.project.model import Region
from mangatl.typeset.page import measure_on_art

MIN_SIDE = 6  # px: a box smaller than this has nothing to read
MIN_INK = 20  # letter pixels in a box for its letters to set its bounds
INK_PAD = 3  # px around the letters
VISIBLE_CHANGE = 8  # a pixel changed by cleaning: some channel by more than this (of 255)
MOSTLY_IN = 0.5  # of a shape inside a box to clean: it is what the box was drawn around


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
    ink = w.glyphs.letters(box)[y1:y2, x1:x2]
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
    again = _inside(boxes, image.size)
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
    measure_on_art(w, new)
    return [r.id for r in regions if r in new]


def restore(w: WorkPage, boxes: list[Box]) -> None:
    """The original art back inside `boxes` (from check_box), but for the bubbles: what cleaning took
    of a drawing. Lettering in a box comes back with it."""
    assert w.canvas is not None
    back = _inside(boxes, w.image.size)
    if (in_bubble := bubble_mask([r for r in w.regions if not r.art], w.image.size)) is not None:
        back &= in_bubble == 0
    canvas = np.array(w.canvas)
    canvas[back] = np.asarray(w.original.convert(w.canvas.mode))[back]
    w.canvas = Image.fromarray(canvas)
    for r in w.regions:  # flat fills are painted over the canvas
        if r.art and r.art.fill and any(overlap(r.bbox, box) > 0 for box in boxes):
            kept = r.art.fill.keep_out
            kept = np.zeros(back.shape, np.uint8) if kept is None else kept.copy()
            kept[back] = 255
            r.art.fill = replace(r.art.fill, keep_out=kept)


def clean_up(w: WorkPage, boxes: list[Box]) -> list[float]:
    """Erase what cleaning left inside `boxes` (from check_box) on the canvas. On a plain background
    the shapes that are mostly inside the box and the letters still there, whole; a frame line
    running through stays (the whole box goes when there is nothing else). On art the whole box is
    redrawn from its surroundings. Returns the share of each box's pixels that visibly changed."""
    assert w.canvas is not None
    changed = []
    for box in boxes:
        before, asked = to_bgr(w.canvas), _inside([box], w.image.size)
        color, plain = background_color(w.canvas, box)
        if color is not None and plain:
            off = np.abs(before.astype(np.int16) - np.array(color[::-1], np.int16)).max(axis=2) > TOLERANCE
            # letters cleaned before are gone, whatever the original's letter map says
            there = np.abs(before.astype(np.int16) - to_bgr(w.original)).max(axis=2) <= VISIBLE_CHANGE
            found = (w.glyphs.letters(box) & there) | _mostly_in(off, asked)
            edges = cv2.dilate(found.astype(np.uint8), ellipse(MIN_DILATION)) > 0
            after = paint(w.canvas, edges & (~off | found) if (found & off).any() else asked, color)
        else:
            after = without(w.canvas.convert("RGB"), asked, w.models, seam=box).convert("RGBA")
        a, b = (np.asarray(im.crop(box)).astype(np.int16)[..., :3] for im in (w.canvas, after))
        changed.append(float((np.abs(a - b).max(axis=2) > VISIBLE_CHANGE).mean()))
        w.canvas = after
    return changed


def _inside(boxes: Iterable[Box], size: tuple[int, int]) -> np.ndarray:
    """Boxes as a mask of the page."""
    mask = np.zeros((size[1], size[0]), bool)
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = True
    return mask


def _mostly_in(ink: np.ndarray, asked: np.ndarray) -> np.ndarray:
    """The connected shapes of `ink` that are mostly inside `asked`, whole."""
    labels, stats = components(ink)
    taken = np.bincount(labels[asked], minlength=len(stats)) >= MOSTLY_IN * stats[:, cv2.CC_STAT_AREA]
    taken[0] = False  # the background
    return taken[labels]
