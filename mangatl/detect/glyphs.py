"""Where the letters are: the text segmentation model's per-pixel probability over a page."""

from __future__ import annotations

from functools import cached_property

import cv2
import numpy as np
from PIL import Image

from mangatl.common.boxes import Box
from mangatl.common.images import components, to_gray
from mangatl.engine import Model, Models

# SAM-TS-L was tuned on Manga109, whose single pages are ~830 px wide; pages are
# shrunk toward that scale but never enlarged. At 2x it gave crisper strokes but
# masked sweat marks and screentone as text, and LaMa results were no better
REFERENCE_SHORT_SIDE = 830
WINDOW = 1024
STRIDE = 768
_SQUARE = np.ones((3, 3), np.uint8)
# At the reference scale, 7 px covers white letter outlines and anti-aliasing
REFERENCE_DILATION = 7
MIN_DILATION = 2
THRESHOLD = 0.5
# What LaMa erases also takes the letters found inside each text box with the page at twice its
# text scale. Hollow and outlined SFX that the reference scale half-misses come out whole there,
# but outside text boxes that scale marks hair and hatching
CLOSER = 2
# Big brush strokes are found in part: their tips and outlines are missed, and a box cuts through
# them. LaMa then grows the rest of the stroke back
SOLID_DARK, SOLID_LIGHT = 70, 225  # gray levels lettering on the art is drawn in
STROKE_SHARE = 0.4  # of a solid shape found to be letters: all of it is
# ...but a thin one that runs out of the text's box is as often a line of the drawing (the edge of an
# arm: 0.78 letters; a ring drawn around a moan: 0.5-0.7) as the outline of a letter (0.89 and up)
LINE_SHARE, BRUSH = 0.85, 0.6  # BRUSH: half a stroke's width, in dilation radii, from which it isn't thin


def solid_shapes(
    gray: np.ndarray, marked: np.ndarray, share: float, thin: tuple[float, float] | None = None
) -> np.ndarray:
    """The solid dark and light shapes of a page that are `marked` for at least this share, whole.
    Hairlines and screentone don't join two shapes. `thin`: half a width and the share a shape that
    is nowhere wider needs instead."""
    found = np.zeros_like(marked)
    for solid in (gray <= SOLID_DARK, gray >= SOLID_LIGHT):
        opened = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, _SQUARE)
        labels, stats = components(opened)
        needed = np.full(len(stats), share)
        if thin:
            wide = np.zeros(len(stats), bool)
            wide[labels[cv2.distanceTransform(opened, cv2.DIST_L2, 5) > thin[0]]] = True
            needed[~wide] = thin[1]
        inside = np.bincount(labels[marked], minlength=len(stats))
        taken = inside >= needed * stats[:, cv2.CC_STAT_AREA]
        taken[0] = False  # the rest of the page
        # back to the tips that opening took
        found |= (cv2.dilate(taken[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & solid
    return found


def text_scale(size: tuple[int, int]) -> float:
    """Scale that brings a (width, height) page to the model's text size."""
    return min(1.0, REFERENCE_SHORT_SIDE / min(size))


def area_scale(size: tuple[int, int]) -> float:
    """Scale of areas on a page relative to the reference scale."""
    return (min(size) / REFERENCE_SHORT_SIDE) ** 2


def dilation_radius(size: tuple[int, int]) -> int:
    """How far letters are grown on a page to cover their edges, in its pixels."""
    return max(MIN_DILATION, round(REFERENCE_DILATION * min(size) / REFERENCE_SHORT_SIDE))


def ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _window_starts(length: int) -> list[int]:
    if length <= WINDOW:
        return [0]
    starts = list(range(0, length - WINDOW + 1, STRIDE))
    if starts[-1] + WINDOW < length:
        starts.append(length - WINDOW)
    return starts


class _Scaled:
    """The page at one scale, read window by window as parts of it are asked for (each once)."""

    def __init__(self, image: Image.Image, scale: float, models: Models):
        size = max(1, round(image.width * scale)), max(1, round(image.height * scale))
        how = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        self.models = models
        self.rgb = cv2.resize(np.asarray(image.convert("RGB")), size, interpolation=how)
        self.total: np.ndarray = np.zeros(self.rgb.shape[:2], np.float32)
        self.counts = np.zeros_like(self.total)
        self.done: set[tuple[int, int]] = set()

    def probability(self, box: Box) -> np.ndarray:
        x1, y1, x2, y2 = box
        rows, cols = self.total.shape
        for y in _window_starts(rows):
            for x in _window_starts(cols):
                if y >= y2 or y + WINDOW <= y1 or x >= x2 or x + WINDOW <= x1 or (y, x) in self.done:
                    continue
                part = np.s_[y : y + WINDOW, x : x + WINDOW]
                with self.models.use(Model.TEXT_SAM) as sam:
                    self.total[part] += sam.text_probability(self.rgb[part])
                self.counts[part] += 1
                self.done.add((y, x))
        return self.total[y1:y2, x1:x2] / self.counts[y1:y2, x1:x2]


class GlyphMap:
    """The original page's text probability, worked out on first use and shared by everything
    that needs it: the model runs at most once per page, and not at all on pages without need."""

    def __init__(self, image: Image.Image, models: Models):
        self.image, self.models = image, models
        self.radius = dilation_radius(image.size)

    @cached_property
    def prob(self) -> np.ndarray:
        page = _Scaled(self.image, text_scale(self.image.size), self.models)
        rows, cols = page.total.shape
        prob = page.probability((0, 0, cols, rows))
        return cv2.resize(prob, self.image.size, interpolation=cv2.INTER_LINEAR)

    @cached_property
    def _closer(self) -> _Scaled:
        return _Scaled(self.image, CLOSER * text_scale(self.image.size), self.models)

    def _closer_probability(self, box: Box) -> np.ndarray:
        """Probability inside `box` at twice the text scale, at the page's resolution."""
        x1, y1, x2, y2 = box
        rows, cols = self._closer.total.shape
        sx, sy = cols / self.image.width, rows / self.image.height

        # Scaled pixels that linear interpolation back to the box reads
        def reads(start: int, end: int, scale: float, length: int) -> tuple[int, int]:
            first = int(np.floor((start + 0.5) * scale - 0.5)) - 1
            last = int(np.ceil((end - 0.5) * scale - 0.5)) + 2
            return max(0, first), min(length, last)

        (left, right), (top, bottom) = reads(x1, x2, sx, cols), reads(y1, y2, sy, rows)
        # Sampled like resizing the whole scaled map back to the page
        to_scaled = np.array(
            [[sx, 0, (x1 + 0.5) * sx - 0.5 - left], [0, sy, (y1 + 0.5) * sy - 0.5 - top]], np.float32
        )
        return cv2.warpAffine(
            self._closer.probability((left, top, right, bottom)),
            to_scaled,
            (x2 - x1, y2 - y1),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def letters(self, box: Box) -> np.ndarray:
        """The letters inside `box`, at both scales, as a mask of the page."""
        x1, y1, x2, y2 = box
        found = np.zeros(self.prob.shape, bool)
        inside = np.maximum(self.prob[y1:y2, x1:x2], self._closer_probability(box))
        found[y1:y2, x1:x2] = inside > THRESHOLD
        return found

    def letters_in(self, mask: np.ndarray, keep_out: np.ndarray | None = None) -> np.ndarray:
        """Each part of `mask` shrunk to the letters in it, grown to cover their edges. A part
        where the model finds no text stays whole, so text it misses is still erased. Strokes that
        are mostly letters are covered whole, those of a brush also outside `mask`, but not in
        `keep_out`."""
        shrunk = np.zeros_like(mask)
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        if not w or not h:
            return shrunk
        # Letters cut by the mask's edge still grow into it, so look past the edge
        r = self.radius
        ox, oy = max(0, x - r), max(0, y - r)
        crop = np.s_[oy : y + h + r, ox : x + w + r]
        letters = self.prob > THRESHOLD
        letters |= self.letters((x, y, x + w, y + h))
        labels, stats = components(mask[crop])
        for label in range(1, len(stats)):
            x, y, w, h = stats[label, :4]
            near = np.s_[max(0, y - r) : y + h + r, max(0, x - r) : x + w + r]
            part = labels[near] == label
            grown = cv2.dilate(letters[crop][near].astype(np.uint8), ellipse(r)).astype(bool) & part
            shrunk[crop][near] |= grown if grown.any() else part
        gray = to_gray(self.image)
        inside, beyond = (
            cv2.dilate(solid_shapes(gray, letters & mask, STROKE_SHARE, thin).astype(np.uint8), ellipse(r))
            > 0
            for thin in (None, (BRUSH * r, LINE_SHARE))
        )
        strokes = (inside & mask) | beyond
        return shrunk | (strokes if keep_out is None else strokes & (keep_out == 0))
