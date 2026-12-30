"""Text outside the bubbles (narration, signs, sound effects): the detector's finds, and the
letters it missed, without what belongs to a bubble and without page numbers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

import cv2
import numpy as np
from PIL import Image

from mangatl.common.boxes import Box, area, belongs, bounds, center, groups, overlap, share_in
from mangatl.common.images import components, to_bgr
from mangatl.common.log import log_message
from mangatl.detect.bubbles import CONTAINED, faint_bubbles, same_place
from mangatl.detect.glyphs import THRESHOLD, GlyphMap, area_scale
from mangatl.engine import Model, Models
from mangatl.ml import yolo
from mangatl.ocr.read import manga_ocr
from mangatl.project.model import Region

CONFIDENCE = 0.5
# Model confidence on crops that confirms a text region the page-level pass missed;
# on 63 sample pages it kept 31 of 44 missed texts and 2 of 60 non-text regions
RECOVERY_CONFIDENCE = 0.2
# Rechecking a region on crops: the page-level pass misses text the model finds once
# the crop changes the scale it sees. Pads are shares of the region's long side
CROP_PADS = (0.25, 0.5, 1.5)
MIN_CROP_PAD = 48
CROP_SIZES = (640, 320)
# A detection belongs to the region when this share of either box lies in the other
REGION_IN_DETECTION = 0.4
DETECTION_IN_REGION = 0.3
# Letters merge into one region when the gap between them is within this share of the larger
# one's letter size. Wider gaps reach art beside the text, and verifying merged regions as one
# lets that art through
LETTER_GAP = 0.4
# Specks and regions smaller than these areas (pixels at the reference scale) are noise
MIN_LETTER_AREA = 20
MIN_TEXT_AREA = 150
LETTER_IN_DETECTION = 0.5  # share of a letter (or word) inside a detection it belongs to
PAGE_NUMBER_MARGIN = 0.1  # page numbers are in the page's margins (shares of its sides)
PAGE_NUMBER_AREA = 0.05  # and no bigger than this share of the page
NARROW = 0.4  # width / height of a column that is grown to hold horizontal text
GROWTH = 2.0
CLEARANCE = 5  # px kept to bubbles, other text and the panel's edges when growing

Found = tuple[Sequence[float], float]  # box, confidence


def find_text(
    image: Image.Image,
    bubbles: list[Region],
    text_free: list[tuple[float, ...]],
    glyphs: GlyphMap,
    models: Models,
) -> list[Found]:
    """The page's text outside its bubbles. `text_free`: boxes the bubble detector took for such
    text, so that a bubble there doesn't claim it."""
    bgr = to_bgr(image)
    boxes: list[Sequence[float]] = [b.bbox for b in bubbles]
    if not bubbles:
        boxes, more = faint_bubbles(image, models)
        text_free = [*text_free, *more]
    found: list[Found] = []
    for f in sorted(
        yolo.boxes(yolo.detect(models, Model.OUTSIDE_TEXT, bgr, CONFIDENCE)), key=lambda f: -area(f[0])
    ):
        if not any(share_in(f[0], g[0]) > CONTAINED for g in found):
            found.append(f)
    found = [f for f in found if not _in_bubble(f[0], boxes, text_free)]
    found += _missed(bgr, found, bubbles, glyphs, models)
    return [f for f in found if not _page_number(image, f[0], models)]


def _in_bubble(text: Sequence[float], bubbles: list, text_free: list) -> bool:
    """Whether the bubble the text overlaps most holds it. A bubble that is really the text's own
    box, seen as a bubble, holds nothing."""
    near = [
        b
        for b in bubbles
        if overlap(text, b) > 0 and not any(belongs(text, t) and same_place(b, t) for t in text_free)
    ]
    return bool(near) and belongs(text, max(near, key=lambda b: overlap(text, b)))


def _page_number(image: Image.Image, box: Sequence[float], models: Models) -> bool:
    """A small text in a margin that reads as a page number ("20", "p. 20", "- 20 -"). The sides
    count too, where page numbers run down the edge (ch6 015: "161")."""
    x1, y1, x2, y2 = (int(c) for c in box)
    w, h = image.size
    x, y = center((x1, y1, x2, y2))
    m = PAGE_NUMBER_MARGIN
    in_margin = y < h * m or y > h * (1 - m) or x < w * m or x > w * (1 - m)
    if not in_margin or (x2 - x1) * (y2 - y1) >= w * h * PAGE_NUMBER_AREA:
        return False
    # manga-ocr returns full-width characters; NFKC folds them to ASCII
    text = unicodedata.normalize("NFKC", manga_ocr(image.crop((x1, y1, x2, y2)), models))
    return bool(re.match(r"^\s*[-–—―ー]?\s*(?:page\.?|p\.?)?\s*\d+\s*[-–—―ー]?\s*$", text, re.IGNORECASE))


# ------------------------------------------------------------------ text the detector missed
def _missed(
    bgr: np.ndarray, found: list[Found], bubbles: list[Region], glyphs: GlyphMap, models: Models
) -> list[Found]:
    """Letters outside every bubble and detection, kept where the detector finds text on crops
    around them, and joined where one of its boxes spans several, like the words of a caption."""
    grow = 2 * glyphs.radius
    covered = np.zeros(bgr.shape[:2], bool)
    for bubble in bubbles:
        covered |= bubble.inside > 0
    covered = cv2.dilate(covered.astype(np.uint8), np.ones((grow + 1,) * 2, np.uint8)).astype(bool)
    # Letters of found text spill past its box
    for pad, box in [*((0, b.bbox) for b in bubbles), *((grow, f[0]) for f in found)]:
        x1, y1, x2, y2 = (int(c) for c in box)
        covered[max(0, y1 - pad) : y2 + pad, max(0, x1 - pad) : x2 + pad] = True

    words: list[Found] = []
    detections: list[Sequence[float]] = []
    for letters in _letter_groups((glyphs.prob > THRESHOLD) & ~covered):
        near = _detected_near(bgr, bounds(letters), models)
        boxes = [d for d, _ in near]
        detections += boxes
        # Art merged into the group, such as a censor bar beside the letters, stays out
        kept = [b for b in letters if any(share_in(b, d) > LETTER_IN_DETECTION for d in boxes)]
        if kept:
            words.append((bounds(kept), max(c for _, c in near)))
    inside = [
        [i for i, (box, _) in enumerate(words) if share_in(box, d) > LETTER_IN_DETECTION] for d in detections
    ]
    texts = [
        [words[i] for i in g] for g in groups(len(words), [(i, held[0]) for held in inside for i in held[1:]])
    ]
    if texts:
        log_message(f"{len(texts)} texts on the art recovered", show=True)
    return [(bounds(b for b, _ in text), max(c for _, c in text)) for text in texts]


def _letter_groups(ink: np.ndarray) -> list[list[Box]]:
    """The boxes of connected ink, grouped into texts by the gaps between them."""
    scale = area_scale(ink.shape)
    _, stats = components(ink)
    letters = sorted(
        (int(x), int(y), int(x + w), int(y + h), int(a))
        for x, y, w, h, a in stats[1:]
        if a >= MIN_LETTER_AREA * scale
    )
    x1, y1, x2, y2, _ = np.array(letters, int).reshape(-1, 5).T
    # Long strokes are measured by their width, so a line doesn't reach far letters
    size = np.minimum(np.maximum(x2 - x1, y2 - y1), 2 * np.minimum(x2 - x1, y2 - y1) + 2)
    gap = np.maximum(
        np.maximum.outer(x1, x1) - np.minimum.outer(x2, x2),
        np.maximum.outer(y1, y1) - np.minimum.outer(y2, y2),
    )
    near = np.triu(gap <= LETTER_GAP * np.maximum.outer(size, size), 1)
    return [
        [letters[i][:4] for i in g]
        for g in groups(len(letters), zip(*np.nonzero(near)))
        if sum(letters[i][4] for i in g) >= MIN_TEXT_AREA * scale
    ]


def _detected_near(bgr: np.ndarray, region: Box, models: Models) -> list[Found]:
    """The detector's finds on crops around a region, at several pads and input sizes."""
    x1, y1, x2, y2 = region
    found = []
    # One crop per call: batched crops are padded to squares, which found fewer texts on the
    # sample pages and saved under a tenth of a second per page
    for share in CROP_PADS:
        pad = max(MIN_CROP_PAD, int(max(x2 - x1, y2 - y1) * share))
        ox, oy = max(0, x1 - pad), max(0, y1 - pad)
        crop = bgr[oy : y2 + pad, ox : x2 + pad]
        for size in CROP_SIZES:
            for box, c in yolo.boxes(
                yolo.detect(models, Model.OUTSIDE_TEXT, crop, RECOVERY_CONFIDENCE, size)
            ):
                box = box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy
                if share_in(region, box) > REGION_IN_DETECTION or share_in(box, region) > DETECTION_IN_REGION:
                    found.append((box, c))
    return found


# ------------------------------------------------------------------ room for the translation
def grown(
    texts: list[Sequence[float]], bubbles: list[Box], panels: list[Box], size: tuple[int, int]
) -> list[Box]:
    """The boxes the translations are drawn in: narrow columns are widened (horizontal text would
    come out tiny in them) inside their panel, clear of the bubbles and of the other texts."""
    width, height = size

    def with_clearance(box: Sequence[float]) -> Box:
        x1, y1, x2, y2 = (int(c) for c in box)
        c = CLEARANCE
        return max(0, x1 - c), max(0, y1 - c), min(width, x2 + c), min(height, y2 + c)

    boxes: list[Box] = [tuple(int(c) for c in t) for t in texts]  # type: ignore[misc]
    obstacles = [with_clearance(b) for b in bubbles]
    for i, text in enumerate(texts):
        x1, y1, x2, y2 = np.asarray(text, np.float32)
        w, h = x2 - x1, y2 - y1
        if float(w) / float(max(1, h)) > NARROW:
            continue
        x, y = x1 + w / 2, y1 + h / 2
        new = [
            max(0, int(x - w * GROWTH / 2)),
            max(0, int(y - h * GROWTH / 2)),
            min(width, int(x + w * GROWTH / 2)),
            min(height, int(y + h * GROWTH / 2)),
        ]
        panel = next((p for p in panels if p[0] <= x <= p[2] and p[1] <= y <= p[3]), None)
        if panel:
            for side in (0, 1):
                low, high = panel[side], panel[side + 2]
                new[side] = max(min(low + CLEARANCE, high), new[side])
                new[side + 2] = min(max(high - CLEARANCE, low), new[side + 2])
        # the other boxes as they are now: those before this one already grown
        others = [with_clearance(b) for j, b in enumerate(boxes) if j != i]
        for obstacle in obstacles + others:
            _retract(new, (float(x1), float(y1), float(x2), float(y2)), obstacle)
        old = boxes[i]
        boxes[i] = min(new[0], old[0]), min(new[1], old[1]), max(new[2], old[2]), max(new[3], old[3])
    return boxes


def _retract(box: list[int], text: Sequence[float], obstacle: Box) -> None:
    """Pull back the side of the grown box that overlaps an obstacle lying beyond the text on that
    side: the one needing the least."""
    if overlap(box, obstacle) <= 0:
        return
    beyond = [
        (box[2] - obstacle[0], 2, obstacle[0]) if obstacle[0] >= text[2] else None,
        (obstacle[2] - box[0], 0, obstacle[2]) if obstacle[2] <= text[0] else None,
        (box[3] - obstacle[1], 3, obstacle[1]) if obstacle[1] >= text[3] else None,
        (obstacle[3] - box[1], 1, obstacle[3]) if obstacle[3] <= text[1] else None,
    ]
    sides = [b for b in beyond if b]
    if sides:
        _, side, edge = min(sides, key=lambda s: s[0])
        box[side] = edge
