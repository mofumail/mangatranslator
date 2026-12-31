"""Erasing text on the art: a flat fill where its background is plain, LaMa elsewhere."""

from __future__ import annotations

import math
from itertools import combinations

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

from mangatl.clean import text_color
from mangatl.clean.lama import inpaint
from mangatl.common.boxes import Box, bounds, center, clip, groups, holds_center
from mangatl.common.images import to_bgr
from mangatl.detect.glyphs import THRESHOLD, GlyphMap
from mangatl.detect.outside_text import Found, grown
from mangatl.detect.tilt import tilt
from mangatl.engine import Models
from mangatl.project.model import Color, Fill, OnArt, Region

RING = 2  # px around a text whose color says what its background is
SOLID = 0.95  # share of the ring near its median that makes the background plain
FLAT_P90 = 6  # and 90% of it this near: paper measured 2-6; blurred dark art 9-10
TOLERANCE = 15
MARGIN = 0.1  # erased around a detection, as a share of its sides
TOGETHER = 0.02  # texts whose centres are this near (of the page's shorter side) are one background
MAX_GROUP = 1568  # px: a bigger group is erased text by text (it shapes the output: a tuned value)


def bubble_mask(bubbles: list[Region], size: tuple[int, int]) -> np.ndarray | None:
    """Where erasing text on the art must not reach: the bubbles, and a little around them."""
    if not bubbles:
        return None
    mask = np.bitwise_or.reduce([b.inside for b in bubbles])
    return cv2.dilate(mask, np.ones((11, 11), np.uint8))


def erase(
    image: Image.Image,
    found: list[Found],
    bubbles: list[Region],
    keep_out: np.ndarray | None,
    panels: list[Box],
    glyphs: GlyphMap,
    models: Models,
) -> tuple[Image.Image, list[Region]]:
    """The page without this text, and the text's regions. Flat fills are left to the renderer
    (`OnArt.fill`). `keep_out`: see bubble_mask."""
    boxes: list[Box] = [tuple(int(c) for c in box) for box, _ in found]  # type: ignore[misc]
    room = grown([box for box, _ in found], [b.bbox for b in bubbles], panels, image.size)
    on_dark = [_on_dark(image, box) for box in boxes]
    page, letters = to_bgr(image), glyphs.prob > THRESHOLD if found else None
    regions = []
    for (_, confidence), box, bbox, dark in zip(found, boxes, room, on_dark, strict=True):
        x1, y1, x2, y2 = clip(box, image.size)
        assert letters is not None
        angle = tilt(page[y1:y2, x1:x2], letters[y1:y2, x1:x2], dark_text=not dark)
        color = text_color.WHITE if dark else text_color.BLACK
        regions.append(Region(bbox, confidence=confidence, art=OnArt(box, color, angle)))

    original, color_page = image, text_color.is_color_page(glyphs.image)
    colors: list[tuple[Box, Color]] = []
    for group in _groups(boxes, image.size):
        mask = np.zeros((image.height, image.width), bool)
        for i in group:
            x1, y1, x2, y2 = _with_margin(boxes[i], image.size)
            mask[y1:y2, x1:x2] = True
        if keep_out is not None:
            mask &= keep_out == 0
        if not mask.any():
            continue
        whole: Box = bounds(boxes[i] for i in group)  # type: ignore[assignment]
        votes = [dark for box, dark in zip(boxes, on_dark, strict=True) if holds_center(whole, box)]
        background: Color = (0, 0, 0) if 2 * sum(votes) >= len(votes) else (255, 255, 255)
        color, plain = background_color(image, whole)
        if color is not None:
            background = color if plain else background
            prob = glyphs.prob if color_page else None
            colors.append((whole, text_color.text_color(original, whole, background, color_page, prob)))
            # The background of the boxes the translations are drawn in decides, when it is plain
            around, around_plain = background_color(
                image, clip(bounds(regions[i].bbox for i in group), image.size)
            )
            if around is not None and around_plain:
                background, plain = around, True
        inside = np.zeros_like(mask)
        x1, y1, x2, y2 = clip(whole, image.size)
        inside[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
        if plain or not inside.any():
            for i in group:
                art, bbox = regions[i].art, regions[i].bbox
                assert art is not None and letters is not None
                art.fill = Fill(
                    background, _around_art(page, bbox, art.detected, background, letters, keep_out)
                )
        else:
            image = inpaint(image, glyphs.letters_in(inside, keep_out), models)
    for region in regions:
        assert region.art is not None
        exact = [c for box, c in colors if box == region.art.detected]
        near = exact or [c for box, c in colors if holds_center(box, region.bbox)]
        region.art.text_color = near[0] if near else region.art.text_color
    return image, regions


def _around_art(
    page: np.ndarray, bbox: Box, detected: Box, color: Color, letters: np.ndarray, keep_out: np.ndarray | None
) -> np.ndarray | None:
    """`keep_out` with the art in a region's box: the box is bigger than the text was, and a fill of
    all of it covered drawings and frame lines beside the text. Art is each connected shape of the
    page that stands out from the background and isn't, for the most part, lettering or inside the
    detection; where it runs through the detection it stays too, but for what is right beside a letter."""
    height, width = page.shape[:2]
    off = cv2.absdiff(page, np.full_like(page, color[::-1])).max(axis=2) > TOLERANCE
    count, labels = cv2.connectedComponents(off.astype(np.uint8))
    shapes = labels.astype(np.intp)
    own = np.zeros((height, width), bool)
    x1, y1, x2, y2 = detected
    own[max(0, y1 - RING) : y2 + RING, max(0, x1 - RING) : x2 + RING] = True
    text = np.bincount(shapes[letters | own], minlength=count)
    is_art = 2 * text < np.bincount(shapes.ravel(), minlength=count)
    is_art[0] = False  # the background
    beside = cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    x1, y1, x2, y2 = clip(bbox, (width, height))
    box = np.s_[y1:y2, x1:x2]
    art = is_art[shapes[box]] & ~(own & beside)[box]
    if not art.any():
        return keep_out
    kept = np.zeros((height, width), np.uint8) if keep_out is None else keep_out.copy()
    kept[box][art] = 255
    return kept


def _with_margin(box: Box, size: tuple[int, int]) -> Box:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
    return clip((max(0, x1 - dx), max(0, y1 - dy), math.ceil(x2 + dx), math.ceil(y2 + dy)), size)


def _groups(boxes: list[Box], size: tuple[int, int]) -> list[list[int]]:
    """The texts erased together."""
    masks = [_with_margin(b, size) for b in boxes]
    near = [
        (i, j)
        for i, j in combinations(range(len(boxes)), 2)
        if math.dist(center(masks[i]), center(masks[j])) <= min(size) * TOGETHER
    ]
    out = []
    for group in groups(len(boxes), near):
        x1, y1, x2, y2 = bounds(masks[i] for i in group)
        out += [[i] for i in group] if max(x2 - x1, y2 - y1) > MAX_GROUP else [group]
    return out


def _on_dark(image: Image.Image, box: Box) -> bool:
    """Whether the text's background, the commoner of its box's two main colors, is dark."""
    pixels = np.asarray(image.crop(box))[..., :3].reshape(-1, 3)
    # Every 4th pixel is plenty to find two colors, at a tenth of the cost
    sample = pixels[::4] if len(pixels) >= 8 else pixels
    found = KMeans(n_clusters=2, random_state=42, n_init=1).fit(sample)  # type: ignore[arg-type]
    r, g, b = found.cluster_centers_[np.argmax(np.bincount(np.asarray(found.labels_)))]
    return bool(0.299 * r + 0.587 * g + 0.114 * b < 128)


def background_color(image: Image.Image, box: Box) -> tuple[Color | None, bool]:
    """The color around a box, and whether it is plain enough to fill the box with (None: too
    little of the page is left around it)."""
    x1, y1, x2, y2 = clip((box[0] - RING, box[1] - RING, box[2] + RING, box[3] + RING), image.size)
    ring = np.ones((max(0, y2 - y1), max(0, x2 - x1)), bool)
    ring[max(0, box[1] - y1) : max(0, box[3] - y1), max(0, box[0] - x1) : max(0, box[2] - x1)] = False
    if np.count_nonzero(ring) < 20:
        return None, False
    pixels = np.asarray(image.crop((x1, y1, x2, y2)).convert("RGB"))[ring].astype(int)
    median = np.median(pixels, axis=0).astype(int)
    off = np.max(np.abs(pixels - median), axis=1)
    # Truly flat only: blurred dark art passes the first test alone and got hard black boxes
    plain = float(np.mean(off <= TOLERANCE)) >= SOLID and float(np.percentile(off, 90)) <= FLAT_P90
    return tuple(int(c) for c in median), plain  # type: ignore[return-value]


# ------------------------------------------------------------------ fills
def paint(image: Image.Image, mask: np.ndarray, color: Color) -> Image.Image:
    """A copy of the image with `color` wherever `mask` is set."""
    painted = image.copy()
    painted.paste(color, (0, 0), Image.fromarray(mask.astype(np.uint8) * 255))
    return painted


def paint_fill(image: Image.Image, region: Region) -> Image.Image:
    """The region's flat fill painted: its whole box, but for what the fill keeps out of. It isn't
    turned with the text: a turned one left source lettering beside it."""
    assert region.art is not None and region.art.fill is not None
    fill = region.art.fill
    x1, y1, x2, y2 = clip(region.bbox, image.size)
    mask = np.zeros((image.height, image.width), bool)
    mask[y1:y2, x1:x2] = True
    if fill.keep_out is not None:
        mask &= fill.keep_out == 0
    return paint(image, mask, fill.color)
