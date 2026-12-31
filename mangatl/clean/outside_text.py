"""Erasing text on the art: a flat fill where its background is plain, or the letters painted over
where they stand on plain paper (a label, a black strip), LaMa elsewhere."""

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
from mangatl.common.images import components, to_bgr
from mangatl.detect.glyphs import SOLID_DARK, THRESHOLD, GlyphMap
from mangatl.detect.outside_text import Found, grown
from mangatl.detect.tilt import tilt
from mangatl.engine import Models
from mangatl.project.model import Color, Fill, OnArt, Region
from mangatl.typeset.style import LetterStyle

RING = 2  # px around a text whose color says what its background is
SOLID = 0.95  # share of the ring near its median that makes the background plain
FLAT_P90 = 6  # and 90% of it this near: paper measured 2-6; blurred dark art 9-10
TOLERANCE = 15
MARGIN = 0.1  # erased around a detection, as a share of its sides
TOGETHER = 0.02  # texts whose centres are this near (of the page's shorter side) are one background
MAX_GROUP = 1568  # px: a bigger group is erased text by text (it shapes the output: a tuned value)
# Letters on paper with no line of the drawing running into them are painted over: this share of what
# is right around them is paper. With lines running in, LaMa draws them on
ALL_PAPER = 0.99
# A plate: at least this many px across, and filling this share of its own box; looked for this far
# around the text
PLATE_SIDE, PLATE, PLATE_MARGIN = 10, 0.7, 12
NEARLY_ALL, COLUMN = 0.8, 1.5  # share of a letter in its box; a column's height to its width
DARK_INK = 110  # gray level of letters: those in ink measured 1-100, pink ones 130-140
MARK, CUT = 6, 0.3  # a mark up to this many letter radii big goes whole when this share of it is erased
AROUND = 41  # px: what a mark LaMa made is compared with
# A shape in a text's box that is hardly lettering stays when it is a rule (this many times longer
# than it is thick) or a frame (covering this share of its own box)
NOT_LETTERS, RULE, FRAME = 0.2, 12, 0.15
RULE_LENGTH = 0.5  # of the text's box: a rule under it or a frame around it runs along most of it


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
    page, letters = to_bgr(image), glyphs.prob > THRESHOLD if found else np.zeros((0, 0), bool)
    on_dark = [_on_dark(image, box, letters) for box in boxes]
    regions = []
    for (_, confidence), box, bbox, dark in zip(found, boxes, room, on_dark, strict=True):
        x1, y1, x2, y2 = clip(box, image.size)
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
        dark_ground = 2 * sum(votes) >= len(votes)
        background: Color = (0, 0, 0) if dark_ground else (255, 255, 255)
        color, plain = background_color(image, whole)
        if color is not None:
            background = color if plain else background
            found_color = text_color.text_color(original, whole, background, color_page, glyphs.prob)
            colors.append((whole, found_color))
            # The background of the boxes the translations are drawn in decides, when it is plain
            around, around_plain = background_color(
                image, clip(bounds(regions[i].bbox for i in group), image.size)
            )
            if around is not None and around_plain:
                background, plain = around, True
        ink = not dark_ground and _dark_ink(page, letters, whole)
        inside = mask & (_reach(page, letters, whole, glyphs.radius) if ink else _within(whole, mask.shape))
        if plain or not inside.any():
            for i in group:
                art, bbox = regions[i].art, regions[i].bbox
                assert art is not None
                art.fill = Fill(
                    background, _around_art(page, bbox, art.detected, background, letters, keep_out)
                )
        else:
            for i in group:
                if (plate := _plate(page, boxes[i], letters)) is not None:
                    regions[i].style = LetterStyle(backing="#{:02x}{:02x}{:02x}".format(*plate))
            erased = glyphs.letters_in(inside, keep_out)
            if not dark_ground:  # on one, a dark line is the ground between two things
                area = bounds(_with_margin(boxes[i], image.size) for i in group)
                erased &= ~_dark_rules(page, area, letters)
            erased = _whole_marks(page, erased, glyphs.radius) if ink else erased
            image = without(image, erased if keep_out is None else erased & (keep_out == 0), models)
    for region in regions:
        assert region.art is not None
        exact = [c for box, c in colors if box == region.art.detected]
        near = exact or [c for box, c in colors if holds_center(box, region.bbox)]
        region.art.text_color = near[0] if near else region.art.text_color
    return image, regions


def _within(box: Box, shape: tuple[int, ...]) -> np.ndarray:
    inside = np.zeros(shape[:2], bool)
    x1, y1, x2, y2 = clip(box, (shape[1], shape[0]))
    inside[y1:y2, x1:x2] = True
    return inside


def _dark_ink(page: np.ndarray, letters: np.ndarray, box: Box) -> bool:
    """Whether a text's letters are dark. What belongs to such letters past their box (on a light
    ground) can be told from the drawing: the edges of light or colored ones, and slivers of a dark
    ground between them, look like the ring drawn around a moan and what is seen through it."""
    x1, y1, x2, y2 = clip(box, (page.shape[1], page.shape[0]))
    marked = letters[y1:y2, x1:x2]
    gray = cv2.cvtColor(page[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return marked.sum() >= 30 and bool(np.median(gray[marked]) < DARK_INK)


def _reach(page: np.ndarray, letters: np.ndarray, box: Box, radius: int) -> np.ndarray:
    """Where the dark letters of a detected text are: its box and a little past it, for their soft
    edges (LaMa makes specks of what is left of them) and the small readings right of a column. Not
    what else is there, which is mostly further out: a ring drawn around them, an ornament."""
    height, width = letters.shape
    x1, y1, x2, y2 = clip(box, (width, height))
    ox1, oy1, ox2, oy2 = clip((x1 - radius, y1 - radius, x2 + radius, y2 + radius), (width, height))
    # (whole shapes are needed to tell: those next to the box reach further out)
    far = MARK * radius
    fx1, fy1, fx2, fy2 = clip((x1 - far, y1 - far, x2 + far, y2 + far), (width, height))
    around = np.s_[fy1:fy2, fx1:fx2]
    inside, reach = _within(box, letters.shape), _within((ox1, oy1, ox2, oy2), letters.shape)
    for shapes in (letters[around], cv2.cvtColor(page[around], cv2.COLOR_BGR2GRAY) < 128):
        labels, stats = components(shapes)
        within = np.bincount(labels[inside[around]], minlength=len(stats))
        other = within < NEARLY_ALL * stats[:, cv2.CC_STAT_AREA]
        if y2 - y1 > COLUMN * (x2 - x1):
            left, _, w, h = stats[:, :4].T
            other &= (2 * np.maximum(w, h) > x2 - x1) | (left + w / 2 < x2 - fx1 - w)
        other[0] = False
        reach[around] &= ~_grown(other[labels], RING)
    return reach | inside


def _whole_marks(page: np.ndarray, erased: np.ndarray, radius: int) -> np.ndarray:
    """What is erased, with the rest of the small dark marks it would cut in half (the small readings
    beside big characters, where the detection stops at those)."""
    marks, stats = components(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) < 128)
    small = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(axis=1) <= MARK * radius
    share = np.bincount(marks[erased], minlength=len(stats)) / stats[:, cv2.CC_STAT_AREA]
    cut = small & (share >= CUT) & (share < 1)
    cut[0] = False
    return erased | _grown(cut[marks], RING)


def without(image: Image.Image, mask: np.ndarray, models: Models, seam: Box | None = None) -> Image.Image:
    """The image without what `mask` covers: each of its shapes painted over in the color of the paper
    it stands on, or redrawn by LaMa when it stands on art (`seam`: see inpaint)."""
    page, pixels = to_bgr(image), np.array(image)
    labels, stats = components(mask)
    on_art = np.zeros_like(mask)
    for label in range(1, len(stats)):
        near = _near(stats[label], RING)
        shape = labels[near] == label
        color, share = _paper(page[near][_grown(shape, RING) & ~mask[near]])
        if share >= ALL_PAPER:
            pixels[near][shape, :3] = color[::-1]
        else:
            on_art[near] |= shape
    image = Image.fromarray(pixels)
    return _without_specks(inpaint(image, on_art, models, seam), on_art) if on_art.any() else image


def _without_specks(image: Image.Image, redrawn: np.ndarray) -> Image.Image:
    """LaMa makes marks up on plain paper: those that stand alone on it, inside what it has redrawn."""
    page, pixels = to_bgr(image), np.array(image)
    labels, stats = components(redrawn)
    for label in range(1, len(stats)):
        near = _near(stats[label], AROUND)
        part = page[near]
        off = cv2.absdiff(part, cv2.medianBlur(part, AROUND)).max(axis=2) > TOLERANCE
        # marks this near each other are one, with their faint edges
        marks, sizes = components(_grown(off, RING))
        goes_on = np.zeros(len(sizes), bool)
        goes_on[marks[off & ~redrawn[near]]] = True  # outside: a line of the drawing
        for mark in np.flatnonzero(~goes_on[1:]) + 1:
            at = _near(sizes[mark], RING)
            shape = marks[at] == mark
            color, share = _paper(part[at][_grown(shape, RING) & ~shape])
            if share >= ALL_PAPER:
                pixels[near][at][shape & redrawn[near][at], :3] = color[::-1]
    return Image.fromarray(pixels)


def _near(stats: np.ndarray, reach: int) -> tuple[slice, slice]:
    """Where a component is, and `reach` px around it."""
    x, y, w, h = (int(v) for v in stats[:4])
    return np.s_[max(0, y - reach) : y + h + reach, max(0, x - reach) : x + w + reach]


def _grown(shape: np.ndarray, by: int) -> np.ndarray:
    return cv2.dilate(shape.astype(np.uint8), np.ones((2 * by + 1,) * 2, np.uint8)) > 0


def _paper(pixels: np.ndarray) -> tuple[np.ndarray, float]:
    """The color of the paper some pixels (BGR) show, and the share of them that does (0: it isn't
    flat, or there are too few to tell)."""
    if len(pixels) < 20:
        return np.zeros(3, np.int16), 0.0
    color = np.median(pixels, axis=0).astype(np.int16)
    off = np.abs(pixels.astype(np.int16) - color).max(axis=1)
    return color, float(np.mean(off <= TOLERANCE)) if np.percentile(off, 90) <= FLAT_P90 else 0.0


def _dark_rules(page: np.ndarray, box: Box, letters: np.ndarray) -> np.ndarray:
    """The dark rules and frames in a text's box, as a mask of the page with their edges, but for
    what is right beside a letter."""
    x1, y1, x2, y2 = box
    dark = cv2.cvtColor(page[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) <= SOLID_DARK
    shapes, stats = components(dark)
    kept = _rules(shapes.astype(np.intp), stats, letters[y1:y2, x1:x2])
    left, top, w, h = stats[:, :4].T
    kept &= (left > 0) & (top > 0) & (left + w < x2 - x1) & (top + h < y2 - y1)  # all of it is here
    # (a sliver of the background between two strokes is thin too)
    kept &= (w >= RULE_LENGTH * (x2 - x1)) | (h >= RULE_LENGTH * (y2 - y1))
    kept[0] = False
    found = np.zeros(page.shape[:2], bool)
    found[y1:y2, x1:x2] = _grown(kept[shapes], RING) & ~_grown(letters[y1:y2, x1:x2], RING)
    return found


def _rules(shapes: np.ndarray, stats: np.ndarray, letters: np.ndarray) -> np.ndarray:
    """Per shape of the page, whether it is a rule or a frame rather than lettering."""
    areas = stats[:, cv2.CC_STAT_AREA]
    sides = np.sort(stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]], axis=1)
    drawn = (sides[:, 1] >= RULE * sides[:, 0]) | (areas <= FRAME * sides[:, 0] * sides[:, 1])
    return drawn & (np.bincount(shapes[letters], minlength=len(stats)) < NOT_LETTERS * areas)


def _around_art(
    page: np.ndarray, bbox: Box, detected: Box, color: Color, letters: np.ndarray, keep_out: np.ndarray | None
) -> np.ndarray | None:
    """`keep_out` with the art in a region's box: the box is bigger than the text was, and a fill of
    all of it covered drawings and frame lines beside the text. Art is each connected shape of the
    page that stands out from the background and isn't, for the most part, lettering or inside the
    detection, or is a rule or a frame; where it runs through the detection it stays too, but for what
    is right beside a letter."""
    height, width = page.shape[:2]
    off = cv2.absdiff(page, np.full_like(page, color[::-1])).max(axis=2) > TOLERANCE
    shapes, stats = components(off)
    count, shapes = len(stats), shapes.astype(np.intp)
    own = np.zeros((height, width), bool)
    x1, y1, x2, y2 = detected
    own[max(0, y1 - RING) : y2 + RING, max(0, x1 - RING) : x2 + RING] = True
    text = np.bincount(shapes[letters | own], minlength=count)
    is_art = (2 * text < stats[:, cv2.CC_STAT_AREA]) | _rules(shapes, stats, letters)
    is_art[0] = False  # the background
    beside = _grown(letters, RING)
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


def _on_dark(image: Image.Image, box: Box, letters: np.ndarray) -> bool:
    """Whether the text's background is dark: what is between its letters, or, when they weren't
    made out, the commoner of its box's two main colors."""
    x1, y1, x2, y2 = clip(box, image.size)
    marked = letters[y1:y2, x1:x2]
    between = ~_grown(marked, RING)
    if marked.sum() >= 50 and between.sum() >= 0.05 * between.size:
        return bool(np.median(np.asarray(image.crop((x1, y1, x2, y2)).convert("L"))[between]) < 128)
    pixels = np.asarray(image.crop(box))[..., :3].reshape(-1, 3)
    # Every 4th pixel is plenty to find two colors, at a tenth of the cost
    sample = pixels[::4] if len(pixels) >= 8 else pixels
    found = KMeans(n_clusters=2, random_state=42, n_init=1).fit(sample)  # type: ignore[arg-type]
    r, g, b = found.cluster_centers_[np.argmax(np.bincount(np.asarray(found.labels_)))]
    return bool(0.299 * r + 0.587 * g + 0.114 * b < 128)


def _plate(page: np.ndarray, box: Box, letters: np.ndarray) -> Color | None:
    """The color of the dark plates a light text stands on (a cover's black strip per column): blank
    ones behind the translation, which never runs along them, leave it unreadable. None: it isn't on
    any (plates are filled rectangles; the outline of a letter isn't)."""
    height, width = page.shape[:2]
    m = PLATE_MARGIN
    x1, y1, x2, y2 = clip((box[0] - m, box[1] - m, box[2] + m, box[3] + m), (width, height))
    crop = page[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # (opened: the ink of the art around touches them)
    dark = cv2.morphologyEx((gray <= SOLID_DARK).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    plates = np.zeros(gray.shape, np.uint8)
    for contour in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        whole = x > 0 and y > 0 and x + w < x2 - x1 and y + h < y2 - y1
        if whole and min(w, h) >= PLATE_SIDE and cv2.contourArea(contour) >= PLATE * (w - 1) * (h - 1):
            cv2.drawContours(plates, [contour], -1, 1, cv2.FILLED)
    light = letters[y1:y2, x1:x2] & (gray >= 128)
    if light.sum() < 30 or (light & (plates > 0)).sum() < light.sum() / 2:
        return None
    if np.mean(dark[plates > 0]) < 0.5:
        return None
    b, g, r = np.median(crop[(plates > 0) & (dark > 0)], axis=0).astype(int)
    return int(r), int(g), int(b)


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
