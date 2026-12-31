"""Cleaning speech bubbles: the paper inside a bubble is found, and its lettering painted over in
the paper's color, or inpainted where there is no one color."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from mangatl.clean.lama import inpaint
from mangatl.common.images import components, to_bgr
from mangatl.common.log import log_message
from mangatl.detect.glyphs import THRESHOLD, area_scale, dilation_radius, ellipse
from mangatl.project.model import Cleaning, Region

if TYPE_CHECKING:
    from mangatl.pipeline.work import WorkPage

# Pixel sizes are for a 1 MP page (WorkPage.scale)
PAPER = 200  # gray level that counts as paper in a pure white bubble
GROWN = 7  # the bubble's mask is grown by this kernel to look for its paper,
SHRINK = 5  # px: and shrunk back by this, off its outline
ERODED = 5  # kernel: letters' centres must be this far inside the bubble
MIN_PAPER = 50  # px²: smaller patches of paper are noise
JUNCTION = 10  # px around where two conjoined bubbles meet: hardly shrunk there, as shrinking
JUNCTION_SHRINK = 1.0  # pinches off a narrow passage and leaves remnant text
SOLID = 0.65  # share of the paper near its median color: text and outline remnants take the rest
TOLERANCE = 15
# Text covers at most 22% of a bubble's fill on 376 sample bubbles, and all of the
# fill of an SFX letter detected as a bubble
MAX_TEXT_SHARE = 0.5
MIN_LETTER_AREA = 20  # pixels at the text model's scale
# Fills keep ink the model doesn't take for text (blush hatching, screentone, frames) from this
# many dilation radii away from the text. On 380 sample bubbles the nearest blush stroke was
# 1.57 away, and the one missed letter (a 。) was 1.31 away
ART_DISTANCE = 1.5
# ...and, this close to the fill's own edge (kernel), the outline: this much darker than the paper
RIM, RIM_CONTRAST = 5, 40

_SQUARE = np.ones((3, 3), np.uint8)


def clean(w: WorkPage, regions: Iterable[Region]) -> None:
    """Clean these bubbles on the canvas (the work image, when there is none yet)."""
    page = w.canvas or w.image
    bubbles = [r for r in regions if not r.art]
    if not bubbles:
        w.canvas = page
        return
    bgr = to_bgr(page)
    art: dict[str, np.ndarray] = {}
    for region in bubbles:
        found = find_paper(w, bgr, region) or find_paper(w, bgr, region, otsu=True)
        region.cleaning = found[0] if found else None
        if found:
            art[region.id] = found[1]
        else:
            log_message(f"Couldn't clean bubble {region.id} {region.bbox}", show=True)
    cleaned = [(r, r.cleaning) for r in bubbles if r.cleaning]

    rgb = page.convert("RGB")
    for _, cleaning in cleaned:
        if cleaning.is_colored:
            inside = cleaning.mask > 0
            rgb = inpaint(rgb, w.glyphs.letters_in(inside), w.models, seam=(0, 0, *rgb.size))
            cleaning.color = (int(np.mean(np.asarray(rgb)[inside])),) * 3
    pixels = np.array(rgb)
    flat = [(r, c) for r, c in cleaned if not c.is_colored]
    for color in dict.fromkeys(c.color for _, c in flat):
        for region, cleaning in flat:
            if cleaning.color == color:
                pixels[(cleaning.mask > 0) & ~art[region.id]] = color[::-1]
    w.canvas = Image.fromarray(pixels).convert(page.mode)
    log_message(f"Cleaned {len(cleaned)} of {len(bubbles)} bubbles", show=True)


def _kernel(size: int, scale: float) -> np.ndarray:
    side = max(1, min(63, round(size * scale))) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))


def find_paper(
    w: WorkPage, bgr: np.ndarray, region: Region, otsu: bool = False
) -> tuple[Cleaning, np.ndarray] | None:
    """The bubble's paper (letters included), its colors, and the art on it to leave alone; None
    when no paper is found. `otsu`: tell paper from ink by the bubble's own histogram."""
    height, width = bgr.shape[:2]
    grow, erode = _kernel(GROWN, w.scale), _kernel(ERODED, w.scale)
    assert region.mask is not None
    x, y, bw, bh = cv2.boundingRect(region.mask)
    if not bw or not bh:
        return None
    # A crop around the bubble: the margin covers the growth, the double erosion and a zero ring
    # for the distance transform, so nothing differs from working on the whole page
    margin = len(grow) // 2 + 2 * (len(erode) // 2) + 2
    ox, oy = max(0, x - margin), max(0, y - margin)
    crop = np.s_[oy : y + bh + margin, ox : x + bw + margin]
    mask, page, prob = region.mask[crop], bgr[crop], w.glyphs.prob[crop]  # type: ignore[index]
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    interior = cv2.erode(mask, erode, iterations=2) > 0

    roi = cv2.dilate(mask, grow)
    lightness = (
        gray if np.mean(gray[mask > 0]) >= 128 else 255 - gray
    )  # of the paper: a black bubble's ink is white
    if otsu:
        threshold, _ = cv2.threshold(lightness[roi > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # off-white or gray paper at the same relative level as pure white
        paper = lightness[interior] if interior.any() else lightness[mask > 0]
        threshold = round(PAPER * float(np.percentile(paper, 75)) / 255)
    reach = _shrunk(roi, region, (ox, oy), w.scale)
    light = (lightness > threshold) & reach

    # The biggest patch of paper whose centre is inside the bubble, its holes (the letters) filled
    inner = cv2.erode(mask, erode) > 0
    min_area = max(1, round(min(max(MIN_PAPER * (w.scale * w.scale), MIN_PAPER), 5000)))
    contours, _ = cv2.findContours(light.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    patches = [c for c in contours if cv2.contourArea(c) > min_area and _centre_in(c, inner)]
    if not patches:
        return None
    joined = cv2.drawContours(np.zeros_like(mask), patches, -1, 255, cv2.FILLED)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    biggest = max(contours, key=cv2.contourArea)
    inside = cv2.drawContours(np.zeros_like(mask), [biggest], -1, 255, cv2.FILLED) > 0
    # Letters touching the outline enclose no paper. Within the same reach as the paper, so
    # where letters cross the outline, the outline is kept
    inside |= _letters_left(prob, (mask > 0) & reach, inside, (width, height))

    ink = ~light & reach
    paper = interior & (cv2.dilate(ink.astype(np.uint8), _SQUARE) == 0)
    pixels = page[paper] if paper.any() else page[mask > 0]
    median = np.median(pixels, axis=0).astype(int)
    near = np.max(np.abs(pixels.astype(int) - median), axis=1) <= TOLERANCE
    colored = float(np.count_nonzero(near)) / float(len(pixels)) < SOLID
    color = tuple(int(c) for c in median)

    whole = np.zeros((height, width), np.uint8)
    whole[crop][inside] = 255
    art = np.zeros((height, width), bool)
    if not colored:  # else the "ink" is shading, which would stay as islands in a flat fill
        art[crop] = _art(prob, ~light, inside, (width, height)) | _rim(prob, lightness, inside, w.scale)
    return Cleaning(whole, color, colored, _ink_color(page, ink, color)), art


def _centre_in(contour: np.ndarray, inside: np.ndarray) -> bool:
    m = cv2.moments(contour)
    return m["m00"] != 0 and bool(inside[int(m["m01"] / m["m00"]), int(m["m10"] / m["m00"])])


def _shrunk(roi: np.ndarray, region: Region, offset: tuple[int, int], scale: float) -> np.ndarray:
    """The grown bubble shrunk back off its outline, but hardly where it meets a conjoined one."""
    distance = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
    kept = distance >= min(64.0, SHRINK * scale)
    margin = max(1, round(JUNCTION * scale))
    x1, y1, x2, y2 = region.bbox
    ox, oy = offset
    for nx1, ny1, nx2, ny2 in region.neighbors:
        left, right, top, bottom = max(x1, nx1), min(x2, nx2), max(y1, ny1), min(y2, ny2)
        if left - right <= margin and top - bottom <= margin:
            near = np.s_[
                max(0, top - margin - oy) : max(0, bottom + margin - oy),
                max(0, left - margin - ox) : max(0, right + margin - ox),
            ]
            kept[near] |= distance[near] >= JUNCTION_SHRINK
    return kept


def _letters_left(
    prob: np.ndarray, region: np.ndarray, filled: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    """The letters inside `region` that `filled` leaves partly uncovered, grown to their edges.
    Those it covers are left out, so it doesn't grow around them. A fill that is mostly text is the
    inside of a hollow letter detected as a bubble, and gets nothing."""
    letters = (prob > THRESHOLD) & region
    if (letters & filled).sum() > MAX_TEXT_SHARE * filled.sum():
        return np.zeros_like(region)
    labels, parts = components(letters)
    kept = np.bincount(labels[letters & ~filled], minlength=len(parts)) >= MIN_LETTER_AREA * area_scale(size)
    kept[0] = False
    grown = cv2.dilate(kept[labels].astype(np.uint8), ellipse(dilation_radius(size)))
    return (grown > 0) & region


def _art(prob: np.ndarray, ink: np.ndarray, filled: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Ink inside `filled` away from all text, with its anti-aliased edge.

    Marks a few pixels apart form one group, which counts as text if any part of it
    is near a letter. Specks are left to the fill, and a fill without text gets
    nothing, since the model misses lone ellipses and small kana."""
    letters = prob > THRESHOLD
    if not (letters & filled).any():
        return np.zeros_like(filled)
    radius = dilation_radius(size)
    ink = ink & filled
    marks = (cv2.dilate(ink.astype(np.uint8), ellipse(max(1, radius // 3))) > 0) & filled
    labels, parts = components(marks)
    distance = cv2.distanceTransform((~letters).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
    nearest = np.full(len(parts), np.inf, np.float32)
    np.minimum.at(nearest, labels[ink], distance[ink])
    area = np.bincount(labels[ink], minlength=len(parts))
    kept = (nearest >= ART_DISTANCE * radius) & (area >= MIN_LETTER_AREA * area_scale(size))
    kept[0] = False
    return kept[labels]


def _rim(prob: np.ndarray, lightness: np.ndarray, filled: np.ndarray, scale: float) -> np.ndarray:
    """What is darker than the paper along the edge of the fill, off the letters: the bubble's own
    outline, which a fill a pixel too wide would break where it is thin."""
    paper = np.median(lightness[filled])
    edge = cv2.erode(filled.astype(np.uint8), _kernel(RIM, scale)) == 0
    letters = cv2.dilate((prob > THRESHOLD).astype(np.uint8), _kernel(RIM, scale)) > 0
    return filled & edge & ~letters & (lightness < paper - RIM_CONTRAST)


def _ink_color(page: np.ndarray, ink: np.ndarray, paper: tuple[int, ...]) -> tuple[int, ...] | None:
    """The lettering's color (BGR): its own when it has one, else black or white, whichever
    reads on the paper."""
    core = cv2.erode(ink.astype(np.uint8), _SQUARE) > 0
    pixels = page[core] if core.any() else page[ink]
    if not len(pixels):
        return None
    color = np.median(pixels, axis=0).astype(int)
    if cv2.cvtColor(np.array([[color]], np.uint8), cv2.COLOR_BGR2HSV)[0, 0, 1] >= 25:
        return tuple(int(c) for c in color)
    b, g, r = paper
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r >= 128 else (255, 255, 255)
