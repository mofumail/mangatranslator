"""The color of lettering on the art, for its translation."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from mangatl.common.boxes import Box, clip
from mangatl.common.images import components
from mangatl.detect.glyphs import THRESHOLD
from mangatl.project.model import Color

BLACK, WHITE = (0, 0, 0), (255, 255, 255)
# Share of strongly colored pixels that marks a color page; B/W scans with stray tints
# measured at most 1%, color pages 8% or more
COLOR_PAGE = 0.05
# Share of a color page's glyph cores that must be strongly colored for the letters to
# keep that hue; colored SFX measured 0.79-0.99, black text whose glyph map spills onto
# tinted paper, and mixed red and black captions, at most 0.36
HUE_SHARE = 0.6
MARGIN = 4  # px looked at around the text
# Letters that are for this share this much darker (or lighter) than what is between them are dark
# (or light), whatever their outlines tell: dark blue print on a label came out white
SEEN_SHARE, SEEN_CONTRAST = 0.7, 60
TINTED = 25  # levels between its channels from which dark or light lettering has a color of its own
_CROSS = np.ones((3, 3), np.uint8)


def is_color_page(image: Image.Image) -> bool:
    hsv = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2HSV)
    return bool(((hsv[..., 1] > 60) & (hsv[..., 2] > 40)).mean() >= COLOR_PAGE)


def text_color(image: Image.Image, box: Box, background: Color, color_page: bool, prob: np.ndarray) -> Color:
    """The color of the text in `box`: the hue of the letters the text map (`prob`) marks, else
    black or white as they are, or as their outlines tell; `background`: the color around the text."""
    padded = clip((box[0] - MARGIN, box[1] - MARGIN, box[2] + MARGIN, box[3] + MARGIN), image.size)
    with_margin = np.asarray(image.crop(padded).convert("RGB"))
    # Outlines only tell dark from light, so colored letters with dark outlines would come out black
    marked = prob[padded[1] : padded[3], padded[0] : padded[2]]
    if found := _hue(with_margin, marked) or _seen(with_margin, marked):
        return found
    if not color_page:
        return _on_gray_page(with_margin)
    return _on_color_page(np.asarray(image.crop(box).convert("RGB")), background)


def _saturation(color) -> int:
    return int(cv2.cvtColor(np.array([[color]], np.uint8), cv2.COLOR_RGB2HSV)[0, 0, 1])


def _median(pixels: np.ndarray) -> Color:
    r, g, b = np.median(pixels, axis=0).astype(int)
    return int(r), int(g), int(b)


# ------------------------------------------------------------------ letters by their borders
class _Glyph(NamedTuple):
    """A solid component whose border mostly contrasts."""

    area: int
    contrast: float  # share of the border that contrasts
    on_frame: bool  # touches the crop's edge, so it may be background
    x: int
    y: int
    mask: np.ndarray  # its pixels within its bounding box at (x, y)


def _glyphs(
    gray: np.ndarray, ink: np.ndarray, contrasting: Callable[[np.ndarray], np.ndarray], min_core: float = 0.0
) -> list[_Glyph]:
    labels, stats = components(ink)
    height, width = gray.shape
    found = []
    for label in range(1, len(stats)):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 10:
            continue
        # Work inside the component's own box, padded for the 5x5 dilation; scanning
        # the whole region per component takes seconds on screentone
        near = np.s_[max(0, y - 3) : y + h + 3, max(0, x - 3) : x + w + 3]
        mask = (labels[near] == label).astype(np.uint8)
        core = np.count_nonzero(cv2.erode(mask, np.ones((2, 2), np.uint8)))
        border = gray[near][(cv2.dilate(mask, np.ones((5, 5), np.uint8)) & ~mask & 1) == 1]
        if core == 0 or core / area < min_core or len(border) == 0:
            continue
        contrast = np.count_nonzero(contrasting(border)) / len(border)
        if contrast >= 0.40:
            on_frame = x == 0 or y == 0 or x + w >= width or y + h >= height
            found.append(_Glyph(area, contrast, on_frame, x, y, labels[y : y + h, x : x + w] == label))
    return found


def _dark_glyphs(gray: np.ndarray) -> list[_Glyph]:
    return _glyphs(gray, gray < 50, lambda border: border > 150)


def _white_glyphs(gray: np.ndarray, ink: np.ndarray | None = None) -> list[_Glyph]:
    return _glyphs(gray, gray > 200 if ink is None else ink, lambda border: border < 90, min_core=0.05)


# ------------------------------------------------------------------ black and white pages
def _on_gray_page(rgb: np.ndarray) -> Color:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Glyphs touching the crop's edge are background, not text
    dark = [g for g in _dark_glyphs(gray) if not g.on_frame]
    white = [g for g in _white_glyphs(gray) if not g.on_frame]
    dark, white = _without_containers(dark, white), _without_containers(white, dark)
    # Strict borders keep enclosed patches of art from passing as glyphs
    dark, white = ([g for g in glyphs if g.contrast >= 0.6] for glyphs in (dark, white))
    dark_area, white_area = sum(g.area for g in dark), sum(g.area for g in white)
    has_dark = len(dark) >= 2 or dark_area >= 0.02 * gray.size
    has_white = len(white) >= 2 or white_area >= 0.02 * gray.size
    if has_dark != has_white:
        return BLACK if has_dark else WHITE
    fills = _hollow_fill_area(gray)
    if has_dark:
        return BLACK if dark_area >= max(white_area, fills) else WHITE
    return WHITE if fills >= 0.01 * gray.size else _by_holes(rgb)


def _filled(mask: np.ndarray) -> np.ndarray:
    """The mask with its holes filled."""
    filled = mask.astype(np.uint8)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(filled), contours, -1, 1, cv2.FILLED).astype(bool)


def _shared(a: _Glyph, a_mask: np.ndarray, b: _Glyph, b_mask: np.ndarray) -> int:
    """Pixels both masks set, each placed at its glyph's corner."""
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2 = min(a.x + a_mask.shape[1], b.x + b_mask.shape[1])
    y2 = min(a.y + a_mask.shape[0], b.y + b_mask.shape[0])
    if x2 <= x1 or y2 <= y1:
        return 0
    parts = (m[y1 - g.y : y2 - g.y, x1 - g.x : x2 - g.x] for g, m in ((a, a_mask), (b, b_mask)))
    return int(np.count_nonzero(np.logical_and(*parts)))


def _without_containers(own: list[_Glyph], other: list[_Glyph]) -> list[_Glyph]:
    """Without the glyphs whose interior holds several glyphs and most of the other polarity's
    area: a caption frame or bubble interior is not a glyph. Glyphs that enclose the candidate
    (the frame around an interior) are its border, not its content, so their area is left
    out of the other polarity's total."""
    total = sum(o.area for o in other)
    kept = []
    for glyph in own:
        h, w = glyph.mask.shape
        nearby = [
            o
            for o in other
            if o.x < glyph.x + w
            and glyph.x < o.x + o.mask.shape[1]
            and o.y < glyph.y + h
            and glyph.y < o.y + o.mask.shape[0]
        ]
        inside, enclosing = [], 0
        if len(nearby) >= 3:
            solid = _filled(glyph.mask)
            for o in nearby:
                if _shared(o, o.mask, glyph, solid) >= 0.5 * o.area:
                    inside.append(o.area)
                elif _shared(glyph, glyph.mask, o, _filled(o.mask)) >= 0.5 * glyph.area:
                    enclosing += o.area
        if len(inside) < 3 or sum(inside) < 0.5 * (total - enclosing):
            kept.append(glyph)
    return kept


def _hollow_fill_area(gray: np.ndarray) -> int:
    """Area of white regions shaped like the fills of hollow (outlined white) letters.

    A fill is a solid, stroke-shaped white region ringed by clearly darker pixels. Compact
    regions (counters), rings around dark letters (white outlines) and interiors holding most
    of the ink (caption frames) are not fills. Unlike the glyph border test, the 1px ring
    still catches outlines too thin or gray to pass it."""
    height, width = gray.shape
    ink = gray < 128
    ink_labels = components(ink)[0]
    labels, stats = components(gray > 200, connectivity=4)
    total = 0
    for label in range(1, len(stats)):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 20 or x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        near = np.s_[max(0, y - 2) : y + h + 2, max(0, x - 2) : x + w + 2]
        m = (labels[near] == label).astype(np.uint8)
        grown = cv2.dilate(m, _CROSS)
        ringed = gray[near][(grown & (1 - m)) == 1] <= float(np.median(gray[near][m == 1])) - 80
        radius = float(cv2.distanceTransform(m, cv2.DIST_L2, 3).max())
        solid = _filled(m)
        if (
            np.mean(ringed) < 0.6
            or area / (4 * radius * radius) < 2.5  # compact
            or solid.sum() - area >= 0.5 * area  # a ring
        ):
            continue
        _, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if int((hierarchy[0][:, 3] >= 0).sum()) > 2:
            enclosed = int((ink[near] & solid & (m == 0)).sum())
            # Ink just outside the region (its frame, or its own outline) is not its content
            outline = np.unique(ink_labels[near][grown.astype(bool) & ~solid & ink[near]])
            content = int(ink.sum()) - int(np.isin(ink_labels, outline[outline > 0]).sum())
            if enclosed >= 0.5 * max(1, content):
                continue
        total += area
    return total


def _by_holes(rgb: np.ndarray) -> Color:
    """From an Otsu split: ink enclosing large holes is an outline around the text."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, light = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    background = int(np.concatenate([light[0], light[-1], light[:, 0], light[:, -1]]).mean() >= 0.5)

    def big_parts(mask: np.ndarray, connectivity: int, on_frame: bool) -> np.ndarray:
        labels, stats = components(mask, connectivity)
        kept = stats[:, cv2.CC_STAT_AREA] >= max(8, gray.size // 2000)
        kept[0] = False
        if not on_frame:
            kept[np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = False
        return kept[labels]

    # Background-class regions not connected to the frame: counters or outlined fills
    holes = big_parts(light == background, 4, on_frame=False)
    ink = big_parts(light != background, 8, on_frame=True)
    outlined = holes.sum() / max(1, ink.sum()) >= 0.4
    text = holes if outlined else ink
    core = cv2.erode(text.astype(np.uint8), _CROSS) > 0
    pixels = rgb[core] if core.sum() >= 10 else rgb[text]
    if len(pixels) and _saturation(color := _median(pixels)) >= 25:
        return color
    # Snap by Otsu class, not luminance: small JPEG text is often mid-gray
    return WHITE if (background if outlined else 1 - background) == 1 else BLACK


# ------------------------------------------------------------------ color pages
def _hue(rgb: np.ndarray, prob: np.ndarray) -> Color | None:
    """The hue of the letters the text model marks, if most of their cores are colored.

    The map covers whole letters, outlines included, so the colored fill of an outlined
    SFX dominates its cores, while black text keeps them mostly dark."""
    core = cv2.erode((prob > THRESHOLD).astype(np.uint8), _CROSS) > 0
    if core.sum() < 30:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    colored = core & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 60)
    return _median(rgb[colored]) if colored.sum() >= HUE_SHARE * core.sum() else None


def _seen(rgb: np.ndarray, prob: np.ndarray) -> Color | None:
    """Black, white or their tint, when most of the marked letters' cores are clearly darker or
    lighter than what is between them."""
    letters = (prob > THRESHOLD).astype(np.uint8)
    core, between = cv2.erode(letters, _CROSS) > 0, cv2.dilate(letters, np.ones((5, 5), np.uint8)) == 0
    if core.sum() < 30 or between.sum() < 0.05 * between.size:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(int)
    off = gray[core] - int(np.median(gray[between]))
    darker, lighter = np.mean(off < -SEEN_CONTRAST), np.mean(off > SEEN_CONTRAST)
    if max(darker, lighter) < SEEN_SHARE:
        return None
    color = _median(rgb[core])
    return color if max(color) - min(color) >= TINTED else BLACK if darker > lighter else WHITE


def _evident(glyphs: list[_Glyph]) -> bool:
    return len(glyphs) >= 2 or sum(g.area for g in glyphs) >= 30


def _on_color_page(rgb: np.ndarray, background: Color) -> Color:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = _dark_glyphs(gray)
    # Light saturated colors (a yellow banner) clear the gray cutoff but aren't white text
    neutral = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1] <= 40
    white = _white_glyphs(gray, (gray > 200) & neutral)
    if _evident(dark) != _evident(white):
        return BLACK if _evident(dark) else WHITE
    if _evident(dark):
        # By area, not count: dark specks of art outnumber letters; glyphs on the crop
        # edge are mostly background
        areas = [sum(g.area for g in glyphs if not g.on_frame) for glyphs in (dark, white)]
        if areas[0] != areas[1]:
            return BLACK if areas[0] > areas[1] else WHITE

    white = _white_glyphs(gray)  # tinted ones too
    if _evident(dark) != _evident(white):
        return BLACK if _evident(dark) else WHITE
    if _evident(dark):
        by_dark, by_white = (float(np.mean([g.contrast for g in glyphs])) for glyphs in (dark, white))
        if len(dark) > len(white) and by_dark >= by_white * 0.8:
            return BLACK
        if len(white) > len(dark) and by_white >= by_dark * 0.8:
            return WHITE
        return BLACK if by_dark > by_white else WHITE
    return _by_contrast(rgb, background)


def _by_contrast(rgb: np.ndarray, background: Color) -> Color:
    """Text without an outline: its color when it has one, else black or white, whichever
    reads on the background."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    paper = cv2.cvtColor(np.array([[background]], np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    distance = np.linalg.norm(lab - paper, axis=2)
    ink = (distance > max(30, np.percentile(distance, 95) * 0.6)).astype(np.uint8) * 255
    ink = cv2.erode(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, _CROSS), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    text = np.zeros_like(ink)
    for contour in contours:
        if cv2.contourArea(contour) >= 4:
            cv2.drawContours(text, [contour], -1, 255, cv2.FILLED)
    pixels = rgb[text == 255]
    if len(pixels) >= 10 and _saturation(color := _median(pixels)) >= 25:
        return color
    r, g, b = background
    return BLACK if 0.299 * r + 0.587 * g + 0.114 * b >= 128 else WHITE
