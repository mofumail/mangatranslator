"""The angle text on the art is written at, measured on its ink."""

from __future__ import annotations

import math
from typing import NamedTuple

import cv2
import numpy as np

MAX_SIDE = 256  # px: bigger crops are measured scaled down to it
MIN_TILT, MAX_TILT = 3.0, 20.0  # degrees: under it the text counts as upright; over it, clamped
MIN_ELONGATION = 1.25  # rounder ink has no direction to measure


class _Ink(NamedTuple):
    """The ink kept for the estimate, with the stats of its connected components."""

    mask: np.ndarray  # uint8, 255 on ink
    stats: np.ndarray  # cv2 component stats rows of the kept components
    centroids: np.ndarray


def _guessed_ink(crop: np.ndarray, dark_text: bool) -> np.ndarray:
    """The ink of a BGR crop guessed from its colors: whichever polarity looks more like text."""
    h, w = crop.shape[:2]
    edge = np.ones((h, w), dtype=bool)
    edge[1:-1, 1:-1] = False
    bg = np.median(crop[edge], axis=0).astype(np.uint8)
    bg_lum = 0.299 * float(bg[2]) + 0.587 * float(bg[1]) + 0.114 * float(bg[0])

    blurred = cv2.GaussianBlur(crop, (3, 3), 1.0)  # attenuates screentone
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg[None, None], cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    contrast = np.sqrt(np.sum((lab - bg_lab) ** 2, axis=2))
    strongest = float(np.percentile(contrast, 95))
    if strongest < 15.0:
        dark = gray <= min(135.0, float(np.percentile(gray, 22)))
        light = gray >= max(130.0, float(np.percentile(gray, 78)))
    else:
        ink = contrast >= max(25.0, 0.40 * strongest)
        dark, light = ink & (gray < bg_lum), ink & (gray >= bg_lum)

    def cleaned(mask: np.ndarray) -> np.ndarray:
        opened = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def score(mask: np.ndarray, expected: bool) -> float:
        ys, xs = np.where(mask > 0)
        n = len(xs)
        if n < 15:
            return -1.0
        span_x, span_y = np.ptp(xs) + 1, np.ptp(ys) + 1
        span = (span_x / float(w)) * (span_y / float(h))
        rows = len(np.unique(ys)) / float(h)
        on_edge = np.count_nonzero(mask[edge] > 0) / float(n)
        value = span * (n / float(span_x * span_y)) * rows - 1.5 * on_edge
        return value * 1.2 if expected else value

    dark, light = cleaned(dark), cleaned(light)
    dark_score, light_score = score(dark, dark_text), score(light, not dark_text)
    if dark_score <= 0.0 and light_score <= 0.0:
        return dark if dark_text else light
    return dark if dark_score >= light_score else light


def _background(x: int, y: int, cw: int, ch: int, ink: int, w: int, h: int) -> bool:
    """Whether a component of guessed ink is the art around the text (beams, walls, frames)."""
    area = float(w * h)
    left_right, top_bottom = (x == 0) + (x + cw >= w), (y == 0) + (y + ch >= h)
    big = ink > 0.12 * area
    return (
        ink > 0.35 * area
        or left_right + top_bottom >= 2
        or (left_right > 0 and (ch / float(h) > 0.30 or big))
        or (top_bottom > 0 and (cw / float(w) > 0.30 or big))
    )


def _text_components(mask: np.ndarray, guessed: bool) -> _Ink | None:
    """Without noise and speed lines (and, in guessed ink, what looks like background); None when
    too little is left to measure."""
    h, w = mask.shape
    area = float(w * h)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = []
    for i in range(1, count):
        x, y, cw, ch, ink = stats[i]
        speed_line = max(cw, ch) / float(min(cw, ch)) > 20.0 and min(cw, ch) < 2.5
        if ink >= max(10, 0.00008 * area) and not speed_line:
            # The text model already leaves out the art, and its letters often fill the box
            if not guessed or not _background(x, y, cw, ch, ink, w, h):
                kept.append(i)
    text = (np.isin(labels, kept) * 255).astype(np.uint8)
    if np.count_nonzero(text) < max(20, 0.005 * area):
        return None
    return _Ink(text, stats[kept], centroids[kept])


def tilt(crop: np.ndarray, letters: np.ndarray, dark_text: bool) -> float:
    """Degrees the text of a BGR crop is turned clockwise (0 when upright, or not clear).

    `letters`: its text pixels, from the segmentation model; its colors are used when that holds
    too little. A line's angle is positive when it slopes down to the right, a column's when it
    slopes down to the left."""
    h, w = crop.shape[:2]
    if min(h, w) < 8:
        return 0.0
    marked = letters.astype(np.float32)
    if max(h, w) > MAX_SIDE:
        scale = float(MAX_SIDE) / float(max(h, w))
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
        marked = cv2.resize(marked, (w, h), interpolation=cv2.INTER_AREA)
    ink = _text_components((marked >= 0.5).astype(np.uint8) * 255, guessed=False)
    guessed = ink is None
    if ink is None:
        ink = _text_components(_guessed_ink(crop, dark_text), guessed=True)
    if ink is None:
        return 0.0

    shape = _Shape.of(ink)
    if shape.elongation < MIN_ELONGATION:
        return 0.0
    aspect = float(h) / float(w)
    vertical = aspect > 1.3
    # A near-square box can't tell a column from a line, but the text model's ink can,
    # e.g. a staircase SFX that runs diagonally. Guessed ink includes art, and there
    # its main direction broke about as many regions as it fixed
    if not guessed and 1 / 1.3 <= aspect <= 1.3:
        vertical = abs(shape.main[1]) > abs(shape.main[0])
    angle = _column_tilt(shape) if vertical else _line_tilt(shape)
    angle = max(-MAX_TILT, min(MAX_TILT, angle))
    return 0.0 if abs(angle) < MIN_TILT else float(angle)


class _Shape(NamedTuple):
    ink: _Ink
    xs: np.ndarray  # the ink pixels
    ys: np.ndarray
    main: np.ndarray  # the ink's main direction
    elongation: float

    @classmethod
    def of(cls, ink: _Ink) -> _Shape:
        ys, xs = np.where(ink.mask > 0)
        points = np.column_stack((xs, ys)).astype(np.float32)
        _, axes, spread = cv2.PCACompute2(points, mean=None)  # type: ignore[call-overload]
        along = math.sqrt(float(spread[0, 0]) / max(float(spread[1, 0]), 1e-4))
        _, sides, _ = cv2.minAreaRect(points)
        return cls(ink, xs, ys, axes[0], max(along, max(sides) / max(1.0, min(sides))))

    @property
    def size(self) -> tuple[int, int]:
        return self.ink.mask.shape[1], self.ink.mask.shape[0]


def _lean(v: np.ndarray) -> float:
    """A direction's lean from straight down (degrees)."""
    if v[1] < 0:
        v = -v
    return -math.degrees(math.atan2(v[0], v[1]))


def _slope(xs, ys, weights=None) -> float:
    """The angle (degrees) of the line of best fit."""
    return math.degrees(math.atan(np.polyfit(xs, ys, 1, w=weights)[0]))


def _middles(along: np.ndarray, across: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's (or column's) median ink pixel."""
    at = np.unique(along)
    return at, np.array([np.median(across[along == v]) for v in at])


# ------------------------------------------------------------------ columns
def _column_tilt(s: _Shape) -> float:
    """Columns: parallel full-height columns agree on their lean; else the turn that
    concentrates the ink most into columns; else one column's line of best fit."""
    h = s.size[1]
    columns = _columns(s)
    tall, texts = [], 0  # (lean, pixels) of the columns spanning 40% of the height; how many span 25%
    for x1, x2 in columns:
        inside = (s.xs >= x1) & (s.xs < x2)
        xs, ys = s.xs[inside], s.ys[inside]
        if len(xs) < 20:
            continue
        texts += np.ptp(ys) >= 0.25 * h
        if np.ptp(ys) >= 0.40 * h:
            points = np.column_stack((xs, ys)).astype(np.float32)
            tall.append((_lean(cv2.PCACompute2(points, mean=None)[1][0]), len(xs)))  # type: ignore[call-overload]
    if len(tall) >= 2:
        leans, weights = zip(*tall, strict=True)
        average = float(np.average(leans, weights=weights))
        return average if max(leans) - min(leans) <= 7.0 and abs(average) >= 4.0 else 0.0
    swept = _column_sweep(s, texts)
    if swept is not None:
        return swept
    # Staggered columns and mask fragments fake a lean, so require one full-height column
    rows, middles = _middles(s.ys, s.xs)
    if len(columns) != 1 or len(tall) != 1 or len(rows) < 8:
        return 0.0
    fitted = -_slope(rows, middles)
    lean = _lean(s.main) if abs(s.main[1]) > 1e-4 else fitted
    if min(abs(fitted), abs(lean)) < MIN_TILT or abs(fitted - lean) > 8.0:
        return 0.0
    return (fitted + lean) / 2.0


def _columns(s: _Shape) -> list[tuple[int, int]]:
    """The x spans of the ink's columns (small gaps inside a column closed)."""
    w = s.size[0]
    counts = np.sum(s.ink.mask > 0, axis=0).astype(np.float32)
    inked = (counts > max(3.0, 0.40 * float(np.mean(counts[counts > 0])))).astype(np.uint8)
    closed = cv2.morphologyEx(
        inked.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, max(2, round(0.045 * w))), np.uint8)
    )[0]
    edges = np.flatnonzero(np.diff(np.concatenate(([0], closed, [0]))))
    spans = zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True)
    return [(x1, x2) for x1, x2 in spans if x2 - x1 >= max(3, int(0.05 * w))]


def _concentration(counts: np.ndarray) -> float:
    total = np.sum(counts)
    return float(np.sum(counts**2) / (total**2)) if total > 0 else 0.0


def _column_sweep(s: _Shape, texts: int) -> float | None:
    """The turn (whole degrees) that concentrates the ink most into columns, when it gains
    enough and the ink's layout leans with it; None to try the next method."""
    w, h = s.size
    # Room to turn: ink clipped at the edge would falsely concentrate the columns of a narrow crop
    side = int(np.ceil(np.hypot(w, h)))
    left, top = (side - w) // 2, (side - h) // 2
    padded = np.zeros((side, side), np.uint8)
    padded[top : top + h, left : left + w] = s.ink.mask
    upright = np.sum(padded > 0, axis=0).astype(np.float64)
    turned = []
    for degrees in range(-int(MAX_TILT), int(MAX_TILT) + 1):  # turned back by as much
        m = cv2.getRotationMatrix2D((left + w / 2.0, top + h / 2.0), float(degrees), 1.0)
        counts = np.sum(cv2.warpAffine(padded, m, (side, side), flags=cv2.INTER_NEAREST) > 0, axis=0)
        if np.sum(counts) >= 0.85 * np.sum(upright):
            turned.append((_concentration(counts.astype(np.float64)), float(degrees)))
    if not turned:
        return None
    best, degrees = max(turned, key=lambda t: t[0])
    if best / max(_concentration(upright), 1e-6) < 1.03 or abs(degrees) < MIN_TILT:
        return None
    # Stroke slant (italics) can win the sweep, but a turned column also moves its glyphs, so
    # the ink layout must lean most of the way with it. Staggered columns lean the ink the way
    # they step, so it only holds with one column
    if texts < 2 and _lean(s.main) * degrees < 0.6 * degrees**2:
        return 0.0
    return degrees


# ------------------------------------------------------------------ lines
def _line_tilt(s: _Shape) -> float:
    """A line: the angle its glyphs, its columns' middles and its main direction agree on,
    if the glyphs' tops and bottoms lean with it and turning it back concentrates the rows."""
    w, h = s.size
    areas = s.ink.stats[:, cv2.CC_STAT_AREA]
    glyphs = areas >= max(8, int(float(w * h) * 0.0005))
    stats, weights = s.ink.stats[glyphs], np.sqrt(areas[glyphs].astype(np.float32))
    angle = _line_angle(s, s.ink.centroids[glyphs], weights)
    # Past 45 deg the ink runs along the other axis; clamping it would invent a tilt
    if angle is None or not MIN_TILT <= abs(angle) <= 45.0:
        return 0.0
    # Glyphs of mixed size slope the line through their centers, e.g. a small kana on the
    # baseline of a big one, but a turned line also moves their tops and bottoms
    xs = stats[:, cv2.CC_STAT_LEFT] + stats[:, cv2.CC_STAT_WIDTH] / 2.0
    if len(stats) >= 2 and np.ptp(xs) > 0:
        tops = stats[:, cv2.CC_STAT_TOP].astype(np.float64)
        for edge in (tops, tops + stats[:, cv2.CC_STAT_HEIGHT]):
            if _slope(xs, edge, weights) * angle < 0.6 * angle**2:
                return 0.0

    def rows(degrees: float) -> tuple[float, float]:
        """How much the ink gathers into rows, turned back by `degrees`: (concentration, peak)."""
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), degrees, 1.0)
        mask = cv2.warpAffine(s.ink.mask, m, (w, h), flags=cv2.INTER_NEAREST) if degrees else s.ink.mask
        counts = np.sum(mask > 0, axis=1).astype(np.float64)
        return _concentration(counts), float(np.max(counts) / (np.mean(counts) + 1e-4))

    (as_is, peak_as_is), (back, peak_back), (away, _) = rows(0), rows(angle), rows(-angle)
    if away > back * 1.30 and abs(angle) > 5.0:
        return 0.0
    if back / max(as_is, 1e-6) < 1.05 and peak_back / max(peak_as_is, 1e-6) < 1.03:
        return 0.0
    return angle


def _line_angle(s: _Shape, centroids: np.ndarray, weights: np.ndarray) -> float | None:
    """The line's angle from the glyph centers, the middle of each pixel column and the ink's
    main direction; None when they disagree."""
    by_glyphs = _slope(centroids[:, 0], centroids[:, 1], weights) if len(centroids) >= 3 else None
    columns, middles = _middles(s.xs, s.ys)
    by_columns = _slope(columns, middles) if len(columns) >= 8 else None
    main = s.main if s.main[0] >= 0 else -s.main
    by_direction = math.degrees(math.atan2(main[1], main[0]))
    angles = [a for a in (by_glyphs, by_columns, by_direction) if a is not None]
    spread = max(angles) - min(angles)
    if spread <= 8.0:
        return float(np.median(angles))
    if by_glyphs is not None and (
        abs(by_glyphs - by_direction) <= 6.0
        or (by_columns is not None and abs(by_glyphs - by_columns) <= 6.0)
    ):
        return by_glyphs
    if spread > 15.0 or (max(angles) > 4.0 and min(angles) < -4.0):
        return None
    return float(np.median(angles))
