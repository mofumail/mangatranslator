from __future__ import annotations

import math
from typing import NamedTuple

import cv2
import numpy as np

DEFAULT_ESTIMATION_MAX_SIDE: int = 256
MIN_INK_ELONGATION_RATIO: float = 1.25


class _Ink(NamedTuple):
    """Ink kept for angle estimation, with the stats of its connected components."""

    mask: np.ndarray  # uint8, 255 on ink
    stats: np.ndarray  # cv2 component stats rows of the kept components
    centroids: np.ndarray


def _heuristic_ink_mask(crop: np.ndarray, is_dark_text: bool) -> np.ndarray:
    """Guess the ink of a BGR crop from its colors: whichever polarity looks more like text."""
    h, w = crop.shape[:2]

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    border_pixels = crop[border_mask]
    bg_bgr = np.median(border_pixels, axis=0).astype(np.uint8)
    bg_lum = 0.299 * float(bg_bgr[2]) + 0.587 * float(bg_bgr[1]) + 0.114 * float(bg_bgr[0])

    # Blurring attenuates screentone
    blurred = cv2.GaussianBlur(crop, (3, 3), 1.0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    bg_lab = cv2.cvtColor(np.uint8([[bg_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    delta_e = np.sqrt(np.sum((lab.astype(np.float32) - bg_lab) ** 2, axis=2))
    p95_de = float(np.percentile(delta_e, 95))

    if p95_de < 15.0:
        p22 = float(np.percentile(gray, 22))
        p78 = float(np.percentile(gray, 78))
        dark_raw = (gray <= min(135.0, p22)).astype(np.uint8) * 255
        bright_raw = (gray >= max(130.0, p78)).astype(np.uint8) * 255
    else:
        tau = max(25.0, 0.40 * p95_de)
        fg = delta_e >= tau
        dark_raw = (fg & (gray < bg_lum)).astype(np.uint8) * 255
        bright_raw = (fg & (gray >= bg_lum)).astype(np.uint8) * 255

    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def clean_mask(m: np.ndarray) -> np.ndarray:
        opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, k2)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k3)

    dark_mask = clean_mask(dark_raw)
    bright_mask = clean_mask(bright_raw)

    def score_mask(m: np.ndarray, is_prior: bool) -> float:
        ys, xs = np.where(m > 0)
        num_fg = len(xs)
        if num_fg < 15:
            return -1.0
        span_x = (np.max(xs) - np.min(xs) + 1) / float(w)
        span_y = (np.max(ys) - np.min(ys) + 1) / float(h)
        span_ratio = span_x * span_y
        box_area = (np.max(xs) - np.min(xs) + 1) * (np.max(ys) - np.min(ys) + 1)
        pixel_density = num_fg / float(box_area)
        row_consistency = len(np.unique(ys)) / float(h)
        edge_touch_count = np.count_nonzero(m[border_mask] > 0)
        edge_touch_penalty = edge_touch_count / float(num_fg)

        score = (span_ratio * pixel_density * row_consistency) - (1.5 * edge_touch_penalty)
        if is_prior:
            score *= 1.2
        return score

    score_dark = score_mask(dark_mask, is_dark_text)
    score_bright = score_mask(bright_mask, not is_dark_text)

    if score_dark <= 0.0 and score_bright <= 0.0:
        return dark_mask if is_dark_text else bright_mask
    return dark_mask if score_dark >= score_bright else bright_mask


def _filter_ink_components(mask: np.ndarray, from_text_model: bool) -> _Ink | None:
    """Drop noise, speed lines and (for heuristic masks) background-like components.

    Returns None when too little ink is left to estimate an angle."""
    h, w = mask.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    crop_area = float(w * h)
    kept: list[int] = []

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        cx = stats[i, cv2.CC_STAT_LEFT]
        cy = stats[i, cv2.CC_STAT_TOP]

        if area < max(10, 0.00008 * crop_area):
            continue

        # The text model already leaves out the art, and its letters often fill the
        # tight OCR box, so these background gates would only drop real glyphs
        if not from_text_model:
            if area > (0.35 * crop_area):
                continue

            touches = 0
            if cx == 0:
                touches += 1
            if cy == 0:
                touches += 1
            if cx + cw >= w:
                touches += 1
            if cy + ch >= h:
                touches += 1
            if touches >= 2:
                continue
            # Discard border-attached background framing (ceiling beams, wall pillars, panel frames)
            if touches >= 1:
                if (cx == 0 or cx + cw >= w) and (ch / float(h) > 0.30 or area > 0.12 * crop_area):
                    continue
                if (cy == 0 or cy + ch >= h) and (cw / float(w) > 0.30 or area > 0.12 * crop_area):
                    continue

        # Speed line filter: high aspect streak with small thickness
        aspect = max(cw, ch) / max(1.0, float(min(cw, ch)))
        thickness = min(cw, ch)
        if aspect > 20.0 and thickness < 2.5:
            continue

        kept.append(i)

    filtered_mask = (np.isin(labels, kept) * 255).astype(np.uint8)
    valid_pixels = np.count_nonzero(filtered_mask)
    if valid_pixels < 20 or valid_pixels < (0.005 * crop_area):
        return None
    return _Ink(filtered_mask, stats[kept], centroids[kept])


def _scaled_ink_mask(ink_mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`ink_mask` as a uint8 mask of (width, height) `size`."""
    mask = np.asarray(ink_mask).astype(np.float32)
    if mask.shape[1::-1] != size:
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    return (mask >= 0.5).astype(np.uint8) * 255


Tilt = tuple[float, float, tuple[float, float], str]  # angle, confidence, oriented size, axis


def detect_crop_tilt_angle(
    crop_cv: np.ndarray,
    is_dark_text: bool = True,
    max_side: int = DEFAULT_ESTIMATION_MAX_SIDE,
    deadband_deg: float = 3.0,
    max_tilt_deg: float = 45.0,
    min_ink_elongation: float = MIN_INK_ELONGATION_RATIO,
    ink_mask: np.ndarray | None = None,
) -> Tilt:
    """Estimate tilt angle and oriented dimensions from an original raw crop.

    Args:
        crop_cv: Raw BGR or grayscale image crop from original_bbox.
        is_dark_text: Prior indication of text polarity (True if ink is dark).
        max_side: Longest edge downscale cap for performance budget.
        deadband_deg: Threshold below which tilt snaps to 0.0 degrees.
        max_tilt_deg: Hard clamp limit on estimated angle.
        min_ink_elongation: Minimum ink elongation (r_pca / r_obb) required to detect tilt.
        ink_mask: Text pixels of the crop (same height and width), e.g. from a text
            segmentation model. It replaces the color heuristics that guess the ink;
            when it holds too little text to measure, the heuristics are used instead.

    Returns:
        (angle_deg, confidence, (obb_length, obb_thickness), tilt_axis)
        - angle_deg: Skia rotation angle in degrees.
          Horizontal: +angle slopes down-and-right, -angle slopes up-and-right.
          Vertical: +angle slopes down-and-left, -angle slopes down-and-right.
        - confidence: Float in [0.0, 1.0].
        - (obb_length, obb_thickness): Oriented dimensions in unscaled crop pixels.
        - tilt_axis: 'horizontal', 'vertical', or 'none'.
    """
    if crop_cv is None or crop_cv.size == 0:
        return 0.0, 0.0, (0.0, 0.0), "none"
    if len(crop_cv.shape) == 2:
        crop_cv = cv2.cvtColor(crop_cv, cv2.COLOR_GRAY2BGR)
    orig_h, orig_w = crop_cv.shape[:2]
    if min(orig_h, orig_w) < 8:
        return 0.0, 0.0, (float(max(orig_w, orig_h)), float(min(orig_w, orig_h))), "none"

    if max(orig_h, orig_w) > max_side:
        scale = float(max_side) / float(max(orig_h, orig_w))
        size = (max(1, round(orig_w * scale)), max(1, round(orig_h * scale)))
        crop = cv2.resize(crop_cv, size, interpolation=cv2.INTER_LINEAR)
    else:
        scale, crop = 1.0, crop_cv.copy()
    h, w = crop.shape[:2]

    ink = None
    if ink_mask is not None:
        ink = _filter_ink_components(_scaled_ink_mask(ink_mask, (w, h)), from_text_model=True)
    from_text_model = ink is not None
    if ink is None:
        ink = _filter_ink_components(_heuristic_ink_mask(crop, is_dark_text), from_text_model=False)
    if ink is None:
        return 0.0, 0.0, (float(max(orig_w, orig_h)), float(min(orig_w, orig_h))), "none"

    e = _Estimate.of(ink, scale, deadband_deg, max_tilt_deg)
    if e.r_pca < min_ink_elongation and e.r_obb < min_ink_elongation:
        return 0.0, 0.0, e.dims, "none"
    aspect = float(h) / float(w)
    is_vertical = aspect > 1.3
    # A near-square box can't tell a column from a line, but the text model's ink can,
    # e.g. a staircase SFX that runs diagonally. Heuristic ink includes art, and there
    # its main direction broke about as many regions as it fixed
    if from_text_model and 1 / 1.3 <= aspect <= 1.3:
        is_vertical = abs(e.axes[0][1]) > abs(e.axes[0][0])
    return _vertical_tilt(e) if is_vertical else _horizontal_tilt(e)


class _Estimate(NamedTuple):
    """A crop's ink and its overall shape, with the limits the estimate keeps to."""

    ink: _Ink
    xs: np.ndarray  # the ink pixels
    ys: np.ndarray
    axes: np.ndarray  # principal directions of the ink, the main one first
    r_pca: float  # elongation along the main direction
    r_obb: float  # elongation of the tightest rotated box
    dims: tuple[float, float]  # that box's length and thickness, in crop pixels before scaling
    deadband: float
    max_tilt: float

    @classmethod
    def of(cls, ink: _Ink, scale: float, deadband: float, max_tilt: float) -> _Estimate:
        ys, xs = np.where(ink.mask > 0)
        pts = np.column_stack((xs, ys)).astype(np.float32)
        _, axes, eigenvalues = cv2.PCACompute2(pts, mean=None)
        r_pca = math.sqrt(float(eigenvalues[0, 0]) / max(float(eigenvalues[1, 0]), 1e-4))
        _, (rect_w, rect_h), _ = cv2.minAreaRect(pts)
        r_obb = max(rect_w, rect_h) / max(1.0, min(rect_w, rect_h))
        scale_inv = 1.0 / scale
        dims = (float(max(rect_w, rect_h) * scale_inv), float(min(rect_w, rect_h) * scale_inv))
        return cls(ink, xs, ys, axes, r_pca, r_obb, dims, deadband, max_tilt)

    @property
    def w(self) -> int:
        return self.ink.mask.shape[1]

    @property
    def h(self) -> int:
        return self.ink.mask.shape[0]

    def clamped(self, angle: float) -> float:
        """The angle within the limit, 0 inside the deadband."""
        clamped = max(-self.max_tilt, min(self.max_tilt, angle))
        return 0.0 if abs(clamped) < self.deadband else clamped


def _down_angle(v: np.ndarray) -> float:
    """A direction's lean from straight down (degrees, Skia's sign for a column)."""
    if v[1] < 0:
        v = -v
    return -math.degrees(math.atan2(v[0], v[1]))


# --- vertical text ----------------------------------------------------------------------------------
def _vertical_tilt(e: _Estimate) -> Tilt:
    """Columns: parallel full-height columns agree on their lean; else the turn that
    concentrates the ink most into columns; else one column's line of best fit."""
    cols = _column_runs(e)
    tall, text_cols = _tall_columns(e, cols)
    if len(tall) >= 2:
        spread = max(a for a, _ in tall) - min(a for a, _ in tall)
        avg_angle = float(np.average([a for a, _ in tall], weights=[wt for _, wt in tall]))
        if spread <= 7.0 and abs(avg_angle) < 4.0:
            return 0.0, 1.0, e.dims, "vertical"
        if spread <= 7.0:
            return float(e.clamped(avg_angle)), 0.85, e.dims, "vertical"
        return 0.0, 0.0, e.dims, "vertical"
    swept = _column_sweep(e, text_cols)
    if swept is not None:
        return swept
    # Staggered columns and mask fragments fake a lean, so require one full-height column
    if len(cols) != 1 or len(tall) != 1:
        return 0.0, 0.0, e.dims, "vertical"
    return _single_column_fit(e)


def _column_runs(e: _Estimate) -> list[tuple[int, int]]:
    """The x spans of the ink's columns (small gaps inside a column closed)."""
    w = e.w
    col_counts = np.sum(e.ink.mask > 0, axis=0).astype(np.float32)
    threshold = max(3.0, 0.40 * float(np.mean(col_counts[col_counts > 0])))
    col_binary = (col_counts > threshold).astype(np.uint8)
    k_col = np.ones((1, max(2, round(0.045 * w))), dtype=np.uint8)
    col_merged = cv2.morphologyEx(col_binary.reshape(1, -1), cv2.MORPH_CLOSE, k_col)[0]
    min_width = max(3, int(0.05 * w))
    cols = []
    start_x = None
    for x_idx, val in enumerate(col_merged):
        if val and start_x is None:
            start_x = x_idx
        elif not val and start_x is not None:
            if x_idx - start_x >= min_width:
                cols.append((start_x, x_idx))
            start_x = None
    if start_x is not None and w - start_x >= min_width:
        cols.append((start_x, w))
    return cols


def _tall_columns(e: _Estimate, cols: list[tuple[int, int]]) -> tuple[list[tuple[float, int]], int]:
    """(lean, pixels) of each column spanning 40% of the height, and how many span 25%."""
    tall, text_cols = [], 0
    for c_x1, c_x2 in cols:
        c_mask = (e.xs >= c_x1) & (e.xs < c_x2)
        c_xs, c_ys = e.xs[c_mask], e.ys[c_mask]
        c_span = np.max(c_ys) - np.min(c_ys)
        if len(c_xs) >= 20 and c_span >= 0.25 * e.h:
            text_cols += 1
        if len(c_xs) >= 20 and c_span >= (0.40 * e.h):
            _, c_evecs, _ = cv2.PCACompute2(np.column_stack((c_xs, c_ys)).astype(np.float32), mean=None)
            tall.append((_down_angle(c_evecs[0]), len(c_xs)))
    return tall, text_cols


def _column_sweep(e: _Estimate, text_cols: int) -> Tilt | None:
    """The turn (whole degrees) that concentrates the ink most into columns, when it gains
    enough and the ink's layout leans with it; None to try the next method."""
    w, h = e.w, e.h
    # Prevent boundary clipping from falsely spiking column concentration on narrow crops
    diag = int(np.ceil(np.hypot(w, h)))
    pad_x, pad_y = (diag - w) // 2, (diag - h) // 2
    padded = cv2.copyMakeBorder(
        e.ink.mask, pad_y, diag - h - pad_y, pad_x, diag - w - pad_x, cv2.BORDER_CONSTANT, value=0
    )
    c_0 = np.sum(padded > 0, axis=0).astype(np.float64)
    base_total = np.sum(c_0)
    base_conc = (np.sum(c_0**2) / (base_total**2)) if base_total > 0 else 0.0
    scores = []
    # Positive OpenCV rotation deskews Skia counter-clockwise tilt
    rot_center = (pad_x + w / 2.0, pad_y + h / 2.0)
    for s_deg in range(-int(e.max_tilt), int(e.max_tilt) + 1):
        m = cv2.getRotationMatrix2D(rot_center, float(s_deg), 1.0)
        rot = cv2.warpAffine(padded, m, (diag, diag), flags=cv2.INTER_NEAREST)
        col_counts = np.sum(rot > 0, axis=0).astype(np.float64)
        total = np.sum(col_counts)
        if total < 0.85 * base_total or total <= 0:
            continue
        scores.append((float(s_deg), np.sum(col_counts**2) / (total**2)))
    if not scores or base_conc <= 0:
        return None
    best_s, best_conc = max(scores, key=lambda sc: sc[1])
    gain = best_conc / max(base_conc, 1e-6)
    if gain < 1.03 or abs(best_s) < e.deadband:
        return None
    # Stroke slant (italics) can win the sweep, but a turned column also moves its glyphs, so
    # the ink layout must lean most of the way with it. Staggered columns lean the ink the way
    # they step, so it only holds with one column
    layout_deg = _down_angle(e.axes[0])
    if text_cols < 2 and layout_deg * best_s < 0.6 * best_s**2:
        return 0.0, 0.0, e.dims, "vertical"
    return float(best_s), min(1.0, max(0.60, (gain - 1.0) / 0.12)), e.dims, "vertical"


def _single_column_fit(e: _Estimate) -> Tilt:
    """One column's lean: the line through its rows' middles, agreeing with its main direction."""
    unique_y = np.unique(e.ys)
    if len(unique_y) < 8:
        return 0.0, 0.0, e.dims, "vertical"
    med_x = np.array([np.median(e.xs[e.ys == y_val]) for y_val in unique_y])
    theta_row = -math.degrees(math.atan(np.polyfit(unique_y, med_x, 1)[0]))
    v1 = e.axes[0] if e.axes[0][1] >= 0 else -e.axes[0]
    theta_pca = -math.degrees(math.atan2(v1[0], v1[1])) if abs(v1[1]) > 1e-4 else theta_row
    if min(abs(theta_row), abs(theta_pca)) < e.deadband:
        return 0.0, 0.75, e.dims, "vertical"
    if abs(theta_row - theta_pca) <= 8.0:
        return float(e.clamped((theta_row + theta_pca) / 2.0)), 0.75, e.dims, "vertical"
    return 0.0, 0.0, e.dims, "vertical"


# --- horizontal text --------------------------------------------------------------------------------
def _horizontal_tilt(e: _Estimate) -> Tilt:
    """A line: the angle its glyphs, its columns' middles and its main direction agree on,
    if the glyphs' tops and bottoms lean with it and deskewing it concentrates the rows."""
    valid_comp = e.ink.stats[:, cv2.CC_STAT_AREA] >= max(8, int(float(e.w * e.h) * 0.0005))
    cand_angle = _line_angle(e, valid_comp)
    if cand_angle is None:
        return 0.0, 0.0, e.dims, "horizontal"
    if abs(cand_angle) < e.deadband:
        return 0.0, 0.9, e.dims, "horizontal"
    # Past 45 deg the ink runs along the other axis; clamping it would invent a tilt
    if abs(cand_angle) > 45.0:
        return 0.0, 0.0, e.dims, "horizontal"
    if _edges_disagree(e, valid_comp, cand_angle):
        return 0.0, 0.0, e.dims, "horizontal"
    return _verified_by_rows(e, cand_angle)


def _line_angle(e: _Estimate, valid_comp: np.ndarray) -> float | None:
    """The line's angle from (a) the glyph centers, (b) the middle of each pixel column and
    (c) the ink's main direction; None when they disagree."""
    theta_a = None
    if np.count_nonzero(valid_comp) >= 3:
        weights = np.sqrt(e.ink.stats[valid_comp, cv2.CC_STAT_AREA].astype(np.float32))
        try:
            slope_a = np.polyfit(
                e.ink.centroids[valid_comp, 0], e.ink.centroids[valid_comp, 1], 1, w=weights
            )[0]
            theta_a = math.degrees(math.atan(slope_a))
        except Exception:
            theta_a = None
    unique_xs = np.unique(e.xs)
    theta_b = None
    if len(unique_xs) >= 8:
        med_ys = np.array([np.median(e.ys[e.xs == x_val]) for x_val in unique_xs])
        try:
            theta_b = math.degrees(math.atan(np.polyfit(unique_xs, med_ys, 1)[0]))
        except Exception:
            theta_b = None
    v1 = e.axes[0] if e.axes[0][0] >= 0 else -e.axes[0]
    theta_c = math.degrees(math.atan2(v1[1], v1[0]))
    cands = [t for t in (theta_a, theta_b, theta_c) if t is not None]
    spread = max(cands) - min(cands)
    if spread <= 8.0:
        return float(np.median(cands))
    if theta_a is not None and (
        abs(theta_a - theta_c) <= 6.0 or (theta_b is not None and abs(theta_a - theta_b) <= 6.0)
    ):
        return float(theta_a)
    if spread > 15.0 or (max(cands) > 4.0 and min(cands) < -4.0):
        return None
    return float(np.median(cands))


def _edges_disagree(e: _Estimate, valid_comp: np.ndarray, cand_angle: float) -> bool:
    """Glyphs of mixed size slope the line through their centers, e.g. a small kana on the
    baseline of a big one, but a turned line also moves their tops and bottoms."""
    if np.count_nonzero(valid_comp) < 2:
        return False
    comp_stats = e.ink.stats[valid_comp]
    comp_xs = comp_stats[:, cv2.CC_STAT_LEFT] + comp_stats[:, cv2.CC_STAT_WIDTH] / 2.0
    if np.ptp(comp_xs) <= 0:
        return False
    comp_weights = np.sqrt(comp_stats[:, cv2.CC_STAT_AREA].astype(np.float32))
    tops = comp_stats[:, cv2.CC_STAT_TOP].astype(np.float64)
    for edge in (tops, tops + comp_stats[:, cv2.CC_STAT_HEIGHT]):
        edge_deg = math.degrees(math.atan(np.polyfit(comp_xs, edge, 1, w=comp_weights)[0]))
        if edge_deg * cand_angle < 0.6 * cand_angle**2:
            return True
    return False


def _row_concentration(img_bin: np.ndarray) -> tuple[float, float]:
    """How much the ink gathers into rows: (sum of squared row shares, peak row / mean row)."""
    row_counts = np.sum(img_bin > 0, axis=1).astype(np.float64)
    total = np.sum(row_counts)
    if total <= 0:
        return 0.0, 0.0
    c = float(np.sum(row_counts**2) / (total**2))
    peak_ratio = float(np.max(row_counts) / (np.mean(row_counts) + 1e-4))
    return c, peak_ratio


def _verified_by_rows(e: _Estimate, cand_angle: float) -> Tilt:
    """Verify the angle and its sign by how much deskewing concentrates the rows."""
    w, h, mask = e.w, e.h, e.ink.mask
    c_orig, peak_orig = _row_concentration(mask)
    abs_cand = abs(cand_angle)
    # In OpenCV getRotationMatrix2D, positive angle rotates counter-clockwise.
    # To deskew a clockwise (+theta) tilt, rotate counter-clockwise (+abs_cand).
    # To deskew a counter-clockwise (-theta) tilt, rotate clockwise (-abs_cand).
    m_cw_deskew = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), abs_cand, 1.0)
    m_ccw_deskew = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -abs_cand, 1.0)
    c_cw, peak_cw = _row_concentration(cv2.warpAffine(mask, m_cw_deskew, (w, h), flags=cv2.INTER_NEAREST))
    c_ccw, peak_ccw = _row_concentration(cv2.warpAffine(mask, m_ccw_deskew, (w, h), flags=cv2.INTER_NEAREST))
    if cand_angle >= 0:
        c_deskew, peak_deskew, c_opp = c_cw, peak_cw, c_ccw
    else:
        c_deskew, peak_deskew, c_opp = c_ccw, peak_ccw, c_cw
    # Fail safe when deskewing the other way concentrates the rows 1.3x more
    if c_opp > (c_deskew * 1.30) and abs(cand_angle) > 5.0:
        return 0.0, 0.0, e.dims, "horizontal"
    c_gain = c_deskew / max(c_orig, 1e-6)
    peak_gain = peak_deskew / max(peak_orig, 1e-6)
    if c_gain < 1.05 and peak_gain < 1.03:
        return 0.0, 0.35, e.dims, "horizontal"
    final_angle = max(-e.max_tilt, min(e.max_tilt, cand_angle))
    return float(final_angle), float(min(1.0, max(0.5, (c_gain - 1.0) / 0.15))), e.dims, "horizontal"


def compute_effective_tilt_angle(
    tilt_deg: float,
    tilt_conf: float,
    follow_tilt: bool = True,
    confidence_threshold: float = 0.5,
    min_tilt_deg: float = 3.0,
    max_tilt_deg: float = 20.0,
) -> float:
    """Compute clamped and deadband-filtered tilt angle for rendering/filling.

    Returns:
        float: Effective rotation angle in degrees (0.0 if disabled, unconfident, or below deadband).
    """
    if not follow_tilt:
        return 0.0
    if float(tilt_conf) < float(confidence_threshold):
        return 0.0
    clamped = max(-float(max_tilt_deg), min(float(max_tilt_deg), float(tilt_deg)))
    if abs(clamped) < float(min_tilt_deg):
        return 0.0
    return float(clamped)
