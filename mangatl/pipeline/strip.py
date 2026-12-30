"""Long strips (webtoons): where to cut them into sections (mangatl.pipeline.draft drafts each)."""

from collections.abc import Callable, Iterable

import numpy as np
from PIL import Image

# Section heights are multiples of the width: bubble detection recall peaks around 4-6x,
# dropping for whole strips (small bubbles lost) and page-shaped sections (large ones lost).
SPLIT_RATIO = 8.0
MIN_RATIO, TARGET_RATIO, MAX_RATIO = 3.0, 5.0, 7.0
MIN_GAP_RATIO = 0.045  # exceeds line spacing of bubble-less narration text
BLANK_TOLERANCE = 8


def _pick_gap(free: np.ndarray, min_gap: int, prefer: int) -> int | None:
    """Middle row of the run of free rows (>= min_gap long) nearest to `prefer`."""
    padded = np.concatenate(([False], free, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    runs = zip(edges[::2], edges[1::2], strict=True)
    middles = [int(start + end) // 2 for start, end in runs if end - start >= min_gap]
    return min(middles, key=lambda row: abs(row - prefer), default=None)


def find_cut_rows(
    image: Image.Image, text_rows: Callable[[Image.Image], Iterable[tuple[int, int]]]
) -> list[int]:
    """Rows at which to split a long strip into sections, or [] if it should stay whole.

    Cuts go through blank gutters when one is in range. Otherwise `text_rows` (the (top, bottom)
    row ranges text takes up in a crop) picks a row between text.
    """
    w, h = image.size
    if h <= SPLIT_RATIO * w:
        return []
    blank = np.ptp(np.asarray(image.convert("L")), axis=1) <= BLANK_TOLERANCE
    min_gap = max(8, int(w * MIN_GAP_RATIO))
    last = int(h - MIN_RATIO * w)
    cuts: list[int] = []
    pos = 0
    while h - pos > MAX_RATIO * w:
        cut = None
        lo = int(pos + MIN_RATIO * w)
        while cut is None and lo < last:
            hi = min(lo + int((MAX_RATIO - MIN_RATIO) * w), last)
            prefer = int(pos + TARGET_RATIO * w) - lo
            cut = _pick_gap(blank[lo:hi], min_gap, prefer)
            if cut is None:
                free = np.ones(hi - lo, dtype=bool)
                for top, bottom in text_rows(image.crop((0, lo, w, hi))):
                    free[max(0, top) : max(0, bottom)] = False
                cut = _pick_gap(free, min_gap, prefer)
            if cut is not None:
                cut += lo
            lo = hi
        if cut is None:  # never cut through text: the rest of the strip stays one section
            break
        cuts.append(cut)
        pos = cut
    return cuts
