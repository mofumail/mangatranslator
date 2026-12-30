"""Reading order: panels in the order a reader goes through them (right to left), and the text
inside each panel: rows top to bottom, in a row columns right to left, each top to bottom."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from mangatl.common.boxes import center
from mangatl.project.model import Box, Region

# Detected panel boxes overlap where gutters are thin or slanted: two panels still count as one
# above (or beside) the other when they overlap by up to this share of the smaller one's height
# (width), or PANEL_OVERLAP_PX (ch6 002: 54 px of a 444 px panel; 007: 68 px of a 318 px one)
PANEL_OVERLAP_SHARE = 0.25
PANEL_OVERLAP_PX = 50
SAME_COLUMN_IOU = 0.2  # panels this much overlapping in x share a column
NEAREST_TO_PANEL_PX = 300  # text outside every panel belongs to the nearest one within this


def _overlap_allowed(a: Box, b: Box, axis: int) -> float:
    """How far boxes a and b may overlap along `axis` (0: x, 1: y) and still be in sequence."""
    return max(PANEL_OVERLAP_PX, PANEL_OVERLAP_SHARE * min(a[axis + 2] - a[axis], b[axis + 2] - b[axis]))


def _above(a: Box, b: Box) -> bool:
    return a[3] <= b[1] + _overlap_allowed(a, b, 1)


def _same_column(a: Box, b: Box) -> bool:
    shared = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    union = (a[2] - a[0]) + (b[2] - b[0]) - shared
    return union > 0 and shared / union > SAME_COLUMN_IOU


def _level(a: Box, b: Box) -> bool:
    """Whether the boxes share enough height to be one row."""
    shared = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    height = min(a[3] - a[1], b[3] - b[1])
    return height > 0 and shared / height > 0.3


class _Panels:
    """The panels not read yet, and where reading goes from one."""

    def __init__(self, boxes: Sequence[Box]):
        self.boxes = boxes
        self.unread = list(range(len(boxes)))

    def order(self) -> list[int]:
        """Down a column or along a row, whichever reads next without skipping a panel; a new
        column starts where nothing is left to go to."""
        order: list[int] = []
        while self.unread:
            following = self._after(order[-1]) if order else None
            order.append(self._entry() if following is None else following)
            self.unread.remove(order[-1])
        return order

    def _covered(self, i: int) -> bool:
        """Whether an unread panel sits above panel i in its column."""
        box = self.boxes[i]
        return any(
            _above(self.boxes[j], box) and _same_column(self.boxes[j], box) for j in self.unread if j != i
        )

    def _entry(self) -> int:
        """The top of the rightmost column; the topmost panel when every one has one above it."""
        tops = [i for i in self.unread if not self._covered(i)]
        if not tops:
            return min(self.unread, key=lambda i: self.boxes[i][1])
        return max(tops, key=lambda i: (self.boxes[i][2], -self.boxes[i][1]))

    def _after(self, c: int) -> int | None:
        """Along the row or down the column: the row when the column's panel starts below it, or
        the row's panel ends level with the current one."""
        row, col = self._beside(c), self._below(c)
        if row is None or col is None:
            return row if row is not None else col
        box, beside = self.boxes[c], self.boxes[row]
        level = abs(box[3] - beside[3]) < (box[3] - box[1]) * 0.25
        return row if self.boxes[col][1] >= beside[3] or level else col

    def _below(self, c: int) -> int | None:
        """The nearest panel below in the column (ties: the rightmost); None when going there would
        skip a panel above it or to its right."""
        box = self.boxes[c]
        half = box[1] + (box[3] - box[1]) * 0.5
        below = [j for j in self.unread if _same_column(box, self.boxes[j]) and self.boxes[j][1] >= half]
        if not below:
            return None
        nearest = min(
            below, key=lambda j: (max(0, self.boxes[j][1] - box[3]) // 50, -center(self.boxes[j])[0])
        )
        to = self.boxes[nearest]
        skipped = any(
            j != nearest and self.boxes[j][0] > to[0] + 20 and _level(to, self.boxes[j]) for j in self.unread
        )
        return None if skipped or self._covered(nearest) else nearest

    def _beside(self, c: int) -> int | None:
        """The nearest panel to the left (overlapping boxes count as no gap; then the top one) with
        none above it, as that one would jump to the bottom of the previous column."""
        box = self.boxes[c]
        row = []
        for j in self.unread:
            other = self.boxes[j]
            if other[2] <= box[0] + _overlap_allowed(other, box, 0) and (
                min(box[3], other[3]) > max(box[1], other[1])
            ):
                row.append((max(0, box[0] - other[2]) // 50, other[1], j))
        return next((j for _, _, j in sorted(row) if not self._covered(j)), None)


# ------------------------------------------------------------------ text in a panel
class _Line(NamedTuple):
    """Texts in one row or column, and what it spans."""

    start: float
    end: float
    texts: list[Region]


def _box(region: Region) -> Box:
    return region.art.detected if region.art else region.bbox


def _lines(texts: list[Region], axis: int, min_overlap: float) -> list[_Line]:
    """Group texts into lines along `axis` (1: rows, 0: columns): each joins the line it
    overlaps best (by `min_overlap` of the shorter, or with its center within half of it),
    else starts one."""
    lines: list[_Line] = []
    for t in texts:
        lo, hi = _box(t)[axis], _box(t)[axis + 2]
        size = max(1.0, hi - lo)
        best, best_score = None, -1.0
        for k, line in enumerate(lines):
            line_size = max(1.0, line.end - line.start)
            shared = max(0.0, min(hi, line.end) - max(lo, line.start)) / min(size, line_size)
            delta = abs((lo + hi) / 2.0 - (line.start + line.end) / 2.0)
            if shared >= min_overlap or delta <= 0.5 * min(size, line_size):
                score = shared - (delta / (size + line_size)) * 0.1
                if score > best_score:
                    best, best_score = k, score
        if best is None:
            lines.append(_Line(lo, hi, [t]))
        else:
            line = lines[best]
            lines[best] = _Line(min(line.start, lo), max(line.end, hi), [*line.texts, t])
    return lines


def _in_panel(regions: list[Region]) -> list[Region]:
    """Slightly offset bubbles stay in their row or column."""

    def middle(region: Region) -> float:
        return center(_box(region))[1]

    out = []
    for row in sorted(_lines(sorted(regions, key=middle), 1, 0.25), key=lambda r: r.start):
        for column in sorted(_lines(row.texts, 0, 0.2), key=lambda c: -(c.start + c.end) / 2.0):
            out += sorted(column.texts, key=middle)
    return out


def _panel_of(region: Region, panels: Sequence[Box]) -> int | None:
    """The panel holding the text's center, else the nearest within NEAREST_TO_PANEL_PX."""
    x, y = center(_box(region))

    def distance(i: int) -> float:
        x1, y1, x2, y2 = panels[i]
        return (max(x1 - x, 0, x - x2) ** 2 + max(y1 - y, 0, y - y2) ** 2) ** 0.5

    nearest = min(range(len(panels)), key=distance, default=None)
    return nearest if nearest is not None and distance(nearest) < NEAREST_TO_PANEL_PX else None


def in_reading_order(regions: list[Region], panels: Sequence[Box]) -> list[Region]:
    """The regions panel by panel, those in no panel last. Sets each one's `panel`."""
    for region in regions:
        region.panel = _panel_of(region, panels)
    order = [*_Panels(panels).order(), None]
    return [r for panel in order for r in _in_panel([r for r in regions if r.panel == panel])]
