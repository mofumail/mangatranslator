"""Reading order: panels in the order a reader goes through them, and the text inside each panel
(columns right to left in a row for rtl, top to bottom in a column)."""

from typing import Any, NamedTuple

# Detected panel boxes overlap where gutters are thin or slanted: two panels still count as one
# above (or beside) the other when they overlap by up to this share of the smaller one's height
# (width), or PANEL_OVERLAP_PX (ch6 002: 54 px of a 444 px panel; 007: 68 px of a 318 px one)
PANEL_OVERLAP_SHARE = 0.25
PANEL_OVERLAP_PX = 50
SAME_COLUMN_IOU = 0.2  # panels this much overlapping in x share a column
NEAREST_TO_PANEL_PX = 300  # text outside every panel belongs to the nearest one within this


def _overlap_allowed(a, b, axis: int) -> float:
    """How far boxes a and b may overlap along `axis` (0: x, 1: y) and still be in sequence."""
    return max(PANEL_OVERLAP_PX, PANEL_OVERLAP_SHARE * min(a[axis + 2] - a[axis], b[axis + 2] - b[axis]))


def _above(a, b) -> bool:
    """Whether box a ends above box b starts (allowing for the boxes' overlap)."""
    return a[3] <= b[1] + _overlap_allowed(a, b, 1)


def _iou_x(a, b) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    union = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / union if union > 0 else 0


def _y_overlap_share(a, b) -> float:
    """The boxes' vertical overlap as a share of the shorter one."""
    inter = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    min_h = min(a[3] - a[1], b[3] - b[1])
    return inter / min_h if min_h > 0 else 0


# --- panels -----------------------------------------------------------------------------------------
def _has_panel_above(i: int, among: list[int], boxes: list) -> bool:
    """Whether a panel of `among` sits above panel i in its column."""
    return any(
        j != i and _above(boxes[j], boxes[i]) and _iou_x(boxes[j], boxes[i]) > SAME_COLUMN_IOU for j in among
    )


def _entry(among: list[int], boxes: list, rtl: bool) -> int:
    """Where reading starts among these panels: the top of the first column (the rightmost
    for rtl); the topmost panel when every panel has one above it."""
    roots = [i for i in among if not _has_panel_above(i, among, boxes)]
    if not roots:
        return min(among, key=lambda i: boxes[i][1])
    if rtl:
        return max(roots, key=lambda i: (boxes[i][2], -boxes[i][1]))
    return min(roots, key=lambda i: (boxes[i][0], boxes[i][1]))


def _next_in_column(c: int, unread: list[int], boxes: list, rtl: bool) -> int | None:
    """The nearest unread panel below panel c in its column (ties: the first in the row)."""
    box = boxes[c]
    below = [
        (max(0, boxes[j][1] - box[3]), j)
        for j in unread
        if _iou_x(box, boxes[j]) > SAME_COLUMN_IOU and boxes[j][1] >= box[1] + (box[3] - box[1]) * 0.5
    ]
    if not below:
        return None

    def center_x(j: int) -> float:
        return (boxes[j][0] + boxes[j][2]) / 2

    return min(below, key=lambda d: (int(d[0] / 50), -center_x(d[1]) if rtl else center_x(d[1])))[1]


def _column_blocked(col: int, unread: list[int], boxes: list, rtl: bool) -> bool:
    """Going down to `col` would skip text: an unread panel above it, or one beside it further
    along the row (to the right for rtl)."""
    box = boxes[col]

    def before_in_row(other) -> bool:
        return other[0] > box[0] + 20 if rtl else other[2] < box[2] - 20

    return _has_panel_above(col, unread, boxes) or any(
        j != col and before_in_row(boxes[j]) and _y_overlap_share(box, boxes[j]) > 0.3 for j in unread
    )


def _next_in_row(c: int, unread: list[int], boxes: list, rtl: bool) -> int | None:
    """The nearest unread panel beside panel c along the row (the next to the left for rtl)
    with no unread panel above it (that one would jump to the bottom of the previous column)."""
    box = boxes[c]
    row = []
    for j in unread:
        other = boxes[j]
        if rtl:
            beside, gap = other[2] <= box[0] + _overlap_allowed(other, box, 0), box[0] - other[2]
        else:
            beside, gap = other[0] >= box[2] - _overlap_allowed(other, box, 0), other[0] - box[2]
        if beside and min(box[3], other[3]) > max(box[1], other[1]):
            row.append((gap, j))
    # the nearest gap first (overlapping boxes count as no gap), then the top one
    row.sort(key=lambda d: (int(max(0, d[0]) / 50), boxes[d[1]][1]))
    return next((j for _, j in row if not _has_panel_above(j, unread, boxes)), None)


def _choose(box, row: int | None, col: int | None, boxes: list) -> int | None:
    """Along the row or down the column: the row when the column panel starts below it or the
    row panel ends level with the current one."""
    if row is None or col is None:
        return row if row is not None else col
    if boxes[col][1] >= boxes[row][3] or abs(box[3] - boxes[row][3]) < (box[3] - box[1]) * 0.25:
        return row
    return col


def sort_panels_by_reading_order(panels, reading_direction="rtl") -> list[int]:
    """Panel indices in reading order: down a column or along a row, whichever reads next
    without skipping a panel; a new column starts where nothing is left to go to."""
    if not panels:
        return []
    rtl = (reading_direction or "rtl").lower() == "rtl"
    boxes = list(panels)
    order = [_entry(list(range(len(boxes))), boxes, rtl)]
    unread = [i for i in range(len(boxes)) if i != order[0]]
    while unread:
        c = order[-1]
        col = _next_in_column(c, unread, boxes, rtl)
        if col is not None and _column_blocked(col, unread, boxes, rtl):
            col = None
        nxt = _choose(boxes[c], _next_in_row(c, unread, boxes, rtl), col, boxes)
        if nxt is None:
            nxt = _entry(unread, boxes, rtl)
        order.append(nxt)
        unread.remove(nxt)
    return order


# --- text in a panel --------------------------------------------------------------------------------
class _Text(NamedTuple):
    item: dict[str, Any]
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def of(cls, item: dict[str, Any]) -> "_Text":
        x1, y1, x2, y2 = item.get("original_bbox") or item["bbox"]
        return cls(item, x1, y1, x2, y2)

    def span(self, axis: int) -> tuple[float, float, float, float]:
        """(start, end, length, center) along axis 0 (x) or 1 (y)."""
        lo, hi = (self.x1, self.x2) if axis == 0 else (self.y1, self.y2)
        return lo, hi, max(1.0, float(hi - lo)), (lo + hi) / 2.0


def _lines(texts: list[_Text], axis: int, min_overlap: float) -> list[list]:
    """Group texts into lines along `axis` (1: rows, 0: columns): each joins the line it
    overlaps best (by `min_overlap` of the shorter, or with its center within half of it),
    else starts one. Returns [start, end, texts] per line."""
    lines: list[list] = []
    for t in texts:
        lo, hi, size, center = t.span(axis)
        best, best_score = None, -1.0
        for line in lines:
            line_size = max(1.0, float(line[1] - line[0]))
            overlap = max(0.0, min(hi, line[1]) - max(lo, line[0])) / min(size, line_size)
            delta = abs(center - (line[0] + line[1]) / 2.0)
            if overlap >= min_overlap or delta <= 0.5 * min(size, line_size):
                score = overlap - (delta / (size + line_size)) * 0.1
                if score > best_score:
                    best, best_score = line, score
        if best is None:
            lines.append([lo, hi, [t]])
        else:
            best[2].append(t)
            best[0], best[1] = min(best[0], lo), max(best[1], hi)
    return lines


def _spatial_sort(items: list[dict[str, Any]], rtl: bool) -> list[dict[str, Any]]:
    """Text in rows top to bottom; in a row, columns (right to left for rtl), each top to
    bottom. Slightly offset bubbles stay in their row or column."""
    texts = sorted((_Text.of(item) for item in items), key=lambda t: t.span(1)[3])
    out = []
    for row in sorted(_lines(texts, 1, 0.25), key=lambda r: r[0]):
        columns = _lines(row[2], 0, 0.2)
        columns.sort(key=lambda c: -((c[0] + c[1]) / 2.0) if rtl else (c[0] + c[1]) / 2.0)
        for col in columns:
            out += [t.item for t in sorted(col[2], key=lambda t: t.span(1)[3])]
    return out


def _panel_of(item: dict[str, Any], panels) -> int | None:
    """The panel holding the text's center, else the nearest within NEAREST_TO_PANEL_PX."""
    x1, y1, x2, y2 = item.get("original_bbox") or item["bbox"]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    for i, (px1, py1, px2, py2) in enumerate(panels):
        if px1 <= cx <= px2 and py1 <= cy <= py2:
            return i
    best_dist, best = float("inf"), -1
    for i, (px1, py1, px2, py2) in enumerate(panels):
        dist = (max(px1 - cx, 0, cx - px2) ** 2 + max(py1 - cy, 0, cy - py2) ** 2) ** 0.5
        if dist < best_dist:
            best_dist, best = dist, i
    return best if best_dist < NEAREST_TO_PANEL_PX else None


def sort_bubbles_by_reading_order(detections, reading_direction="rtl", panels=None):
    """Text in reading order: panel by panel (see sort_panels_by_reading_order), within a panel
    by rows and columns; text in no panel last. Sets each detection's panel_id."""
    if not detections:
        return []
    rtl = (reading_direction or "rtl").lower() == "rtl"
    if not panels:
        return _spatial_sort(detections, rtl)
    bins: dict[int, list] = {i: [] for i in range(len(panels))}
    unassigned = []
    for detection in detections:
        detection["panel_id"] = _panel_of(detection, panels)
        if detection["panel_id"] is None:
            unassigned.append(detection)
        else:
            bins[detection["panel_id"]].append(detection)
    out = []
    for i in sort_panels_by_reading_order(panels, reading_direction):
        out += _spatial_sort(bins[i], rtl)
    return out + (_spatial_sort(unassigned, rtl) if unassigned else [])
