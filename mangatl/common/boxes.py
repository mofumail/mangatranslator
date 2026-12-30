"""Boxes (x1, y1, x2, y2): how they overlap, and grouping what belongs together."""

from collections.abc import Iterable, Sequence

BELONGS_IOA = 0.2  # text belongs to a bubble holding this share of it (or its centre)

Box = tuple[int, int, int, int]


def area(a: Sequence[float]) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """The area two boxes share."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def share_in(a: Sequence[float], b: Sequence[float]) -> float:
    """The share of box a's area inside box b."""
    return overlap(a, b) / area(a) if area(a) > 0 else 0.0


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    shared = overlap(a, b)
    union = area(a) + area(b) - shared
    return shared / union if union > 0 else 0.0


def center(a: Sequence[float]) -> tuple[float, float]:
    return (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0


def holds_center(outer: Sequence[float], inner: Sequence[float]) -> bool:
    x, y = center(inner)
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def belongs(text: Sequence[float], bubble: Sequence[float]) -> bool:
    """Whether a text box belongs to a bubble's box rather than just touching it."""
    return overlap(text, bubble) > 0 and (share_in(text, bubble) >= BELONGS_IOA or holds_center(bubble, text))


def bounds(boxes: Iterable[Sequence]) -> tuple:
    x1, y1, x2, y2 = zip(*boxes)
    return min(x1), min(y1), max(x2), max(y2)


def clip(a: Sequence[float], size: tuple[int, int]) -> Box:
    """The box in whole pixels, on a (width, height) page."""
    w, h = size
    x1, y1, x2, y2 = (int(v) for v in a)
    return max(0, min(w, x1)), max(0, min(h, y1)), max(0, min(w, x2)), max(0, min(h, y2))


def groups(n: int, pairs: Iterable[tuple[int, int]]) -> list[list[int]]:
    """0..n-1 grouped by the pairs that join them (transitively), each group and the groups
    themselves in order of their first member."""
    root = list(range(n))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for a, b in pairs:
        root[find(a)] = find(b)
    found: dict[int, list[int]] = {}
    for i in range(n):
        found.setdefault(find(i), []).append(i)
    return list(found.values())
