"""Speech bubbles and panels.

Two detectors look for bubbles: a segmentation YOLO (the primary, which also gives each bubble's
outline) and an RT-DETR that sees the lobes of conjoined bubbles as bubbles of their own. A bubble
holding two or more of the RT-DETR's, or several primaries overlapping each other, is a conjoined
one: its outline is split between them, along a line that leaves each lobe's text whole.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from PIL import Image

from mangatl.common.boxes import area, belongs, bounds, center, groups, iou, overlap, share_in
from mangatl.common.images import to_bgr
from mangatl.common.log import log_message
from mangatl.engine import Model, Models
from mangatl.ml import yolo
from mangatl.project.model import Region

CONFIDENCE = 0.6  # the primary's, and the text boxes' that bubbles are grown to hold
FAINT_CONFIDENCE = 0.5
CONJOINED_CONFIDENCE = 0.35
PANEL_CONFIDENCE = 0.25
SAME = 0.7  # IoU: two detections of one bubble
CONTAINED = 0.9  # share of a box inside another: the inner one is dropped
COVERED = 0.5  # share inside another: the same bubble, seen by the other detector
SPLIT_OVERLAP = 0.15  # primaries overlapping by this share are one bubble split by the detector
AMBIGUOUS_TEXT = 0.85  # text overlapping two lobes nearly equally steers no split
SPLIT_INSET = 0.08  # keeps a split off the overlap's edges
MIN_SPLIT_SHARE = 0.08  # each lobe's least share of the overlap
AXIS_DOMINANCE = 3.0  # offset ratio of boxes side by side (or stacked)
MIN_COVERAGE = 0.3  # share of a lobe's box the outline must hold; under it the whole box is added

Boxf = Sequence[float]


@dataclass
class _Found:
    box: Boxf
    confidence: float
    label: str
    index: int | None = None  # its mask in the primary's results


def _without_duplicates(found: list[_Found]) -> list[_Found]:
    """The most confident of the detections of each bubble, most confident first."""
    kept: list[_Found] = []
    for f in sorted(found, key=lambda f: -f.confidence):
        if all(iou(f.box, k.box) <= SAME for k in kept):
            kept.append(f)
    return kept


def _without_contained(found: list[_Found]) -> list[_Found]:
    """Without the boxes (almost) inside another; of two boxes inside each other the later goes."""
    kept = [True] * len(found)
    for i, f in enumerate(found):
        for j, g in enumerate(found):
            if i == j or not kept[j] or share_in(f.box, g.box) <= CONTAINED:
                continue
            if j > i and share_in(g.box, f.box) > CONTAINED:
                continue
            kept[i] = False
            break
    return [f for f, k in zip(found, kept, strict=True) if k]


def same_place(a: Boxf, b: Boxf) -> bool:
    return share_in(a, b) > COVERED or share_in(b, a) > COVERED


def faint_bubbles(image: Image.Image, models: Models) -> tuple[list[Boxf], list[tuple[float, ...]]]:
    """On a page without bubbles, the boxes that may be some after all: too faint to letter, but
    the text in them isn't text on the art. And the boxes of text outside bubbles."""
    bgr = to_bgr(image)
    boxes = yolo.boxes(yolo.detect(models, Model.BUBBLES, bgr, FAINT_CONFIDENCE, 1600, retina_masks=True))
    seen = _seen_by_conjoined(image, models)
    lobes = [f.box for f in seen if f.label == "bubble"]
    return [b for b, _ in boxes] + lobes, [tuple(f.box) for f in seen if f.label == "text_free"]


def _seen_by_conjoined(image: Image.Image, models: Models) -> list[_Found]:
    with models.use(Model.CONJOINED) as detector:
        found = detector.detect(np.asarray(image.convert("RGB")), CONJOINED_CONFIDENCE)
    return [_Found(box, c, label) for label, c, box in found]


def _grown_to_text(bubbles: list[Boxf], texts: list[Boxf]) -> list[Boxf]:
    """Each bubble's box grown to hold the text boxes that belong to it."""
    grown = list(bubbles)
    for t in texts:
        best = max(range(len(grown)), key=lambda i: overlap(t, grown[i]))
        if belongs(t, grown[best]):
            grown[best] = bounds([grown[best], t])
    return grown


def detect_bubbles(
    image: Image.Image, models: Models, with_text: bool = True
) -> tuple[list[Region], list[tuple[float, ...]]]:
    """The page's bubbles, and the boxes of text the RT-DETR saw outside them. `with_text`: grow
    the bubbles to the text the outside-text detector finds in them."""
    bgr = to_bgr(image)
    size = image.size
    results = yolo.detect(models, Model.BUBBLES, bgr, CONFIDENCE, 1600, retina_masks=True)
    names = [results.names[int(c)] for c in results.boxes.cls]
    primaries = _without_contained(
        _without_duplicates([_Found(box, c, names[i], i) for i, (box, c) in enumerate(yolo.boxes(results))])
    )
    if not primaries:
        return [], []

    seen = _without_contained(_seen_by_conjoined(image, models))
    text_free = [tuple(f.box) for f in seen if f.label == "text_free"]
    lobes = [f for f in seen if f.label == "bubble"]
    primaries += [f for f in lobes if not any(same_place(f.box, p.box) for p in primaries)]
    primaries = [p for p in primaries if not any(same_place(p.box, t) for t in text_free)]
    if not primaries:
        return [], text_free

    texts: list[Boxf] = []
    if with_text:
        texts = [b for b, _ in yolo.boxes(yolo.detect(models, Model.OUTSIDE_TEXT, bgr, CONFIDENCE))]
    grown = _grown_to_text([p.box for p in primaries], texts)

    def outline(found: _Found, box: Boxf) -> np.ndarray:
        if found.index is None:
            return _rectangle(box, size)
        return (results.masks.data[found.index] > 0.5).cpu().numpy()

    # A primary holding two or more lobes is a conjoined bubble; a primary over a lobe already
    # taken by one is a duplicate
    held: dict[int, list[int]] = {}
    taken: set[int] = set()
    for i, p in enumerate(primaries):
        inside = [j for j, f in enumerate(lobes) if j not in taken and share_in(f.box, p.box) > COVERED]
        if len(inside) >= 2:
            held[i] = inside
            taken.update(inside)
    simple = [
        i
        for i, p in enumerate(primaries)
        if i not in held and not any(share_in(lobes[j].box, p.box) > COVERED for j in taken)
    ]
    # Primaries overlapping each other: a conjoined bubble the primary saw as several
    overlapping = [
        (a, b)
        for a, b in combinations(range(len(simple)), 2)
        for x, y in [(primaries[simple[a]].box, primaries[simple[b]].box)]
        if share_in(x, y) > SPLIT_OVERLAP or share_in(y, x) > SPLIT_OVERLAP
    ]
    together = [[simple[k] for k in g] for g in groups(len(simple), overlapping)]

    regions = [
        _region(primaries[i], grown[i], outline(primaries[i], grown[i])) for i, *more in together if not more
    ]
    for i, members in held.items():
        parts = [lobes[j] for j in members]
        whole = bounds([grown[i], *(f.box for f in parts)])
        regions += _conjoined(parts, outline(primaries[i], whole), whole, texts)
    for members in together:
        if len(members) > 1:
            parts = [primaries[i] for i in members]
            whole = bounds([f.box for f in parts])
            regions += _conjoined(parts, _rectangle(whole, size), whole, texts)
    log_message(
        f"{len(regions)} bubbles ({len(held)} conjoined, {len(text_free)} texts outside them)", show=True
    )
    return regions, text_free


def _rounded(box: Boxf) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (round(v) for v in box)
    return x1, y1, x2, y2


def _region(found: _Found, box: Boxf, mask: np.ndarray) -> Region:
    return Region(
        bbox=_rounded(box),
        confidence=found.confidence,
        label=found.label,
        mask=mask.astype(np.uint8) * 255,
    )


def _rectangle(box: Boxf, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    mask = np.zeros((h, w), bool)
    x1, y1 = (int(np.floor(max(0, min(v, m)))) for v, m in zip(box[:2], size, strict=True))
    x2, y2 = (int(np.ceil(max(0, min(v, m)))) for v, m in zip(box[2:], size, strict=True))
    mask[y1:y2, x1:x2] = True
    return mask


# ------------------------------------------------------------------ conjoined bubbles
def _conjoined(parts: list[_Found], outline: np.ndarray, whole: Boxf, texts: list[Boxf]) -> list[Region]:
    """One bubble's lobes as regions, the outline split between them."""
    size = outline.shape[1], outline.shape[0]
    boxes = [f.box for f in parts]
    rects = [_rectangle(b, size) for b in boxes]
    held = outline.copy()
    for rect in rects:  # a lobe the outline misses gets its box (only then: it leaks past the corners)
        if np.count_nonzero(outline & rect) < MIN_COVERAGE * np.count_nonzero(rect):
            held |= rect
    texts = [t for t in texts if overlap(t, whole) > 0]
    masks = _split(held, boxes, rects, _lobe_texts(_precise(texts), boxes))
    regions = [_region(f, b, m) for f, b, m in zip(parts, boxes, masks, strict=True)]
    for i, region in enumerate(regions):
        region.neighbors = [r.bbox for k, r in enumerate(regions) if k != i]
    return regions


def _precise(texts: list[Boxf]) -> list[Boxf]:
    """Without the text boxes that hold a smaller one: a detection across both lobes would block
    every split between them."""
    dropped: set[int] = set()
    for i, t in enumerate(texts):
        if any(
            j not in dropped and area(t) > area(u) and share_in(u, t) > CONTAINED
            for j, u in enumerate(texts)
            if j != i
        ):
            dropped.add(i)
    return [t for i, t in enumerate(texts) if i not in dropped]


def _lobe_texts(texts: list[Boxf], boxes: list[Boxf]) -> list[list[Boxf]]:
    """The text boxes of each lobe: those that clearly belong to one."""
    found: list[list[Boxf]] = [[] for _ in boxes]
    for t in texts:
        best = sorted(((overlap(t, b), -i) for i, b in enumerate(boxes) if belongs(t, b)), reverse=True)
        if best and (len(best) == 1 or best[1][0] / best[0][0] < AMBIGUOUS_TEXT):
            found[-best[0][1]].append(t)
    return found


def _split(
    outline: np.ndarray, boxes: list[Boxf], rects: list[np.ndarray], texts: list[list[Boxf]]
) -> list[np.ndarray]:
    """Each lobe's part of the outline: its box, the overlaps split between two lobes, and what no
    box covers given to the nearest."""
    parts = [outline & rect for rect in rects]
    for part, box in zip(parts, boxes, strict=True):
        if not part.any():  # the outline's pixel nearest to the box, to grow from
            ys, xs = np.nonzero(outline)
            x, y = center(box)
            k = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
            part[ys[k], xs[k]] = True
    arrangement = _arrangement(boxes)
    for i, j in combinations(range(len(boxes)), 2):
        ys, xs = np.nonzero(outline & rects[i] & rects[j])
        if not len(xs):
            continue
        parts[i][ys, xs] = parts[j][ys, xs] = False
        if overlap(boxes[i], boxes[j]) > 0:
            first = _split_overlap(xs, ys, (boxes[i], boxes[j]), (texts[i], texts[j]), arrangement)
            parts[i][ys, xs], parts[j][ys, xs] = first, ~first
    rest = outline & ~np.logical_or.reduce(parts)
    if rest.any():
        distance = [
            cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 5)
            if p.any()
            else np.full(p.shape, np.inf, np.float32)
            for p in parts
        ]
        nearest = np.argmin(np.stack(distance), axis=0)
        parts = [p | (rest & (nearest == k)) for k, p in enumerate(parts)]
    return parts


def _arrangement(boxes: list[Boxf]) -> str | None:
    """Whether every two boxes sit side by side ("horizontal") or stacked ("vertical")."""
    found = set()
    for a, b in combinations(boxes, 2):
        dx, dy = (abs(q - p) for p, q in zip(center(a), center(b), strict=True))
        if dx > AXIS_DOMINANCE * max(dy, 1e-6):
            found.add("horizontal")
        elif dy > AXIS_DOMINANCE * max(dx, 1e-6):
            found.add("vertical")
        else:
            return None
    return found.pop() if len(found) == 1 else None


def _split_overlap(
    xs: np.ndarray,
    ys: np.ndarray,
    boxes: tuple[Boxf, Boxf],
    texts: tuple[list[Boxf], list[Boxf]],
    arrangement: str | None,
) -> np.ndarray:
    """Which of the overlap's pixels go to the first lobe: along the first line that keeps both
    lobes' text whole, else along the preferred line."""
    (ax, ay), (bx, by) = center(boxes[0]), center(boxes[1])
    x1, y1 = (max(p, q) for p, q in zip(boxes[0][:2], boxes[1][:2], strict=True))
    x2, y2 = (min(p, q) for p, q in zip(boxes[0][2:], boxes[1][2:], strict=True))
    # Across the overlap's corners between the lobes; or along an axis, midway between the
    # centres, so that a big lobe doesn't take the junction's text from a small one
    diagonal = ((x2, y1), (x1, y2)) if (bx - ax) * (by - ay) >= 0 else ((x1, y1), (x2, y2))
    mx, my = np.clip((ax + bx) / 2, x1, x2), np.clip((ay + by) / 2, y1, y2)
    across, down = ((x1, my), (x2, my)), ((mx, y1), (mx, y2))
    lines = {
        "horizontal": [down, diagonal, across],
        "vertical": [across, diagonal, down],
    }.get(arrangement or "", [diagonal, across, down])
    if texts[0] and texts[1]:
        for line in lines:
            first = _along(xs, ys, boxes, line, texts)
            if first is not None:
                return first
    first = _along(xs, ys, boxes, lines[0], None)
    assert first is not None
    return first


def _along(
    xs: np.ndarray,
    ys: np.ndarray,
    boxes: tuple[Boxf, Boxf],
    line: tuple,
    texts: tuple[list[Boxf], list[Boxf]] | None,
) -> np.ndarray | None:
    """The pixels on the first lobe's side of `line`, moved into the gap between the two lobes'
    `texts`; None when there is no such gap."""
    (sx, sy), (ex, ey) = line
    length = np.hypot(ex - sx, ey - sy)
    nx, ny = (ey - sy) / length, -(ex - sx) / length

    def distance(x, y):
        return (x - sx) * nx + (y - sy) * ny

    pixels = distance(xs, ys)
    centers = center(boxes[0]), center(boxes[1])
    offset = 0.0
    if texts:
        low, high = float(pixels.min()), float(pixels.max())
        inset = max(1.0, (high - low) * SPLIT_INSET)
        if low + inset <= high - inset:
            low, high = low + inset, high - inset
        for of_lobe, c in zip(texts, centers, strict=True):
            side = distance(*c)
            corners = [distance(x, y) for x1, y1, x2, y2 in of_lobe for x in (x1, x2) for y in (y1, y2)]
            if side >= 1e-6:
                high = min(high, *corners)
            elif side <= -1e-6:
                low = max(low, *corners)
        if low > high:
            return None
        offset = (low + high) / 2.0
    a, b = (distance(*c) - offset for c in centers)
    if a * b > 0 or abs(a - b) < 1e-6:  # both centres on one side: halfway between them
        (ax, ay), (bx, by) = centers
        first = (xs - (ax + bx) / 2.0) * (bx - ax) + (ys - (ay + by) / 2.0) * (by - ay) <= 0
    else:
        first = pixels - offset <= 0 if a < b else pixels - offset >= 0
    if offset != 0.0:
        least = max(1, int(np.ceil(len(xs) * MIN_SPLIT_SHARE)))
        if not least <= np.count_nonzero(first) <= len(xs) - least:
            return None
    return first


def detect_panels(image: Image.Image, models: Models) -> list[tuple[int, int, int, int]]:
    results = yolo.detect(models, Model.PANELS, to_bgr(image), PANEL_CONFIDENCE)
    labels = [results.names[int(c)] for c in results.boxes.cls]
    found = zip(yolo.boxes(results), labels, strict=True)
    return [_rounded(box) for (box, _), label in found if label == "frame"]
