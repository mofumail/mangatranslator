"""Drawing a laid-out text on the page, and measuring how it sits there."""

from __future__ import annotations

import math

import cv2
import numpy as np
import skia
from PIL import Image

from mangatl.common.boxes import Box, clip
from mangatl.typeset.layout import Layout, Setting, ink_past, pixels

SAMPLING = 4  # text is drawn this much bigger, then the area scaled down
TILT_MARGIN = 8  # px around a tilted text's area
SLANT = -0.2  # a font without an italic: the regular, slanted ~11 degrees
OUTLINE_PX = (1.0, 6.0)  # an outline is no thinner or wider than this
OUTLINE_REF = 36.0  # the font size at which it is outline_ratio of it
OUTLINE_TOLERANCE = 3  # px on a 1 MP page: a bubble's outline's own width, and how exact masks are
OUTLINE_MIN_INK = 6  # pixels of lettering past that: less is a stroke's tip
TOUCHING = 2  # px between two texts' letters that count as touching
MISPLACED = 0.05  # a share of its ink off the page or out of its panel: less is a stroke's end


def _center(s: Setting) -> tuple[float, float]:
    return s.center[0] + s.offset[0], s.center[1] + s.offset[1]


def _outline_width(s: Setting, size: float) -> float:
    if s.outline is not None or s.outline_ratio <= 0:
        return s.outline or 0.0
    # Grows slower than the size, so small letters keep a readable weight while big ones stay bounded
    low, high = OUTLINE_PX
    return max(low, min(s.outline_ratio * math.sqrt(size * OUTLINE_REF), high))


def draw(image: Image.Image, s: Setting, layout: Layout) -> None:
    """The text drawn on the image, about its centre."""
    x1, y1, x2, y2 = s.area
    turned = abs(s.rotation) > 0.01
    margin = math.ceil(max(abs(v) for v in s.offset))
    if turned:
        reach = max(x2 - x1, y2 - y1) * math.sin(math.radians(abs(s.rotation))) / 2
        margin += math.ceil(reach) + TILT_MARGIN
    left, top, right, bottom = clip((x1 - margin, y1 - margin, x2 + margin, y2 + margin), image.size)
    size = right - left, bottom - top
    crop = image.crop((left, top, right, bottom)).convert("RGBA")
    crop = crop.resize((size[0] * SAMPLING, size[1] * SAMPLING), Image.Resampling.LANCZOS)

    surface = skia.Surface(*crop.size)
    cx, cy = ((c - o) * SAMPLING for c, o in zip(_center(s), (left, top)))
    with surface as canvas:
        canvas.drawImage(skia.Image.frombytes(crop.tobytes(), crop.size, skia.kRGBA_8888_ColorType), 0, 0)
        if turned:
            canvas.translate(cx, cy)
            canvas.rotate(s.rotation)
            cx = cy = 0.0
        _draw_lines(canvas, s, layout, cx, cy)
    drawn = surface.makeImageSnapshot().convert(
        alphaType=skia.kUnpremul_AlphaType, colorType=skia.kRGBA_8888_ColorType
    )
    image.paste(Image.fromarray(drawn).resize(size, Image.Resampling.LANCZOS), (left, top))


def _draw_lines(canvas: skia.Canvas, s: Setting, layout: Layout, cx: float, cy: float) -> None:
    paints = [skia.Paint(AntiAlias=True, Color=skia.Color(*s.color))]
    if (outline := _outline_width(s, layout.size)) > 0:
        r, g, b = s.color
        contrast = (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b >= 80 else (255, 255, 255)
        paints.insert(
            0,
            skia.Paint(
                AntiAlias=True,
                Color=skia.Color(*(s.outline_color or contrast)),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=outline * SAMPLING,
                StrokeJoin=skia.Paint.kRound_Join,
            ),
        )
    size = layout.size * SAMPLING
    for line in layout.lines:
        x, y = cx + layout.x(line, s.align) * SAMPLING, cy + line.y * SAMPLING
        for text, style in line.runs:
            font = skia.Font(s.font.face(style).typeface, size)
            font.setSubpixel(True)
            font.setHinting(skia.FontHinting.kNone)
            if s.synthetic and not s.stacked and style not in s.font.faces:
                font.setEmbolden("bold" in style)
                font.setSkewX(SLANT if "italic" in style else 0.0)
            run = s.font.shape(text, style, size)
            builder = skia.TextBlobBuilder()
            builder.allocRunPos(font, run.glyphs, [skia.Point(x + gx, y + gy) for gx, gy in run.points])
            blob = builder.make()
            for paint in paints if blob else []:
                canvas.drawTextBlob(blob, 0, 0, paint)
            x += run.advance


def measure(s: Setting, layout: Layout, mask: np.ndarray | None, outline: np.ndarray | None) -> dict:
    """Where the text landed and how it sits in its area (`mask`, a bubble's inside; else the box):
    the block's box on the page, its line count (`rewrapped`: the agent's line breaks had to be
    wrapped further; `auto_font`: the size without them, when clearly bigger), the share of the area
    it covers, the smallest margin of its lines to the area's edge (0: one touches it), and whether
    its ink `crosses` the bubble's outline. For a box in a bubble the margin is to the bubble's."""
    cx, cy = _center(s)
    x1, y1 = cx - layout.width / 2, cy - layout.height / 2
    x2, y2 = cx + layout.width / 2, cy + layout.height / 2
    turn = math.radians(s.rotation)
    tilt = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])

    def placed(points: np.ndarray) -> np.ndarray:
        return (points - (cx, cy)) @ tilt + (cx, cy) if s.rotation else points

    corners = placed(np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)]))
    block = [*corners.min(axis=0), *corners.max(axis=0)]
    out: dict = {"text_box": [round(v) for v in block], "lines": len(layout.lines)}
    if layout.rewrapped:
        out["rewrapped"] = True
    if layout.auto_size:
        out["auto_font"] = layout.auto_size
    distance, (ox, oy), area = _edge_distance(s.area, mask, outline)
    if area:
        boxes = [(x1, y1, x2, y2)]  # each line's: a block in a round bubble has spare corners
        if not s.stacked:
            boxes = [
                (x, cy + line.y + layout.ascent, x + line.width, cy + line.y + layout.descent)
                for line in layout.lines
                for x in [cx + layout.x(line, s.align)]
            ]
        out["fill"] = round(layout.width * layout.height / area, 2)
        out["margin"] = round(min(_margin(distance, placed(_edge(box)) - (ox, oy)) for box in boxes), 1)
    if outline is not None and _crosses(s, layout, outline):
        out["crosses"] = True
    return out


def _edge_distance(
    box: Box, mask: np.ndarray | None, outline: np.ndarray | None
) -> tuple[np.ndarray, tuple[int, int], int]:
    """How far each pixel around the text's area is from its edge, where that crop is on the page,
    and the size of what the text should fill."""
    x1, y1, x2, y2 = box
    area = None
    if mask is None and outline is not None:  # a box in a bubble
        area, mask = (x2 - x1) * (y2 - y1), outline
        x1, y1, w, h = cv2.boundingRect(mask)
        x2, y2 = x1 + w, y1 + h
    if mask is None:
        inside = np.pad(np.ones((y2 - y1, x2 - x1), np.uint8), 1)
        origin = x1 - 1, y1 - 1
    else:
        left, top, right, bottom = clip((x1 - 2, y1 - 2, x2 + 2, y2 + 2), (mask.shape[1], mask.shape[0]))
        inside = (mask[top:bottom, left:right] > 0).astype(np.uint8)
        origin = left, top
    filled = int(inside.sum())
    return cv2.distanceTransform(inside, cv2.DIST_L2, 3), origin, filled and (area or filled)


def _edge(box: tuple[float, float, float, float]) -> np.ndarray:
    """Points along the edge of a line's box."""
    x1, y1, x2, y2 = box
    sides = [(x, y) for x in np.linspace(x1, x2, 8) for y in (y1, y2)]
    return np.array(sides + [(x, y) for y in np.linspace(y1, y2, 4) for x in (x1, x2)])


def _margin(distance: np.ndarray, points: np.ndarray) -> float:
    """The smallest distance at these points."""
    h, w = distance.shape
    if (points < 0).any() or (points > (w - 1, h - 1)).any():
        return 0.0
    xs, ys = np.round(points).astype(int).T
    return float(distance[ys, xs].min())


def ink(s: Setting, layout: Layout) -> skia.Path:
    """The lettering as drawn (moved and rotated), on the page."""
    block, placed = skia.Path(), skia.Path()
    for line in layout.lines:
        block.addPath(s.font.ink(line.runs, layout.size), layout.x(line, s.align), line.y)
    block.transform(skia.Matrix().preTranslate(*_center(s)).preRotate(s.rotation), placed)
    return placed


def _tolerance(page: np.ndarray) -> int:
    return max(2, round(OUTLINE_TOLERANCE * math.sqrt(page.size / 1e6)))


def _crosses(s: Setting, layout: Layout, outline: np.ndarray) -> bool:
    """Whether the lettering reaches past the bubble's outline by more than a few px."""
    return ink_past(ink(s, layout), outline, _tolerance(outline)) >= OUTLINE_MIN_INK


def leaves(path: skia.Path, page_size: tuple[int, int], frame: Box) -> bool:
    """Whether lettering reaches out of a frame on the page: a panel, or the page itself."""
    inside = np.zeros((page_size[1], page_size[0]), np.uint8)
    x1, y1, x2, y2 = frame
    inside[y1:y2, x1:x2] = 255
    total = np.count_nonzero(pixels(path)[0])
    return bool(ink_past(path, inside, _tolerance(inside)) > MISPLACED * total)


def touches(a: skia.Path, b: skia.Path) -> bool:
    """Whether two texts' letters overlap or touch."""
    (ink_a, ax, ay), (ink_b, bx, by) = pixels(a), pixels(b)
    grown = np.pad(ink_a, TOUCHING).astype(np.uint8)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOUCHING + 1,) * 2)
    ink_a, ax, ay = cv2.dilate(grown, disc) > 0, ax - TOUCHING, ay - TOUCHING
    left, top = max(ax, bx), max(ay, by)
    right = min(ax + ink_a.shape[1], bx + ink_b.shape[1])
    bottom = min(ay + ink_a.shape[0], by + ink_b.shape[0])
    if right <= left or bottom <= top:
        return False
    both = (
        ink_a[top - ay : bottom - ay, left - ax : right - ax]
        & ink_b[top - by : bottom - by, left - bx : right - bx]
    )
    return int(np.count_nonzero(both)) >= OUTLINE_MIN_INK
