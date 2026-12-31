"""Fitting a text into its area: the biggest size it fits at, and its lines, the way a letterer
would set it.

- A bubble keeps the agent's line breaks as written and is set at the size they fit (run 6: four
  lines wrapped again into eight choppy ones at a bigger size). Only when they don't fit even at the
  smallest size is each line wrapped, and the layout says so (`rewrapped`), for the agent to rebreak;
  when the text without its breaks would be clearly bigger, it carries that size (`auto_size`).
- Two tricks let text grow: hyphenating long words ("NEUROTOX-/IN") and moving trailing marks to a
  line of their own ("MOTHER/!!"). They are only used when they allow clearly bigger text, as in a
  short "Fu..." in a narrow bubble.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
import skia

from mangatl.common.boxes import Box, clip
from mangatl.typeset.shaping import UNIT, FontPack
from mangatl.typeset.style import SMALL_TEXT
from mangatl.typeset.text import break_lines, segments, words

KEEP_SHARE = 0.6  # a less clean layout must allow 1/0.6 = 1.67x bigger text to win
MIN_WORD = 8  # letters of the shortest word hyphenated (Setting.hyphenate)...
NARROW_MIN_WORD = 6  # ...and in a narrow bubble (names: Sakura, Annette), where
NARROW_GAIN = 1.2  # each word broken must make the text this much bigger
AUTO_BREAKS_GAIN = 1.2  # text this much bigger without the agent's line breaks: worth telling
# Lettering fonts disagree on their built-in line spacing (CC Wild Words is 0.86 em, so lines of
# capitals nearly touch): tight ones are opened up to this many ems between baselines
LINE_HEIGHT_EM = 1.0
PARAGRAPH_GAP = 0.4  # lines between the agent's own lines, once one of them had to be wrapped
STACK_TRACKING = 0.90  # letters of a stack, closer than the font's vertical advance
STACK_WORD_GAP = 0.5  # stacked words are set apart by this share of the font size
# A lone letter after leading dots belongs to its word ("...I / SEE" reads as a stutter; "... / I SEE"
# doesn't), for text at most this much smaller
_DANGLING, DANGLING_SHARE = re.compile(r"(\W*[.…]{2,}) ?((\w)\s.+)", re.DOTALL), 0.7
CONSTRICTED = 0.70  # a bubble this much narrower at its centroid than at its widest is two in one


@dataclass
class Setting:
    """One text, where it goes and how it is lettered."""

    text: str  # in characters the font has
    font: FontPack
    area: Box  # the region's box, or its style's
    center: tuple[float, float]  # of the text, before `offset`
    width: float  # what its lines must fit in
    height: float
    min_size: int
    max_size: int
    safe: np.ndarray | None = None  # where a bubble's letters may be (its inside, off the outline)
    line_spacing: float = 1.0
    stacked: bool = False  # one letter per line
    keep_breaks: bool = False
    hyphenate: bool = False
    hyphenate_narrow: bool = False  # break a word too wide for its bubble when the text comes out small
    align: str = "center"  # lines within the block
    rotation: float = 0.0  # degrees, clockwise
    offset: tuple[float, float] = (0.0, 0.0)
    color: tuple[int, int, int] = (0, 0, 0)
    outline: float | None = None  # px; None: outline_ratio of the font size
    outline_ratio: float = 0.0
    outline_color: tuple[int, int, int] | None = None  # None: black or white by contrast
    synthetic: bool = False  # bold / italic drawn from the regular face when the pack lacks them


@dataclass
class Line:
    runs: list[tuple[str, str]]  # (text, style)
    width: float
    x: float  # where its baseline starts, from the block's centre, when lines are centred
    y: float


@dataclass
class Layout:
    size: int
    lines: list[Line]
    width: float  # of the block
    height: float
    ascent: float = 0.0  # of a line, from its baseline (negative: up)
    descent: float = 0.0
    rewrapped: bool = field(default=False)
    auto_size: int | None = None

    def x(self, line: Line, align: str) -> float:
        """Where a line starts, from the block's centre."""
        return {"left": -self.width / 2, "right": self.width / 2 - line.width}.get(align, line.x)


def lay_out(s: Setting) -> Layout | None:
    """The text at the biggest size it fits at; None when it doesn't fit at min_size."""
    text = "\n".join(line for line in s.text.split("\n") if line.strip())
    if not text or s.stacked:
        return _biggest(s, text) if text else None
    if not s.keep_breaks or "\n" not in text:
        return _automatic(s, text)
    layout = _biggest(s, text, keep=True)
    if layout is None:
        layout = _automatic(s, text)
        if layout is None:
            return None
        layout.rewrapped = len(layout.lines) > text.count("\n") + 1
    if layout.size < s.max_size:
        free = _automatic(s, without_breaks(text))
        if free is not None and free.size >= AUTO_BREAKS_GAIN * layout.size:
            layout.auto_size = free.size
    return layout


def without_breaks(text: str) -> str:
    """The text with its line breaks as spaces, a word broken by hand ("APOTHE-/CARY") whole."""
    return re.sub(r"(?<=\w)-(\**)\n\1(?=\w)", "", text).replace("\n", " ")


def _automatic(s: Setting, text: str) -> Layout | None:
    best = _wrapped(s, text)
    if best and "\n" in text and (kept := _biggest(s, text, keep=True)) and kept.size >= best.size:
        return kept  # wrapping its lines gains nothing
    m = _DANGLING.fullmatch(text)
    if best and m and _dangles(best, m.group(3)):
        parts = f"{m.group(1)}\n{m.group(2)}"
        for apart in (_wrapped(s, parts), _biggest(s, parts, keep=True)):
            if apart and not _dangles(apart, m.group(3)) and apart.size >= DANGLING_SHARE * best.size:
                return apart
    return best


def _dangles(layout: Layout, letter: str) -> bool:
    """Whether this letter ends the first line, after its dots, or has the second to itself."""
    first, *rest = ("".join(run for run, _ in line.runs) for line in layout.lines)
    return bool(rest) and (first.endswith(letter) or rest[0] == letter)


def _wrapped(s: Setting, text: str) -> Layout | None:
    clean = _biggest(s, text)
    if clean is not None and clean.size >= s.max_size:
        return clean
    if s.hyphenate:
        options = [clean, _biggest(s, text, MIN_WORD), _biggest(s, text, detach=True)]
        options.append(_biggest(s, text, MIN_WORD, detach=True))
    else:
        options = [clean, _biggest(s, text, detach=True)]
    best = _cleanest(options, KEEP_SHARE)
    if s.hyphenate_narrow and (best is None or best.size < SMALL_TEXT * s.max_size):
        # not KEEP_SHARE: the small layout that keeps the marks attached would win here, then lose
        # to `best`, and the word would stay whole and tiny
        options = [_biggest(s, text, NARROW_MIN_WORD), _biggest(s, text, NARROW_MIN_WORD, detach=True)]
        broken = _cleanest(options, 1 / NARROW_GAIN)
        if broken is not None:
            breaks = max(1, sum(line.runs[-1][0].endswith("-") for line in broken.lines))
            if best is None or broken.size >= NARROW_GAIN**breaks * best.size:
                return broken
    return best


def _cleanest(options: list[Layout | None], share: float) -> Layout | None:
    """The first of the layouts (in order of preference) that isn't clearly smaller than the
    biggest (under `share` of its size); None when none fits."""
    valid = [o for o in options if o is not None]
    best = max((o.size for o in valid), default=0)
    return next((o for o in valid if o.size >= share * best), None)


def _biggest(
    s: Setting, text: str, min_word: int | None = None, detach: bool = False, keep: bool = False
) -> Layout | None:
    best, low, high = None, s.min_size, s.max_size
    while low <= high:
        size = (low + high) // 2
        layout = _stack(s, text, size) if s.stacked else _fit(s, text, size, min_word, detach, keep)
        if layout is None:
            high = size - 1
        else:
            best, low = layout, size + 1
    return best


def _fit(s: Setting, text: str, size: int, min_word: int | None, detach: bool, keep: bool) -> Layout | None:
    """The text at one size: in the whole width, else in a narrower block that clears the outline."""
    width = s.width
    for _ in range(1 if s.safe is None else 3):
        layout = _block(s, text, size, width, min_word, detach, keep)
        if layout is None or s.safe is None or not _leaves(s, layout, s.safe):
            return layout
        width *= 0.90
    return None


def _block(
    s: Setting, text: str, size: int, width: float, min_word: int | None, detach: bool, keep: bool
) -> Layout | None:
    def measure(line: str) -> float:
        return s.font.width(line, size)

    lines = text.split("\n") if keep else []
    starts: list[int] = []  # of the agent's own lines, which would run together where one is wrapped
    for paragraph in [] if keep else text.split("\n"):
        tokens = words(paragraph, detach, lambda word: measure(word) > width, min_word)
        wrapped = break_lines(tokens, width, measure, detach)
        if wrapped is None:
            return None
        starts.append(len(lines))
        lines += wrapped
    ascent, descent, leading = s.font.metrics(size)
    step = (-ascent + descent + leading) * s.line_spacing * max(1.0, LINE_HEIGHT_EM / s.font.line_em)
    widths = [measure(line) for line in lines]
    gaps = np.zeros(len(lines))
    if len(lines) > len(starts) > 1 and not s.keep_breaks:
        gaps[starts[1:]] = PARAGRAPH_GAP * step
    gaps = np.cumsum(gaps)
    height = -ascent + descent + (len(lines) - 1) * step + float(gaps[-1])
    if max(widths) > width or height > s.height:
        return None
    first = -height / 2 - ascent
    placed = [
        Line(segments(line), w, -w / 2, first + i * step + float(gap))
        for i, (line, w, gap) in enumerate(zip(lines, widths, gaps, strict=True))
    ]
    return Layout(size, placed, max(widths), height, ascent, descent)


def _leaves(s: Setting, layout: Layout, safe: np.ndarray) -> bool:
    """Whether a letter comes out of where a bubble's letters may be."""
    x, y = s.center
    return any(
        ink_past(_moved(s.font.ink(line.runs, layout.size), x + line.x, y + line.y, s), safe)
        for line in layout.lines
    )


def _moved(path: skia.Path, x: float, y: float, s: Setting) -> skia.Path:
    out = skia.Path()
    out.addPath(path, x, y)
    if s.rotation:
        out.transform(skia.Matrix.RotateDeg(s.rotation, skia.Point(*s.center)))
    return out


def pixels(path: skia.Path) -> tuple[np.ndarray, int, int]:
    """The pixels a shape covers (by half or more: less is antialiasing), and where they are."""
    bounds = path.computeTightBounds()
    x, y = math.floor(bounds.left()), math.floor(bounds.top())
    w, h = math.ceil(bounds.right()) - x, math.ceil(bounds.bottom()) - y
    if w <= 0 or h <= 0:
        return np.zeros((0, 0), bool), x, y
    surface = skia.Surface(w, h)
    with surface as canvas:
        canvas.translate(-x, -y)
        canvas.drawPath(path, skia.Paint(AntiAlias=True))
    return surface.toarray()[..., 3] >= 128, x, y


def ink_past(path: skia.Path, mask: np.ndarray, tolerance: int = 0) -> int:
    """How many pixels a shape covers outside the mask, by more than `tolerance` px. Off the page is
    outside."""
    ink, x1, y1 = pixels(path)
    h, w = ink.shape
    if not ink.size:
        return 0
    t = tolerance
    ox, oy = x1 - t, y1 - t
    left, top, right, bottom = clip((ox, oy, x1 + w + t, y1 + h + t), (mask.shape[1], mask.shape[0]))
    under = np.zeros((h + 2 * t, w + 2 * t), np.uint8)
    if right > left and bottom > top:
        under[top - oy : bottom - oy, left - ox : right - ox] = mask[top:bottom, left:right] > 0
    if t:
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1))
        under = cv2.dilate(under, disc)[t:-t, t:-t]
    return int(np.count_nonzero(ink & (under == 0)))


# --- one letter per line ----------------------------------------------------------------------
def stack_units(text: str) -> list[tuple[str, str, bool]]:
    """The letters of a stack, one per line, marks in a row together: (letter, style, whether a word
    break comes before it). Spaces and line breaks aren't drawn; they leave a gap."""
    units, gap = [], False
    for run, style in segments(text):
        for unit in re.findall(r"\s+|[.,;:!?…]+|\S[\u0300-\u036f]*", run):
            if unit.isspace():
                gap = bool(units)
            else:
                units.append((unit, style, gap))
                gap = False
    return units


def _stack(s: Setting, text: str, size: int) -> Layout | None:
    lines, y, tops, bottoms = [], 0.0, [0.0], [0.0]
    for unit, style, gap in stack_units(text):
        font, run = s.font.face(style).sized(size), s.font.shape(unit, style, size)
        found = [(p, e) for g, p in zip(run.glyphs, run.points) if (e := font.get_glyph_extents(g))]
        if not found:
            continue
        xs = [x + side / UNIT for (x, _), e in found for side in (e.x_bearing, e.x_bearing + e.width)]
        ys = [y0 - side / UNIT for (_, y0), e in found for side in (e.y_bearing, e.y_bearing + e.height)]
        height = max(1.0, max(ys) - min(ys))
        advance = max(abs(font.get_glyph_v_advance(g)) / UNIT for g in run.glyphs)
        advance = max(height, advance or size)
        origin = font.get_glyph_v_origin(run.glyphs[0])
        if gap and lines:
            y += size * STACK_WORD_GAP
        baseline = y + (origin[1] / UNIT if origin else -min(ys))
        lines.append(Line([(unit, style)], max(1.0, max(xs) - min(xs)), -(min(xs) + max(xs)) / 2, baseline))
        tops.append(baseline + min(ys))
        bottoms += [baseline + max(ys), y + advance]
        y += max(height, advance * s.line_spacing * STACK_TRACKING)
    if not lines:
        return None
    top, height = min(tops), max(1.0, max(bottoms) - min(tops))
    width = max(line.width for line in lines)
    if width > s.width or height > s.height:
        return None
    lines = [replace(line, y=line.y - top - height / 2) for line in lines]
    return Layout(size, lines, width, height)


# --- a bubble's room ---------------------------------------------------------------------------
def safe_area(
    inside: np.ndarray, padding: float
) -> tuple[tuple[float, float], float, float, np.ndarray] | None:
    """The room for text in a bubble: (its centre, width, height, where letters may be): the part
    at least `padding` off the outline, and the biggest box centred on its centroid whose middle row
    and column stay in it. The box may miss inward spikes, so the letters are checked against the
    whole area too. None when there is none."""
    distance = np.zeros(inside.shape, np.float32)
    x, y, w, h = cv2.boundingRect(inside)
    if not w or not h:
        return None
    # The ring of zeros makes the page's edges an outline like any other
    ringed = cv2.copyMakeBorder(inside[y : y + h, x : x + w], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance[y : y + h, x : x + w] = cv2.distanceTransform(ringed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]
    safe = distance >= max(padding, 1.0)  # the first pixel inside is 1 from the outline
    if not safe.any():
        return None
    height, width = inside.shape
    m = cv2.moments(safe.astype(np.uint8) * 255)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    col, row = min(round(cx), width - 1), min(round(cy), height - 1)
    _, deepest, _, pole = cv2.minMaxLoc(distance)
    if distance[row, col] < deepest * CONSTRICTED:  # conjoined bubbles: into the bigger one
        col, row = pole
        cx, cy = float(col), float(row)
    if not safe[row, col]:
        ys, xs = np.nonzero(safe)
        nearest = int(np.argmin(np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)))
        col, row = int(xs[nearest]), int(ys[nearest])
        cx, cy = float(col), float(row)

    def reach(line: np.ndarray, at: int) -> int:
        """How far the area goes on both sides of a point of a row or column."""
        before, after = np.flatnonzero(~line[:at]), np.flatnonzero(~line[at:])
        shorter = min(
            at - (int(before[-1]) if before.size else 0), int(after[0]) if after.size else len(line) - at
        )
        return 2 * (shorter - 1 if shorter > 1 else shorter)

    across, down = reach(safe[row], col), reach(safe[:, col], row)
    left, top = round(cx - across / 2.0), round(cy - down / 2.0)
    if min(across, down) <= 0 or min(left, top) < 0 or left + across > width or top + down > height:
        return None
    return (left + across / 2.0, top + down / 2.0), float(across), float(down), safe
