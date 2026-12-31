"""Typesetting a page: its font sizes, taken from the source lettering, and every translation drawn
into its bubble or onto the art."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from mangatl.clean.bubbles import find_paper
from mangatl.clean.outside_text import paint_fill
from mangatl.common.boxes import Box, bounds, center, clip, overlap, share_in
from mangatl.common.images import components, to_bgr, to_gray
from mangatl.common.log import log_message
from mangatl.detect.glyphs import THRESHOLD
from mangatl.pipeline.work import WorkPage
from mangatl.project.model import Color, Page, Region
from mangatl.typeset.draw import draw, ink, leaves, touches
from mangatl.typeset.draw import measure as measure_text
from mangatl.typeset.fonts import drawable
from mangatl.typeset.layout import Layout, Setting, lay_out, safe_area
from mangatl.typeset.sfx_labels import draw_labels, sfx_label
from mangatl.typeset.shaping import font_pack
from mangatl.typeset.style import (
    SMALL_TEXT,
    LetterStyle,
    default_preset,
    is_dark,
    resolve,
    rgb,
    styled_text,
)

# Font sizes on a 1 MP page, scaled to the page's size: (smallest, biggest), and the bounds of both
BUBBLE_SIZES, BUBBLE_BOUNDS = (8, 32), (4, 256, 384)
ART_SIZES, ART_BOUNDS = (10, 64), (4, 512, 640)
PADDING = 4.0  # px on a 1 MP page, from the text to the edge of its area...
BIG_PADDING = 0.2  # ...and at least this share of the size of text bigger than the page's dialogue...
BIG_PADDING_COST = 0.85  # ...unless that leaves it smaller than this share of the size
TIGHT_PADDING = 2.5  # ...in a bubble where it comes out small otherwise (typesetting.tighten_narrow)
FALLBACK_PADDING = 0.08  # ...in a bubble whose mask leaves no room: a share of its box
OUTLINE_RATIO = 0.15  # of the font size, for text on the art and in bubbles it shows through

# Japanese glyphs fill the em box and their translations run longer: professional lettering's
# capitals sit near this share of the source glyphs' height
GLYPH_TO_CAPS = 0.71
TYPICAL_CAPS = 13.0  # a capital's height on a 1 MP page, assumed when nothing can be measured
# Ink parts at which one bubble's measurement is fully trusted. Bubbles with fewer count for less,
# and a page that can't reach it in total (e.g. a lone "..." bubble) is unmeasurable
TRUSTED_PARTS = 10
INK_CONTRAST = 0.25
MIN_PART = 6  # px²: smaller ink specks are noise

EMPHASIS_MIN_RATIO = 1.4  # source lettering this much above the page's typical size is emphasis
EMPHASIS_MAX_SCALE = 3.0  # at most this much bigger than the page's dialogue size
MIN_EMPHASIS_PARTS = 3  # a lone "..." or "!!" is a few strokes: its size says nothing

# typesetting.grow_short_text: text at its size cap covering less of its bubble than this grows
# towards covering this much, by at most this much. Only short text ("NO!", "Ho...", "Am I
# wrong?"): a sentence keeps the page's dialogue size, so dialogue stays one size across the page
GROW_UNDERFILLED, GROW_TARGET_FILL, GROW_MAX = 0.2, 0.3, 1.5
GROW_MAX_LETTERS = 12

# A sound effect or title whose block is under this share of the source lettering's length, and of its
# area, is a small caption where something loud was drawn. Run 9's critics rejected effects and titles
# at up to 0.397 of the length and accepted them from 0.403. Print (more letters) may well be shorter,
# and an effect drawn small isn't loud: those they rejected were at least 0.35 of the page's size long
QUIET_LENGTH, QUIET_AREA, QUIET_LETTERS = 0.4, 0.5, 12
ROOM_BESIDE = 0.35  # of its width, on each side of speech on the art too narrow for its words...
BIG_SPEECH = 1.6  # ...to be set at up to this many times the dialogue's size
OVER_BUBBLE = 0.25  # of an effect's height (or area): a bubble covering this much of it is in its way
PRINT = 1.1  # print that goes down its column is this many times the source's size at most
TURNED_WORDS = 2  # a sentence isn't read sideways
TURN_GAIN = 1.5  # what is drawn loud in a column is turned to run along it when it gets this much bigger
LOUD_GLYPH = 1.5  # times the page's lettering: letters this big are drawn, not printed
EFFECT_LETTERS = 6  # a sound effect or short title; longer ones have more than one column
PIECE_LETTERS = 2  # of an effect's piece that was detected on its own
AS_DRAWN = 1.5  # an effect's letters are as big as its own, this much bigger where there is room
LOUD_LENGTH = 250.0  # px on a 1 MP page: from here on, lettering on the art is drawn large...
HUGE_GLYPH = 3.0  # ...and at this many times the page's lettering, however short it is
STROKES = 5  # ink parts per letter: a brush's strokes, not print (3 or 4)

IN_PANEL = 0.95  # lettering this much inside a panel belongs in it (a sound effect may cross borders)
USABLE_MASK = 0.35  # a mask covering less of its bubble's box than this doesn't show its outline
ROTATED_FRAME_HEIGHTS = (0.25, 0.5, 1.0)  # shares of the largest frame's height, flattest first
# a rotated frame that breaks the text into one more line must letter it this much bigger
# (ch6 012: "GUH..." one line at 15 px over "GUH / ..." at 16)
EXTRA_LINE_GAIN = 1.1


# --- font sizes ---------------------------------------------------------------------------------
def _sizes(sizes: tuple[int, int], bounds: tuple[int, int, int], scale: float) -> tuple[int, int]:
    lowest, high_min, high_max = bounds
    smallest = round(min(max(sizes[0] * scale, lowest), high_min))
    return smallest, round(min(max(sizes[1] * scale, smallest), high_max))


def _padding(w: WorkPage, style: LetterStyle | None = None) -> float:
    """The margin around a text (px): its style's, else in keeping with the page's size."""
    if style is not None and style.padding is not None:
        return style.padding
    return min(max(PADDING * w.scale, 1.0), 80.0)


def measure(w: WorkPage, glyph_size: float | None = None) -> None:
    """The page's dialogue size, matched to its source lettering (or the chapter's,
    typesetting.base_size), and each bubble's own lettering size, for emphasis. `glyph_size`: the
    lettering's typical size when it is known (a strip's later sections)."""
    page, ts = w.page, w.config.typesetting
    page.glyph_size = glyph_size
    if glyph_size is None:
        gray, bubbles = to_gray(w.image), [r for r in w.regions if not r.art]
        for r in bubbles:
            r.glyph = _glyph_size(gray, r.bbox, r.cleaning.mask) if r.cleaning else None
        page.glyph_size = _typical([r.glyph for r in bubbles if r.glyph])
    caps = page.glyph_size * GLYPH_TO_CAPS if page.glyph_size else TYPICAL_CAPS * w.scale
    smallest, biggest = _sizes(BUBBLE_SIZES, BUBBLE_BOUNDS, w.scale)
    size = round(caps / font_pack(ts.bubbles.font).cap_height)
    page.dialogue_size = round(ts.base_size) if ts.base_size else max(smallest, min(biggest, size))


def _glyph_size(gray: np.ndarray, box: Box, mask: np.ndarray) -> tuple[float, int] | None:
    """The size of the source lettering in a bubble (px), and how many ink parts it was read from."""
    x1, y1, x2, y2 = box
    # Eroded, so the bubble's outline isn't read as ink
    interior = cv2.erode(mask, np.ones((5, 5), np.uint8))[y1:y2, x1:x2] > 0
    if not interior.any():
        return None
    crop = gray[y1:y2, x1:x2]
    paper = float(np.median(crop[interior]))
    dark = paper < 128
    ink = crop > paper + INK_CONTRAST * (255 - paper) if dark else crop < paper * (1 - INK_CONTRAST)
    return _parts_size(ink & interior)


def measure_on_art(w: WorkPage, regions: list[Region]) -> None:
    """The size texts on the art were lettered at: a shout there is as loud as one in a bubble."""
    gray = to_gray(w.original)
    for r in regions:
        if not r.art:
            continue
        x1, y1, x2, y2 = r.art.detected
        crop, marked = gray[y1:y2, x1:x2], w.glyphs.prob[y1:y2, x1:x2] > THRESHOLD
        ink = crop < 128 if is_dark(r.art.text_color[:3]) else crop >= 128
        if found := _parts_size(ink & marked):
            r.glyph = min(found[0], float(min(x2 - x1, y2 - y1))), found[1]


def _parts_size(ink: np.ndarray) -> tuple[float, int] | None:
    """The size of the glyphs these ink parts make up, and how many parts there are."""
    _, stats = components(ink)
    parts = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= MIN_PART]
    if not len(parts):
        return None
    # Ruby text and detached strokes are smaller than a whole glyph, so read the upper tail
    sides = np.maximum(parts[:, cv2.CC_STAT_HEIGHT], parts[:, cv2.CC_STAT_WIDTH])
    return float(np.percentile(sides, 90)), len(parts)


def _typical(glyphs: list[tuple[float, int]]) -> float | None:
    """The bubbles' median lettering size weighted by their ink parts, so ellipses and shouts in a
    few giant strokes are outvoted; None when there is too little."""
    measured = sorted((size, min(parts, TRUSTED_PARTS)) for size, parts in glyphs)
    total = sum(weight for _, weight in measured)
    if total < TRUSTED_PARTS:
        return None
    so_far = 0
    for i, (size, weight) in enumerate(measured):
        so_far += weight
        if so_far * 2 == total:
            return (size + measured[i + 1][0]) / 2
        if so_far * 2 > total:
            return size


def source_ratio(page: Page, region: Region) -> float | None:
    """The region's source lettering size relative to the page's typical size (None: unmeasured)."""
    # (a page with speech on the art alone has none; its dialogue size is about as many px)
    typical = page.glyph_size or (page.dialogue_size if region.art else None)
    if not typical or not region.glyph or region.glyph[1] < MIN_EMPHASIS_PARTS:
        return None
    return region.glyph[0] / typical if region.speaker or not region.art else None


def size_cap(page: Page, region: Region, style: LetterStyle) -> int:
    """The biggest size a bubble's text is set at: its style's (`size`, or `scale` of the page's
    dialogue size), else the dialogue size, grown with clearly bigger source lettering: a letterer
    follows the source, exaggerating a little (a shout reads bigger than its glyph ratio)."""
    assert page.dialogue_size is not None
    if style.size or style.scale:
        return max(1, round(style.size or page.dialogue_size * (style.scale or 1.0)))
    ratio = source_ratio(page, region)
    if ratio is None or ratio < EMPHASIS_MIN_RATIO:
        return page.dialogue_size
    return round(page.dialogue_size * min(ratio**1.5, EMPHASIS_MAX_SCALE))


def line_width(w: WorkPage, r: Region, style: LetterStyle) -> float | None:
    """The width a bubble's lines have, in its style's box or its inside (None: no room)."""
    padding = _padding(w, style)
    if style.box:
        return max(0.0, style.box[2] - style.box[0] - 2 * padding)
    room = safe_area(r.cleaning.mask, padding) if r.cleaning else None
    return float(room[1]) if room else None


# --- fitting one region ---------------------------------------------------------------------------
@dataclass
class _Fitted:
    setting: Setting
    layout: Layout
    outcome: dict


def _style(w: WorkPage, r: Region) -> LetterStyle:
    """How the region is lettered; big speech on the art is heavy too, unless its style says."""
    style = resolve(r.style, w.config.typesetting.presets, r.kind, r.speaker, r.ocr)
    if r.art and r.speaker and style.bold is None:
        if (source_ratio(w.page, r) or 0) >= EMPHASIS_MIN_RATIO:
            return style.model_copy(update={"bold": True})
    return style


def _setting(w: WorkPage, r: Region, style: LetterStyle, sizes: tuple[int, int], sized: bool) -> Setting:
    """What bubbles and text on the art have in common. `sized`: the style sets the size."""
    ts, art = w.config.typesetting, r.art is not None
    font = font_pack(style.font or (ts.outside if art else ts.bubbles).font)
    smallest, biggest = min(sizes), sizes[1]
    area = style.box or r.bbox
    stacked = style.layout == "stacked"
    if stacked and not sized:  # as big as its area allows
        biggest = max(biggest, area[3] - area[1])
    text = styled_text(r.translation.upper() if art else r.translation, style, ts.em_dash)
    text = "\n".join(" ".join(line.split()) for line in text.split("\n"))
    return Setting(
        text=drawable(text, font.chars),
        font=font,
        area=area,
        center=center(area),
        **_inset(area, _padding(w, style)),
        min_size=smallest,
        max_size=biggest,
        line_spacing=style.line_spacing or 1.0,
        stacked=stacked,
        keep_breaks=not art,
        hyphenate=ts.hyphenate_before_scaling and style.hyphenate is not False,
        hyphenate_narrow=(ts.hyphenate_narrow and not art) if style.hyphenate is None else style.hyphenate,
        align="center" if stacked else style.align or "center",
        rotation=style.rotation or 0.0,
        offset=style.offset or (0.0, 0.0),
        color=rgb(style.color) or (0, 0, 0),
        outline=style.outline,
        outline_ratio=OUTLINE_RATIO if art or (r.cleaning and r.cleaning.is_colored) else 0.0,
        outline_color=rgb(style.outline_color),
        synthetic=ts.synthetic_styles,
    )


def _inset(area: Box, padding: float) -> dict[str, Any]:
    """The frame text is laid out in, `padding` inside the area (all of it when that leaves none)."""
    w, h = area[2] - area[0], area[3] - area[1]
    inset = w - 2 * padding, h - 2 * padding
    return dict(zip(("width", "height"), inset if min(inset) > 0 else (max(1.0, w), max(1.0, h))))


def _in_bubble(w: WorkPage, r: Region) -> _Fitted | None:
    """The translation fitted in its bubble; closer to the outline when it comes out small otherwise
    (tall, narrow bubbles), as a letterer would (typesetting.tighten_narrow)."""
    style = _style(w, r)
    fit = _with_margin(w, r, style)
    sound = (r.style and r.style.preset) or default_preset(r.kind, r.speaker, r.ocr)
    if sound == "sfx" and not _placed(style):  # down its column, when that is clearly bigger
        turned = _with_margin(w, r, style.model_copy(update={"rotation": 90.0}))
        if turned and (fit is None or turned.layout.size >= TURN_GAIN * fit.layout.size):
            return turned
    if fit and style.padding is None and not style.box and fit.layout.size > (w.page.dialogue_size or 0):
        wide = max(_padding(w), BIG_PADDING * fit.layout.size)
        roomy = _with_margin(w, r, style.model_copy(update={"padding": wide}))
        if roomy and roomy.layout.size >= BIG_PADDING_COST * fit.layout.size:
            return roomy if len(roomy.layout.lines) == len(fit.layout.lines) else fit
    if not w.config.typesetting.tighten_narrow or style.padding is not None or style.box:
        return fit
    if fit and fit.layout.size >= SMALL_TEXT * fit.outcome["max_font"]:
        return fit
    closer = _with_margin(w, r, style.model_copy(update={"padding": TIGHT_PADDING * w.scale}))
    if closer is None or closer.outcome.get("crosses"):
        return fit
    return closer if fit is None or closer.layout.size > fit.layout.size else fit


def _placed(style: LetterStyle) -> bool:
    """Whether the size or the direction of a text is its style's."""
    return bool(style.size or style.scale or style.box or style.layout) or style.rotation is not None


def _with_margin(w: WorkPage, r: Region, style: LetterStyle) -> _Fitted | None:
    """The translation fitted in its bubble at the style's margin, sized to its own lettering
    (size_cap); below the smallest size when it doesn't fit otherwise (often after an OCR misread)."""
    sized = bool(style.size or style.scale)
    cap = size_cap(w.page, r, style)
    s = _setting(w, r, style, (_sizes(BUBBLE_SIZES, BUBBLE_BOUNDS, w.scale)[0], cap), sized)
    paper, inside, outline = (255, 255, 255), None, None
    if r.cleaning:
        inside, paper = _room(w, r, s, style)
        outline = _outline(r, inside)
    if style.box:
        inside = None
    elif s.safe is None:
        x1, y1, x2, y2 = r.bbox
        s.width, s.height = (side * (1 - 2 * FALLBACK_PADDING) for side in (x2 - x1, y2 - y1))
    if not style.color:
        # Bubbles that were inpainted, not filled (outlines over the art, common in doujin CG), know
        # the color their lettering had
        ink = r.cleaning.text_color_bgr if r.cleaning else None
        dark = sum(paper[:3]) / 3.0 < 128
        s.color = (ink[2], ink[1], ink[0]) if ink else (255, 255, 255) if dark else (0, 0, 0)

    def fitted(outcome: str, s: Setting, layout: Layout) -> _Fitted:
        return _Fitted(s, layout, _outcome(outcome, s, layout, cap, measure_text(s, layout, inside, outline)))

    if laid := _laid_out(s, _around(s), s.rotation, 0.0):
        fit = fitted("fit", *laid)
        if w.config.typesetting.grow_short_text and not sized and not s.stacked:
            return _grown(fit, fitted) or fit
        return fit
    s.min_size = max(4, s.min_size // 2)
    if laid := _laid_out(s, _around(s), s.rotation, 0.0):
        log_message(f"{r.id}: fitted below the smallest font size", show=True)
        return fitted("below_min_font", *laid)
    return None


def _around(s: Setting) -> tuple[float, float, float, float]:
    """The box its text is laid out in."""
    (x, y), across, down = s.center, s.width / 2, s.height / 2
    return x - across, y - down, x + across, y + down


def _laid_out(
    s: Setting, area: Sequence[float], angle: float, padding: float
) -> tuple[Setting, Layout] | None:
    """The text at an angle in `area`: a rotated one in the frame it comes out biggest in (an extra
    line has to earn EXTRA_LINE_GAIN; the flattest of equals). None: it doesn't fit."""
    frames = [(s.width, s.height)]
    if abs(angle) > 0.01 and not s.stacked:
        frames = rotated_frames(area, angle, padding)
    best = None
    for width, height in frames:
        turned = replace(s, width=width, height=height, rotation=angle)
        if layout := lay_out(turned):
            size = layout.size / EXTRA_LINE_GAIN ** (len(layout.lines) - 1)
            if best is None or size > best[0]:
                best = size, turned, layout
    return best and best[1:]


def _room(w: WorkPage, r: Region, s: Setting, style: LetterStyle) -> tuple[np.ndarray, Color]:
    """Put the text where the bubble has room for it; its inside and paper color. Cleaned again by
    its own histogram when the mask leaves none."""
    assert r.cleaning is not None
    inside, paper = r.cleaning.mask, r.cleaning.color
    if style.box:
        return inside, paper
    padding = _padding(w, style)
    room = safe_area(inside, padding)
    if room is None and (found := find_paper(w, to_bgr(w.image), r, otsu=True)):
        inside, paper = found[0].mask, found[0].color
        room = safe_area(inside, padding)
    if room:
        s.center, s.width, s.height, s.safe = room
    return inside, paper


def _grown(fit: _Fitted, fitted: Callable[[str, Setting, Layout], _Fitted]) -> _Fitted | None:
    """Short text that fitted at its size cap and covers little of a big bubble ("NO!" in a balloon)
    lettered bigger, as a letterer would (typesetting.grow_short_text); None: it stays as it is."""
    s, cap, fill = fit.setting, fit.outcome["max_font"], fit.outcome.get("fill")
    short = sum(ch.isalnum() for ch in s.text) <= GROW_MAX_LETTERS
    if not short or not fill or fill >= GROW_UNDERFILLED or fit.layout.size < cap:
        return None
    bigger = round(cap * min(GROW_MAX, (GROW_TARGET_FILL / fill) ** 0.5))
    # bigger than the page's dialogue is no reason to break a word (one that is broken already may be)
    broken = any(line.runs[-1][0].endswith("-") for line in fit.layout.lines)
    s = replace(s, max_size=bigger, hyphenate_narrow=s.hyphenate_narrow and broken)
    layout = lay_out(s) if bigger > cap else None
    if layout is None or layout.size < fit.layout.size:
        return None
    layout.auto_size = None  # its line breaks cost it nothing: it is above the dialogue's size
    grown = fitted("fit", s, layout)
    grown.outcome["max_font"] = bigger
    return grown


def _outcome(outcome: str, s: Setting, layout: Layout, cap: int, placed: dict) -> dict:
    if s.stacked and outcome == "fit":
        cap = max(cap, layout.size)
    return {"outcome": outcome, "font_size": layout.size, "max_font": cap, **placed}


def _outline(r: Region, inside: np.ndarray) -> np.ndarray | None:
    """The bubble inside its drawn outline (0/255), what its text is checked against: what was
    detected and cleaned. None when the masks don't show it."""
    outline = inside if r.mask is None else np.maximum(inside, r.mask)
    x1, y1, x2, y2 = r.bbox
    return outline if np.count_nonzero(outline) >= USABLE_MASK * (x2 - x1) * (y2 - y1) else None


def _on_art(w: WorkPage, r: Region) -> _Fitted | None:
    """The translation fitted in place of text on the art: at the letterer's angle, else the
    source's, else upright. A sound effect or title drawn in a column runs along it when it would be
    a small caption across. Letters are stacked only when the agent asks for it: whether a word drawn
    in a column is stacked is a letterer's call."""
    assert r.art is not None
    style = _style(w, r)
    smallest, biggest = _sizes(ART_SIZES, ART_BOUNDS, w.scale)
    sized = bool(style.size or style.scale)
    cap = max(1, round(style.size or biggest * (style.scale or 1.0))) if sized else biggest
    if r.speaker:  # speech: at the dialogue's size
        cap = size_cap(w.page, r, style)
    s = _setting(w, r, style, (smallest, cap), sized)
    letters = _letters(r)
    if not sized and 0 < letters <= EFFECT_LETTERS and _is_loud(w, r):  # as big as it was drawn
        x1, y1, x2, y2 = r.art.detected
        drawn = min(x2 - x1, y2 - y1, AS_DRAWN * math.hypot(x2 - x1, y2 - y1) / letters)
        s.max_size = cap = max(cap, round(drawn * GLYPH_TO_CAPS / s.font.cap_height))
    s.color = rgb(style.color) or r.art.text_color[:3]  # type: ignore[assignment]
    if backing := rgb(style.backing):
        s.color = rgb(style.color) or ((255, 255, 255) if is_dark(backing) else (0, 0, 0))
        s.outline = style.outline or 0
    padding = _padding(w, style)
    if r.speaker and not sized and not style.box and not s.stacked and not backing:
        s = _wider(w, r, s, padding)
    chosen, column = _placed(style), s.height > s.width
    if not chosen and not backing and not r.speaker:
        s = _off_bubbles(w, r, s)
    angles = [style.rotation] if style.rotation is not None else [*dict.fromkeys((r.art.tilt, 0.0))]
    laid = next((found for angle in angles if (found := _laid_out(s, s.area, angle, padding))), None)
    if laid is None and column and not chosen:  # print whose words are too long for it goes down it
        print_size = round(PRINT * r.glyph[0] * GLYPH_TO_CAPS / s.font.cap_height) if r.glyph else s.max_size
        small = replace(s, max_size=max(s.min_size, min(s.max_size, print_size)))
        own = replace(small, area=r.art.detected, center=center(r.art.detected))  # where it was, if it fits
        laid = _laid_out(own, own.area, 90.0, 0.0) or _laid_out(small, s.area, 90.0, padding)
    if laid is None:
        return None
    quiet = _quiet(w, r, laid[1])
    if _is_loud(w, r) and not chosen and len(s.text.split()) <= TURNED_WORDS:
        along = _laid_out(s, s.area, 90.0, padding)
        if along and along[1].size > laid[1].size:
            still = _quiet(w, r, along[1])
            if (quiet and not still) or (column and along[1].size >= TURN_GAIN * laid[1].size):
                laid, quiet = along, still
    placed = measure_text(*laid, None, None)
    if quiet:
        placed["quiet"] = quiet
    return _Fitted(*laid, _outcome("fit", *laid, cap, placed))


def _wider(w: WorkPage, r: Region, s: Setting, padding: float) -> Setting:
    """Big speech in a narrow column, whose words would come out small across it, given up to
    ROOM_BESIDE of its width more on both sides: within its panel and off the other texts."""
    assert r.art is not None
    assert w.page.dialogue_size is not None
    laid, big = lay_out(s), round(min(s.max_size, BIG_SPEECH * w.page.dialogue_size))
    if laid and laid.size >= SMALL_TEXT * big:
        return s
    x1, y1, x2, y2 = s.area
    room = round(ROOM_BESIDE * (x2 - x1))
    left, _, right, _ = w.page.panels[r.panel] if r.panel is not None else (0, 0, *w.image.size)
    for other in w.regions:
        ox1, oy1, ox2, oy2 = other.bbox
        if other is not r and oy1 < y2 and oy2 > y1:
            if ox2 <= x1:
                left = max(left, ox2)
            if ox1 >= x2:
                right = min(right, ox1)
    area = min(x1, max(left, x1 - room)), y1, max(x2, min(right, x2 + room)), y2
    return replace(s, area=area, center=center(area), max_size=big, **_inset(area, padding))


def _off_bubbles(w: WorkPage, r: Region, s: Setting) -> Setting:
    """An effect drawn partly over a bubble, moved off it sideways, as its English would cover what is
    said there. It stays where its panel or another text leaves no room."""
    x1, y1, x2, y2 = s.area
    bubbles = [b for b in w.regions if not b.art]
    for b in bubbles:
        covered = np.flatnonzero(b.inside[y1:y2, x1:x2].mean(axis=0) > OVER_BUBBLE * 255)  # (not its tail)
        if not len(covered):
            continue
        right = center(b.bbox)[0] > center(s.area)[0]
        shift = int(covered[0]) - (x2 - x1) if right else int(covered[-1]) + 1
        area = x1 + shift, y1, x2 + shift, y2
        left, _, end, _ = w.page.panels[r.panel] if r.panel is not None else (0, 0, *w.image.size)
        if area[0] < left or area[2] > end:
            return s
        free = not any(o.art and o is not r and overlap(o.art.detected, area) for o in w.regions)
        free &= all((o.inside[y1:y2, area[0] : area[2]] > 0).mean() < OVER_BUBBLE for o in bubbles)
        return replace(s, area=area, center=center(area)) if free else s
    return s


def _is_loud(w: WorkPage, r: Region) -> bool:
    """Whether this is a sound effect or a title drawn big. Speech on the art is as big as the
    dialogue, whatever its length, and print is read, not heard: long, or a column of small letters."""
    if r.speaker or _letters(r) > QUIET_LETTERS:
        return False
    drawn, typical = _drawn(w, r), w.page.glyph_size or w.page.dialogue_size
    long = _long_side(drawn) >= LOUD_LENGTH * w.scale
    if not r.glyph or not typical:
        return long
    size, parts = r.glyph
    if (letters := _letters(r)) and parts >= STROKES * letters:  # measured in pieces: by their room
        x1, y1, x2, y2 = drawn
        size = max(size, min(x2 - x1, y2 - y1, math.hypot(x2 - x1, y2 - y1) / letters))
    return size >= (LOUD_GLYPH if long else HUGE_GLYPH) * typical


def _letters(r: Region) -> int:
    return sum(ch.isalnum() for ch in r.ocr)


def _drawn(w: WorkPage, r: Region) -> Box:
    """What the source lettering of a text on the art covered, with the pieces of it that were
    detected on their own and left blank (the small ッ of a long effect)."""
    assert r.art is not None
    return bounds([r.art.detected, *(x.art.detected for x in w.regions if x.art and _whole_of(w, x) is r)])


def _whole_of(w: WorkPage, x: Region) -> Region | None:
    """The translated text on the art that a blank one is a piece of: the one it is linked with, else
    the nearest in its panel, when it is close to that, no bigger and of PIECE_LETTERS at most (ッ, ンッ:
    more may well be an effect of its own that nobody translated)."""
    if not x.art or x.dismissed or x.speaker or x.translation.strip():
        return None
    told = [t for t in w.regions if t.art and not t.dismissed and not t.speaker and t.translation.strip()]
    if x.link:
        return next((t for t in told if t.link == x.link), None)
    if _letters(x) > PIECE_LETTERS:
        return None
    piece = x.art.detected
    beside = [(_gap(piece, t.art.detected), t) for t in told if t.art and t.panel == x.panel]
    if not beside:
        return None
    gap, near = min(beside, key=lambda found: found[0])
    long = _long_side(near.art.detected)  # type: ignore[union-attr]
    return near if 2 * gap <= long and _long_side(piece) <= long else None


def _long_side(box: Box) -> int:
    return max(box[2] - box[0], box[3] - box[1])


def _gap(a: Box, b: Box) -> int:
    """How far apart two boxes are (px)."""
    return max(0, a[0] - b[2], b[0] - a[2]) + max(0, a[1] - b[3], b[1] - a[3])


def _quiet(w: WorkPage, r: Region, layout: Layout) -> tuple[int, int] | None:
    """A big sound effect or title set far smaller than it was drawn: its length and the source's (px)."""
    if not _is_loud(w, r):
        return None
    x1, y1, x2, y2 = _drawn(w, r)
    length, source = round(max(layout.width, layout.height)), max(x2 - x1, y2 - y1)
    small = layout.width * layout.height < QUIET_AREA * (x2 - x1) * (y2 - y1)
    return (length, source) if small and length < QUIET_LENGTH * source else None


def _frame_inside(w: float, h: float, turn: float, frame_h: float) -> tuple[float, float] | None:
    """The longest frame `frame_h` tall that fits in a w x h box when rotated by `turn` (radians)."""
    c, s = abs(math.cos(turn)), abs(math.sin(turn))
    frame_w = min(
        (w - frame_h * s) / c if c > 1e-6 else math.inf, (h - frame_h * c) / s if s > 1e-6 else math.inf
    )
    return (frame_w, frame_h) if frame_w >= 1 and frame_h >= 1 else None


def _largest_height(w: float, h: float, turn: float) -> float:
    """The height of the largest-area rectangle, rotated by `turn`, inside a w x h box."""
    s, c = abs(math.sin(turn)), abs(math.cos(turn))
    if min(w, h) <= 2 * s * c * max(w, h) or abs(s - c) < 1e-10:
        return min(w, h) / 2 / (c if w >= h else s)
    return (h * c - w * s) / (c * c - s * s)


def rotated_frames(area: Sequence[float], rotation: float, padding: float) -> list[tuple[float, float]]:
    """Layout areas for text rotated by `rotation` inside `area` (padded), flattest first: the
    largest rotated rectangle that fits and longer, flatter ones (a diagonal sound effect runs
    along the diagonal). Each fits inside the area, so the text never reaches past it."""
    w = max(1.0, area[2] - area[0] - 2 * padding)
    h = max(1.0, area[3] - area[1] - 2 * padding)
    turn = math.radians(rotation)
    largest = _largest_height(w, h, turn)
    frames = [f for k in ROTATED_FRAME_HEIGHTS if (f := _frame_inside(w, h, turn, largest * k))]
    return frames or [(w, h)]


# --- the page -------------------------------------------------------------------------------------
def _undrawn(r: Region, label: str | None) -> str | None:
    """Why a region's translation isn't drawn: it isn't text ("dismissed"), there is none ("empty":
    the region stays cleaned), or the original lettering stays ("kept_original": it couldn't be
    read, the translation repeats it, or a sound effect has its label beside it). A read that looks
    like junk ("h" for わ) is no reason: the translation is the agent's."""
    text = r.translation.strip()
    if r.dismissed:
        return "dismissed"
    if not text:
        return "kept_original" if r.ocr.strip().upper() == "[OCR FAILED]" else "empty"
    return "kept_original" if r.art and (label or r.ocr.strip() == text) else None


def render(w: WorkPage) -> tuple[Image.Image, dict[str, dict]]:
    """The translations drawn on the cleaned page, and how each region's came out: {"outcome":
    "fit" | "below_min_font" | "kept_original_no_fit" | "kept_original" | "dismissed" | "empty",
    "font_size", "max_font", and what typeset.draw.measure tells}. The page isn't changed."""
    assert w.canvas is not None
    image, ts = w.canvas.copy(), w.config.typesetting
    labels = {}
    if ts.sfx == "label":
        labels = {r.id: sfx_label(r.ocr, r.translation) for r in w.regions if r.art and not r.dismissed}
    undrawn = {r.id: _undrawn(r, labels.get(r.id)) for r in w.regions}
    # The flat fills under text on the art all go down before any text, which can reach past its box;
    # the source lettering needs none where it stays
    fitted: dict[str, _Fitted | None] = {}
    for r in w.regions:
        if not r.art:
            continue
        if undrawn[r.id] is None:
            fitted[r.id] = _on_art(w, r)
        fit = fitted.get(r.id)
        if r.art.fill and (fit or undrawn[r.id] == "empty"):
            image = paint_fill(image, r)
    keeps = {r.id for r in w.regions if r.art and undrawn[r.id] != "empty" and not fitted.get(r.id)}
    _strokes_back(w, image, keeps)

    pen = ImageDraw.Draw(image)
    for r in w.regions:
        if fitted.get(r.id) and (backing := rgb(_style(w, r).backing)):
            x1, y1, x2, y2 = _backing(w, r, fitted[r.id])  # type: ignore[arg-type]
            pen.rectangle((x1, y1, x2 - 1, y2 - 1), fill=backing)

    outcomes: dict[str, dict] = {}
    for r in w.regions:
        outcome = undrawn[r.id]
        if outcome is None:
            fit = fitted[r.id] if r.art else _in_bubble(w, r)
            if fit:
                fitted[r.id] = fit
                draw(image, fit.setting, fit.layout)
                outcomes[r.id] = fit.outcome
                continue
            log_message(f"{r.id}: the translation doesn't fit, original lettering kept", show=True)
            outcome = "kept_original_no_fit"
        outcomes[r.id] = {"outcome": outcome}
        if whole := _whole_of(w, r):
            outcomes[r.id]["piece_of"] = whole.id
        if outcome != "empty":
            image.paste((w.original if r.art else w.image).crop(r.bbox), r.bbox[:2])
    if any(labels.values()):
        assert w.page.dialogue_size is not None
        size = max(w.page.dialogue_size, _sizes(BUBBLE_SIZES, BUBBLE_BOUNDS, w.scale)[0])
        beside = [(r.bbox, label) for r in w.regions if (label := labels.get(r.id))]
        taken = [r.bbox for r in w.regions if not labels.get(r.id)]
        draw_labels(image, beside, taken, ts.outside.font, size)
    for region_id, wrong in _misplaced(w, fitted).items():
        outcomes[region_id].update(wrong)
    return image, outcomes


def _backing(w: WorkPage, r: Region, fit: _Fitted) -> Box:
    """Where a text's backing goes: its style's box, else what the source lettering covered and the
    text with a margin."""
    if (box := _style(w, r).box) is not None:
        return box
    assert r.art is not None
    m = round(2 * _padding(w))
    x1, y1, x2, y2 = fit.outcome["text_box"]
    return clip(bounds([(x1 - m, y1 - m, x2 + m, y2 + m), r.art.detected]), w.image.size)


def _strokes_back(w: WorkPage, image: Image.Image, stay: set[str]) -> None:
    """What was erased outside their boxes of the texts on the art that keep their original lettering:
    strokes are erased whole (detect.glyphs)."""
    if not any(r.id in stay and r.art and not r.art.fill for r in w.regions):
        return
    labels, stats = components((to_bgr(w.original) != to_bgr(w.image)).any(axis=2))
    theirs = np.zeros(len(stats), bool)
    for x1, y1, x2, y2 in (r.bbox for r in w.regions if r.id in stay):
        theirs[labels[y1:y2, x1:x2]] = True
    theirs[0] = False  # what wasn't erased
    back = theirs[labels]
    # (nothing is erased in a bubble, but a stroke may run into the corners of the box around one)
    for x1, y1, x2, y2 in (r.bbox for r in w.regions if r.art and r.id not in stay):
        back[y1:y2, x1:x2] = False
    image.paste(w.original, (0, 0), Image.fromarray(back.astype(np.uint8) * 255))


def _misplaced(w: WorkPage, fitted: dict[str, _Fitted | None]) -> dict[str, dict]:
    """What is wrong with where text on the art landed, per region: the texts whose letters it
    `covers`, whether it runs `off_page`, or `off_panel`: out of the panel the source is in."""
    inks = {region_id: ink(fit.setting, fit.layout) for region_id, fit in fitted.items() if fit}
    page = (0, 0, *w.image.size)
    found: dict[str, dict] = {}
    earlier: list[str] = []  # of two texts on the art that touch, the later one says so
    for r in w.regions:
        if not r.art or not (path := inks.get(r.id)):
            continue
        others = [other.id for other in w.regions if not other.art and other.id in inks] + earlier
        earlier.append(r.id)
        wrong: dict[str, Any] = {}
        if covered := [other for other in others if touches(path, inks[other])]:
            wrong["covers"] = covered
        panel = w.page.panels[r.panel] if r.panel is not None else page
        if leaves(path, w.image.size, page):
            wrong["off_page"] = True
        elif share_in(r.art.detected, panel) >= IN_PANEL and leaves(path, w.image.size, panel):
            wrong["off_panel"] = True
        if wrong:
            found[r.id] = wrong
    return found
