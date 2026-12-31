"""Typesetting a page: its font sizes, taken from the source lettering, and every translation drawn
into its bubble or onto the art."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from mangatl.clean.bubbles import find_paper
from mangatl.clean.outside_text import paint_fill
from mangatl.common.boxes import Box, center, share_in
from mangatl.common.images import components, to_bgr, to_gray
from mangatl.common.log import log_message
from mangatl.pipeline.work import WorkPage
from mangatl.project.model import Color, Page, Region
from mangatl.typeset.draw import draw, ink, leaves, touches
from mangatl.typeset.draw import measure as measure_text
from mangatl.typeset.fonts import drawable
from mangatl.typeset.layout import Layout, Setting, lay_out, safe_area
from mangatl.typeset.sfx_labels import draw_labels, sfx_label
from mangatl.typeset.shaping import font_pack
from mangatl.typeset.style import SMALL_TEXT, LetterStyle, is_dark, resolve, rgb, styled_text

# Font sizes on a 1 MP page, scaled to the page's size: (smallest, biggest), and the bounds of both
BUBBLE_SIZES, BUBBLE_BOUNDS = (8, 32), (4, 256, 384)
ART_SIZES, ART_BOUNDS = (10, 64), (4, 512, 640)
PADDING = 4.0  # px on a 1 MP page, from the text to the edge of its area
TIGHT_PADDING = 1.0  # ...in a bubble where it comes out small otherwise (typesetting.tighten_narrow)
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
LOUD_LENGTH = 250.0  # px on a 1 MP page: from here on, lettering on the art is drawn large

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
        gray = to_gray(w.image)
        for r in w.regions:
            r.glyph = _glyph_size(gray, r.bbox, r.cleaning.mask) if r.cleaning else None
        page.glyph_size = _typical([r.glyph for r in w.regions if r.glyph])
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
    _, stats = components(ink & interior)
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
    """The bubble's source lettering size relative to the page's typical size (None: unmeasured)."""
    if not page.glyph_size or not region.glyph or region.glyph[1] < MIN_EMPHASIS_PARTS:
        return None
    return region.glyph[0] / page.glyph_size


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
    return resolve(r.style, w.config.typesetting.presets, r.kind, r.speaker)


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
        **_inset(area, _padding(w, None if art else style)),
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
    if not w.config.typesetting.tighten_narrow or style.padding is not None or style.box:
        return fit
    if fit and fit.layout.size >= SMALL_TEXT * fit.outcome["max_font"]:
        return fit
    closer = _with_margin(w, r, style.model_copy(update={"padding": TIGHT_PADDING * w.scale}))
    if closer is None or closer.outcome.get("crosses"):
        return fit
    return closer if fit is None or closer.layout.size > fit.layout.size else fit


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

    if layout := lay_out(s):
        fit = fitted("fit", s, layout)
        if w.config.typesetting.grow_short_text and not sized and not s.stacked:
            return _grown(fit, fitted) or fit
        return fit
    s.min_size = max(4, s.min_size // 2)
    if layout := lay_out(s):
        log_message(f"{r.id}: fitted below the smallest font size", show=True)
        return fitted("below_min_font", s, layout)
    return None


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
    # bigger than the page's dialogue is no reason to break a word
    s = replace(s, max_size=bigger, hyphenate_narrow=False)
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
    source's, else upright, a rotated one in the frame its text comes out biggest in (an extra line
    has to earn EXTRA_LINE_GAIN; the flattest of equals). Letters are stacked only when the agent
    asks for it: whether a word drawn in a column is stacked is a letterer's call."""
    assert r.art is not None
    style = _style(w, r)
    smallest, biggest = _sizes(ART_SIZES, ART_BOUNDS, w.scale)
    sized = bool(style.size or style.scale)
    cap = max(1, round(style.size or biggest * (style.scale or 1.0))) if sized else biggest
    if r.speaker:  # speech: at the dialogue's size
        cap = size_cap(w.page, r, style)
    s = _setting(w, r, style, (smallest, cap), sized)
    s.color = rgb(style.color) or r.art.text_color[:3]  # type: ignore[assignment]
    if backing := rgb(style.backing):
        s.color = rgb(style.color) or ((255, 255, 255) if is_dark(backing) else (0, 0, 0))
        s.outline = style.outline or 0
    padding = _padding(w, style)
    for angle in [style.rotation] if style.rotation is not None else dict.fromkeys((r.art.tilt, 0.0)):
        frames = [(s.width, s.height)]
        if abs(angle) > 0.01 and not s.stacked:
            frames = rotated_frames(s.area, angle, padding)
        best = None
        for width, height in frames:
            turned = replace(s, width=width, height=height, rotation=angle)
            if layout := lay_out(turned):
                size = layout.size / EXTRA_LINE_GAIN ** (len(layout.lines) - 1)
                if best is None or size > best[0]:
                    best = size, turned, layout
        if best:
            _, turned, layout = best
            placed = measure_text(turned, layout, None, None)
            if quiet := _quiet(w, r, placed["text_box"]):
                placed["quiet"] = quiet
            return _Fitted(turned, layout, _outcome("fit", turned, layout, cap, placed))
    return None


def _quiet(w: WorkPage, r: Region, text_box: list[int]) -> tuple[int, int] | None:
    """A big sound effect or title set far smaller than it was drawn: its length and the source's (px).
    Speech on the art is as big as the dialogue, whatever the source."""
    assert r.art is not None
    if r.speaker or sum(ch.isalnum() for ch in r.ocr) > QUIET_LETTERS:
        return None
    (wide, high), (source_w, source_h) = ((x2 - x1, y2 - y1) for x1, y1, x2, y2 in (text_box, r.art.detected))
    length, source = max(wide, high), max(source_w, source_h)
    small = length < QUIET_LENGTH * source and wide * high < QUIET_AREA * source_w * source_h
    return (length, source) if small and source >= LOUD_LENGTH * w.scale else None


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


def rotated_frames(area: Box, rotation: float, padding: float) -> list[tuple[float, float]]:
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
            x1, y1, x2, y2 = fitted[r.id].setting.area  # type: ignore[union-attr]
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
