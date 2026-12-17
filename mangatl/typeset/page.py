"""Typesetting a page: font sizes from the source lettering, then every translation drawn into its bubble or onto the art."""

import dataclasses
import math
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import cv2
import numpy as np
from PIL import Image

from mangatl.clean.bubbles import inpaints_colored_bubbles, retry_cleaning_with_otsu
from mangatl.clean.outside_text import paint_pending_osb_fill, paint_pending_osb_fills
from mangatl.common.cancellation import raise_if_manager_cancelled
from mangatl.common.exceptions import FontError, ImageProcessingError, RenderingError
from mangatl.common.image_utils import estimate_glyph_size
from mangatl.common.log import log_message
from mangatl.common.scaling import scale_font_size, scale_scalar
from mangatl.detect.tilt import compute_effective_tilt_angle
from mangatl.settings import FONTS_DIR, Settings
from mangatl.typeset import sfx_labels
from mangatl.typeset.fonts import find_font_variants, get_cap_height_ratio
from mangatl.typeset.renderer import RenderingConfig, render_text_skia
from mangatl.typeset.style import LetterStyle, resolve, rgb, styled_text
from mangatl.typeset.text import supports_long_word_breaking

if TYPE_CHECKING:
    from mangatl.common.cancellation import CancellationManager


# Translated cap height relative to the measured original lettering. CJK glyphs fill the em
# box and their translations run longer, so professional lettering sits near 0.71 of it.
# Other scripts are measured at about cap height already, so they are matched as is.
AUTO_FONT_CJK_GLYPH_RATIO = 0.71


AUTO_FONT_CJK_LANGUAGE_PREFIXES = ("japanese", "korean", "chinese")


# Typical translated cap height on a 1 MP page, assumed when a page has no measurable text
AUTO_FONT_TYPICAL_CAP_HEIGHT = 13.0


# Ink parts at which one bubble's measurement is fully trusted. Bubbles with fewer count for
# less, and a page that cannot reach it in total (e.g. a lone "..." bubble) is unmeasurable.
AUTO_FONT_TRUSTED_INK_PARTS = 10


def _page_glyph_size(
    page_image: np.ndarray, bubbles_info: list[dict[str, Any]], full_width: bool
) -> float | None:
    """Typical original lettering size across the page's speech bubbles, None if unmeasurable."""
    gray = page_image if page_image.ndim == 2 else cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)
    measured = []
    for info in bubbles_info:
        mask = info.get("mask")
        if mask is None:
            continue
        size_and_parts = estimate_glyph_size(gray, info["bbox"], mask, full_width)
        if size_and_parts:
            size, parts = size_and_parts
            measured.append((size, min(parts, AUTO_FONT_TRUSTED_INK_PARTS)))
    total_weight = sum(weight for _, weight in measured)
    if total_weight < AUTO_FONT_TRUSTED_INK_PARTS:
        return None

    # Weighted median, so ellipses and shouts in a few giant strokes are outvoted
    measured.sort()
    weight_so_far = 0
    for i, (size, weight) in enumerate(measured):
        weight_so_far += weight
        if weight_so_far * 2 > total_weight:
            return size
        if weight_so_far * 2 == total_weight:
            return (size + measured[i + 1][0]) / 2


def _bubble_glyph_sizes(
    page_image: np.ndarray, bubbles_info: list[dict[str, Any]], full_width: bool
) -> dict[tuple, tuple]:
    """Each speech bubble's own lettering size (estimate_glyph_size) by its bbox."""
    gray = page_image if page_image.ndim == 2 else cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)
    own = {}
    for info in bubbles_info:
        if info.get("mask") is None or not info.get("bbox"):
            continue
        est = estimate_glyph_size(gray, info["bbox"], info["mask"], full_width)
        if est:
            own[tuple(int(v) for v in info["bbox"])] = est
    return own


def resolve_main_max_font(
    config: Settings,
    page_image: np.ndarray,
    bubbles_info: list[dict[str, Any]],
    min_font: int,
    max_font: int,
    processing_scale: float,
    strip_glyph_size: list[float] | None,
    verbose: bool,
    page_glyphs: dict | None = None,
) -> int:
    """Speech bubble max font size, lowered to the auto size when that is enabled.

    When the page's lettering is measured here, `page_glyphs` receives the page's typical size
    ("page") and each bubble's own (glyph size, ink parts) by bbox ("own"), for _emphasis_sizes.
    Sections of a long strip that reuse the first section's size get no emphasis data.
    """
    if not config.typesetting.bubbles.auto_font_size:
        return max_font

    cjk_source = config.ocr.source_language.lower().startswith(AUTO_FONT_CJK_LANGUAGE_PREFIXES)
    if strip_glyph_size:
        glyph_size = strip_glyph_size[0]
    else:
        glyph_size = _page_glyph_size(page_image, bubbles_info, cjk_source)
        if glyph_size is not None and strip_glyph_size is not None:
            strip_glyph_size.append(glyph_size)
        if page_glyphs is not None:
            page_glyphs["page"] = glyph_size
            page_glyphs["own"] = _bubble_glyph_sizes(page_image, bubbles_info, cjk_source)

    if glyph_size is None:
        cap_height = AUTO_FONT_TYPICAL_CAP_HEIGHT * processing_scale
    else:
        cap_height = glyph_size * (AUTO_FONT_CJK_GLYPH_RATIO if cjk_source else 1.0)
    regular_font_path = find_font_variants(config.typesetting.bubbles.font_dir, verbose=verbose)["regular"]
    auto_max = round(cap_height / get_cap_height_ratio(str(regular_font_path)))
    auto_max = max(min_font, min(max_font, auto_max))
    log_message(f"Auto font size: {auto_max}", verbose=verbose)
    return auto_max


class _RenderSizes(NamedTuple):
    """Font sizes and paddings scaled to the page."""

    main_min_font: int
    main_max_font: int
    osb_min_font: int
    osb_max_font: int
    padding_pixels: float
    osb_padding_pixels: float
    osb_outline_ratio: float


def scaled_render_sizes(config: Settings, processing_scale: float) -> _RenderSizes:
    main_min_font = scale_font_size(
        config.typesetting.bubbles.min_font_size, processing_scale, minimum=4, maximum=256
    )
    osb_min_font = scale_font_size(
        config.typesetting.outside.min_font_size,
        processing_scale,
        minimum=4,
        maximum=512,
    )
    return _RenderSizes(
        main_min_font=main_min_font,
        main_max_font=scale_font_size(
            config.typesetting.bubbles.max_font_size,
            processing_scale,
            minimum=main_min_font,
            maximum=384,
        ),
        osb_min_font=osb_min_font,
        osb_max_font=scale_font_size(
            config.typesetting.outside.max_font_size,
            processing_scale,
            minimum=osb_min_font,
            maximum=640,
        ),
        padding_pixels=scale_scalar(
            config.typesetting.bubbles.padding,
            processing_scale,
            minimum=1.0,
            maximum=80.0,
        ),
        osb_padding_pixels=scale_scalar(
            config.typesetting.outside.padding,
            processing_scale,
            minimum=1.0,
            maximum=80.0,
        ),
        osb_outline_ratio=config.typesetting.outside.outline_ratio,
    )


def _paste_original_crop(image: Image.Image, bubble: dict[str, Any]) -> Image.Image:
    bbox = bubble["bbox"]
    restored = image.copy()
    restored.paste(bubble["original_crop_pil"], (round(bbox[0]), round(bbox[1])))
    return restored


def _text_render_config(config: Settings, sizes: _RenderSizes, is_outside_text: bool) -> RenderingConfig:
    ts = config.typesetting
    style = ts.outside if is_outside_text else ts.bubbles
    # Hyphenating languages insert hyphens; Korean/Thai use
    # no-hyphen emergency breaks under the same user setting.
    should_hyphenate = ts.hyphenate_before_scaling and supports_long_word_breaking(
        config.typesetting.target_language
    )
    return RenderingConfig(
        min_font_size=sizes.osb_min_font if is_outside_text else sizes.main_min_font,
        max_font_size=sizes.osb_max_font if is_outside_text else sizes.main_max_font,
        line_spacing_mult=style.line_spacing,
        use_ligatures=style.ligatures,
        hyphenate_before_scaling=should_hyphenate,
        hyphenation_min_word_length=ts.hyphenation_min_word_length,
        hyphenation_language=config.typesetting.target_language,
        badness_exponent=ts.badness_exponent,
        padding_pixels=(sizes.osb_padding_pixels if is_outside_text else sizes.padding_pixels),
        outline_ratio=sizes.osb_outline_ratio if is_outside_text else 0.0,
        supersampling_factor=ts.supersampling,
        detach_trailing_punctuation=ts.detach_trailing_punctuation,
        vertical_line_spacing_mult=style.vertical_line_spacing,
        vertical_font_size_mult=style.vertical_font_size,
        synthetic_styles=ts.synthetic_styles,
        em_dash=ts.em_dash,
        keep_line_breaks=not is_outside_text,
        hyphenate_narrow=not is_outside_text
        and ts.hyphenate_narrow
        and supports_long_word_breaking(ts.target_language),
    )


# --- a region's style (mangatl.typeset.style) -------------------------------------------------------
def _style_of(bubble: dict[str, Any], config: Settings, kind: str) -> LetterStyle | None:
    return resolve(bubble.get("style"), config.typesetting.presets, kind)


def _source_ratio(bubble: dict[str, Any], page_glyphs: dict | None) -> float | None:
    """The bubble's source lettering size relative to the page's typical size (None: unmeasured;
    a lone "..." or "!!" is a few strokes, so only measurements from enough ink count)."""
    page = (page_glyphs or {}).get("page")
    est = _lookup_bubble_glyph(page_glyphs["own"], bubble.get("bbox", ())) if page_glyphs and page else None
    return est[0] / page if est and est[1] >= 3 else None


def _styled_sizes(sizes: _RenderSizes, style: LetterStyle | None, outside: bool) -> _RenderSizes:
    """The size range with the style's size (or scale of the page's size) as its top."""
    if style is None or not (style.size or style.scale):
        return sizes
    base = sizes.osb_max_font if outside else sizes.main_max_font
    top = max(1, round(style.size or base * (style.scale or 1.0)))
    if outside:
        return sizes._replace(osb_max_font=top, osb_min_font=min(sizes.osb_min_font, top))
    return sizes._replace(main_max_font=top, main_min_font=min(sizes.main_min_font, top))


def _styled_config(rc: RenderingConfig, style: LetterStyle | None) -> RenderingConfig:
    if style is None:
        return rc
    return dataclasses.replace(
        rc,
        line_spacing_mult=style.line_spacing or rc.line_spacing_mult,
        padding_pixels=rc.padding_pixels if style.padding is None else style.padding,
        outline_px=style.outline if style.outline is not None else rc.outline_px,
        outline_color_rgb=rgb(style.outline_color) or rc.outline_color_rgb,
        align=style.align or rc.align,
        hyphenate_before_scaling=rc.hyphenate_before_scaling and style.hyphenate is not False,
        hyphenate_narrow=rc.hyphenate_narrow if style.hyphenate is None else style.hyphenate,
    )


def _styled_font(style: LetterStyle | None, default_dir: str) -> str:
    return str(FONTS_DIR / style.font) if style is not None and style.font else default_dir


_OsbAttempt = tuple[float, bool, tuple[float, float] | None]


def _osb_area(bubble: dict[str, Any], style: LetterStyle | None) -> tuple:
    """Where text on the art goes: the style's box (the original lettering is still cleaned), else
    the region's box."""
    return tuple(style.box) if style is not None and style.box else tuple(bubble["bbox"])


def _osb_render_attempts(bubble: dict[str, Any], config: Settings, sizes: _RenderSizes) -> list[_OsbAttempt]:
    """(rotation, vertical stack, layout dimensions) to try for an outside text, in order; the
    dimensions of a rotated attempt are chosen when fitting (_rotated_frames)."""
    style = _style_of(bubble, config, "outside")
    if style is not None and style.rotation is not None:  # the letterer's angle
        return [(float(style.rotation), False, None)]
    verbose = config.verbose
    osb = config.typesetting.outside
    rotation_deg = 0.0
    if osb.follow_tilt:
        rotation_deg = compute_effective_tilt_angle(
            tilt_deg=float(bubble.get("tilt_deg", 0.0) or 0.0),
            tilt_conf=float(bubble.get("tilt_conf", 0.0) or 0.0),
            follow_tilt=osb.follow_tilt,
            confidence_threshold=osb.tilt_confidence,
            min_tilt_deg=osb.min_tilt,
            max_tilt_deg=osb.max_tilt,
        )
        if abs(rotation_deg) > 0.01:
            conf = float(bubble.get("tilt_conf", 0.0) or 0.0)
            log_message(
                f"OSB tilt applied: {rotation_deg:.1f} deg (conf: {conf:.2f}, axis: {bubble.get('tilt_axis', 'none')})",
                verbose=verbose,
            )
    # The detected tilt first, then upright. Letters are stacked only when the agent asks for it
    # (LetterStyle.layout): whether a word drawn in a column is stacked is a letterer's call
    attempts = [(rotation_deg, False, None)]
    if abs(rotation_deg) > 0.01:
        attempts.append((0.0, False, None))
    return attempts


def _frame_inside(w: float, h: float, deg: float, frame_h: float) -> tuple[float, float] | None:
    """The longest frame `frame_h` tall that fits in a w x h box when rotated by `deg`."""
    c, s = abs(math.cos(math.radians(deg))), abs(math.sin(math.radians(deg)))
    limits = [
        (w - frame_h * s) / c if c > 1e-6 else math.inf,
        (h - frame_h * c) / s if s > 1e-6 else math.inf,
    ]
    frame_w = min(limits)
    return (frame_w, frame_h) if frame_w >= 1 and frame_h >= 1 else None


def _largest_frame(w: float, h: float, deg: float) -> tuple[float, float]:
    """The largest-area rectangle, rotated by `deg`, inside a w x h box (its sides along the
    rotated axes)."""
    s, c = abs(math.sin(math.radians(deg))), abs(math.cos(math.radians(deg)))
    long_side, short_side = max(w, h), min(w, h)
    if short_side <= 2 * s * c * long_side or abs(s - c) < 1e-10:
        x = short_side / 2
        return (x / s, x / c) if w >= h else (x / c, x / s)
    cos_2a = c * c - s * s
    return (w * c - h * s) / cos_2a, (h * c - w * s) / cos_2a


ROTATED_FRAME_HEIGHTS = (0.25, 0.5, 1.0)  # shares of the largest frame's height, flattest first
# a rotated frame that breaks the text into one more line must letter it this much bigger
# (ch6 012: "GUH..." one line at 15 px over "GUH / ..." at 16)
EXTRA_LINE_GAIN = 1.1


def _rotated_frames(area: tuple, rotation: float, padding: float) -> list[tuple[float, float]]:
    """Layout areas for text rotated by `rotation` inside `area` (padded), flattest first: the
    largest rotated rectangle that fits and longer, flatter ones (a diagonal sound effect runs
    along the diagonal). Each fits inside the area, so the text never reaches past it."""
    w = max(1.0, area[2] - area[0] - 2 * padding)
    h = max(1.0, area[3] - area[1] - 2 * padding)
    largest = _largest_frame(w, h, rotation)
    frames = [f for k in ROTATED_FRAME_HEIGHTS if (f := _frame_inside(w, h, rotation, largest[1] * k))]
    return frames or [(w, h)]


def _render_osb_attempt(
    image: Image.Image,
    bubble: dict[str, Any],
    text: str,
    bubble_id: str,
    config: Settings,
    sizes: _RenderSizes,
    attempt: _OsbAttempt,
    layout_only: bool = False,
) -> Image.Image:
    """Render outside text with one attempt's settings; raises if it doesn't fit."""
    rotation_deg, vertical_stack, layout_dims = attempt
    style = _style_of(bubble, config, "outside")
    sizes = _styled_sizes(sizes, style, outside=True)
    text = styled_text(text, style, config.typesetting.em_dash)
    is_dark_text = bubble.get("is_dark_text", True)
    text_color_rgb = bubble.get("text_color_rgb", None)
    if style is not None and style.color:
        text_color_rgb = rgb(style.color)
    text_bg_rgb = None
    if bubble.get("needs_text_background"):
        if text_color_rgb:
            lum = 0.299 * text_color_rgb[0] + 0.587 * text_color_rgb[1] + 0.114 * text_color_rgb[2]
            text_bg_rgb = (255, 255, 255) if lum < 128 else (0, 0, 0)
        else:
            text_bg_rgb = (0, 0, 0) if is_dark_text else (255, 255, 255)

    area = _osb_area(bubble, style)
    render_config = _styled_config(_text_render_config(config, sizes, is_outside_text=True), style)
    render_config = _stacked_config(render_config, style, area)
    return render_text_skia(
        pil_image=image,
        text=text,
        bbox=area,
        font_dir=_styled_font(
            style, config.typesetting.outside.font_dir or config.typesetting.bubbles.font_dir
        ),
        # Outside text was inpainted, no mask needed
        cleaned_mask=None,
        bubble_color_bgr=(50, 50, 50) if is_dark_text else (255, 255, 255),
        config=render_config,
        verbose=config.verbose,
        bubble_id=bubble_id,
        rotation_deg=rotation_deg,
        vertical_stack=vertical_stack or _stacked(style),
        text_color_rgb=text_color_rgb,
        raise_on_safe_error=False,
        text_background_color=text_bg_rgb,
        fallback_padding_pixels=sizes.osb_padding_pixels,
        layout_dimensions=layout_dims,
        layout_only=layout_only,
        offset=style.offset if style is not None else None,
    )


def _stacked(style: LetterStyle | None) -> bool:
    return style is not None and style.layout == "stacked"


def _stacked_config(rc: RenderingConfig, style: LetterStyle | None, area) -> RenderingConfig:
    """A stacked layout is lettered as big as its area allows unless the style sets the size."""
    if _stacked(style) and not (style is not None and (style.size or style.scale)):
        return dataclasses.replace(rc, vertical_max_font_size=int(area[3] - area[1]))
    return rc


def _fitting_osb_attempts(
    image: Image.Image,
    bubble: dict[str, Any],
    text: str,
    bubble_id: str,
    config: Settings,
    sizes: _RenderSizes,
) -> list[_OsbAttempt]:
    """The OSB attempts from the first one whose layout fits, a rotated one in the frame its text
    comes out biggest in (an extra line has to earn EXTRA_LINE_GAIN; the flattest of equals);
    empty if none fits."""
    attempts = _osb_render_attempts(bubble, config, sizes)
    style = _style_of(bubble, config, "outside")
    area = _osb_area(bubble, style)
    padding = _styled_config(_text_render_config(config, sizes, is_outside_text=True), style).padding_pixels
    for k, (rotation, stacked, dims) in enumerate(attempts):
        frames = [dims]
        if abs(rotation) > 0.01 and not (stacked or _stacked(style)):
            frames = _rotated_frames(area, rotation, padding)
        best: tuple[float, tuple[float, float] | None] | None = None
        for frame in frames:
            try:
                out = _render_osb_attempt(
                    image, bubble, text, bubble_id, config, sizes, (rotation, stacked, frame), True
                )
            except Exception as e:
                log_message(
                    f"OSB layout failed at {rotation:.1f} deg (vertical_stack={stacked}, frame {frame}): {e}",
                    verbose=config.verbose,
                )
                continue
            lines = int(out.info.get("lines") or 1)
            size = float(out.info.get("font_size") or 0) / EXTRA_LINE_GAIN ** (lines - 1)
            if best is None or size > best[0]:
                best = (size, frame)
        if best is not None:
            return [(rotation, stacked, best[1]), *attempts[k + 1 :]]
    return []


def _render_outside_text(
    image: Image.Image,
    bubble: dict[str, Any],
    text: str,
    bubble_id: str,
    config: Settings,
    sizes: _RenderSizes,
    attempts: list[_OsbAttempt],
) -> Image.Image | None:
    """Render one outside text translation, or None if it could not be placed."""
    verbose = config.verbose
    bbox = bubble["bbox"]
    log_message(f"Rendering outside text {bbox}: '{text[:30]}...'", verbose=verbose)
    style = _style_of(bubble, config, "outside")
    bubble["mt_max_font"] = _styled_sizes(sizes, style, True).osb_max_font
    for attempt in attempts:
        try:
            rendered = _render_osb_attempt(image, bubble, text, bubble_id, config, sizes, attempt)
            bubble["mt_outcome"], bubble["mt_font_size"] = "fit", rendered.info.get("font_size")
            bubble["mt_layout"] = rendered.info.get("layout")
            if _stacked(style):  # a stack is lettered as big as its area allows
                bubble["mt_max_font"] = max(bubble["mt_max_font"], bubble["mt_font_size"] or 0)
            return rendered
        except Exception as e:
            log_message(
                f"OSB render failed at {attempt[0]:.1f} deg (vertical_stack={attempt[1]}): {e}",
                verbose=verbose,
            )

    # Last resort: restore the original OSB patch if available
    if "original_crop_pil" in bubble:
        log_message(
            f"Restoring original OSB patch for {bbox}",
            verbose=verbose,
            always_print=True,
        )
        bubble["mt_outcome"] = "kept_original_no_fit"
        return _paste_original_crop(image, bubble)
    bubble["mt_outcome"] = "failed"
    return None


EMPHASIS_MIN_RATIO = 1.4  # source lettering this much above the page's typical size is emphasis
GROW_UNDERFILLED = 0.2  # text at its size cap covering less of the bubble than this grows...
GROW_TARGET_FILL = 0.3  # ...towards covering this much...
GROW_MAX = 1.5  # ...by at most this much (typesetting.grow_short_text)
# Only short text grows ("NO!", "Ho...", "Am I wrong?"): a sentence keeps the page's dialogue
# size, so ordinary dialogue stays one size across the page
GROW_MAX_LETTERS = 12


def _grow_short_text(
    image: Image.Image,
    bubble: dict[str, Any],
    text: str,
    bubble_id: str,
    render_info: dict[str, Any] | None,
    page_cv: np.ndarray,
    config: Settings,
    sizes: _RenderSizes,
    processing_scale: float,
    outlined: bool,
    style: LetterStyle | None,
) -> Image.Image | None:
    """Short text that fitted at its size cap and covers little of a big bubble ("NO!" in a
    balloon) is lettered bigger, as a letterer would; the fit search then breaks it into
    stacked lines where the bubble is narrow. None: it stays as it was."""
    fill = (bubble.get("mt_layout") or {}).get("fill")
    size, cap = bubble.get("mt_font_size"), sizes.main_max_font
    if not fill or not size or size < cap or fill >= GROW_UNDERFILLED:
        return None
    if sum(ch.isalnum() for ch in text) > GROW_MAX_LETTERS:
        return None
    bigger = round(cap * min(GROW_MAX, (GROW_TARGET_FILL / fill) ** 0.5))
    if bigger <= cap:
        return None
    before = (bubble["mt_font_size"], bubble["mt_layout"], dict(render_info) if render_info else None)
    grown = _render_bubble_once(
        image,
        bubble,
        text,
        bubble_id,
        render_info,
        page_cv,
        config,
        sizes._replace(main_max_font=bigger),
        processing_scale,
        outlined,
        style,
        hyphenate_narrow=False,  # bigger than the page's dialogue is no reason to break a word
    )
    if grown is not None and (bubble["mt_font_size"] or 0) < size:
        grown = None  # it only fits its cap with a word broken
    if grown is None:
        bubble["mt_font_size"], bubble["mt_layout"] = before[0], before[1]
        if render_info is not None and before[2] is not None:
            render_info.clear()
            render_info.update(before[2])
        return None
    log_message(f"Bubble {bubble_id}: short text grown, max font {cap} -> {bigger}", verbose=config.verbose)
    bubble["mt_max_font"] = bigger
    if bubble["mt_layout"]:  # its line breaks cost it nothing: it is above the dialogue's size
        bubble["mt_layout"].pop("auto_font", None)
    return grown


EMPHASIS_MAX_SCALE = 3.0  # at most this much bigger than the page's dialogue size


def _emphasis_sizes(
    bubble: dict[str, Any],
    bubble_id: str,
    sizes: _RenderSizes,
    page_glyphs: dict | None,
    config: Settings,
) -> _RenderSizes:
    """Every bubble is capped at one page-wide size taken from the typical source glyph, so a
    shout lettered three times bigger would get the same small English as a whisper, lost in
    its big bubble. Professional letterers follow the source: bubbles with clearly bigger
    lettering (page_glyphs, measured by resolve_main_max_font) grow by the same ratio."""
    ratio = _source_ratio(bubble, page_glyphs)
    if ratio is not None and ratio >= EMPHASIS_MIN_RATIO:
        # a letterer exaggerates a little: shouts read bigger than their glyph ratio
        scale = min(ratio**1.5, EMPHASIS_MAX_SCALE)
        bigger = round(sizes.main_max_font * scale)
        log_message(
            f"Bubble {bubble_id}: source lettering {ratio:.1f}x the page's, "
            f"max font {sizes.main_max_font} -> {bigger}",
            verbose=config.verbose,
        )
        sizes = sizes._replace(main_max_font=bigger)
    return sizes


def _lookup_bubble_glyph(own: dict, bbox) -> tuple | None:
    key = tuple(int(v) for v in bbox)
    if key in own:
        return own[key]
    best, best_d = None, 1e9
    for k, v in own.items():
        d = sum(abs(a - b) for a, b in zip(k, key))
        if d < best_d:
            best, best_d = v, d
    return best if best_d <= 8 else None


def _render_bubble(
    image: Image.Image,
    bubble: dict[str, Any],
    text: str,
    bubble_id: str,
    render_info: dict[str, Any] | None,
    page_cv: np.ndarray,
    config: Settings,
    sizes: _RenderSizes,
    processing_scale: float,
    page_glyphs: dict | None = None,
) -> Image.Image | None:
    """Render one speech bubble translation, sized to its own lettering (_emphasis_sizes).

    A translation that does not fit at the minimum font size (tall, narrow bubbles, often after
    an OCR misread) is retried at half the minimum size; if it still does not fit, the original
    lettering goes back instead of leaving the bubble blank. Colored / see-through bubbles
    (outline-only bubbles over the art, common in doujin CG) are inpainted, not filled, so
    their text gets an outline like text on the art.
    """
    style = _style_of(bubble, config, "bubble")
    sized = style is not None and bool(style.size or style.scale)
    if sized:
        sizes = _styled_sizes(sizes, style, outside=False)
    else:
        sizes = _emphasis_sizes(bubble, bubble_id, sizes, page_glyphs, config)
    text = styled_text(text, style, config.typesetting.em_dash)
    bubble["mt_max_font"] = sizes.main_max_font
    outlined = bool(render_info and render_info.get("is_colored"))
    rendered = _render_bubble_once(
        image, bubble, text, bubble_id, render_info, page_cv, config, sizes, processing_scale, outlined, style
    )
    if rendered is not None:
        bubble["mt_outcome"] = "fit"
        if _stacked(style):  # a stack is lettered as big as its area allows
            bubble["mt_max_font"] = max(bubble["mt_max_font"], bubble.get("mt_font_size") or 0)
        if config.typesetting.grow_short_text and not sized and not _stacked(style):
            grown = _grow_short_text(
                image,
                bubble,
                text,
                bubble_id,
                render_info,
                page_cv,
                config,
                sizes,
                processing_scale,
                outlined,
                style,
            )
            return grown or rendered
        return rendered
    smaller = sizes._replace(main_min_font=max(4, sizes.main_min_font // 2))
    rendered = _render_bubble_once(
        image,
        bubble,
        text,
        bubble_id,
        render_info,
        page_cv,
        config,
        smaller,
        processing_scale,
        outlined,
        style,
    )
    if rendered is not None:
        log_message(f"Bubble {bubble_id}: fitted below the minimum font size", always_print=True)
        bubble["mt_outcome"] = "below_min_font"
        return rendered
    if "original_crop_pil" in bubble:
        log_message(
            f"Bubble {bubble_id}: translation does not fit, kept the original lettering ('{text[:30]}')",
            always_print=True,
        )
        bubble["mt_outcome"] = "kept_original_no_fit"
        return _paste_original_crop(image, bubble)
    bubble["mt_outcome"] = "failed"
    return None


def _render_bubble_once(
    image: Image.Image,
    bubble: dict[str, Any],
    text: str,
    bubble_id: str,
    render_info: dict[str, Any] | None,
    page_cv: np.ndarray,
    config: Settings,
    sizes: _RenderSizes,
    processing_scale: float,
    outlined: bool = False,
    style: LetterStyle | None = None,
    hyphenate_narrow: bool = True,
) -> Image.Image | None:
    """Render one speech bubble translation, or None if it could not be placed.

    When the cleaning mask leaves no safe area, the mask is rebuilt with Otsu and the
    render retried, then a padded bbox render is the final fallback.
    """
    verbose = config.verbose
    bbox = bubble["bbox"]
    log_message(f"Rendering bubble {bbox}: '{text[:30]}...'", verbose=verbose)

    bubble_color_bgr = (255, 255, 255)
    cleaned_mask = None
    base_mask = None
    is_seg_mask = False
    text_color_rgb = None
    if render_info:
        bubble_color_bgr = render_info["color"]
        cleaned_mask = render_info.get("mask")
        base_mask = render_info.get("base_mask")
        is_seg_mask = render_info.get("is_seg", False)
        text_color_bgr = render_info.get("text_color_bgr")
        if text_color_bgr:
            text_color_rgb = (text_color_bgr[2], text_color_bgr[1], text_color_bgr[0])

    render_config = _text_render_config(config, sizes, is_outside_text=False)
    if outlined:
        render_config = dataclasses.replace(render_config, outline_ratio=sizes.osb_outline_ratio)
    render_config = _styled_config(render_config, style)
    box = style.box if style is not None and style.box else None  # the text area, instead of the bubble
    render_config = _stacked_config(render_config, style, box or bbox)
    if not hyphenate_narrow:
        render_config = dataclasses.replace(render_config, hyphenate_narrow=False)
    if style is not None and style.color:
        text_color_rgb = rgb(style.color)

    def render(mask, color, raise_on_safe_error: bool) -> Image.Image:
        out = render_text_skia(
            pil_image=image,
            text=text,
            bbox=box or bbox,
            font_dir=_styled_font(style, config.typesetting.bubbles.font_dir),
            cleaned_mask=None if box else mask,
            bubble_color_bgr=color,
            config=render_config,
            verbose=verbose,
            bubble_id=bubble_id,
            rotation_deg=style.rotation or 0.0 if style is not None else 0.0,
            vertical_stack=_stacked(style),
            text_color_rgb=text_color_rgb,
            raise_on_safe_error=raise_on_safe_error and not box,
            fallback_padding_pixels=render_config.padding_pixels if box else None,
            offset=style.offset if style is not None else None,
            bubble_mask=_outline_mask(mask, base_mask, bbox, image.size),
        )
        # set by this call (a pasted crop's info isn't)
        bubble["mt_font_size"], bubble["mt_layout"] = out.info.get("font_size"), out.info.get("layout")
        return out

    try:
        return render(cleaned_mask, bubble_color_bgr, raise_on_safe_error=True)
    except ImageProcessingError as e:
        safe_area_failed = "Safe area calculation failed" in str(e)
        retry_result = None
        if safe_area_failed and base_mask is not None:
            log_message(
                f"Safe area failed for bubble {bbox}, retrying mask with Otsu",
                verbose=verbose,
                always_print=True,
            )
            retry_result = retry_cleaning_with_otsu(
                page_cv,
                {
                    "base_mask": base_mask,
                    "bbox": bbox,
                    "is_seg": is_seg_mask,
                    "is_colored": (render_info.get("is_colored", False) if render_info else False),
                    "text_bbox": render_info.get("text_bbox") if render_info else None,
                    "text_color_bgr": (render_info.get("text_color_bgr") if render_info else None),
                },
                config.cleaning.threshold,
                config.cleaning.roi_shrink_px,
                processing_scale,
                verbose=verbose,
                classify_colored=inpaints_colored_bubbles(config),
            )

        if retry_result and retry_result.get("mask") is not None:
            cleaned_mask = retry_result["mask"]
            bubble_color_bgr = retry_result.get("color", bubble_color_bgr)
            base_mask = retry_result.get("base_mask", base_mask)
            if render_info is not None:
                render_info.update(
                    {
                        "mask": cleaned_mask,
                        "color": bubble_color_bgr,
                        "base_mask": base_mask,
                        "is_colored": retry_result.get("is_colored", render_info.get("is_colored", False)),
                        "text_bbox": retry_result.get("text_bbox", render_info.get("text_bbox")),
                    }
                )
            try:
                return render(cleaned_mask, bubble_color_bgr, raise_on_safe_error=False)
            except (RenderingError, FontError, ImageProcessingError) as e2:
                log_message(f"Text rendering failed after Otsu retry: {e2}", verbose=verbose)

        log_message(
            f"Safe area calculation failed for {bbox}, using padded bbox fallback"
            if safe_area_failed
            else f"Rendering retry fallback for {bbox}, using padded bbox method",
            verbose=verbose,
        )
        try:
            return render(cleaned_mask, bubble_color_bgr, raise_on_safe_error=False)
        except (RenderingError, FontError) as e2:
            log_message(f"Text rendering failed: {e2}", verbose=verbose)
            return None
    except (RenderingError, FontError) as e:
        log_message(f"Text rendering failed: {e}", verbose=verbose)
        return None


USABLE_MASK = 0.35  # a mask covering less of its bubble's box than this doesn't show its outline


def _outline_mask(
    mask: np.ndarray | None, base_mask: np.ndarray | None, bbox, page_size: tuple[int, int]
) -> np.ndarray | None:
    """The bubble inside its drawn outline (0/255), what its text is checked against: what was
    detected (base_mask) and cleaned. None when the masks don't show it."""
    w, h = page_size
    found = [m for m in (mask, base_mask) if m is not None and m.shape[:2] == (h, w)]
    if not found:
        return None
    outline = np.where(np.any([m > 0 for m in found], axis=0), np.uint8(255), np.uint8(0))
    x1, y1, x2, y2 = (int(v) for v in bbox)
    if np.count_nonzero(outline) < USABLE_MASK * (x2 - x1) * (y2 - y1):
        return None
    return outline


def _render_action(bubble: dict[str, Any], text: str) -> str:
    """How to handle one region's translation:
    - "ocr_failed": nothing to draw and the text couldn't be read: its lettering goes back;
    - "invalid": nothing to draw (the region stays cleaned);
    - "keep_original": outside text left as drawn: its translation repeats the source; and sound
      effects that get a label beside the artist's lettering (typeset.sfx_labels). A read that
      looks like junk ("h" for わ) is no reason: the translation is the agent's, and art the
      detector took for lettering is dismissed;
    - "render"."""
    ocr_text = (bubble.get("ocr_text") or "").strip()
    trimmed = (text or "").strip()
    if not trimmed:
        return "ocr_failed" if ocr_text.upper() == "[OCR FAILED]" else "invalid"
    if bubble.get("is_outside_text") and "original_crop_pil" in bubble and ocr_text == trimmed:
        return "keep_original"
    if bubble.get("_sfx_label"):  # label mode only
        return "keep_original"
    return "render"


def _paint_osb_fills(
    image: Image.Image,
    sorted_bubble_data: list[dict[str, Any]],
    translated_texts: list[str],
    config: Settings,
    sizes: _RenderSizes,
) -> tuple[Image.Image, dict[int, list[_OsbAttempt]]]:
    """Paint each outside text's pending fill at the angle its translation fits at.

    All fills go down before any text, since a tilted fill can reach past its box.
    Returns the page and, per rendered outside text index, the attempts to draw it with.
    """
    attempts_by_index = {}
    for i, (bubble, text) in enumerate(zip(sorted_bubble_data, translated_texts, strict=True)):
        if not bubble.get("is_outside_text", False):
            continue
        if bubble.get("dismissed"):  # its art goes back as it was: nothing to fill
            bubble.pop("pending_fill", None)
            continue
        action = _render_action(bubble, text)
        attempts = []
        if action == "render":
            attempts = _fitting_osb_attempts(image, bubble, text.upper(), str(i + 1), config, sizes)
            attempts_by_index[i] = attempts
            if attempts:
                image = paint_pending_osb_fill(image, bubble, attempts[0][0])
                continue
        if action != "invalid" and "original_crop_pil" in bubble:
            bubble.pop("pending_fill", None)  # the original patch goes back
        else:
            image = paint_pending_osb_fill(image, bubble)
    return image, attempts_by_index


def render_translations(
    image: Image.Image,
    sorted_bubble_data: list[dict[str, Any]],
    translated_texts: list[str],
    processed_bubbles_info: list[dict[str, Any]],
    page_cv: np.ndarray,
    config: Settings,
    sizes: _RenderSizes,
    processing_scale: float,
    empty_bubbles: list,
    cancellation_manager: Optional["CancellationManager"],
    page_glyphs: dict | None = None,
) -> Image.Image:
    """Render the page's translations (_render_page_texts); with --sfx label, sound effects keep
    their lettering and get an English label beside it (typeset.sfx_labels)."""
    labels = (
        sfx_labels.mark_labels(sorted_bubble_data, translated_texts)
        if config.typesetting.sfx == "label"
        else []
    )
    image = _render_page_texts(
        image,
        sorted_bubble_data,
        translated_texts,
        processed_bubbles_info,
        page_cv,
        config,
        sizes,
        processing_scale,
        empty_bubbles,
        cancellation_manager,
        page_glyphs,
    )
    return sfx_labels.draw_labels(image, labels, sorted_bubble_data, config, sizes)


def _render_page_texts(
    image: Image.Image,
    sorted_bubble_data: list[dict[str, Any]],
    translated_texts: list[str],
    processed_bubbles_info: list[dict[str, Any]],
    page_cv: np.ndarray,
    config: Settings,
    sizes: _RenderSizes,
    processing_scale: float,
    empty_bubbles: list,
    cancellation_manager: Optional["CancellationManager"],
    page_glyphs: dict | None = None,
) -> Image.Image:
    """Render each translation onto the cleaned page, recording bubbles left empty."""
    verbose = config.verbose
    render_info_by_bbox = {
        tuple(info["bbox"]): {
            "color": info["color"],
            "mask": info.get("mask"),
            "base_mask": info.get("base_mask"),
            "is_seg": info.get("is_seg", False),
            "is_colored": info.get("is_colored", False),
            "text_bbox": info.get("text_bbox"),
            "text_color_bgr": info.get("text_color_bgr"),
        }
        for info in processed_bubbles_info
        if "bbox" in info and "color" in info and "mask" in info
    }
    log_message("Rendering translations...", verbose=verbose)
    if len(translated_texts) != len(sorted_bubble_data):
        log_message(
            f"Warning: Bubble/translation count mismatch ({len(sorted_bubble_data)}/{len(translated_texts)})",
            always_print=True,
        )
        # blocks erased on purpose (mt_skip: other-language text) are not "left empty"
        empty_bubbles.extend(b["bbox"] for b in sorted_bubble_data if not b.get("mt_skip"))
        return paint_pending_osb_fills(image, sorted_bubble_data)

    image, osb_attempts = _paint_osb_fills(image, sorted_bubble_data, translated_texts, config, sizes)
    for i, (bubble, text) in enumerate(zip(sorted_bubble_data, translated_texts, strict=True)):
        raise_if_manager_cancelled(cancellation_manager)
        bubble["translation"] = text
        bbox = bubble["bbox"]
        is_outside_text = bubble.get("is_outside_text", False)
        entry_type = "outside text" if is_outside_text else "bubble"
        if bubble.get("dismissed"):  # not text after all: the art as it was
            if "original_crop_pil" in bubble:
                image = _paste_original_crop(image, bubble)
            bubble["mt_outcome"] = "dismissed"
            continue
        action = _render_action(bubble, text)

        if action == "ocr_failed":
            if "original_crop_pil" in bubble:
                log_message(
                    f"Restoring original {entry_type} patch due to OCR failure for {bbox}",
                    verbose=verbose,
                    always_print=True,
                )
                image = _paste_original_crop(image, bubble)
                bubble["mt_outcome"] = "kept_original"
            else:
                log_message(
                    f"Skipping {entry_type} {bbox} - OCR failed and no original crop available",
                    verbose=verbose,
                )
                bubble["mt_outcome"] = "empty"
                if not bubble.get("mt_skip"):
                    empty_bubbles.append(bbox)
            continue

        if action == "invalid":
            log_message(f"Skipping {entry_type} {bbox} - invalid translation", verbose=verbose)
            bubble["mt_outcome"] = "empty"
            if not bubble.get("mt_skip"):  # erased on purpose (other-language block)
                empty_bubbles.append(bbox)
            continue

        if action == "keep_original":
            log_message(
                f"Restoring original OSB patch because OCR matches translation for {bbox}",
                verbose=verbose,
                always_print=True,
            )
            image = _paste_original_crop(image, bubble)
            bubble["mt_outcome"] = "kept_original"
            continue

        if is_outside_text:
            text = text.upper()
            bubble["translation"] = text
            rendered = _render_outside_text(image, bubble, text, str(i + 1), config, sizes, osb_attempts[i])
        else:
            rendered = _render_bubble(
                image,
                bubble,
                text,
                str(i + 1),
                render_info_by_bbox.get(tuple(bbox)),
                page_cv,
                config,
                sizes,
                processing_scale,
                page_glyphs,
            )

        if rendered is None:
            log_message(f"Failed to render bubble {bbox}", verbose=verbose)
            if not bubble.get("mt_skip"):
                empty_bubbles.append(bbox)
        else:
            image = rendered
    return image
