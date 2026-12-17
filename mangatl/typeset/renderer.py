import math
from dataclasses import dataclass

import numpy as np
import skia
from PIL import Image

from mangatl.common.exceptions import FontError, ImageProcessingError, RenderingError
from mangatl.common.image_utils import calculate_centroid_expansion_box, padded_safe_area_mask
from mangatl.common.log import log_message
from mangatl.typeset import symbols
from mangatl.typeset.drawing import (
    draw_layout,
    load_font_resources,
    pil_to_skia_surface,
    resolve_outline_width,
    skia_surface_to_pil,
)
from mangatl.typeset.fonts import find_font_variants, get_font_features, sanitize_text_for_font
from mangatl.typeset.layout import _styled_line_ink_path, find_optimal_layout
from mangatl.typeset.text import parse_styled_segments


@dataclass
class RenderingConfig:
    """Parameters of one text render (built from Settings by pipeline._text_render_config)."""

    font_dir: str = "./fonts"
    max_font_size: int = 32
    min_font_size: int = 8
    auto_font_size: bool = True
    line_spacing_mult: float = 1.0
    use_ligatures: bool = False
    hyphenate_before_scaling: bool = True
    hyphenation_min_word_length: int = 8
    # Set per render from the output language; not a user setting.
    hyphenation_language: str = ""
    badness_exponent: float = 3.0
    padding_pixels: float = 4.0
    outline_ratio: float = 0.0
    supersampling_factor: int = 4
    detach_trailing_punctuation: bool = True
    vertical_line_spacing_mult: float = 1.0
    vertical_font_size_mult: float = 1.0
    vertical_max_font_size: int | None = None  # a stacked layout's own size cap (None: max_font_size)
    # lettering beyond the automatic fit (a region's style, mangatl.typeset.style)
    align: str = "center"  # lines within the block: center, left, right
    outline_px: float | None = None  # outline width; None: outline_ratio of the font size
    outline_color_rgb: tuple[int, int, int] | None = None  # None: black or white by contrast
    synthetic_styles: bool = False  # bold / italic drawn from the regular font when missing
    em_dash: bool = False  # draw em dashes (else they become hyphens, which wrap better)
    keep_line_breaks: bool = False  # explicit lines as written (bubbles), else wrapped further
    hyphenate_narrow: bool = False  # break a word too wide for its bubble when the text comes out small


GRAYSCALE_MIDPOINT = 128  # Threshold for determining text color
FALLBACK_PADDING_RATIO = 0.08  # 8% padding ratio when safe area calculation fails
OSB_TILT_SUPERSAMPLE_MARGIN = 8


class _ScaledMetrics:
    """Font metrics scaled by the supersampling factor."""

    def __init__(self, original, scale_factor):
        self.fAscent = original.fAscent * scale_factor
        self.fDescent = original.fDescent * scale_factor
        if hasattr(original, "fLeading"):
            self.fLeading = original.fLeading * scale_factor
        if hasattr(original, "fXMin"):
            self.fXMin = original.fXMin * scale_factor
        if hasattr(original, "fXMax"):
            self.fXMax = original.fXMax * scale_factor
        if hasattr(original, "fYMin"):
            self.fYMin = original.fYMin * scale_factor
        if hasattr(original, "fYMax"):
            self.fYMax = original.fYMax * scale_factor


def _scale_layout_data(layout_data: dict, factor: float) -> dict:
    """Copy of `layout_data` with every size and position scaled by `factor`."""
    scaled_layout_data = layout_data.copy()
    scaled_layout_data["lines"] = [line_data.copy() for line_data in layout_data["lines"]]
    scaled_layout_data["font_size"] = layout_data["font_size"] * factor
    scaled_layout_data["line_height"] = layout_data["line_height"] * factor
    scaled_layout_data["max_line_width"] = layout_data["max_line_width"] * factor
    if layout_data.get("block_height") is not None:
        scaled_layout_data["block_height"] = layout_data["block_height"] * factor

    for line_data in scaled_layout_data["lines"]:
        for key in (
            "width",
            "height",
            "advance_height",
            "baseline_offset_y",
            "left",
            "right",
            "top",
            "bottom",
            "origin_y",
        ):
            if key in line_data:
                line_data[key] = line_data[key] * factor

    scaled_layout_data["metrics"] = _ScaledMetrics(layout_data["metrics"], factor)
    return scaled_layout_data


def _load_style_variants(
    clean_text: str,
    font_variants: dict,
    regular_typeface,
    regular_hb_face,
    verbose: bool,
) -> tuple[dict, dict]:
    """Load the italic/bold variants the text's style markers use (regular as fallback)."""
    required_styles = {"regular"} | {style for _, style in parse_styled_segments(clean_text)}
    log_message(f"Required styles: {sorted(required_styles)}", verbose=verbose)

    loaded_typefaces = {"regular": regular_typeface}
    loaded_hb_faces = {"regular": regular_hb_face}

    for style in ["italic", "bold", "bold_italic"]:
        if style in required_styles:
            font_path = font_variants.get(style)
            if font_path:
                log_message(f"Loading {style}: {font_path.name}", verbose=verbose)
                _, typeface, hb_face = load_font_resources(str(font_path), style=style)
                if typeface and hb_face:
                    loaded_typefaces[style] = typeface
                    loaded_hb_faces[style] = hb_face
                else:
                    log_message(
                        f"Failed to load {style} variant, using regular",
                        verbose=verbose,
                    )
            else:
                log_message(
                    f"Style '{style}' not found, using regular",
                    verbose=verbose,
                )
    if symbols.active():  # hearts, notes, stars (typeset.symbols)
        loaded_typefaces["symbol"], loaded_hb_faces["symbol"] = symbols.symbol_resources()
    return loaded_typefaces, loaded_hb_faces


def _resolve_text_color(
    text_color_rgb: tuple[int, int, int] | None,
    bubble_color_bgr: tuple[int, int, int] | None,
):
    """Explicit text color, else black or white by contrast with the bubble background."""
    if text_color_rgb is not None:
        return skia.Color(text_color_rgb[0], text_color_rgb[1], text_color_rgb[2])
    if bubble_color_bgr is None:
        return skia.ColorBLACK
    try:
        # bubble_color_bgr may be a grayscale proxy; treat as BGR
        bg_brightness = (bubble_color_bgr[0] + bubble_color_bgr[1] + bubble_color_bgr[2]) / 3.0
        return skia.ColorWHITE if bg_brightness < GRAYSCALE_MIDPOINT else skia.ColorBLACK
    except Exception:
        return skia.ColorBLACK


def _draw_text(
    surface,
    layout_data: dict,
    center: tuple[float, float],
    rotation_deg: float,
    fonts: tuple,
    text_color,
    outline_width: float,
    verbose: bool,
    text_background_color,
) -> None:
    """Draw the layout centered on `center`, rotated about it when tilted.

    `fonts` is (typefaces, hb_faces, regular_typeface, regular_hb_face, features).
    Rotation and translation are delegated to drawing_engine so Skia state stays
    consistent."""
    rotated = bool(rotation_deg and abs(rotation_deg) > 0.01)
    center_x, center_y = center
    success = draw_layout(
        surface,
        layout_data,
        0.0 if rotated else center_x,
        0.0 if rotated else center_y,
        *fonts,
        text_color,
        outline_width,
        verbose,
        pre_translate_x=float(center_x) if rotated else 0.0,
        pre_translate_y=float(center_y) if rotated else 0.0,
        pre_rotate_deg=float(rotation_deg) if rotated else 0.0,
        text_background_color=text_background_color,
    )
    if not success:
        log_message("Drawing failed", always_print=True)
        raise RenderingError("Text drawing failed")


def _render_supersampled(
    pil_image: Image.Image,
    bbox: tuple[int, int, int, int],
    layout_data: dict,
    center: tuple[float, float],
    rotation_deg: float,
    factor: int,
    fonts: tuple,
    text_color,
    outline_width: float,
    verbose: bool,
    text_background_color,
    margin: int = 0,
) -> Image.Image:
    """Draw at `factor`x on an upscaled crop of the bbox (grown by `margin`), then downscale and
    paste back."""
    x1, y1, x2, y2 = bbox
    # Crop the bbox region (plus room for tilted or moved text), within image bounds
    img_width, img_height = pil_image.size
    tilt_margin = margin
    if rotation_deg and abs(rotation_deg) > 0.01:
        tilt_margin += (
            math.ceil(max(x2 - x1, y2 - y1) * math.sin(math.radians(abs(rotation_deg))) / 2)
            + OSB_TILT_SUPERSAMPLE_MARGIN
        )
    crop_x1 = max(0, x1 - tilt_margin)
    crop_y1 = max(0, y1 - tilt_margin)
    crop_x2 = min(img_width, x2 + tilt_margin)
    crop_y2 = min(img_height, y2 + tilt_margin)

    cropped_region = pil_image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    crop_width = crop_x2 - crop_x1
    crop_height = crop_y2 - crop_y1

    upscaled_region = cropped_region.resize(
        (int(crop_width * factor), int(crop_height * factor)), Image.Resampling.LANCZOS
    )

    # Scale coordinates relative to the crop origin
    scaled_center = (
        (center[0] - crop_x1) * factor,
        (center[1] - crop_y1) * factor,
    )
    scaled_layout_data = _scale_layout_data(layout_data, factor)

    try:
        scaled_surface = pil_to_skia_surface(upscaled_region)
    except RenderingError as e:
        raise RenderingError(f"Scaled surface preparation failed: {e}") from e

    _draw_text(
        scaled_surface,
        scaled_layout_data,
        scaled_center,
        rotation_deg,
        fonts,
        text_color,
        outline_width * factor,
        verbose,
        text_background_color,
    )

    try:
        scaled_pil_result = skia_surface_to_pil(scaled_surface)
    except RenderingError as e:
        raise RenderingError(f"Scaled conversion failed: {e}") from e

    downscaled_result = scaled_pil_result.resize((crop_width, crop_height), Image.Resampling.LANCZOS)
    final_pil_image = pil_image.copy()
    final_pil_image.paste(downscaled_result, (crop_x1, crop_y1))
    return final_pil_image


def _text_area(
    bbox: tuple[int, int, int, int],
    cleaned_mask: np.ndarray | None,
    config: RenderingConfig,
    raise_on_safe_error: bool,
    layout_dimensions: tuple[float, float] | None,
    fallback_padding_pixels: float | None,
    verbose: bool,
):
    """Where text may go: the mask's centered safe box, else a padded bbox.

    Returns (layout box top-left or None, max width, max height, center x, center y,
    padded safe-area mask or None).
    """
    x1, y1, x2, y2 = bbox
    bubble_width = x2 - x1
    bubble_height = y2 - y1
    layout_box_top_left = None
    safe_area_mask = None
    safe_area_result = None
    safe_area_fallback_logged = False
    if cleaned_mask is not None:
        try:
            safe_area_result = calculate_centroid_expansion_box(
                cleaned_mask, padding_pixels=config.padding_pixels, verbose=verbose
            )
        except ImageProcessingError:
            # Safe area calculation failed, will use fallback below
            safe_area_result = None
            if raise_on_safe_error:
                raise
            log_message(
                "Safe area calculation failed, falling back to padded bbox method",
                verbose=verbose,
            )
            safe_area_fallback_logged = True

    if safe_area_result is not None:
        guaranteed_box, _ = safe_area_result
        box_x, box_y, box_w, box_h = guaranteed_box
        layout_box_top_left = (box_x, box_y)
        # The box only clears the outline along the centroid's row and column, so
        # layout checks each line against the full padded area to catch inward spikes
        safe_area_mask = padded_safe_area_mask(cleaned_mask, config.padding_pixels)
        max_render_width = float(box_w)
        max_render_height = float(box_h)
        target_center_x = box_x + box_w / 2.0
        target_center_y = box_y + box_h / 2.0
        log_message("Using centroid-based safe area calculation", verbose=verbose)
    else:
        # Fallback to padded bbox
        if not safe_area_fallback_logged:
            log_message(
                "Safe area calculation failed, falling back to padded bbox method",
                verbose=verbose,
            )
        if layout_dimensions is not None:
            max_render_width, max_render_height = layout_dimensions
        elif fallback_padding_pixels is not None:
            max_render_width = bubble_width - 2 * fallback_padding_pixels
            max_render_height = bubble_height - 2 * fallback_padding_pixels
        else:
            max_render_width = bubble_width * (1 - 2 * FALLBACK_PADDING_RATIO)
            max_render_height = bubble_height * (1 - 2 * FALLBACK_PADDING_RATIO)

        if max_render_width <= 0 or max_render_height <= 0:
            max_render_width = max(1.0, float(bubble_width))
            max_render_height = max(1.0, float(bubble_height))

        target_center_x = x1 + bubble_width / 2.0
        target_center_y = y1 + bubble_height / 2.0
    return (
        layout_box_top_left,
        max_render_width,
        max_render_height,
        target_center_x,
        target_center_y,
        safe_area_mask,
    )


def render_text_skia(
    pil_image: Image.Image,
    text: str,
    bbox: tuple[int, int, int, int],
    font_dir: str,
    cleaned_mask: np.ndarray | None = None,
    bubble_color_bgr: tuple[int, int, int] | None = (255, 255, 255),
    config: RenderingConfig | None = None,
    raise_on_safe_error: bool = False,
    verbose: bool = False,
    bubble_id: str | None = None,
    rotation_deg: float = 0.0,
    vertical_stack: bool = False,
    text_color_rgb: tuple[int, int, int] | None = None,
    text_background_color: tuple[int, int, int] | None = None,
    layout_only: bool = False,
    fallback_padding_pixels: float | None = None,
    layout_dimensions: tuple[float, float] | None = None,
    offset: tuple[float, float] | None = None,
    bubble_mask: np.ndarray | None = None,
) -> Image.Image:
    """
    Fits and renders text within a bounding box using Skia and HarfBuzz.

    This is the high-level orchestrator that coordinates:
    1. Font loading (font_manager)
    2. Safe area calculation (image_utils)
    3. Layout optimization (layout_engine)
    4. Text rendering (drawing_engine)

    Uses the 5-step Distance Transform Insetting Method for safe area calculation:
    1. Establish Safe Zone: Create safe_area_mask using cv2.distanceTransform()
    2. Find Unbiased Anchor: Calculate centroid of the safe_area_mask
    3. Measure Available Space: Ray cast from centroid to find distances to edges
    4. Calculate Symmetrical Dimensions: Use min distances for width/height
    5. Construct Final Box: Create centered rectangle within safe zone

    This ensures text is perfectly centered and never touches bubble boundaries.

    Args:
        pil_image: PIL Image object to draw onto.
        text: Text to render.
        bbox: Bounding box coordinates (x1, y1, x2, y2).
        font_dir: Directory containing font files.
        cleaned_mask: Binary mask of the cleaned bubble (0/255). Used for safe area calculation.
        bubble_color_bgr: Background color of the bubble (BGR tuple). Used to determine text color.
        config: RenderingConfig object containing all rendering parameters. If None, uses defaults.
        fallback_padding_pixels: Pixel inset for the no-mask padded-bbox fallback; None keeps the ratio-based fallback.
        bubble_mask: The bubble's own outline (0/255), which the drawn text is checked against
            (_measure); the text is still fitted in cleaned_mask, or the bbox without one.
        verbose: Whether to print detailed logs.

    Returns:
        Modified PIL Image object with rendered text; its info carries "font_size" and "layout"
        (the text block's box on the page, line count, how much of the area it fills, its
        smallest margin to the area's edge: _measure).

    Raises:
        RenderingError: If rendering fails due to invalid inputs, font issues, or layout problems
        FontError: If font loading fails
    """
    x1, y1, x2, y2 = bbox
    bubble_width = x2 - x1
    bubble_height = y2 - y1

    if bubble_width <= 0 or bubble_height <= 0:
        log_message(f"Invalid bbox dimensions: {bbox}", always_print=True)
        raise RenderingError(f"Invalid bounding box dimensions: {bbox}")

    if config is None:
        config = RenderingConfig()

    # em dash can break wrapping
    normalized_text = text if config.em_dash else text.replace("—", "-")

    # collapse whitespace within lines but keep explicit line breaks (the layout honours them:
    # narration and lists are set one utterance / entry per line)
    clean_text = "\n".join(" ".join(l.split()) for l in normalized_text.split("\n")).strip()
    if not clean_text:
        return pil_image

    layout_text = clean_text

    (
        layout_box_top_left,
        max_render_width,
        max_render_height,
        target_center_x,
        target_center_y,
        safe_area_mask,
    ) = _text_area(
        bbox,
        cleaned_mask,
        config,
        raise_on_safe_error,
        layout_dimensions,
        fallback_padding_pixels,
        verbose,
    )

    try:
        font_variants = find_font_variants(font_dir, verbose=verbose)
        regular_font_path = font_variants.get("regular")
    except FontError as e:
        raise RenderingError(f"Font loading failed: {e}") from e

    layout_text = sanitize_text_for_font(layout_text, str(regular_font_path), verbose=verbose)
    if not layout_text.strip():
        log_message(
            "All text characters unsupported by font, skipping render",
            always_print=True,
        )
        return pil_image

    try:
        _, regular_typeface, regular_hb_face = load_font_resources(str(regular_font_path))
    except FontError as e:
        raise RenderingError(f"Font resource loading failed: {e}") from e

    available_features = get_font_features(str(regular_font_path))
    features_to_enable = {
        "kern": "kern" in available_features["GPOS"],
        "liga": config.use_ligatures and "liga" in available_features["GSUB"],
        "calt": "calt" in available_features["GSUB"],
    }
    log_message(
        f"Font features: {[k for k, v in features_to_enable.items() if v]}",
        verbose=verbose,
    )

    # Pre-load all required font variants for layout engine
    preload_hb_faces = {"regular": regular_hb_face}
    if symbols.active():
        preload_hb_faces["symbol"] = symbols.symbol_resources()[1]
    for style_key in ["italic", "bold", "bold_italic"]:
        style_path = font_variants.get(style_key)
        if style_path:
            _, _typeface, _hb_face = load_font_resources(str(style_path), style=style_key)
            if _hb_face:
                preload_hb_faces[style_key] = _hb_face

    def _find_layout(use_vertical_stack: bool) -> dict:
        line_spacing = config.vertical_line_spacing_mult if use_vertical_stack else config.line_spacing_mult
        min_font = config.min_font_size
        max_font = config.max_font_size
        if use_vertical_stack and config.vertical_font_size_mult != 1.0:
            min_font = max(1, round(min_font * config.vertical_font_size_mult))
            max_font = max(1, round(max_font * config.vertical_font_size_mult))
        if use_vertical_stack and config.vertical_max_font_size:
            max_font = max(max_font, config.vertical_max_font_size)

        return find_optimal_layout(
            layout_text,
            max_render_width,
            max_render_height,
            regular_hb_face,
            regular_typeface,
            preload_hb_faces,
            features_to_enable,
            min_font,
            max_font,
            line_spacing,
            False if use_vertical_stack else config.hyphenate_before_scaling,
            config.hyphenation_min_word_length,
            config.badness_exponent,
            verbose,
            bubble_id,
            safe_area_mask,
            layout_box_top_left,
            config.detach_trailing_punctuation,
            use_vertical_stack,
            config.hyphenation_language,
            config.keep_line_breaks,
            config.hyphenate_narrow,
        )

    try:
        layout_data = _find_layout(vertical_stack)
    except RenderingError as e:
        raise RenderingError(f"Layout optimization failed: {e}") from e

    if layout_only:
        log_message(f"Rendered at size {layout_data['font_size']}", verbose=verbose)
        result = Image.new("RGBA", (1, 1))
        result.info["font_size"] = layout_data["font_size"]
        result.info["lines"] = len(layout_data["lines"])
        return result

    loaded_typefaces, loaded_hb_faces = _load_style_variants(
        clean_text, font_variants, regular_typeface, regular_hb_face, verbose
    )
    fonts = (
        loaded_typefaces,
        loaded_hb_faces,
        regular_typeface,
        regular_hb_face,
        features_to_enable,
    )

    text_color = _resolve_text_color(text_color_rgb, bubble_color_bgr)
    if offset is not None:
        target_center_x += offset[0]
        target_center_y += offset[1]
    layout_data["look"] = {
        "align": config.align,
        "outline_color": skia.Color(*config.outline_color_rgb) if config.outline_color_rgb else None,
        "synthetic": config.synthetic_styles,
    }
    measured = _measure(
        layout_data,
        (target_center_x, target_center_y),
        bbox,
        cleaned_mask,
        pil_image.size,
        config.align,
        bubble_mask,
    )
    if bubble_mask is not None and _crosses_outline(
        _block_ink(layout_data, config.align, preload_hb_faces, features_to_enable),
        (target_center_x, target_center_y),
        rotation_deg,
        bubble_mask,
    ):
        measured["crosses"] = True

    skia_bg_color = None
    if text_background_color is not None:
        skia_bg_color = skia.Color(
            text_background_color[0],
            text_background_color[1],
            text_background_color[2],
        )

    outline_px = (
        config.outline_px
        if config.outline_px is not None
        else resolve_outline_width(layout_data["font_size"], config.outline_ratio)
    )
    factor = config.supersampling_factor
    if factor > 1:
        log_message(f"Using supersampling factor {factor}", verbose=verbose)
        final_pil_image = _render_supersampled(
            pil_image,
            bbox,
            layout_data,
            (target_center_x, target_center_y),
            rotation_deg,
            factor,
            fonts,
            text_color,
            outline_px,
            verbose,
            skia_bg_color,
            math.ceil(max(abs(v) for v in offset)) if offset else 0,
        )
        log_message(
            f"Rendered at size {layout_data['font_size']} with {factor}x supersampling",
            verbose=verbose,
        )
    else:
        try:
            surface = pil_to_skia_surface(pil_image)
        except RenderingError as e:
            raise RenderingError(f"Surface preparation failed: {e}") from e

        _draw_text(
            surface,
            layout_data,
            (target_center_x, target_center_y),
            rotation_deg,
            fonts,
            text_color,
            outline_px,
            verbose,
            skia_bg_color,
        )

        try:
            final_pil_image = skia_surface_to_pil(surface)
        except RenderingError as e:
            raise RenderingError(f"Final conversion failed: {e}") from e

        log_message(f"Rendered at size {layout_data['font_size']}", verbose=verbose)

    final_pil_image.info["font_size"] = layout_data["font_size"]
    final_pil_image.info["layout"] = measured
    return final_pil_image


def _measure(
    layout_data: dict,
    center: tuple[float, float],
    bbox: tuple[int, int, int, int],
    mask: np.ndarray | None,
    page_size: tuple[int, int],
    align: str = "center",
    bubble_mask: np.ndarray | None = None,
) -> dict:
    """Where the text block landed and how it sits in its area (the bubble's mask, else the box):
    the block's box on the page, its line count (and `rewrapped` when the agent's line breaks
    had to be wrapped further; `auto_font`, the size without them when clearly bigger), the share
    of the area it covers, and the smallest margin of its lines to the area's edge (0: one touches
    or crosses it); for a box in a bubble, to the bubble's (bubble_mask). Rotation is ignored here
    (_crosses_outline takes it into account)."""
    import cv2

    lines = layout_data["lines"]
    width = float(layout_data["max_line_width"])
    if layout_data.get("orientation") == "vertical":
        height = float(layout_data.get("block_height") or 0.0)
    else:
        m = layout_data["metrics"]
        height = (len(lines) - 1) * layout_data["line_height"] - m.fAscent + m.fDescent
    cx, cy = center
    tx1, ty1, tx2, ty2 = cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2
    out = {"text_box": [round(tx1), round(ty1), round(tx2), round(ty2)], "lines": len(lines)}
    if layout_data.get("rewrapped"):
        out["rewrapped"] = True
    if layout_data.get("auto_size"):
        out["auto_font"] = layout_data["auto_size"]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    pw, ph = page_size
    box_area = None
    if mask is None and bubble_mask is not None:  # a box in a bubble
        box_area = (x2 - x1) * (y2 - y1)
        mask = bubble_mask
        x1, y1, w, h = cv2.boundingRect(mask)
        x2, y2 = x1 + w, y1 + h
    if mask is not None and mask.shape[:2] == (ph, pw):
        pad = 2
        ox, oy = max(0, x1 - pad), max(0, y1 - pad)
        inside = (mask[oy : min(ph, y2 + pad), ox : min(pw, x2 + pad)] > 0).astype(np.uint8)
    else:  # the box itself
        ox, oy = x1 - 1, y1 - 1
        inside = np.zeros((y2 - y1 + 2, x2 - x1 + 2), np.uint8)
        inside[1:-1, 1:-1] = 1
    area = int(inside.sum())
    if area == 0:
        return out
    dist = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    h, w = inside.shape
    boxes = [(tx1, ty1, tx2, ty2)]  # each line's box: a block in a round bubble has spare corners
    if layout_data.get("orientation") != "vertical" and lines:
        m, step = layout_data["metrics"], layout_data["line_height"]
        boxes = []
        for i, line in enumerate(lines):
            baseline = ty1 - m.fAscent + i * step
            spare = width - float(line["width"])
            lx = tx1 + {"left": 0.0, "right": spare}.get(align, spare / 2)
            boxes.append((lx, baseline + m.fAscent, lx + float(line["width"]), baseline + m.fDescent))
    margin = float("inf")
    for bx1, by1, bx2, by2 in boxes:
        if bx1 - ox < 0 or by1 - oy < 0 or bx2 - ox > w - 1 or by2 - oy > h - 1:
            margin = 0.0
            break
        xs = np.round(np.linspace(bx1, bx2, 8) - ox).astype(int)
        ys = np.round(np.linspace(by1, by2, 4) - oy).astype(int)
        edge = np.concatenate([dist[ys[0], xs], dist[ys[-1], xs], dist[ys, xs[0]], dist[ys, xs[-1]]])
        margin = min(margin, float(edge.min()))
    out["fill"] = round(width * height / (box_area or area), 2)
    out["margin"] = round(margin, 1)
    return out


def _block_ink(layout_data: dict, align: str, hb_faces: dict, features: dict) -> skia.Path:
    """The block's glyph outlines placed as draw_layout places them, the block's centre at (0, 0)."""
    block = skia.Path()
    lines, size = layout_data["lines"], layout_data["font_size"]
    stacked = layout_data.get("orientation") == "vertical"
    m, step = layout_data["metrics"], layout_data["line_height"]
    if stacked:
        top = -float(layout_data.get("block_height") or 0.0) / 2
    else:
        top = -((len(lines) - 1) * step - m.fAscent + m.fDescent) / 2
    for i, line in enumerate(lines):
        width = float(line["width"])
        ink = _styled_line_ink_path(line["text_with_markers"], width, size, hb_faces, features)
        if ink is None:
            continue
        if stacked:
            x, y = -(line["left"] + line["right"]) / 2, top + line["origin_y"]
        else:
            half = float(layout_data["max_line_width"]) / 2
            x = {"left": -half, "right": half - width}.get(align, -width / 2)
            y = top - m.fAscent + i * step
        block.addPath(ink, x, y)
    return block


OUTLINE_TOLERANCE = 3  # px on a 1 MP page: the outline's own width, and how exact masks are
OUTLINE_MIN_INK = 6  # pixels of lettering past that: less is a stroke's tip


def _crosses_outline(
    ink: skia.Path, center: tuple[float, float], rotation_deg: float, bubble_mask: np.ndarray
) -> bool:
    """Whether the block's lettering, as drawn (moved to `center` and rotated), reaches past the
    bubble's outline by more than a few px."""
    import cv2

    ph, pw = bubble_mask.shape[:2]
    tolerance = max(2, round(OUTLINE_TOLERANCE * math.sqrt(pw * ph / 1e6)))
    placed = skia.Path()
    ink.transform(skia.Matrix().preTranslate(*center).preRotate(rotation_deg or 0.0), placed)
    bounds = placed.computeTightBounds()
    x1, y1 = math.floor(bounds.left()), math.floor(bounds.top())
    x2, y2 = math.ceil(bounds.right()), math.ceil(bounds.bottom())
    if x2 <= x1 or y2 <= y1:
        return False
    surface = skia.Surface(x2 - x1, y2 - y1)
    with surface as canvas:
        canvas.translate(-x1, -y1)
        canvas.drawPath(placed, skia.Paint(AntiAlias=True))
    drawn = surface.toarray()[..., 3] >= 128
    # the mask under the text and `tolerance` around it, empty where that leaves the page
    t = tolerance
    under = np.zeros((y2 - y1 + 2 * t, x2 - x1 + 2 * t), np.uint8)
    px1, py1, px2, py2 = max(0, x1 - t), max(0, y1 - t), min(pw, x2 + t), min(ph, y2 + t)
    if px2 > px1 and py2 > py1:
        under[py1 - y1 + t : py2 - y1 + t, px1 - x1 + t : px2 - x1 + t] = bubble_mask[py1:py2, px1:px2] > 0
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1))
    allowed = cv2.dilate(under, disc)[t:-t, t:-t] > 0
    return int((drawn & ~allowed).sum()) >= OUTLINE_MIN_INK
