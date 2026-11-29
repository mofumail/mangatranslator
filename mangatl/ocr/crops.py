"""Speech-bubble crops for OCR: cut from the page, upscaled to a readable size, encoded."""

import base64
from typing import Any

import cv2
import numpy as np

from mangatl.common.image_utils import (
    cv2_to_pil,
    pil_to_cv2,
    process_bubble_image_cached,
    resize_lanczos_antiring,
)
from mangatl.common.log import log_message


def prepare_bubble_crops(
    bubble_data: list[dict[str, Any]],
    original_cv_image: np.ndarray,
    upscaler: Any,
    mime_type: str,
    bubble_min_side_pixels: int,
    upscale_method: str = "model_lite",
    whiteout_conjoined_bubbles: bool = True,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """
    Crop each speech bubble for OCR: cropped (to the bubble's mask), neighbouring bubbles of a
    conjoined crop whited out, upscaled to a minimum size (upscale_method), base64-encoded.

    Args:
        bubble_data: List of bubble detection dicts with 'bbox' keys
        original_cv_image: OpenCV image array of the original image
        upscaler: The upscaling model (an image_utils.Upscaler) for "model" / "model_lite"
        mime_type: MIME type for image encoding
        upscale_method: Method for upscaling - "model", "lanczos", or "none"
        verbose: Whether to print detailed logging

    Returns:
        List of bubble dicts with added 'image_b64' and 'mime_type' keys
        (immutable approach - returns new list without mutating input)
    """
    cv2_ext = ".png" if mime_type == "image/png" else ".jpg"

    prepared_bubbles = []

    mask_lookup = {}
    for b in bubble_data:
        b_bbox = tuple(round(v) for v in b["bbox"])
        mask_lookup[b_bbox] = b.get("seg_mask")

    if upscale_method == "model":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with 2x-AnimeSharpV4_RCAN",
            always_print=True,
        )
    elif upscale_method == "model_lite":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with 2x-AnimeSharpV4_Fast_RCAN_PU (Lite)",
            always_print=True,
        )
    elif upscale_method == "lanczos":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with LANCZOS",
            always_print=True,
        )
    else:
        log_message(
            f"Processing {len(bubble_data)} bubble images without upscaling",
            always_print=True,
        )

    for bubble in bubble_data:
        prepared_bubble = bubble.copy()
        bx1, by1, bx2, by2 = [round(c) for c in bubble["bbox"]]
        bx1 = max(0, min(original_cv_image.shape[1], bx1))
        by1 = max(0, min(original_cv_image.shape[0], by1))
        bx2 = max(0, min(original_cv_image.shape[1], bx2))
        by2 = max(0, min(original_cv_image.shape[0], by2))
        if bx2 > bx1 and by2 > by1:
            prepared_bubble["original_crop_pil"] = cv2_to_pil(original_cv_image[by1:by2, bx1:bx2].copy())

        x1, y1, x2, y2 = (max(0, round(v)) for v in bubble["bbox"])

        # Use the tight bbox of the mask
        _mask = bubble.get("seg_mask")
        _ma = None
        if _mask is not None:
            _ma = np.asarray(_mask)
            if _ma.ndim == 3:
                _ma = _ma[..., 0]
            if _ma.ndim == 2:
                mx, my, mw, mh = cv2.boundingRect((_ma > 0).view(np.uint8))
                if mw and mh:
                    x1 = min(x1, mx)
                    y1 = min(y1, my)
                    x2 = max(x2, mx + mw)
                    y2 = max(y2, my + mh)

        bubble_image_cv = original_cv_image[y1:y2, x1:x2].copy()

        # White-out conjoined neighbor text regions visible in this crop
        neighbor_bboxes = bubble.get("conjoined_neighbor_bboxes")
        if whiteout_conjoined_bubbles and neighbor_bboxes:
            own_mask_crop = _ma[y1:y2, x1:x2] > 0 if (_ma is not None and _ma.ndim == 2) else None

            for nb in neighbor_bboxes:
                nb_tuple = tuple(round(v) for v in nb)
                neighbor_mask = mask_lookup.get(nb_tuple)

                if neighbor_mask is not None:
                    _nm = np.asarray(neighbor_mask)
                    if _nm.ndim == 3:
                        _nm = _nm[..., 0]
                    if _nm.ndim == 2:
                        nm_crop = _nm[y1:y2, x1:x2] > 0

                        if own_mask_crop is not None:
                            region_mask = nm_crop & ~own_mask_crop
                        else:
                            region_mask = nm_crop

                        # Apply whiteout precisely on neighbor's mask pixels
                        bubble_image_cv[region_mask] = 255

        bubble_image_pil = cv2_to_pil(bubble_image_cv)

        if upscale_method in {"model", "model_lite"}:
            final_bubble_pil = process_bubble_image_cached(
                bubble_image_pil,
                upscaler,
                bubble_min_side_pixels,
                "min",
                upscale_method,
                verbose,
            )
        elif upscale_method == "lanczos":
            w, h = bubble_image_pil.size
            min_side = min(w, h)
            if min_side < bubble_min_side_pixels:
                scale_factor = bubble_min_side_pixels / min_side
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                resized_bubble = resize_lanczos_antiring(bubble_image_pil, (new_w, new_h))
            else:
                resized_bubble = bubble_image_pil
            final_bubble_pil = resized_bubble
        else:
            final_bubble_pil = bubble_image_pil

        final_bubble_cv = pil_to_cv2(final_bubble_pil)

        try:
            is_success, buffer = cv2.imencode(cv2_ext, final_bubble_cv)
            if is_success:
                image_b64 = base64.b64encode(buffer).decode("utf-8")
                prepared_bubble["image_b64"] = image_b64
                prepared_bubble["mime_type"] = mime_type
                log_message(
                    f"Bubble {x1},{y1} ({final_bubble_pil.size[0]}x{final_bubble_pil.size[1]})",
                    verbose=verbose,
                )
            else:
                log_message(f"Failed to encode bubble {bubble['bbox']}", verbose=verbose)
                prepared_bubble["image_b64"] = None
        except Exception as e:
            log_message(f"Error encoding bubble {bubble['bbox']}: {e}", verbose=verbose)
            prepared_bubble["image_b64"] = None

        prepared_bubbles.append(prepared_bubble)

    return prepared_bubbles
