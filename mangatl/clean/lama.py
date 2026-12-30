"""Inpainting with the manga-finetuned Big-LaMa."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

from mangatl.common.boxes import Box, clip
from mangatl.engine import Model, Models

# The surroundings LaMa sees, as a share of the mask's longer side, and at most (px)
CONTEXT = 1.0
MAX_CONTEXT = 160
MIN_SIDE, MAX_SIDE = 64, 2048  # of the crop it works on
MAX_PIXELS = 4_000_000  # of VRAM
MULTIPLE = 16  # of the crop's sides
# The width of the seam where the patch fades into the page, as a share of the mask's longer side
SEAM = 0.1
MAX_SEAM = 10
RING = 12  # px around the mask whose colors the patch is matched to


def inpaint(image: Image.Image, mask: np.ndarray, models: Models, seam: Box | None = None) -> Image.Image:
    """The image with what `mask` covers redrawn from its surroundings. LaMa runs at the page's
    own resolution and invents every masked pixel, so give it only the letters. `seam`: the patch
    may fade into the page around the mask, inside this box."""
    if not mask.any():
        return image
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    side = max(w, h) - 1
    pad = 2 * int(min(int(side * CONTEXT / 2), MAX_CONTEXT / 2))
    (x1, x2), (y1, y2) = (
        _span(start - pad, start + length + pad, full)
        for start, length, full in ((x, w, image.width), (y, h, image.height))
    )
    crop, hole = image.crop((x1, y1, x2, y2)), mask[y1:y2, x1:x2]
    patch = _matched(_redrawn(crop.convert("RGB"), hole, models), crop.convert("RGB"), hole)

    alpha = hole.astype(np.float32)
    if seam is not None:
        width = max(1, min(int(side * SEAM), MAX_SEAM))
        alpha = np.clip(1.0 - distance_transform_edt(~hole) / width, 0.0, 1.0).astype(np.float32)  # type: ignore[operator]
        sx1, sy1, sx2, sy2 = clip(seam, image.size)
        inside = np.zeros_like(alpha)
        reach = np.s_[max(0, sy1 - y1) : max(0, sy2 - y1), max(0, sx1 - x1) : max(0, sx2 - x1)]
        inside[reach] = alpha[reach]
        alpha = inside
    alpha = alpha[..., None]
    new = np.asarray(patch.convert(image.mode), np.float32) / 255.0
    old = np.asarray(crop, np.float32) / 255.0
    out = image.copy()
    out.paste(Image.fromarray(((new * alpha + old * (1 - alpha)) * 255).astype(np.uint8)), (x1, y1))
    return out


def _span(start: int, end: int, full: int) -> tuple[int, int]:
    """A crop's extent along one side of the image: at least MIN_SIDE, a multiple of MULTIPLE."""
    start, end = max(0, start), min(full, end)
    least = min(MIN_SIDE, full)
    if (short := least - (end - start)) > 0:
        start, end = max(0, start - short // 2), min(full, end + short - short // 2)
        if end - start < least:
            start, end = (0, least) if start == 0 else (max(0, full - least), end)
    length = min(max(MIN_SIDE, end - start) // MULTIPLE * MULTIPLE, full)
    start = max(0, min(start, full - length))
    return start, start + length


def _redrawn(crop: Image.Image, hole: np.ndarray, models: Models) -> Image.Image:
    w, h = crop.size
    scale = min(1.0, math.sqrt(MAX_PIXELS / (w * h)), MAX_SIDE / w, MAX_SIDE / h)
    size = (
        max(MIN_SIDE, int(w * scale)) // MULTIPLE * MULTIPLE,
        max(MIN_SIDE, int(h * scale)) // MULTIPLE * MULTIPLE,
    )
    small = crop if size == crop.size else crop.resize(size, Image.Resampling.LANCZOS)
    mask = cv2.resize(hole.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    with models.use(Model.LAMA) as net, torch.inference_mode():
        pixels = torch.from_numpy(np.asarray(small, np.float32) / 255.0).permute(2, 0, 1)[None]
        masked = torch.from_numpy(mask.astype(np.float32))[None, None]
        out = net(pixels.to(net.device), masked.to(net.device))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    patch = Image.fromarray((out * 255).round().astype(np.uint8))
    return patch if size == crop.size else patch.resize(crop.size, Image.Resampling.LANCZOS)


def _matched(patch: Image.Image, crop: Image.Image, hole: np.ndarray) -> Image.Image:
    """The patch with its lightness and color shifted to those right around the hole; on black
    and white art without any color at all."""
    square = np.ones((2 * RING + 1,) * 2, np.uint8)
    around = (cv2.dilate(hole.astype(np.uint8), square) > 0) & ~hole
    if np.count_nonzero(around) < 32:
        around = ~hole
    if not around.any():
        return patch
    lab, page = (cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2LAB).astype(np.float32) for im in (patch, crop))
    gray = all(float(np.mean(np.abs(page[..., c][around] - 128.0))) < 3.0 for c in (1, 2))
    for c in range(3):
        if c and gray:  # 128 is neutral
            lab[..., c][hole] = 128.0
            continue
        shift = float(np.mean(page[..., c][around])) - float(np.mean(lab[..., c][around]))
        if abs(shift) > 1.0 or (c == 0 and abs(shift) == 1.0):
            lab[..., c][hole] = np.clip(lab[..., c][hole] + shift, 0, 255)
    return Image.fromarray(cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB))
