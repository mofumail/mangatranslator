"""Images and masks in and out of a project file's blob table.

Everything is stored as PNG at zlib's best compression (Pillow encodes without holding the GIL,
so other threads, the studio's requests among them, go on meanwhile; oxipng would make files a
few percent smaller at three times the time, all of it blocking). Masks are 1-bit PNGs of their bounding crop (an empty mask as a 1x1 crop),
so a full-page mask with a small bubble in it costs a few hundred bytes. Edits to a page are
patches of only the pixels that changed (diff_patches). An edit re-stores the whole page, so
each encoding is remembered by its raw pixels (Project.encoded): what didn't change isn't
encoded again.
"""

from __future__ import annotations

import hashlib
import io
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from mangatl.project.model import ImageRef, MaskRef, Patch

if TYPE_CHECKING:
    from mangatl.project.store import Project


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=9)
    return buf.getvalue()


def _open(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def _reduced(pixels: np.ndarray, mode: str) -> tuple[np.ndarray, str]:
    """The smallest of RGBA, RGB and L holding `pixels` exactly (readers convert back to the
    mode they were stored from): an opaque image loses its alpha, a gray one its color."""
    if mode == "RGBA" and (pixels[..., 3] == 255).all():
        pixels, mode = pixels[..., :3], "RGB"
    if (
        mode == "RGB"
        and (pixels[..., 0] == pixels[..., 1]).all()
        and (pixels[..., 1] == pixels[..., 2]).all()
    ):
        pixels, mode = pixels[..., 0], "L"
    return pixels, mode


def _put_pixels(project: Project, pixels: np.ndarray, mode: str) -> str:
    """The blob of `pixels` (an image of `mode`), encoded once per project and process."""
    h = hashlib.blake2b(f"{mode} {pixels.shape} {pixels.dtype}".encode(), digest_size=20)
    h.update(np.ascontiguousarray(pixels).data)
    key = h.digest()
    sha = project.encoded.get(key)
    if sha is None or not project.has_blob(sha):
        if mode != "1":
            pixels, mode = _reduced(pixels, mode)
        sha = project.put_blob(_png(Image.fromarray(np.ascontiguousarray(pixels))))
        project.encoded[key] = sha
    return sha


def put_mask(project: Project, mask: np.ndarray) -> MaskRef:
    """Store a binary mask (bool, or uint8 holding 0 and one other value)."""
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got {mask.shape}")
    if mask.dtype == np.bool_:
        dtype, on = "bool", 1
    elif mask.dtype == np.uint8:
        top = int(mask.max())
        if top and np.any(mask[mask != 0] != top):
            raise ValueError(f"not a binary mask: {mask.dtype} {np.unique(mask)[:5]}")
        dtype, on = "uint8", top or 255
    else:
        raise ValueError(f"not a binary mask: {mask.dtype}")
    page_h, page_w = mask.shape
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows):
        x, y, x2, y2 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
    else:
        x, y, x2, y2 = 0, 0, 1, 1
    blob = _put_pixels(project, mask[y:y2, x:x2] != 0, "1")
    return MaskRef(blob=blob, x=x, y=y, w=x2 - x, h=y2 - y, page_w=page_w, page_h=page_h, dtype=dtype, on=on)


def get_mask(project: Project, ref: MaskRef) -> np.ndarray:
    crop = np.asarray(_open(project.get_blob(ref.blob)).convert("1"), dtype=bool)
    out = np.zeros((ref.page_h, ref.page_w), dtype=bool)
    out[ref.y : ref.y + ref.h, ref.x : ref.x + ref.w] = crop
    if ref.dtype == "bool":
        return out
    return out.astype(np.uint8) * np.uint8(ref.on)


def put_image(project: Project, image: Image.Image) -> ImageRef:
    if image.mode in ("L", "RGB", "RGBA"):
        blob = _put_pixels(project, np.asarray(image), image.mode)
    else:
        blob = project.put_blob(_png(image))
    return ImageRef(blob=blob, mode=image.mode, w=image.width, h=image.height)


def get_image(project: Project, ref: ImageRef) -> Image.Image:
    image = _open(project.get_blob(ref.blob))
    return image if image.mode == ref.mode else image.convert(ref.mode)


def diff_patches(project: Project, base: Image.Image, edited: Image.Image, tile: int = 64) -> list[Patch]:
    """Patches that turn `base` into `edited` (same size and mode): per band of `tile` rows, the
    changed pixels' bounding crop, holding only the changed pixels (the rest blank, under a
    1-bit mask)."""
    if base.mode not in ("L", "RGB", "RGBA"):
        raise ValueError(f"unsupported mode {base.mode}")
    a, b = np.asarray(base), np.asarray(edited)
    if a.shape != b.shape or base.mode != edited.mode:
        raise ValueError(f"size/mode differ: {base.mode}{a.shape} vs {edited.mode}{b.shape}")
    changed = a != b
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    patches = []
    for top in range(0, changed.shape[0], tile):
        band = changed[top : top + tile]
        ys, xs = np.nonzero(band)
        if not len(ys):
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = top + int(ys.min()), top + int(ys.max()) + 1
        keep = changed[y0:y1, x0:x1]
        pixels = b[y0:y1, x0:x1].copy()
        # blank in a changed pixel's color (compresses best)
        pixels[~keep] = pixels[keep][0]
        mask = None if keep.all() else _put_pixels(project, keep, "1")
        patches.append(Patch(blob=_put_pixels(project, pixels, edited.mode), x=x0, y=y0, mask=mask))
    return patches


def apply_patches(project: Project, base: Image.Image, patches: list[Patch]) -> Image.Image:
    out = base.copy()
    for p in patches:
        crop = _open(project.get_blob(p.blob))
        crop = crop if crop.mode == out.mode else crop.convert(out.mode)
        mask = _open(project.get_blob(p.mask)).convert("1") if p.mask else None
        out.paste(crop, (p.x, p.y), mask)
    return out
