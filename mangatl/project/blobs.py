"""Images and masks in and out of a project file's blob table.

Everything is stored as PNG at zlib's best compression (Pillow encodes without holding the GIL,
so the studio's requests go on meanwhile; oxipng would make files a few percent smaller at three
times the time, all of it blocking). Masks are 1-bit PNGs of their bounding crop, so a full-page
mask with a small bubble in it costs a few hundred bytes. Edits to a page are patches of only the
pixels that changed. An edit re-stores the whole page, so each encoding is remembered by its raw
pixels (Project.encoded): what didn't change isn't encoded again.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image

from mangatl.project.model import MaskRef, Patch
from mangatl.project.store import Project


def _open(project: Project, blob: str) -> Image.Image:
    return Image.open(io.BytesIO(project.get_blob(blob)))


def _reduced(pixels: np.ndarray) -> np.ndarray:
    """RGBA pixels without what they don't need (readers convert back): an opaque image loses its
    alpha, a gray one its color."""
    if (pixels[..., 3] == 255).all():
        pixels = pixels[..., :3]
        if (pixels[..., :1] == pixels).all():
            pixels = pixels[..., 0]
    return pixels


def _put_pixels(project: Project, pixels: np.ndarray) -> str:
    """The blob of `pixels` (RGBA, or a bool mask), encoded once per project and process."""
    pixels = np.ascontiguousarray(pixels)
    key = hashlib.blake2b(f"{pixels.shape} {pixels.dtype}".encode() + pixels.tobytes()).digest()
    sha = project.encoded.get(key)
    if sha is None or not project.has_blob(sha):
        buf = io.BytesIO()
        image = Image.fromarray(np.ascontiguousarray(_reduced(pixels)) if pixels.ndim == 3 else pixels)
        image.save(buf, format="PNG", compress_level=9)
        sha = project.encoded[key] = project.put_blob(buf.getvalue())
    return sha


def put_mask(project: Project, mask: np.ndarray) -> MaskRef:
    if mask.dtype != np.uint8 or not np.isin(mask, (0, 255)).all():
        raise ValueError(f"a mask is uint8 holding 0 and 255, not {mask.dtype} {np.unique(mask)[:5]}")
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    (y1, y2), (x1, x2) = ((v[0], v[-1] + 1) if len(v) else (0, 1) for v in (rows, cols))
    blob = _put_pixels(project, mask[y1:y2, x1:x2] != 0)
    return MaskRef(blob, int(x1), int(y1), (mask.shape[1], mask.shape[0]))


def get_mask(project: Project, ref: MaskRef) -> np.ndarray:
    out = Image.new("L", ref.size)
    out.paste(_open(project, ref.blob).convert("L"), (ref.x, ref.y))
    return np.array(out)


def diff_patches(project: Project, base: Image.Image, edited: Image.Image, tile: int = 64) -> list[Patch]:
    """Patches that turn `base` into `edited` (RGBA, same size): per band of `tile` rows, the
    changed pixels' bounding crop, holding only the changed pixels (the rest blank, under a
    1-bit mask)."""
    a, b = np.asarray(base), np.asarray(edited)
    changed = (a != b).any(axis=2)
    patches = []
    for top in range(0, changed.shape[0], tile):
        ys, xs = np.nonzero(changed[top : top + tile])
        if not len(ys):
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = top + int(ys.min()), top + int(ys.max()) + 1
        keep = changed[y0:y1, x0:x1]
        pixels = b[y0:y1, x0:x1].copy()
        pixels[~keep] = pixels[keep][0]  # blank in a changed pixel's color (compresses best)
        mask = None if keep.all() else _put_pixels(project, keep)
        patches.append(Patch(_put_pixels(project, pixels), x0, y0, mask))
    return patches


def apply_patches(project: Project, base: Image.Image, patches: list[Patch]) -> Image.Image:
    out = base.copy()
    for p in patches:
        mask = _open(project, p.mask).convert("1") if p.mask else None
        out.paste(_open(project, p.blob).convert("RGBA"), (p.x, p.y), mask)
    return out
