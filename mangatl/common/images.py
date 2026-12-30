"""Images between Pillow and OpenCV, and writing the finished pages."""

import os
import subprocess
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mangatl.common.log import log_message


def to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def to_gray(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)


def components(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The connected parts of a mask: their labels (0: the rest), and per label its left, top, width,
    height and area."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    return labels, stats


def snapped(color: Sequence[int] | np.ndarray) -> tuple[int, ...]:
    """Almost white and almost black made pure."""
    if min(color) >= 245:
        return 255, 255, 255
    if max(color) <= 10:
        return 0, 0, 0
    return tuple(int(c) for c in color)


# pyoxipng holds the GIL while it works (seconds on a big page, #40), stalling every other thread
# (the studio's requests, the draft), so it runs in a child process that optimises the file in
# place; waiting on it releases the GIL. Nothing goes through pipes (subprocess sends input in
# 4 KB writes, each waiting for the GIL while other threads are busy), and only oxipng is
# imported there, so the child starts in tens of milliseconds.
_OXIPNG_CHILD = (
    "import sys, oxipng; oxipng.optimize(sys.argv[1], level=int(sys.argv[2]), optimize_alpha=True)"
)


def _oxipng(path: Path, level: int) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _OXIPNG_CHILD, str(path), str(level)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if done.returncode != 0:
        lines = done.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"oxipng exited with {done.returncode}")


def save_png(image: Image.Image, path: Path, level: int = 2) -> None:
    """Write a page, optimised by oxipng at `level` (0-6). It is written beside `path` and moved
    over it when done: readers (the review image, the inspector, export) never see half a page."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        # oxipng recompresses the data anyway, so a slower Pillow level gains nothing
        image.save(tmp, format="PNG", compress_level=1)
        try:
            _oxipng(tmp, level)
        except (RuntimeError, OSError) as e:  # Pillow's PNG instead: lossless, only bigger
            log_message(f"oxipng optimization failed: {e}", show=True)
            image.save(tmp, format="PNG", compress_level=1)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
