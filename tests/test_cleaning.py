"""Erasing text on the art where its background is plain. No models: the letters are given."""

from types import SimpleNamespace

import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("sklearn")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mangatl.clean.outside_text import erase, paint_fill  # noqa: E402

COLUMN = (300, 400, 340, 800)  # a narrow column: its region's box is grown for English


def test_a_fill_leaves_the_art_beside_the_text():
    """The critic loop's first run, 035: the box of a column of small print was grown over a drawing
    and a frame line, and the white fill took them."""
    page, prob = np.full((1000, 800, 3), 255, np.uint8), np.zeros((1000, 800), np.float32)
    for y in range(410, 790, 40):  # the letters, the last one sticking out of the detection
        x2 = 352 if y > 760 else 335
        page[y : y + 25, 305:x2] = 0
        prob[y : y + 25, 305:x2] = 1
    page[330:392, 250:420] = 40  # a drawing above it
    page[:, 368:371] = 0  # a frame line beside it
    page[402:405, 200:500] = 0  # and one inside the detection, at its edge
    image = Image.fromarray(page).convert("RGBA")
    glyphs = SimpleNamespace(prob=prob, image=image)
    after, (region,) = erase(image, [(COLUMN, 1.0)], [], None, [], glyphs, None)  # type: ignore[arg-type]
    assert region.art and region.art.fill and region.bbox[0] < 300 and region.bbox[1] < 392
    painted = np.asarray(paint_fill(after, region).convert("L"))
    assert (painted[408:800, 298:366] == 255).all()  # every letter is gone, also outside the detection
    assert (painted[402:405, 200:500] == 0).all()
    assert (painted[330:392, 250:420] < 60).all() and (painted[:, 368:371] == 0).all()
