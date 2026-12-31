"""Erasing text on the art where its background is plain. No models: the letters are given."""

from types import SimpleNamespace

import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("sklearn")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mangatl.clean.outside_text import background_color, erase, paint_fill  # noqa: E402
from mangatl.detect.glyphs import GlyphMap  # noqa: E402
from mangatl.pipeline.regions import clean_up, restore  # noqa: E402
from mangatl.pipeline.work import WorkPage  # noqa: E402
from mangatl.project.model import Fill, OnArt, Page, Region, Source  # noqa: E402
from mangatl.settings import Settings  # noqa: E402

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


def glyphs_of(page: np.ndarray, letters: np.ndarray) -> GlyphMap:
    """The page's letters, as if the model had found these."""
    glyphs = GlyphMap(Image.fromarray(page), None)  # type: ignore[arg-type]
    glyphs.prob = letters.astype(np.float32)
    glyphs._closer_probability = lambda box: np.zeros((box[3] - box[1], box[2] - box[0]), np.float32)
    return glyphs


def test_a_stroke_that_is_mostly_letters_is_erased_whole():
    """Run 9, 003: the long stroke of a sound effect was cut where its box ended."""
    page, letters = np.full((600, 600, 3), 160, np.uint8), np.zeros((600, 600), bool)
    page[100:400, 200:230] = 0  # a stroke, found but for its lower end
    letters[100:300, 200:230] = True
    page[100:102, 230:560] = 0  # a line of the drawing that touches it
    page[450:550, 100:500] = 0  # a black drawing, a corner of it taken for letters
    letters[450:470, 100:120] = True
    asked, bubble = np.zeros((600, 600), bool), np.zeros((600, 600), np.uint8)
    asked[90:320, 190:240], asked[440:480, 90:130] = True, True
    bubble[380:, :] = 255
    glyphs = glyphs_of(page, letters)
    erased = glyphs.letters_in(asked)
    assert erased[100:400, 200:230].all()
    assert not erased[450:550, 140:500].any() and not erased[90:115, 300:560].any()
    kept = glyphs.letters_in(asked, bubble)
    assert kept[100:380, 200:230].all() and not kept[380:440].any()


def work_page(original: np.ndarray, canvas: np.ndarray, *regions: Region) -> WorkPage:
    images = [Image.fromarray(a).convert("RGBA") for a in (original, canvas)]
    page = Page("1.png", Source("1.png", ""), Settings(), regions=list(regions))
    w = WorkPage(page, None, images[0], False, images[1], images[1])  # type: ignore[arg-type]
    w.glyphs = glyphs_of(original, np.zeros(original.shape[:2], bool))
    return w


def test_cleaning_again_erases_what_is_mostly_in_the_box_and_leaves_the_lines():
    """Run 9: remains the letter finder doesn't know as letters couldn't be cleaned, and the same
    boxes were sent three to five times."""
    page = np.full((400, 400, 3), 246, np.uint8)
    page[100:120, 100:206] = 30  # a remnant, reaching a little out of the box
    page[:, 90:92] = 0  # a frame line through it
    w = work_page(page, page)
    (changed,) = clean_up(w, [(50, 50, 200, 200)])
    after = np.asarray(w.canvas)[..., :3]
    assert changed > 0 and (after[95:125, 95:210] == 246).all()  # in the paper's own colour
    assert (after[:, 90:92] == 0).all()
    assert clean_up(w, [(260, 260, 340, 340)]) == [0]  # nothing there
    clean_up(w, [(50, 50, 200, 200)])  # nothing but the line left: that is what is meant
    after = np.asarray(w.canvas)[..., :3]
    assert (after[50:200, 50:200] == 246).all() and (after[:50, 90:92] == 0).all()


def test_restoring_brings_the_art_back_also_from_under_a_fill():
    """Run 9, 019: a staff taken for lettering came back through five regions of junk text."""
    original, canvas = np.full((400, 400, 3), 255, np.uint8), np.full((400, 400, 3), 255, np.uint8)
    original[100:110, 50:350] = 0  # a staff
    bubble = np.zeros((400, 400), np.uint8)
    bubble[80:130, 300:380] = 255
    box = (180, 60, 280, 160)
    filled = Region(box, "r1", art=OnArt(box, (0, 0, 0), fill=Fill((255, 255, 255))))
    w = work_page(original, canvas, filled, Region((300, 80, 380, 130), "r2", mask=bubble))
    restore(w, [(50, 90, 350, 120)])
    assert w.canvas
    painted = np.asarray(paint_fill(w.canvas, filled).convert("L"))
    assert (painted[100:110, 50:290] == 0).all() and (painted[100:110, 300:] == 255).all()


def test_a_fill_has_the_papers_own_colour():
    """Run 9, 032: pure white boxes on a page whose paper is 246."""
    page = np.full((300, 300, 3), 246, np.uint8)
    page[100:120, 100:200] = 0
    assert background_color(Image.fromarray(page), (90, 90, 210, 130)) == ((246, 246, 246), True)
