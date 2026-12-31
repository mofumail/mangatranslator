"""Erasing text on the art where its background is plain. No models: the letters are given."""

from types import SimpleNamespace

import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("sklearn")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mangatl.clean.bubbles import _rim  # noqa: E402
from mangatl.clean.outside_text import (  # noqa: E402
    _dark_ink,
    _dark_rules,
    _plate,
    _reach,
    _whole_marks,
    background_color,
    erase,
    paint_fill,
    without,
)
from mangatl.clean.text_color import text_color  # noqa: E402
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
    glyphs = SimpleNamespace(prob=prob, image=image, radius=2)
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


# --- run 10: what its critics rejected ---------------------------------------------------------------
def test_letters_on_plain_paper_are_painted_over_not_redrawn():
    """014, 023 and 032: the network that redraws the art made specks of letters on white paper.
    Here there is none: asking it would fail."""
    page, mask = np.full((300, 300, 3), 246, np.uint8), np.zeros((300, 300), bool)
    page[100:140, 100:140], mask[98:142, 98:142] = 0, True
    page[:, 200:203] = 0  # a frame line, off the letters
    after = np.asarray(without(Image.fromarray(page), mask, None))  # type: ignore[arg-type]
    assert (after[90:150, 90:150] == 246).all() and (after[:, 200:203] == 0).all()


def test_small_readings_cut_by_the_box_are_erased_whole():
    """014: the readings beside a column, half of them past what was detected."""
    page, erased = np.full((300, 300, 3), 255, np.uint8), np.zeros((300, 300), bool)
    page[100:112, 100:112] = 0  # half of it erased
    page[200:210, 60:240] = 0  # a line, a bit of it erased
    erased[90:120, 90:106] = erased[195:215, 90:170] = True
    whole = _whole_marks(page, erased, 7)
    assert whole[100:112, 100:112].all() and not whole[200:210, 175:240].any()


def test_rules_and_frames_in_a_texts_box_are_no_letters():
    """029 and 031: the rule under a title and the frame around a label were erased with them."""
    page, letters = np.full((300, 400, 3), 255, np.uint8), np.zeros((300, 400), bool)
    page[100:140, 60:100] = 0  # a letter
    letters[100:140, 60:100] = True
    page[160:163, 50:340] = 0  # a rule
    page[110:113, 200:260] = 0  # a sliver of the background between two strokes (001)
    rules = _dark_rules(page, (40, 80, 360, 200), letters)
    assert rules[160:163, 50:340].all() and not rules[100:140, 60:300].any()


def test_light_text_on_dark_plates_keeps_their_colour_under_it():
    """034, two runs in a row: white columns on black strips over a map, left blank by the English."""
    page, letters = np.full((500, 500, 3), 150, np.uint8), np.zeros((500, 500), bool)
    for x in (120, 200):
        page[100:380, x : x + 40] = (18, 16, 20)
        for y in range(110, 370, 30):
            page[y : y + 20, x + 10 : x + 30] = 255
            letters[y : y + 20, x + 10 : x + 30] = True
    assert _plate(page, (115, 95, 245, 385), letters) == (20, 16, 18)
    outlined = np.full((500, 500, 3), 150, np.uint8)  # white letters with a dark outline aren't on one
    for y in range(110, 370, 60):
        outlined[y - 4 : y + 44, 126:174], outlined[y : y + 40, 130:170] = 0, 255
    assert _plate(outlined, (115, 95, 185, 385), (outlined == 255).all(axis=2)) is None


def test_a_texts_colour_is_its_letters_own():
    """032: dark print on a pale label came out white with a black outline."""
    page, letters = np.full((200, 400, 3), 225, np.uint8), np.zeros((200, 400), np.float32)
    # near black is black, but a dark purple moan is purple
    for ink, color in ((40, (0, 0, 0)), ((3, 2, 1), (0, 0, 0)), ((61, 9, 34), (61, 9, 34))):
        for x in range(20, 380, 40):  # heavy: more of the box is ink than paper
            page[20:180, x : x + 32], letters[20:180, x : x + 32] = ink, 1
        for color_page in (True, False):
            box = (15, 15, 385, 185)
            assert text_color(Image.fromarray(page), box, (40, 40, 40), color_page, letters) == color


def test_a_bubbles_thin_outline_survives_its_fill():
    """011: the fill, a pixel too wide, broke a grey outline."""
    lightness, filled = np.full((200, 200), 255, np.uint8), np.zeros((200, 200), bool)
    filled[20:180, 20:180] = True
    lightness[20:180, 21] = 150  # the outline, a pixel inside
    lightness[60:140, 90:110] = 0  # a letter
    prob = (lightness == 0).astype(np.float32)
    rim = _rim(prob, lightness, filled, 1.0)
    assert rim[20:180, 21].all() and rim.sum() == 160


def test_what_is_erased_past_a_texts_box_is_its_own_letters():
    letters = np.zeros((600, 600), bool)
    letters[100:140, 170:204] = True  # a letter whose edge sticks out of the box
    letters[200:210, 205:215] = True  # a small reading beside the column
    letters[80:420, 92:97] = True  # the side of a ring drawn around the text
    letters[404:480, 120:180] = True  # another text's letter, just below
    page = np.where(letters[..., None], 0, np.full((600, 600, 3), 200)).astype(np.uint8)
    reach = _reach(page, letters, (100, 100, 200, 400), 8)
    assert reach[100:140, 170:204].all() and reach[200:210, 205:208].all()
    assert not reach[80:420, 92:96].any() and not reach[404:480, 120:180].any()


def test_only_dark_letters_are_looked_for_past_their_box():
    # djn: around pink moans in a pink ring, on dark art, it is the ring that would be cut
    letters = np.zeros((100, 100), bool)
    letters[20:80, 40:60] = True
    for ink, dark in (((20, 20, 20), True), ((160, 86, 229), False), ((250, 250, 250), False)):
        page = np.where(letters[..., None], ink, 200).astype(np.uint8)
        assert _dark_ink(page, letters, (10, 10, 90, 90)) is dark
