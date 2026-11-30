"""Lettering the agent chooses: a stacked layout (LetterStyle.layout), and nothing stacked
unless it asks. Needs skia and the bundled fonts, no models."""

import pytest

pytest.importorskip("skia")

from PIL import Image  # noqa: E402

from mangatl.settings import FONTS_DIR  # noqa: E402
from mangatl.typeset.renderer import RenderingConfig, render_text_skia  # noqa: E402

PAGE = Image.new("RGB", (400, 1300), "white")
COLUMN = (50, 20, 350, 1280)  # a tall column on the art, as a brush word is drawn (run 3: DETOX)


def layout(text: str, stacked: bool, box=COLUMN, **config) -> dict:
    rc = RenderingConfig(**{"min_font_size": 8, "max_font_size": 80, **config})
    out = render_text_skia(
        PAGE, text, box, str(FONTS_DIR / "Bangers"), None, None, rc, vertical_stack=stacked
    )
    return {"font_size": out.info["font_size"], **out.info["layout"]}


def test_a_stacked_word_is_lettered_as_big_as_its_column():
    stack = layout("DETOX", stacked=True, vertical_max_font_size=1260)
    assert stack["font_size"] > 160 and stack["lines"] == 5


def test_stacked_words_keep_a_gap_between_them():
    """Run 5: "Gonna cum" stacked read as GONNACUM: a space or line break leaves a gap."""
    from mangatl.typeset.layout import _iter_vertical_units

    units = _iter_vertical_units("GO ON\nUP")
    assert [u[0] for u in units] == list("GOONUP")
    assert [u[2] for u in units] == [False, False, True, False, True, False]
    one = layout("GOON", stacked=True, vertical_max_font_size=120)
    two = layout("GO ON", stacked=True, vertical_max_font_size=120)
    height = lambda out: out["text_box"][3] - out["text_box"][1]  # noqa: E731
    assert two["lines"] == one["lines"] == 4 and height(two) > height(one)


def test_a_bubble_keeps_the_line_breaks_written_in_it():
    """Run 6, 008 r3: four lines written for the bubble came out as eight at a bigger size. A
    bubble keeps them and is set smaller; text on the art still wraps inside long lines."""
    text = "TRAINING WITH\nMY MASTER MADE\nME IMMUNE TO\nALL POISONS."
    box = (50, 100, 345, 412)  # its size: 295 x 312
    kept = layout(text, stacked=False, box=box, max_font_size=60, keep_line_breaks=True)
    assert kept["lines"] == 4 and "rewrapped" not in kept
    wrapped = layout(text, stacked=False, box=box, max_font_size=60)
    assert wrapped["lines"] > 4 and wrapped["font_size"] > kept["font_size"]


def test_a_line_too_wide_even_at_the_minimum_size_is_wrapped_and_said():
    text = "SHORT\nA LINE MUCH TOO WIDE FOR THIS BUBBLE"
    box = (0, 0, 220, 600)
    out = layout(text, stacked=False, box=box, max_font_size=60, keep_line_breaks=True, min_font_size=20)
    assert out["lines"] > 2 and out["rewrapped"] is True


def test_nothing_is_stacked_unless_asked():
    # a short word in a tall column stays one line at the page's cap: stacking is the agent's call
    line = layout("DETOX", stacked=False)
    assert line["font_size"] <= 80 and line["lines"] == 1


def test_a_bubbles_budget_before_its_first_render_uses_the_renderers_size_cap():
    """The translator writes to `~N` before anything is rendered: a loud bubble's cap grows with
    its source lettering, as the renderer letters it (run 3: 2-3x too generous otherwise)."""
    from mangatl.studio.workspace import _size_cap
    from mangatl.typeset.style import LetterStyle

    assert _size_cap(None, 20, None) == 20
    assert _size_cap(None, 20, 1.2) == 20  # ordinary lettering
    assert _size_cap(None, 20, 2.0) == pytest.approx(20 * 2.0**1.5)  # a shout
    assert _size_cap(LetterStyle(scale=1.3), 20, 2.0) == pytest.approx(26)  # a style decides
    assert _size_cap(LetterStyle(size=40), 20, None) == 40


@pytest.mark.parametrize("deg", [-40, -12, 7, 30, 45, 70])
def test_rotated_text_is_fitted_in_frames_inside_its_area(deg):
    """Text on the art rotated by its tilt or the letterer's angle is laid out in rectangles that
    stay inside the area once rotated (run 3: a diagonal sound effect got the upright box), the
    flatter ones longer: a diagonal effect can run along the diagonal."""
    import math

    from mangatl.typeset.page import _rotated_frames

    area = (100, 50, 400, 250)
    frames = _rotated_frames(area, deg, padding=5)
    c, s = abs(math.cos(math.radians(deg))), abs(math.sin(math.radians(deg)))
    for fw, fh in frames:
        assert fw * c + fh * s <= 290 + 1e-6 and fw * s + fh * c <= 190 + 1e-6
    assert frames[0][0] > frames[-1][0]  # the flatter frames are longer
