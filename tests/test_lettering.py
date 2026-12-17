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


BUBBLES = str(FONTS_DIR / "Comic Neue")


def bubble(w: int, h: int, text: str, page=(400, 600), **kw) -> tuple[dict, str]:
    """Text set in an oval bubble `w` x `h` in the middle of a page: its outcome and font size, and
    the lines it was broken into."""
    import cv2
    import numpy as np

    import mangatl.typeset.renderer as renderer

    mask = np.zeros((page[1], page[0]), np.uint8)
    cx, cy = page[0] // 2, page[1] // 2
    cv2.ellipse(mask, (cx, cy), (w // 2, h // 2), 0, 0, 360, 255, -1)
    box = kw.pop("box", None)
    place = {k: kw.pop(k) for k in ("rotation_deg", "offset") if k in kw}
    rc = RenderingConfig(
        **{
            "min_font_size": 8,
            "max_font_size": 30,
            "keep_line_breaks": True,
            "hyphenate_before_scaling": False,
            "hyphenate_narrow": True,
            "hyphenation_language": "English",
            "supersampling_factor": 1,
            **kw,
        }
    )
    drawn = []
    real = renderer.draw_layout

    def draw_layout(surface, layout_data, *args, **kwargs):
        drawn.append([line["text_with_markers"] for line in layout_data["lines"]])
        return real(surface, layout_data, *args, **kwargs)

    renderer.draw_layout = draw_layout
    try:
        out = render_text_skia(
            Image.new("RGB", page, "white"),
            text,
            box or (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2),
            BUBBLES,
            None if box else mask,
            config=rc,
            bubble_mask=mask,
            **place,
        )
    finally:
        renderer.draw_layout = real
    return {"font_size": out.info["font_size"], **out.info["layout"]}, "/".join(drawn[0])


@pytest.mark.parametrize(
    "width, text, lines",
    [
        (90, "YOU'RE QUITE HOPELESS.", "HOPE-/LESS."),
        (75, "REALLY,", "REAL-/LY,"),
        (90, "SAKURA!!", "SAKU-/RA!!"),
        (90, "TAKASHI...", "TAKA-/SHI..."),
        # the marks on their own line when that is clearly bigger (kept on "DERED" they cost the break)
        (80, "ELTON WAS... MURDERED...!?", "MUR-/DERED/...!?"),
        (60, "WAIT...!?", "WAIT/...!?"),
    ],
)
def test_a_long_word_in_a_narrow_bubble_is_broken_without_asking(width, text, lines):
    """A word wider than its bubble made the whole text tiny; names are short and no dictionary has
    them all."""
    broken, how = bubble(width, 300, text)
    whole, _ = bubble(width, 300, text, hyphenate_narrow=False)  # a style's hyphenate: false
    assert how.endswith(lines)
    assert broken["font_size"] >= 1.2 * whole["font_size"] and "crosses" not in broken


@pytest.mark.parametrize("text", ["YOU'RE QUITE HOPELESS.", "I HAD MISJUDGED YOU, SAKURA. LET'S GO HOME."])
def test_an_ordinary_bubble_lays_out_as_before(text):
    assert bubble(300, 300, text) == bubble(300, 300, text, hyphenate_narrow=False)
    # a little narrower than the text would like: smaller, not broken
    slightly = bubble(150, 300, text)
    assert slightly == bubble(150, 300, text, hyphenate_narrow=False) and "-" not in slightly[1]


def test_written_line_breaks_stay_and_say_what_they_cost():
    text = "YOU ARE QUITE\nHOPELESS."
    kept, how = bubble(130, 300, text)
    assert how == "YOU ARE QUITE/HOPELESS."
    auto, _ = bubble(130, 300, text.replace("\n", " "))
    assert kept["auto_font"] == auto["font_size"] >= 1.2 * kept["font_size"]
    good, _ = bubble(300, 300, text)  # they cost nothing here
    assert "auto_font" not in good


def test_a_word_broken_by_hand_is_whole_without_its_breaks():
    from mangatl.typeset.layout import _without_breaks

    assert _without_breaks("AN APOTHE-\nCARY\nHERE") == "AN APOTHECARY HERE"
    assert _without_breaks("*APOTHE-*\n*CARY*") == "*APOTHECARY*"
    assert _without_breaks("WAIT--\nWHAT") == "WAIT-- WHAT"


def test_words_break_where_a_reader_would_break_them():
    from mangatl.typeset.text import _break_pairs

    def first(word):
        return "-".join(next(iter(_break_pairs(word, "english")), ("none",)))

    assert [first(w) for w in ("REALLY", "HOPELESS", "GAOSHUN", "SATOSHI")] == [
        "REAL-LY",
        "HOPE-LESS",
        "GAO-SHUN",
        "SATO-SHI",
    ]
    # English the dictionary leaves whole stays whole, and a contraction's ending isn't a syllable
    assert [first(w) for w in ("STRANGER", "THROUGH", "COULDN'T")] == ["none"] * 3


def test_text_past_the_bubbles_outline_is_reported():
    """Letterers widened a box past its bubble to get bigger text, and were told it fits."""
    inside, _ = bubble(120, 300, "SENSEI!!", box=(150, 200, 250, 400))
    assert "crosses" not in inside and inside["margin"] > 0
    wide, _ = bubble(120, 300, "SENSEI!!", box=(100, 200, 300, 400), max_font_size=50)
    assert wide["crosses"] is True and wide["margin"] == 0
    # a box past the outline is fine as long as the lettering stays in
    roomy, _ = bubble(120, 300, "NO.", box=(100, 200, 300, 400))
    assert "crosses" not in roomy


def test_moved_or_rotated_text_is_checked_where_it_is_drawn():
    # drawn down a tall bubble it fits, across it doesn't
    long = {"box": (60, 270, 340, 330), "max_font_size": 30}
    assert bubble(100, 400, "SO LONG A LINE", **long)[0]["crosses"] is True
    assert "crosses" not in bubble(100, 400, "SO LONG A LINE", rotation_deg=90, **long)[0]
    assert "crosses" not in bubble(200, 200, "HEY")[0]
    assert bubble(200, 200, "HEY", offset=(90, 0))[0]["crosses"] is True


def test_a_mask_that_doesnt_show_the_bubble_isnt_used():
    import numpy as np

    from mangatl.typeset.page import _outline_mask

    box, page = (100, 100, 200, 300), (400, 600)
    full, scrap = np.zeros((600, 400), np.uint8), np.zeros((600, 400), np.uint8)
    full[100:300, 100:200], scrap[100:140, 100:140] = 255, 255
    assert _outline_mask(None, None, box, page) is None
    assert _outline_mask(scrap, None, box, page) is None
    outline = _outline_mask(scrap, full, box, page)
    assert outline is not None and np.array_equal(outline, full)
