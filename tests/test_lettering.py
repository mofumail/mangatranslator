"""Lettering a text into its area, bubble or column. Needs skia, cv2 and the bundled fonts, no
models."""

import math

import pytest

pytest.importorskip("skia")
cv2 = pytest.importorskip("cv2")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mangatl.pipeline.work import WorkPage  # noqa: E402
from mangatl.project.model import Cleaning, OnArt, Page, Region, Source  # noqa: E402
from mangatl.settings import Settings  # noqa: E402
from mangatl.typeset.draw import measure  # noqa: E402
from mangatl.typeset.layout import Setting, lay_out, safe_area, stack_units, without_breaks  # noqa: E402
from mangatl.typeset.page import _outline, render, rotated_frames, size_cap  # noqa: E402
from mangatl.typeset.shaping import font_pack  # noqa: E402
from mangatl.typeset.style import LetterStyle  # noqa: E402
from mangatl.typeset.text import break_pairs  # noqa: E402

COLUMN = (50, 20, 350, 1280)  # a tall column on the art, as a brush word is drawn (run 3: DETOX)


def on_art(text: str, box=COLUMN, **setting) -> dict:
    x1, y1, x2, y2 = box
    place = {"center": ((x1 + x2) / 2, (y1 + y2) / 2), "width": x2 - x1, "height": y2 - y1}
    s = Setting(text, font_pack("Bangers"), box, **{"min_size": 8, "max_size": 80, **place, **setting})
    layout = lay_out(s)
    assert layout is not None
    return {"font_size": layout.size, **measure(s, layout, None, None)}


def test_a_stacked_word_is_lettered_as_big_as_its_column():
    stack = on_art("DETOX", stacked=True, max_size=1260)
    assert stack["font_size"] > 160 and stack["lines"] == 5


def test_stacked_words_keep_a_gap_between_them():
    """Run 5: "Gonna cum" stacked read as GONNACUM: a space or line break leaves a gap."""
    units = stack_units("GO ON\nUP")
    assert [u[0] for u in units] == list("GOONUP")
    assert [u[2] for u in units] == [False, False, True, False, True, False]
    one, two = (on_art(text, stacked=True, max_size=120) for text in ("GOON", "GO ON"))
    height = lambda out: out["text_box"][3] - out["text_box"][1]  # noqa: E731
    assert two["lines"] == one["lines"] == 4 and height(two) > height(one)


def test_a_bubble_keeps_the_line_breaks_written_in_it():
    """Run 6, 008 r3: four lines written for the bubble came out as eight at a bigger size. A
    bubble keeps them and is set smaller; text on the art still wraps inside long lines, when that
    makes it bigger."""
    text = "TRAINING WITH\nMY MASTER MADE\nME IMMUNE TO\nALL POISONS."
    box = (50, 100, 345, 412)  # its size: 295 x 312
    kept = on_art(text, box, max_size=60, keep_breaks=True)
    assert kept["lines"] == 4 and "rewrapped" not in kept
    assert on_art(text, box, max_size=60)["lines"] == 4
    long = text.replace("\nMY", " MY").replace("\nALL", " ALL")
    kept, wrapped = (on_art(long, box, max_size=60, keep_breaks=keep) for keep in (True, False))
    assert wrapped["lines"] > 2 and wrapped["font_size"] > kept["font_size"]


def test_a_line_too_wide_even_at_the_minimum_size_is_wrapped_and_said():
    text = "SHORT\nA LINE MUCH TOO WIDE FOR THIS BUBBLE"
    out = on_art(text, (0, 0, 220, 600), max_size=60, min_size=20, keep_breaks=True)
    assert out["lines"] > 2 and out["rewrapped"] is True


def test_nothing_is_stacked_unless_asked():
    # a short word in a tall column stays one line at the page's cap: stacking is the agent's call
    line = on_art("DETOX")
    assert line["font_size"] <= 80 and line["lines"] == 1


def test_a_loud_bubbles_size_cap_grows_with_its_source_lettering():
    """The translator writes to `~N` before anything is rendered, at the renderer's cap (run 3: 2-3x
    too generous otherwise)."""
    page = Page("1", Source("1", ""), Settings(), dialogue_size=20, glyph_size=30.0)

    def cap(ratio: float | None, **style) -> int:
        glyph = (30.0 * ratio, 10) if ratio else None
        return size_cap(page, Region((0, 0, 9, 9), glyph=glyph), LetterStyle(**style))

    assert cap(None) == 20 and cap(1.2) == 20  # ordinary lettering
    assert cap(2.0) == round(20 * 2.0**1.5)  # a shout
    assert cap(2.0, scale=1.3) == 26 and cap(None, size=40) == 40  # a style decides


@pytest.mark.parametrize("deg", [-40, -12, 7, 30, 45, 70])
def test_rotated_text_is_fitted_in_frames_inside_its_area(deg):
    """Text on the art rotated by its tilt or the letterer's angle is laid out in rectangles that
    stay inside the area once rotated (run 3: a diagonal sound effect got the upright box), the
    flatter ones longer: a diagonal effect can run along the diagonal."""
    frames = rotated_frames((100, 50, 400, 250), deg, padding=5)
    c, s = abs(math.cos(math.radians(deg))), abs(math.sin(math.radians(deg)))
    for fw, fh in frames:
        assert fw * c + fh * s <= 290 + 1e-6 and fw * s + fh * c <= 190 + 1e-6
    assert frames[0][0] > frames[-1][0]  # the flatter frames are longer


def bubble(w: int, h: int, text: str, box=None, **setting) -> tuple[dict, str]:
    """Text set in an oval bubble `w` x `h` in the middle of a page (or in `box`): its outcome and
    font size, and the lines it was broken into."""
    mask = np.zeros((600, 400), np.uint8)
    cv2.ellipse(mask, (200, 300), (w // 2, h // 2), 0, 0, 360, 255, -1)
    x1, y1, x2, y2 = area = box or (200 - w // 2, 300 - h // 2, 200 + w // 2, 300 + h // 2)
    room = None if box else safe_area(mask, 5.0)
    if room is None:
        room = ((x1 + x2) / 2, (y1 + y2) / 2), x2 - x1 - 10, y2 - y1 - 10, None
    asked = {"min_size": 8, "max_size": 30, "keep_breaks": True, "hyphenate_narrow": True, **setting}
    s = Setting(text, font_pack("Comic Neue"), area, *room[:3], safe=room[3], **asked)
    layout = lay_out(s)
    assert layout is not None
    lines = "/".join("".join(run for run, _ in line.runs) for line in layout.lines)
    return {"font_size": layout.size, **measure(s, layout, None if box else mask, mask)}, lines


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
    assert without_breaks("AN APOTHE-\nCARY\nHERE") == "AN APOTHECARY HERE"
    assert without_breaks("*APOTHE-*\n*CARY*") == "*APOTHECARY*"
    assert without_breaks("WAIT--\nWHAT") == "WAIT-- WHAT"


def test_words_break_where_a_reader_would_break_them():
    def first(word):
        return "-".join(next(iter(break_pairs(word)), ("none",)))

    assert [first(w) for w in ("REALLY", "HOPELESS", "GAOSHUN", "SATOSHI")] == [
        "REAL-LY",
        "HOPE-LESS",
        "GAO-SHUN",
        "SATO-SHI",
    ]
    # English the dictionary leaves whole stays whole, and a contraction's ending isn't a syllable
    # ...nor is "ed" half a word (run 10, 012: "WAIT-/ED")
    assert [first(w) for w in ("STRANGER", "THROUGH", "COULDN'T", "WAITED")] == ["none"] * 4


def test_text_past_the_bubbles_outline_is_reported():
    """Letterers widened a box past its bubble to get bigger text, and were told it fits."""
    inside, _ = bubble(120, 300, "SENSEI!!", box=(150, 200, 250, 400))
    assert "crosses" not in inside and inside["margin"] > 0
    wide, _ = bubble(120, 300, "SENSEI!!", box=(100, 200, 300, 400), max_size=50)
    assert wide["crosses"] is True and wide["margin"] == 0
    # a box past the outline is fine as long as the lettering stays in
    roomy, _ = bubble(120, 300, "NO.", box=(100, 200, 300, 400))
    assert "crosses" not in roomy


def test_moved_or_rotated_text_is_checked_where_it_is_drawn():
    # drawn down a tall bubble it fits, across it doesn't
    across = (60, 270, 340, 330)
    assert bubble(100, 400, "SO LONG A LINE", across)[0]["crosses"] is True
    assert "crosses" not in bubble(100, 400, "SO LONG A LINE", across, rotation=90)[0]
    assert "crosses" not in bubble(200, 200, "HEY")[0]
    assert bubble(200, 200, "HEY", offset=(90, 0))[0]["crosses"] is True


def test_a_mask_that_doesnt_show_the_bubble_isnt_used():
    full, scrap = np.zeros((600, 400), np.uint8), np.zeros((600, 400), np.uint8)
    full[100:300, 100:200], scrap[100:140, 100:140] = 255, 255

    def outline(detected):
        cleaning = Cleaning(scrap, (255, 255, 255))
        return _outline(Region((100, 100, 200, 300), mask=detected, cleaning=cleaning), scrap)

    assert outline(None) is None and outline(scrap) is None
    shown = outline(full)
    assert shown is not None and np.array_equal(shown, full)


def in_bubble(region_id: str, box, text: str, **fields) -> Region:
    mask = np.zeros((1200, 800), np.uint8)
    x1, y1, x2, y2 = box
    cv2.ellipse(mask, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 255, -1)
    cleaning = Cleaning(mask, (255, 255, 255))
    return Region(box, region_id, mask=mask, cleaning=cleaning, translation=text, **fields)


def rendered(
    *regions: Region, original=None, canvas=None, **typesetting
) -> tuple[Image.Image, dict[str, dict]]:
    """Regions on a page of two panels (cleaned from `original` to `canvas`: blank), and how they come
    out."""
    settings = Settings().updated({f"typesetting.{k}": v for k, v in typesetting.items()})
    page = Page("1.png", Source("1.png", ""), settings, regions=list(regions), dialogue_size=26)
    page.panels = [(20, 20, 780, 580), (20, 620, 780, 1180)]
    blank = canvas or Image.new("RGBA", (800, 1200), "white")
    return render(WorkPage(page, None, original or blank, False, blank, blank))  # type: ignore[arg-type]


def outcomes(*regions: Region, **typesetting) -> dict[str, dict]:
    return rendered(*regions, **typesetting)[1]


def test_a_narrow_bubble_is_lettered_closer_to_its_edge():
    """December run: a fifth of the bubbles came out small, and most of the letterers' work was
    giving them a smaller `padding`."""
    narrow, wide = (100, 100, 160, 400), (300, 100, 600, 400)
    regions = [in_bubble("r1", narrow, "Same here."), in_bubble("r2", wide, "Same here.")]
    loose, tight = (outcomes(*regions, tighten_narrow=on) for on in (False, True))
    assert tight["r1"]["font_size"] > loose["r1"]["font_size"] and "crosses" not in tight["r1"]
    assert tight["r2"] == loose["r2"]
    # a margin somebody chose stays
    asked = in_bubble("r1", narrow, "Same here.", style=LetterStyle(padding=6))
    assert outcomes(asked) == outcomes(asked, tighten_narrow=False)


def test_no_padding_still_keeps_text_inside_its_bubble():
    """`padding: 0` made the whole page the text's area, and set it across the outline."""
    tall = in_bubble("r1", (100, 100, 160, 400), "Same here.", style=LetterStyle(padding=0))
    out = outcomes(tall)["r1"]
    assert "crosses" not in out and 100 <= out["text_box"][0] and out["text_box"][2] <= 160


def on_the_art(region_id: str, box, text: str, **fields) -> Region:
    return Region(box, region_id, art=OnArt(box, (0, 0, 0)), translation=text, panel=0, **fields)


def test_lettering_on_the_art_says_what_it_runs_into():
    said = in_bubble("r1", (100, 100, 300, 400), "You murdered my father")
    clear = on_the_art("r2", (400, 100, 700, 300), "KRAKL")
    assert not {"covers", "off_page", "off_panel"} & set(outcomes(said, clear)["r2"])

    def moved(dx, dy):
        return on_the_art("r2", (400, 100, 700, 300), "KRAKL", style=LetterStyle(offset=(dx, dy)))

    over = outcomes(said, moved(-330, 50))
    assert over["r2"]["covers"] == ["r1"] and "covers" not in over["r1"]
    assert outcomes(said, moved(0, 380))["r2"]["off_panel"] is True
    assert outcomes(said, moved(330, 0))["r2"]["off_page"] is True
    # of two on the art, the later one says so
    twice = outcomes(clear, on_the_art("r3", (420, 120, 700, 300), "KRAKL"))
    assert "covers" not in twice["r2"] and twice["r3"]["covers"] == ["r2"]


def test_an_effect_much_smaller_than_it_was_drawn_is_quiet():
    """Run 9, 023: an effect down the whole panel, lettered across the width of its column."""
    column = (100, 40, 213, 561)

    def quiet(ocr="ザァアア", box=column, **fields):
        return outcomes(on_the_art("r1", box, "FWOOOSH", ocr=ocr, **fields))["r1"].get("quiet")

    assert (small := quiet(style=LetterStyle(rotation=0))) and small[0] < 0.4 * small[1] == 0.4 * 521
    assert quiet() is None  # turned along the column, unless told otherwise
    assert quiet(style=LetterStyle(rotation=90, size=30))
    assert quiet(style=LetterStyle(layout="stacked")) is None
    assert quiet(box=(100, 40, 143, 240)) is None  # drawn small, it isn't loud
    assert quiet(speaker="Pope") is None  # speech is as big as the dialogue
    assert quiet(ocr="発行所〒一〇一東京都千代田区") is None  # print


def test_a_backing_is_a_solid_box_under_the_text():
    """Run 9, 034: white columns on black strips, imitated with a very thick outline."""
    box, inside = (400, 100, 700, 300), np.s_[100:300, 400:700]

    def drawn(**style):
        image, _ = rendered(on_the_art("r1", box, "AT THE FAR END", style=LetterStyle(**style)))
        return np.asarray(image.convert("RGB")).astype(int)

    page = drawn(backing="#102030")
    assert (page[100, 400] == (0x10, 0x20, 0x30)).all() and (page[299, 699] == (0x10, 0x20, 0x30)).all()
    assert (page[inside].min(axis=2) > 250).any()  # its text is white, without an outline
    page[inside] = 255
    assert (page == 255).all()  # nothing outside the box
    assert (drawn(backing="#ffffff")[inside].max(axis=2) < 5).any()  # black on a light one
    assert (drawn(backing="#102030", color="#ff0000")[inside] == (255, 0, 0)).all(axis=2).any()


def test_an_effect_that_stays_is_whole_beside_a_bubble():
    # its stroke was erased whole, also where it runs into a corner of the box around a round bubble
    page = np.full((1200, 800, 4), 255, np.uint8)
    page[370:390, 270:420, :3] = 0
    beside = in_bubble("r1", (100, 100, 300, 400), "HELLO THERE")
    effect = on_the_art("r2", (310, 350, 430, 410), "プラーン", ocr="プラーン")
    image, out = rendered(beside, effect, original=Image.fromarray(page))
    assert out["r2"]["outcome"] == "kept_original"
    # (lettering the bubble softens the stroke's edge a little)
    assert (np.asarray(image)[370:390, 270:420, :3] < 64).all()


def test_speech_on_the_art_is_no_bigger_than_the_dialogue():
    box = (50, 50, 700, 500)
    said, drawn = (
        outcomes(on_the_art("r1", box, "Once again,", speaker=who))["r1"] for who in ("Pope", None)
    )
    assert said["font_size"] <= 26 < drawn["font_size"]


# --- run 10: what its critics rejected, done by the studio -----------------------------------------
def test_text_turned_in_a_bubble_has_the_bubbles_length():
    """011 and 012: "CRACK" turned down a narrow bubble was fitted across it, at 9 px."""
    narrow = (100, 100, 160, 400)
    across, along = (
        outcomes(in_bubble("r1", narrow, "CRACKLE", style=LetterStyle(rotation=angle)))["r1"]
        for angle in (0, 90)
    )
    assert along["font_size"] > 1.5 * across["font_size"] and "crosses" not in along
    x1, y1, x2, y2 = along["text_box"]
    assert y2 - y1 > 2 * (x2 - x1) and 100 <= x1 and x2 <= 160  # told as it is drawn


def test_a_loud_effect_is_as_big_as_it_was_drawn():
    """006, 014, 019, 023 and 026: effects down a whole panel came out as captions of 64 px."""
    column = (100, 40, 230, 561)

    def lettered(text="WHAM", **fields):
        return outcomes(on_the_art("r1", column, text, **{"ocr": "ザァア", **fields}))["r1"]

    out = lettered()
    x1, y1, x2, y2 = out["text_box"]
    assert out["font_size"] > 90 and y2 - y1 > 1.5 * (x2 - x1) and "quiet" not in out
    # speech, print, and what somebody chose stay as they are
    assert lettered(speaker="Pope")["font_size"] <= 64
    assert lettered(glyph=(27.0, 12))["font_size"] <= 64
    x1, y1, x2, y2 = lettered("He's healing now!?")["text_box"]
    assert y2 - y1 < 2 * (x2 - x1)  # a sentence isn't turned
    for style in (LetterStyle(rotation=0), LetterStyle(layout="horizontal")):
        x1, y1, x2, y2 = lettered(style=style)["text_box"]
        assert x2 - x1 > y2 - y1
    assert lettered(style=LetterStyle(size=40))["font_size"] <= 40


def test_an_effect_detected_in_pieces_is_measured_whole():
    """006: the English on the first half of an effect whose other half was left blank."""
    first = on_the_art("r1", (40, 60, 140, 260), "WHAM", ocr="バ", style=LetterStyle(size=30))
    rest, far = (
        on_the_art("r2", box, "", ocr="ンッ") for box in ((180, 290, 340, 460), (500, 400, 640, 520))
    )
    assert "quiet" not in outcomes(first)["r1"] and "quiet" not in outcomes(first, far)["r1"]
    assert outcomes(first, rest)["r1"]["quiet"][1] == 400  # from the one's edge to the other's


def test_letters_measured_in_strokes_are_as_loud_as_their_room():
    """Run 11, 002 r12: six letters across the panel, 81 brush strokes of 37 px, came out at 75 px."""
    wide = (40, 60, 616, 266)
    brush, print_ = (
        outcomes(on_the_art("r1", wide, "VWOOOOSH", ocr="ギュオオオオ", glyph=glyph))["r1"]
        for glyph in ((27.0, 81), (27.0, 12))
    )
    assert brush["font_size"] > 1.5 * print_["font_size"]
    x1, _, x2, _ = brush["text_box"]
    assert x2 - x1 > 0.7 * 576


def test_a_short_huge_effect_runs_down_its_column():
    """Run 11, 002 r13: ANNG small across a column its three letters filled, too short to be `quiet`."""
    out = outcomes(on_the_art("r1", (100, 40, 212, 260), "ANNG", ocr="リィッ", glyph=(100.0, 10)))["r1"]
    x1, y1, x2, y2 = out["text_box"]
    assert out["font_size"] > 70 and y2 - y1 > 1.5 * (x2 - x1)


def test_only_the_letters_touch_the_art():
    """The area around a text was enlarged and shrunk with it: a turned effect softened the screentone
    of most of its page (ch6 012)."""
    tone = np.random.default_rng(1).integers(0, 2, (1200, 800), np.uint8) * 255
    page = Image.fromarray(tone).convert("RGBA")
    text = on_the_art("r1", (100, 40, 230, 561), "WHAM", ocr="ザァア")
    image, out = rendered(text, original=page, canvas=page)
    changed = (np.asarray(image) != np.asarray(page)).any(axis=2)
    x1, y1, x2, y2 = out["r1"]["text_box"]
    assert changed[y1:y2, x1:x2].any()
    changed[y1 - 16 : y2 + 16, x1 - 16 : x2 + 16] = False
    assert not changed.any()


def test_print_that_fits_no_other_way_goes_down_its_column():
    """Run 11: credits and book titles in 26 px columns stayed in Japanese until the translator turned
    each of them, in four turns."""
    title = on_the_art("r1", (100, 40, 126, 500), "No Longer Allowed in Another World", ocr="異世界失格" * 3)
    out = outcomes(title)["r1"]
    x1, y1, x2, y2 = out["text_box"]
    assert out["outcome"] == "fit" and y2 - y1 > 5 * (x2 - x1)


def test_an_effect_over_a_bubble_moves_off_it():
    """Run 11, 002 r14: KRAKL on top of the line in the bubble its strokes ran behind."""
    says = in_bubble("r2", (180, 100, 380, 420), "You who slew my father")
    effect = on_the_art("r1", (130, 140, 230, 340), "KRAKL", ocr="バチ", glyph=(90.0, 11))
    out = outcomes(effect, says)["r1"]
    assert "covers" not in out and out["text_box"][2] <= 215
    # not where its style puts it
    effect.style = LetterStyle(rotation=0)
    assert outcomes(effect, says)["r1"]["text_box"][2] > 215


def test_a_piece_of_an_effect_says_whose_it_is():
    """Run 11: ッ left blank on purpose stood as "not translated" until the end."""
    first = on_the_art("r1", (40, 60, 140, 260), "FLASH", ocr="パ")
    near = on_the_art("r2", (180, 290, 240, 360), "", ocr="ッ")
    far = on_the_art("r3", (500, 500, 640, 620), "", ocr="ッ")
    out = outcomes(first, near, far)
    assert out["r2"]["piece_of"] == "r1" and "piece_of" not in out["r3"]
    own = on_the_art("r2", (180, 290, 240, 360), "", ocr="ゴゴゴ")  # an effect of its own, forgotten
    assert "piece_of" not in outcomes(first, own)["r2"]
    first.link = far.link = "r1+r3"  # the translator says so
    assert outcomes(first, far)["r3"]["piece_of"] == "r1"


def test_big_speech_on_the_art_is_big_in_english():
    """023, three runs in a row: a line four times the dialogue's size, lettered as dialogue."""
    column = (300, 60, 400, 560)

    def said(glyph, box=column, text="I must rewrite it."):
        return outcomes(on_the_art("r1", box, text, speaker="Pope", glyph=glyph))["r1"]

    plain, big = said((26.0, 12)), said((90.0, 12))
    assert plain["font_size"] <= 26 < big["font_size"] <= 1.6 * 26 + 1
    assert big["text_box"][2] - big["text_box"][0] > 100  # wider than its column...
    at_the_border = said((90.0, 12), (30, 60, 130, 560))["text_box"]
    assert at_the_border[0] >= 20  # ...but in its panel


def test_a_lone_letter_goes_with_its_word():
    """021: "......I / see." read as a stutter."""
    for text in ("......I see.", "...... I see."):
        for width in (56, 60, 64):  # too narrow for one line
            assert bubble(width, 220, text, max_size=22)[1] == "....../I see."
    assert bubble(300, 220, "......I see.", max_size=22)[1] == "......I see."


def test_lines_that_had_to_be_wrapped_stay_apart():
    """030: a list of titles, one per line, ran together as one paragraph."""
    s = Setting("THE FIRST OF THE TITLES\nTHE SECOND", font_pack("Bangers"), (0, 0, 200, 400), (100, 200),
                200, 400, 8, 40)  # fmt: skip
    layout = lay_out(s)
    assert layout is not None and len(layout.lines) == 3
    first, second, third = (line.y for line in layout.lines)
    assert third - second > 1.3 * (second - first)


def test_a_word_that_is_broken_anyway_still_grows():
    """017, three runs in a row: "Check-/mate." small in a big bubble."""
    tall = in_bubble("r1", (100, 80, 217, 520), "Checkmate.")
    small, grown = (outcomes(tall, grow_short_text=on, hyphenate_narrow=True)["r1"] for on in (False, True))
    assert small["lines"] == grown["lines"] == 2 and grown["font_size"] > small["font_size"]
