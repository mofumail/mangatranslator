"""The studio's pieces that need no models: what counts as a problem, overlays, project ids, page
order, where strips' sections go, what tool results show, claims and page notes."""

import asyncio
import json
import time
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from mangatl.studio import tools  # noqa: E402
from mangatl.studio.book import Book, natural_key  # noqa: E402
from mangatl.studio.images import overlay  # noqa: E402
from mangatl.studio.report import (  # noqa: E402
    STATIC,
    agent_page,
    agent_region,
    for_the_words,
    hint_of,
    longest_word,
    problem_of,
    script_page,
    sentences,
)
from mangatl.typeset.style import LetterStyle  # noqa: E402


def region(**kw):
    return {
        "id": "r1",
        "order": 1,
        "kind": "bubble",
        "bbox": [10, 10, 60, 90],
        "translation": "Hi.",
        "outcome": "fit",
        "font_size": 20,
        "max_font": 20,
        **kw,
    }


def test_problems_an_agent_must_fix():
    assert problem_of(region()) is None
    assert problem_of(region(translation="")) == "not translated"
    assert problem_of(region(outcome="below_min_font")) == "below minimum size"
    assert problem_of(region(outcome="kept_original_no_fit")) == "doesn't fit, original kept"
    assert problem_of(region(outcome="kept_original")) is None  # on purpose (a labelled SFX)
    # codes and numbers alone: every later request re-reads them, the playbook has the advice
    assert problem_of(region(kind="bubble", font_size=10)) == "small text: 10px of 20px"
    assert problem_of(region(kind="bubble"), rewrapped=True) == "line breaks re-wrapped"
    assert problem_of(region(kind="bubble"), crosses=True) == "crosses the outline"
    assert problem_of(region(kind="outside", font_size=10)) is None  # its cap is only a ceiling


def test_small_text_is_left_out_for_those_who_write_the_words():
    both = str(problem_of(region(kind="bubble", font_size=10), crosses=True))
    assert both == "crosses the outline; small text: 10px of 20px"
    assert for_the_words(both) == "crosses the outline"
    assert for_the_words("small text: 10px of 20px") is None
    assert for_the_words("below minimum size") == "below minimum size"


def test_the_longest_word_follows_the_bubbles_width_and_its_lettering():
    font, normal = "Comic Neue", LetterStyle()
    plain = longest_word(120, 20, normal, font)
    assert 8 <= plain <= 14
    assert longest_word(60, 20, normal, font) == pytest.approx(plain / 2, abs=1)
    assert longest_word(120, 40, normal, font) == pytest.approx(plain / 2, abs=1)
    assert longest_word(120, 20, LetterStyle(caps=True), font) < plain  # capitals are wider
    assert longest_word(1, 20, normal, font) == 1


def test_a_script_line_gives_a_narrow_bubbleslongest_word():
    """ "HOPELESS" was within its bubble's ~N and wider than the bubble: the script says both, to the
    translator and to the editor, and only where the width limits the words."""

    def line(source=True, **kw):
        r = region(ocr="絶望的", fits=20, problem="small text: 10px of 20px", **kw)
        info = {"page": "1", "state": "drafted", "translated": 1, "regions_total": 1, "regions": [r]}
        return script_page(info, budgets=True, source=source)[-1]

    assert line(longest_word=7) == "1. r1 ~20/7 絶望的 → Hi.   !! small text: 10px of 20px"
    assert line(source=False, longest_word=7) == "1. r1 ~20/7 Hi."
    assert " ~20 " in line()


def test_overlay_scales_boxes_from_the_work_image():
    image = Image.new("RGB", (200, 300), "white")
    out = overlay(image, (100, 150), [region()])  # the work image was half the size
    assert out.size == (200, 300)
    assert out.getpixel((20, 100)) != (255, 255, 255)  # the box's left edge, at x = 10 * 2


def test_pages_in_reading_order():
    names = ["ch2/10.png", "ch10/1.png", "ch2/2.png", "ch2/Cover.png", "ch2/1b.png"]
    ordered = sorted(names, key=lambda n: natural_key(Path(n)))
    assert ordered == ["ch2/1b.png", "ch2/2.png", "ch2/10.png", "ch2/Cover.png", "ch10/1.png"]


def book(tmp_path, *pages: str) -> Book:
    """A project of these pages, drafted."""
    for page in pages:
        (tmp_path / "in" / page).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "in" / page).touch()
    b = Book(tmp_path / "ws", tmp_path / "in")
    b.mark(list(pages), draft="drafted")
    return b


def test_a_strips_sections_are_its_pages_and_render_beside_it(tmp_path):
    b = book(tmp_path, "ch1/1.png", "ch1/strip.png")
    b.record_draft("ch1/strip.png", {"ch1/strip.png#1": {}, "ch1/strip.png#2": {}})
    assert b.pages == ["ch1/1.png", "ch1/strip.png#1", "ch1/strip.png#2"]
    assert b.is_drafted("ch1/strip.png#2") and b.file_of("ch1/strip.png#2") == "ch1/strip.png"
    assert b.output_path("ch1/strip.png") == b.out / "ch1/strip_translated.png"
    assert b.output_path("ch1/strip.png#2") == b.out / "sections/ch1/strip_2.png"
    b.record_draft("ch1/strip.png", {"ch1/strip.png": {}})  # drafted again, short enough now
    assert Book(b.dir, b.folder).pages == ["ch1/1.png", "ch1/strip.png"]


def test_tool_results_leave_out_what_says_nothing():
    untranslated = region(
        id="r2",
        kind="bubble",
        translation="",
        outcome="empty",
        font_size=None,
        problem="not translated",
        preset="dialogue",
        speaker=None,
    )
    assert agent_region(untranslated) == {
        "id": "r2",
        "kind": "bubble",
        "bbox": [10, 10, 60, 90],
        "outcome": "empty",
        "max_font": 20,
    }
    shout = region(kind="bubble", preset="shout", style={"preset": "shout"}, panel=0)
    assert "preset" not in agent_region(shout) and agent_region(shout)["panel"] == 0
    assert set(agent_region(region(kind="bubble", ocr="あ", fits=12, longest_word=5), drop=STATIC)) == {
        "id",
        "translation",
        "outcome",
        "font_size",
        "max_font",
    }


def test_an_edit_result_names_the_rest_of_the_pages_work_once():
    info = {
        "page": "001.jpg",
        "translated": 2,
        "regions_total": 4,
        "regions": [region(kind="bubble", problem="below minimum size")],
        "problems": {"r1": "below minimum size", "r3": "not translated", "r4": "small text: 9px"},
    }
    out = agent_page(info)
    assert out["translated"] == "2/4"
    assert out["regions"][0]["problem"] == "below minimum size"
    assert out["untranslated_elsewhere"] == ["r3"] and out["problems_elsewhere"] == {"r4": "small text: 9px"}
    assert "reviews" not in out and "size" not in out


def test_each_role_reads_its_own_part_of_the_playbook():
    playbook = tools.playbook
    full, translator, letterer = playbook("coordinator"), playbook("translator"), playbook("letterer")
    assert "## Translator" in translator and "## Writing for the bubble" in translator
    assert "## Lettering" not in translator and "## Letterer" not in translator
    assert "## Letterer" in letterer and "## Lettering" in letterer and "## Reading the outcomes" in letterer
    assert "## Translator" not in letterer and "## Coordinator" not in letterer
    assert len(letterer) < 0.8 * len(full) and len(translator) < 0.6 * len(full)
    editor = playbook("editor")  # text only: how English reads, not how it is lettered
    assert "## Editor" in editor and "## Natural English" in editor and "## Natural English" in translator
    assert "## Natural English" not in letterer and "## Lettering" not in editor
    assert len(editor) < 0.4 * len(full)


def test_the_tool_list_is_lean():
    from mcp import Client

    class NoStudio:
        projects: dict = {}

    async def listed():
        async with Client(tools.build(NoStudio())) as c:  # type: ignore[arg-type]
            return (await c.list_tools()).tools

    names = {t.name: t for t in asyncio.run(listed())}
    assert {"start_pages", "view_regions", "view_pages", "set_script", "release_pages"} <= set(names)
    gone = {"claim_page", "get_context", "get_glossary", "set_style", "view_region", "release_page"}
    assert not gone & set(names)
    assert '"title"' not in json.dumps([t.input_schema for t in names.values()])


def test_a_workers_calls_keep_all_its_claims(tmp_path):
    b = book(tmp_path, "1.png", "2.png", "3.png")
    b.claim(["1.png", "2.png"], "w")
    b.claim(["3.png"], "other")
    old = time.time() - 600
    b.claims = {page: (who, old) for page, (who, _) in b.claims.items()}
    b.renew("w")
    assert b.claims["1.png"][1] > old and b.claims["2.png"][1] > old and b.claims["3.png"][1] == old
    with pytest.raises(ValueError, match="claimed by other"):
        b.may_edit("3.png", "w")
    with pytest.raises(ValueError, match="claimed by other"):
        b.claim(["1.png", "3.png"], "w")
    assert b.claim(["1.png", "3.png"], "w", take_over=True) == ["other"]


def test_page_notes_go_to_their_page(tmp_path):
    p = book(tmp_path, "1.png", "2.png")
    p.update_notes("Characters: ...", "replace")
    p.update_notes("r3 reads あと, not おと", "replace", page="2.png")
    p.update_notes("link r1+r2", "append", page="2.png")
    assert p.notes().strip() == "Characters: ..."
    assert p.page_notes() == {"2.png": "r3 reads あと, not おと\nlink r1+r2"}
    p.update_notes("", "replace", page="2.png")
    assert p.page_notes() == {}
    with pytest.raises(ValueError, match="no page"):
        p.update_notes("x", "replace", page="9.png")


def test_the_agent_definitions_name_real_tools():
    """docs/agents: the translator's and letterer's tool lists are tools the studio has."""
    from mcp import Client

    class NoStudio:
        projects: dict = {}

    async def listed():
        async with Client(tools.build(NoStudio())) as c:  # type: ignore[arg-type]
            return {t.name for t in (await c.list_tools()).tools}

    names = asyncio.run(listed())
    root = Path(__file__).resolve().parent.parent / "docs/agents"
    for f in sorted(root.glob("*.md")):
        listed_tools = next(line for line in f.read_text().splitlines() if line.startswith("tools:"))
        wanted = {t.strip().removeprefix("mcp__mangatl-studio__") for t in listed_tools[6:].split(",")}
        assert wanted <= names, (f.name, wanted - names)


def test_hints_flag_text_touching_its_bubble_and_short_text_left_small():
    assert hint_of(region(kind="bubble", margin=0.0, fill=0.5)) == "touches the edge"
    assert hint_of(region(kind="bubble", margin=4.0, fill=0.5)) is None
    assert hint_of(region(kind="outside", margin=0.0, fill=0.5)) is None  # text on the art: no edge
    assert hint_of(region(kind="bubble", margin=9.0, fill=0.1)) == "fills 10% at full size"


def test_line_breaks_that_cost_size_are_said_even_beside_aproblem_of():
    small = region(kind="bubble", font_size=10, margin=0.0)
    assert hint_of(small, auto_font=18, has_problem=True) == "without line breaks: 18px"
    assert hint_of(small, has_problem=True) is None  # one thing at a time otherwise


def test_the_consistency_pass_reads_a_sentence_across_linked_bubbles_and_line_breaks():
    """Run 3: three false warnings, a name broken by \\n and a term whose source and English sat
    in different halves of a linked sentence."""
    regions = [
        ("001", {"id": "r1", "ocr": "トルティ", "translation": "Mister", "linked_with": ["r2"]}),
        ("001", {"id": "r2", "ocr": "ヤーノ様", "translation": "Tortiyano!", "linked_with": ["r1"]}),
        ("001", {"id": "r3", "ocr": "毒だ", "translation": "It's\nnerve\npoison"}),
    ]
    assert sentences(regions) == [
        ("001", "r1+r2", "トルティヤーノ様", "Mister Tortiyano!"),
        ("001", "r3", "毒だ", "It's nerve poison"),
    ]


def test_a_page_is_released_only_after_a_look_since_the_last_change(tmp_path):
    """Run 6: a letterer lettered six pages and never looked at one of them."""
    b = book(tmp_path, "1.png", "2.png")

    def checked(*calls):
        b.activity = []
        for tool, *other in calls:
            entry = {"worker": "w1", "page": "1.png", "ok": True, **(other[0] if other else {})}
            b.log(entry["worker"], tool, entry["page"], entry["ok"], "", time.time())
        return b.checked("1.png", "w1")

    assert not checked()
    assert not checked(("set_translations",))
    assert checked(("view_page",), ("set_translations",), ("view_page",))
    assert not checked(("view_page",), ("fix_regions",))
    assert not checked(("set_translations",), ("view_page", {"worker": "w2"}))
    assert not checked(("set_translations",), ("view_page", {"page": "2.png"}))
    assert checked(("view_page",), ("set_translations", {"ok": False}))
    b.claim(["1.png"], "w1")
    b.release({"1.png": "done"}, "w1")
    assert b.page("1.png")["state"] == "translated" and b.claimed_by("1.png") is None
    assert b.page("1.png")["reports"][0]["text"] == "done"
