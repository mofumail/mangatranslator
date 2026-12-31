"""The studio's pieces that need no models: what counts as a problem, overlays, project ids, page
order, where strips' sections go, what tool results show, claims, page notes, and the loop between
the critic and the letterers."""

import asyncio
import json
import re
import time
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from mangatl.studio import tools  # noqa: E402
from mangatl.studio.book import Book, even_share, natural_key  # noqa: E402, even_share
from mangatl.studio.images import overlay  # noqa: E402
from mangatl.studio.report import (  # noqa: E402
    STATIC,
    agent_page,
    agent_region,
    consistency,
    fixed_page,
    for_the_words,
    hint_of,
    longest_word,
    plainly_wrong,
    problem_of,
    script_page,
    sentences,
    words_left,
)
from mangatl.typeset.style import LetterStyle  # noqa: E402
from mangatl.typeset.text import bad_breaks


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
    assert problem_of(region(kind="bubble", font_size=10)) == "tiny text: 10px of 20px"
    assert problem_of(region(kind="bubble", font_size=12)) == "small text: 12px of 20px"
    loud = region(kind="bubble", font_size=27, max_font=66)  # run 10, 011: a shout bigger than speech
    assert problem_of(loud, None, 22) is None and problem_of(loud, None, 30) == "tiny text: 27px of 66px"
    assert problem_of(region(kind="bubble"), {"rewrapped": True}) == "line breaks re-wrapped"
    assert problem_of(region(kind="bubble"), {"crosses": True}) == "crosses the outline"
    assert problem_of(region(kind="outside", font_size=10)) is None  # its cap is only a ceiling
    assert problem_of(region(kind="outside"), {"covers": ["r2", "r5"]}) == "covers r2, r5"
    assert problem_of(region(kind="outside"), {"off_page": True}) == "runs off the page"


def test_only_what_is_plainly_wrong_is_rejected_without_a_critic():
    small = problem_of(region(font_size=10), {"crosses": True})
    assert plainly_wrong(small) == "crosses the outline"
    assert plainly_wrong("covers r2") == "covers r2"
    assert plainly_wrong("doesn't fit, original kept") == "doesn't fit, original kept"
    for judged in (
        "small text: 12px of 20px",
        "tiny text: 10px of 20px",
        "quiet: 9px long, source 90px",
        "line breaks re-wrapped",
        "not translated",
        None,
    ):
        assert plainly_wrong(judged) is None


def test_small_text_is_left_out_for_those_who_write_the_words():
    both = str(problem_of(region(kind="bubble", font_size=12), {"crosses": True}))
    assert both == "crosses the outline; small text: 12px of 20px"
    assert for_the_words(both) == "crosses the outline"
    assert for_the_words("small text: 12px of 20px") is None
    assert for_the_words("below minimum size") == "below minimum size"
    # but for what only other words solve
    assert for_the_words("tiny text: 10px of 20px") == "tiny text: 10px of 20px"


def test_the_translator_hears_only_what_its_words_solve():
    """Run 11: told of `quiet` effects, the translator sized them for nine turns, at 150-200k each."""
    quiet = problem_of(region(kind="outside"), {"quiet": (113, 521)})
    assert quiet == "quiet: 113px long, source 521px"
    problems = {"r1": quiet, "r2": quiet, "r3": "tiny text: 10px of 20px", "r4": "small text: 12px of 20px"}
    info = {"translated": 4, "regions_total": 4, "problems": problems, "regions": []}
    assert words_left(info, links=False)["problems"] == {"r3": problems["r3"]}
    assert for_the_words(quiet) is None  # the editor writes words alone


def test_the_longest_word_follows_the_bubbles_width_and_its_lettering():
    font, normal = "Comic Neue", LetterStyle()
    plain = longest_word(120, 20, normal, font)
    assert 8 <= plain <= 14
    assert longest_word(60, 20, normal, font) == pytest.approx(plain / 2, abs=1)
    assert longest_word(120, 40, normal, font) == pytest.approx(plain / 2, abs=1)
    assert longest_word(120, 20, LetterStyle(caps=True), font) < plain  # capitals are wider
    assert longest_word(1, 20, normal, font) == 1


def test_a_blank_piece_of_an_effect_is_no_work_left():
    piece = region(kind="outside", translation="", outcome="empty")
    assert problem_of(piece) == "not translated" and problem_of(piece, {"piece_of": "r9"}) is None


def test_a_script_line_gives_a_narrow_bubbleslongest_word():
    """ "HOPELESS" was within its bubble's ~N and wider than the bubble: the script says both, to the
    translator and to the editor, and only where the width limits the words."""

    def line(source=True, **kw):
        r = region(ocr="絶望的", fits=20, problem="small text: 10px of 20px", **kw)
        info = {"page": "1", "state": "drafted", "translated": 1, "regions_total": 1, "regions": [r]}
        flags = "problems" if source else "words"
        return script_page(info, budgets=True, source=source, flags=flags)[-1]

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
        "problems": {
            "r1": "below minimum size",
            "r3": "not translated",
            "r4": "small text: 9px",
            "r5": "covers r1",
        },
    }
    out = agent_page(info)
    assert out["translated"] == "2/4"
    assert out["regions"][0]["problem"] == "below minimum size"
    # r4 is for a critic to judge: named here, a letterer would rework what was accepted
    assert out["untranslated_elsewhere"] == ["r3"] and out["problems_elsewhere"] == {"r5": "covers r1"}
    assert "reviews" not in out and "size" not in out


def test_each_role_reads_its_own_part_of_the_playbook():
    parts = {role: tools.playbook(role) for role in tools.ROLE_SECTIONS}
    for role, part in parts.items():
        assert f"## {role.capitalize()}\n" in part
        assert not [r for r in parts if r != role and f"## {r.capitalize()}\n" in part]
        assert len(part) < 0.6 * len(tools.PLAYBOOK)
    # the coordinator's and the critic's are re-read on the most expensive turns
    assert len(parts["coordinator"]) < 3500 and len(parts["critic"]) < 5000
    assert "## Writing for the bubble" in parts["translator"] and "## Lettering" not in parts["translator"]
    assert "## Reading the outcomes" not in parts["translator"]  # run 11: it lettered the chapter
    assert "## Lettering" in parts["letterer"] and "## Reading the outcomes" in parts["letterer"]
    # text only: how English reads, not how it is lettered
    assert "## Natural English" in parts["editor"] and "## Natural English" in parts["translator"]
    assert "## Natural English" not in parts["letterer"] and "## Lettering" not in parts["editor"]


def test_the_playbook_names_real_tools_and_agents():
    root = Path(__file__).resolve().parent.parent / "docs/agents"
    agents = {f.stem for f in root.glob("*.md")}
    assert set(re.findall(r"manga-[a-z]+", tools.PLAYBOOK)) <= agents
    called = set(re.findall(r"`([a-z]+_[a-z_]+)\(", tools.PLAYBOOK))
    names = set(listed_tools())
    assert called <= names, called - names


def listed_tools() -> dict:
    """The studio's tools, as an MCP client lists them."""
    from mcp import Client

    class NoStudio:
        projects: dict = {}

    async def listed():
        async with Client(tools.build(NoStudio())) as c:  # type: ignore[arg-type]
            return {t.name: t for t in (await c.list_tools()).tools}

    return asyncio.run(listed())


def test_the_tool_list_is_lean():
    listed = listed_tools()
    loop = {"start_chapter", "start_review", "review", "start_fixes", "finish_fixes"}
    assert loop | {"view_regions", "view_pages", "set_script", "redraft"} <= set(listed)
    gone = {"open_project", "draft", "start_pages", "release_pages", "review_pages", "claim_page"}
    assert not gone & set(listed)
    assert '"title"' not in json.dumps([t.input_schema for t in listed.values()])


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
    b.let_go("other")  # it returned without handing its page back
    b.claim(["1.png", "3.png"], "w")
    assert b.held("w") == ["1.png", "2.png", "3.png"] and b.held("other") == []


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
    """docs/agents: the tools and subagents they list exist."""
    names = set(listed_tools())
    root = Path(__file__).resolve().parent.parent / "docs/agents"
    files = sorted(root.glob("*.md"))
    for f in files:
        wanted = next(line for line in f.read_text().splitlines() if line.startswith("tools:"))[6:]
        if subagents := re.search(r"Agent\(([^)]*)\), ", wanted):
            assert {a.strip() for a in subagents[1].split(",")} == {
                other.stem for other in files if other != f
            }
            wanted = wanted.replace(subagents[0], "")
        wanted = {t.strip().removeprefix("mcp__mangatl-studio__") for t in wanted.split(",")}
        assert wanted <= names, (f.name, wanted - names)


def test_hints_flag_text_touching_its_bubble_and_short_text_left_small():
    assert hint_of(region(kind="bubble", margin=0.0, fill=0.5)) == "touches the edge"
    assert hint_of(region(kind="bubble", margin=4.0, fill=0.5)) is None
    assert hint_of(region(kind="outside", margin=0.0, fill=0.5)) is None  # text on the art: no edge
    assert hint_of(region(kind="bubble", margin=9.0, fill=0.1)) == "fills 10% at full size"
    assert hint_of(region(kind="outside"), {"off_panel": True}) == "crosses its panel's border"


def test_line_breaks_that_cost_size_are_said_even_beside_aproblem_of():
    small = region(kind="bubble", font_size=10, margin=0.0)
    assert hint_of(small, {"auto_font": 18}, has_problem=True) == "without line breaks: 18px"
    assert hint_of(small, has_problem=True) is None  # one thing at a time otherwise


def test_the_consistency_pass_reads_a_sentence_across_linked_bubbles_and_line_breaks():
    """Run 3: three false warnings, a name broken by \\n and a term whose source and English sat
    in different halves of a linked sentence."""
    regions = [
        ("001", {"id": "r1", "ocr": "トルティ", "translation": "Mister", "linked_with": ["r2"]}),
        ("001", {"id": "r2", "ocr": "ヤーノ様", "translation": "Tortiyano!", "linked_with": ["r1"]}),
        ("001", {"id": "r3", "ocr": "毒だ", "translation": "It's\nnerve\npoison"}),
        ("001", {"id": "r4", "ocr": "転移者", "translation": "vital\nother-\nworlder--"}),
    ]
    assert sentences(regions) == [
        ("001", "r1+r2", "トルティヤーノ様", "Mister Tortiyano!"),
        ("001", "r3", "毒だ", "It's nerve poison"),
        ("001", "r4", "転移者", "vital other-worlder--"),
    ]


def test_a_term_broken_over_two_lines_is_still_the_term():
    """Run 11: "other-/worlder" was reported missing."""
    glossary = [
        {"source": "転移者", "english": "other-worlder"},
        {"source": "失格", "english": "disqualified"},
    ]
    page = {"page": "011", "regions": []}
    for rid, ocr, text in (("r1", "転移者", "Other-\nworlder--"), ("r2", "失格", "disquali-\nfied!")):
        page["regions"].append({"id": rid, "ocr": ocr, "translation": text, "kind": "bubble", "speaker": "A"})
    assert consistency(glossary, [page])["glossary_missing"] == []
    page["regions"][0]["translation"] = "traveller"
    assert len(consistency(glossary, [page])["glossary_missing"]) == 1


def test_a_rejected_region_goes_round_until_it_is_accepted(tmp_path):
    b = book(tmp_path, "1.png", "2.png", "3.png")
    with pytest.raises(ValueError, match="start_review first"):
        b.review({}, "critic")
    b.claim(["1.png", "2.png"], "critic")
    with pytest.raises(ValueError, match="not in your review"):
        b.review({"3.png": {"r1": "tiny"}}, "critic")
    with pytest.raises(ValueError, match="say what to change on r1"):
        b.review({"1.png": {"r1": " "}}, "critic")
    verdict = {"1.png": {"r1": "tiny", "r2": "covers a face"}}
    assert b.review(verdict, "critic") == {"1.png": "rejected", "2.png": "approved"}
    assert b.held("critic") == []
    assert b.page("1.png")["reviews"][0]["notes"] == "r1: tiny\nr2: covers a face"

    # a letterer: what it neither changed nor explains isn't handed back
    assert list(b.to_fix()) == ["1.png"] and set(b.to_fix()["1.png"]) == {"r1", "r2"}
    b.claim(["1.png"], "letterer")
    assert b.to_fix() == {}  # it has it
    b.edited("1.png", ["r1", "r7"])
    with pytest.raises(ValueError, match="1.png: r2 not changed"):
        b.finish_fixes({}, "letterer")
    assert b.finish_fixes({"1.png": "r2: no other place for it"}, "letterer") == ["1.png"]
    assert b.page("1.png")["state"] == "fixed" and b.claimed_by("1.png") is None
    assert b.page("1.png")["reports"][0]["text"] == "r2: no other place for it"

    # two rounds of fixes, then it is the user's
    for round_ in (2, 3):
        b.claim(["1.png"], "critic")
        b.review({"1.png": {"r2": "still"}}, "critic")
        assert bool(b.to_fix()) == (round_ == 2)
        assert "edited" not in b.page("1.png")["rejected"]["r2"]
    # drafted again: a new page
    b.record_draft("1.png", {"1.png": {}})
    assert b.page("1.png")["rejected"] == {} and b.page("1.png")["rounds"] == 0


def test_letterers_share_the_rejected_regions():
    """The critic loop's first run: one letterer got 4 regions, the other 21."""
    assert even_share(24, 24) == 24 and even_share(25, 24) == 12.5 and even_share(0, 24) == 0


def test_batches_are_even_and_leave_nothing(tmp_path):
    names = [f"{k:02}.png" for k in range(1, 18)]
    b = book(tmp_path, *names)
    b.claim(names, "critic")
    many = {f"r{k}": "tiny" for k in range(4)}
    b.review(
        {name: many if name == names[-1] else {"r1": "tiny"} for name in names[1:]}
        | {names[0]: {f"r{k}": "x" for k in range(6)}},
        "critic",
    )
    first = b.batch_to_fix()
    b.claim(first, "letterer-1")
    second = b.batch_to_fix()
    b.claim(second, "letterer-2")
    assert sorted(first + second) == names and b.batch_to_fix() == []
    sizes = [sum(len(b.page(p)["rejected"]) for p in batch) for batch in (first, second)]
    assert sum(sizes) == 25 and max(sizes) <= 13


def test_a_page_whose_art_changed_is_seen_whole_again(tmp_path):
    b = book(tmp_path, "1.png")
    b.claim(["1.png"], "critic")
    b.review({"1.png": {"r1": "leftover Japanese"}}, "critic")
    b.edited("1.png", ["r1"], art=True)
    assert b.page("1.png")["art_changed"] and b.page("1.png")["rejected"]["r1"]["edited"]
    b.claim(["1.png"], "critic")
    b.review({}, "critic")
    assert not b.page("1.png")["art_changed"]


def test_words_broken_where_no_letterer_would_are_a_problem():
    """The critic loop's first run: A-/greed, would-/n't and To-/ge-/ther, to reach a size."""
    for text, broken in (
        ("A-\ngreed.", "A-/greed"),
        ("I\nwould-\nn't.", "would-/n't"),
        ("To-\nge-\nther,\nfor-\never.", "To-/ge-/ther"),
        ("**A-**\n**greed**", "A-/greed"),
    ):
        assert bad_breaks(text) == [broken]
    assert problem_of(region(translation="A-\ngreed.")) == "bad break: A-/greed"
    fine = (
        "Check-\nmate.",
        "B-\nb-\nbut",
        "I-\nI'm",
        "S-\nrank",
        "an A-\nrank",
        "X-\nray",
        "T-\nthat",
        "that other-\nworlder's",
        "mur-\ndered\n...!?",
        "other-\nworld-\ners",
    )
    assert not [text for text in fine if bad_breaks(text)]


def test_the_critic_checks_a_fix_against_what_it_asked():
    info = {"page": "1.png", "regions": [region(translation="An-\nnette", font_size=18, max_font=22)]}
    rejected = {"r1": {"why": "tiny"}, "page": {"why": "the sign is still Japanese"}}
    assert fixed_page(info, rejected, "r1: broken in two") == [
        "## 1.png",
        "r1: rejected: tiny → now An- / nette (18px of 22px)",
        "page: rejected: the sign is still Japanese",
        "letterer: r1: broken in two",
    ]
