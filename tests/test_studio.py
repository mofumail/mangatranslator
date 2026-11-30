"""The studio's pieces that need no models: what counts as a problem, overlays, project ids, page
order, where strips' sections go, what tool results show, claims and page notes."""

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from mangatl.studio.workspace import (  # noqa: E402
    STATIC,
    StudioProject,
    _hint,
    _natural_key,
    _problem,
    _slug,
    agent_page,
    agent_region,
    overlay,
)


def region(**kw):
    return {
        "id": "r1",
        "order": 1,
        "bbox": [10, 10, 60, 90],
        "translation": "Hi.",
        "outcome": "fit",
        "font_size": 20,
        "max_font": 20,
        **kw,
    }


def test_problems_an_agent_must_fix():
    assert _problem(region()) is None
    assert _problem(region(translation="")) == "not translated"
    assert "minimum font size" in str(_problem(region(outcome="below_min_font")))
    assert "Japanese lettering was put back" in str(_problem(region(outcome="kept_original_no_fit")))
    assert _problem(region(outcome="kept_original")) is None  # on purpose (a labelled SFX)
    small = str(_problem(region(kind="bubble", font_size=10)))
    assert small.startswith("small text") and "line breaks" not in small
    broken = str(_problem(region(kind="bubble", font_size=10, translation="ONE\nTWO")))
    assert "line breaks" in broken  # kept as written: fewer breaks before fewer words
    assert "re-wrapped" in str(_problem(region(kind="bubble"), rewrapped=True))
    assert _problem(region(kind="outside", font_size=10)) is None  # its cap is only a ceiling


def test_overlay_scales_boxes_from_the_work_image():
    image = Image.new("RGB", (200, 300), "white")
    out = overlay(image, (100, 150), [region()])  # the work image was half the size
    assert out.size == (200, 300)
    assert out.getpixel((20, 100)) != (255, 255, 255)  # the box's left edge, at x = 10 * 2


def test_project_ids_are_stable_and_distinct():
    assert _slug(Path("/a/My Manga ch.1")) == _slug(Path("/a/My Manga ch.1"))
    assert _slug(Path("/a/ch1")) != _slug(Path("/b/ch1"))
    assert _slug(Path("/a/My Manga ch.1")).startswith("My-Manga-ch-1-")


def test_pages_in_reading_order():
    names = ["ch2/10.png", "ch10/1.png", "ch2/2.png", "ch2/Cover.png", "ch2/1b.png"]
    ordered = sorted(names, key=lambda n: _natural_key(Path(n)))
    assert ordered == ["ch2/1b.png", "ch2/2.png", "ch2/10.png", "ch2/Cover.png", "ch10/1.png"]


def test_a_strips_sections_render_beside_its_page(tmp_path):
    p = object.__new__(StudioProject)  # output paths need only the out folder
    p.out = tmp_path / "out"
    assert p.output_path("ch1/strip.png") == tmp_path / "out/ch1/strip_translated.png"
    assert p.output_path("ch1/strip.png#2") == tmp_path / "out/sections/ch1/strip_2.png"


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
    assert set(agent_region(region(kind="bubble", ocr="あ", fits=12), drop=STATIC)) == {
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
        "regions": [region(kind="bubble", problem="text only fits below the minimum font size")],
        "problems": [
            "r1: text only fits below the minimum font size",
            "r3: not translated",
            "r4: small text: 9px",
        ],
    }
    out = agent_page(info)
    assert out["translated"] == "2/4"
    assert out["regions"][0]["problem"].startswith("text only fits")
    assert out["untranslated_elsewhere"] == ["r3"] and out["problems_elsewhere"] == {"r4": "small text: 9px"}
    assert "reviews" not in out and "size" not in out


def test_each_role_reads_its_own_part_of_the_playbook():
    from mangatl.studio.tools import playbook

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

    from mangatl.studio import tools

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


def bare_project(tmp_path, pages):
    p = object.__new__(StudioProject)  # claims and notes need only the metadata
    p.dir, p.id, p.lock, p.claims, p.pages = tmp_path, "test", threading.RLock(), {}, pages
    p.meta = {"pages": {pid: {"draft": "drafted"} for pid in pages}}
    return p


def test_a_workers_calls_keep_all_its_claims(tmp_path):
    p = bare_project(tmp_path, ["1", "2", "3"])
    p.claim("1", "w")
    p.claim("2", "w")
    p.claim("3", "other")
    old = time.time() - 600
    p.claims = {pid: (who, old) for pid, (who, _) in p.claims.items()}
    p.renew("w")
    assert p.claims["1"][1] > old and p.claims["2"][1] > old and p.claims["3"][1] == old
    with pytest.raises(ValueError, match="claimed by other"):
        p._may_edit("3", "w")


def test_page_notes_go_to_their_page(tmp_path):
    p = bare_project(tmp_path, ["1", "2"])
    p.update_notes("Characters: ...", "replace")
    p.update_notes("r3 reads あと, not おと", "replace", page="2")
    p.update_notes("link r1+r2", "append", page="2")
    assert p.notes().strip() == "Characters: ..."
    assert p.page_notes() == {"2": "r3 reads あと, not おと\nlink r1+r2"}
    p.update_notes("", "replace", page="2")
    assert p.page_notes() == {}
    with pytest.raises(ValueError, match="no page"):
        p.update_notes("x", "replace", page="9")


def test_the_agent_definitions_name_real_tools():
    """docs/agents: the translator's and letterer's tool lists are tools the studio has."""
    from mcp import Client

    from mangatl.studio import tools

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
    assert "touches" in str(_hint(region(kind="bubble", margin=0.0, fill=0.5)))
    assert _hint(region(kind="bubble", margin=4.0, fill=0.5)) is None
    assert _hint(region(kind="outside", margin=0.0, fill=0.5)) is None  # text on the art: no edge
    assert "bigger scale" in str(_hint(region(kind="bubble", margin=9.0, fill=0.1)))


def test_the_consistency_pass_reads_a_sentence_across_linked_bubbles_and_line_breaks():
    """Run 3: three false warnings, a name broken by \\n and a term whose source and English sat
    in different halves of a linked sentence."""
    from mangatl.studio.workspace import sentences

    regions = [
        ("001", {"id": "r1", "ocr": "トルティ", "translation": "Mister", "linked_with": ["r2"]}),
        ("001", {"id": "r2", "ocr": "ヤーノ様", "translation": "Tortiyano!", "linked_with": ["r1"]}),
        ("001", {"id": "r3", "ocr": "毒だ", "translation": "It's\nnerve\npoison"}),
    ]
    assert sentences(regions) == [
        ("001", "r1+r2", "トルティヤーノ様", "Mister Tortiyano!"),
        ("001", "r3", "毒だ", "It's nerve poison"),
    ]


def test_a_page_is_released_only_after_a_look_since_the_last_change():
    """Run 6: a letterer lettered six pages and never looked at one of them."""
    import threading
    from types import SimpleNamespace

    from mangatl.studio.workspace import StudioProject

    def entry(tool, page="001.jpg", worker="w1", ok=True):
        return {"tool": tool, "page": page, "worker": worker, "ok": ok}

    def checked(*entries):
        p = SimpleNamespace(lock=threading.RLock(), activity=list(entries))
        return StudioProject._checked(p, "001.jpg", "w1")  # type: ignore[arg-type]

    assert not checked()
    assert not checked(entry("set_translations"))
    assert checked(entry("view_page"), entry("set_translations"), entry("view_page"))
    assert not checked(entry("view_page"), entry("fix_regions"))
    assert not checked(entry("set_translations"), entry("view_page", worker="w2"))
    assert not checked(entry("set_translations"), entry("view_page", page="002.jpg"))
    assert checked(entry("view_page"), entry("set_translations", ok=False))
