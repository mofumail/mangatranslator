"""The studio over MCP, end to end on one om10 page: draft it, write the harness run's
translations through set_translations, and get exactly the harness run's page (with the studio's
lettering defaults off); then letter regions with styles and previews.

Needs the models, a GPU and a local harness run of om10 (see test_stages_gpu); skipped otherwise.
"""

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
pytest.importorskip("mcp")

from tests.test_stages_gpu import _source_project  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = "002.jpg"


def test_an_agent_translates_a_page_over_mcp(tmp_path):
    import numpy as np
    from mcp import Client
    from PIL import Image

    from mangatl.engine import Engine
    from mangatl.project.store import Project
    from mangatl.studio import tools
    from mangatl.studio.workspace import Studio

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    src = _source_project()
    if src is None:
        pytest.skip("no stored om10 project (run eval/harness.py run --sets om10)")
        raise AssertionError
    stored = Project(src, create=False).load_page(PAGE)
    expected = np.asarray(Image.open(stored.output or ""))
    translations = {r.id: r.translation or "" for r in stored.regions if r.order is not None}
    engine = Engine()
    # the pipeline's lettering, so the page can match the harness run
    plain = [
        "typesetting.presets={}",
        "typesetting.em_dash=false",
        "typesetting.synthetic_styles=false",
        "typesetting.grow_short_text=false",
        "typesetting.hyphenate_before_scaling=true",
    ]
    studio = Studio(engine, tmp_path / "ws", plain)
    server = tools.build(studio)

    async def run() -> dict:
        async with Client(server) as c:

            async def call(name: str, **args):
                result = await c.call_tool(name, args)
                text = next((x.text for x in result.content if x.type == "text"), "")
                return result, text

            _, text = await call("open_project", folder=str(ROOT / "eval/in/tojime_no_siora"))
            pid = json.loads(text)["project"]
            result, _ = await call("get_page", project=pid, page=PAGE)
            assert result.is_error  # not drafted yet
            await call("draft", project=pid, pages=[PAGE])
            _, text = await call("project_status", project=pid, wait_seconds=600)
            assert next(p for p in json.loads(text)["pages"] if p["page"] == PAGE)["draft"] == "drafted"

            # the translator's pass: the script for the page, then what still needs work
            _, text = await call("get_script", project=pid, pages=[PAGE])
            assert "(panel" in text and " ~" in text
            first, second = list(translations)[:2]
            script = {"translations": translations, "links": [[first, second]]}
            _, text = await call("set_script", project=pid, pages={PAGE: script}, worker="translator")
            done = json.loads(text)[PAGE]
            assert done["translated"] == f"{len(translations)}/{len(translations)}"
            assert "untranslated" not in done and done["links"] == [[first, second]]
            wrong = {PAGE: {"regions": {first: {"link": second}}}}
            result, text = await call("set_script", project=pid, pages=wrong, worker="translator")
            assert result.is_error and "links" in text  # sentences are linked with links, not a partner id
            unlink = {PAGE: {"links": [[first], [second]]}}
            _, text = await call("set_script", project=pid, pages=unlink, worker="translator")
            assert json.loads(text)[PAGE]["links"] == []

            _, text = await call("start_pages", project=pid, pages=[PAGE], worker="page-002")
            start = json.loads(text)
            assert [r["id"] for r in start["pages"][PAGE]["regions"]] == list(translations)
            result, _ = await call(
                "set_translations", project=pid, page=PAGE, translations={}, worker="intruder"
            )
            assert result.is_error  # claimed by someone else
            _, text = await call(
                "set_translations", project=pid, page=PAGE, translations=translations, worker="page-002"
            )
            info = json.loads(text)
            result, _ = await call("view_page", project=pid, page=PAGE)
            assert [x.type for x in result.content] == ["text", "image"]
            result, _ = await call("view_regions", project=pid, page=PAGE, regions=list(translations)[:3])
            assert [x.type for x in result.content] == ["text", "image"]
            result, text = await call("view_page", project=pid, page=PAGE, layer="review")
            assert [x.type for x in result.content] == ["text", "image"], text
            result, _ = await call("view_pages", project=pid)
            assert [x.type for x in result.content] == ["image"]
            out = Path(json.loads((await call("project_status", project=pid))[1])["output"])
            same = np.array_equal(np.asarray(Image.open(out / "002_translated.png")), expected)

            # lettering: a sheet, a style, a preview
            _, text = await call(
                "set_style_sheet", project=pid, presets={"shout": {"bold": True, "scale": 1.3}}
            )
            assert "shout" in json.loads(text)["presets"]
            rid = next(iter(translations))
            result, text = await call(
                "set_translations",
                project=pid,
                page=PAGE,
                styles={rid: {"preset": "shout", "align": "left"}},
                worker="page-002",
            )
            assert not result.is_error, text
            styled = json.loads(text)["regions"][0]
            assert styled["style"] == {"preset": "shout", "align": "left"}
            assert {"fill", "margin", "lines"} <= set(styled) and "ocr" not in styled
            result, _ = await call(
                "set_translations", project=pid, page=PAGE, styles={rid: {"font": "Nope"}}, worker="page-002"
            )
            assert result.is_error  # no such font
            result, text = await call(
                "preview_region",
                project=pid,
                page=PAGE,
                region=rid,
                variants=[{"style": {"scale": 1.5}}, {"text": "Hm."}],
            )
            assert [x.type for x in result.content] == ["text", "image"] and len(json.loads(text)) == 2
            _, text = await call("get_page", project=pid, page=PAGE)
            assert next(r for r in json.loads(text)["regions"] if r["id"] == rid)["style"] == {
                "preset": "shout",
                "align": "left",
            }
            await call("release_pages", project=pid, worker="page-002", reports={PAGE: "done"})
            await workflow(call, pid, list(translations))
            return {**info, "same_as_harness": same}

    async def workflow(call, pid: str, ids: list[str]) -> None:
        """The coordinator's and workers' bookkeeping (#31)."""
        a, b, c = ids[1], ids[2], ids[3]
        # a touch-up doesn't claim; reports accumulate; reviews set the page's state
        result, _ = await call(
            "set_translations", project=pid, page=PAGE, translations={a: "Fixed."}, worker="coordinator"
        )
        assert not result.is_error
        await call(
            "review_page", project=pid, page=PAGE, verdict="changes_requested", notes="Make it rougher."
        )
        await call("update_notes", project=pid, text="r1 is a pun", page=PAGE)
        _, text = await call("start_pages", project=pid, pages=[PAGE], worker="page-002b")
        start = json.loads(text)
        page = start["pages"][PAGE]
        assert page["state"] == "in_progress" and page["reviews"][-1]["notes"] == "Make it rougher."
        assert start["page_notes"] == {PAGE: "r1 is a pun"}
        await call("release_pages", project=pid, worker="page-002b", reports={PAGE: "rougher now"})
        _, text = await call("get_page", project=pid, page=PAGE)
        assert [r["text"] for r in json.loads(text)["reports"]] == ["done", "rougher now"]

        # speaker, source, dismissal, link; counts agree between get_page and project_status
        await call("set_translations", project=pid, page=PAGE, translations={c: ""}, worker="coordinator")
        _, text = await call(
            "annotate_regions",
            project=pid,
            page=PAGE,
            regions={
                a: {"speaker": "Thug", "link": "s1"},
                b: {"source": "直した", "link": "s1"},
                c: {"dismissed": "speed lines"},
            },
            worker="coordinator",
        )
        got = {r["id"]: r for r in json.loads(text)["regions"]}
        assert got[a]["speaker"] == "Thug" and got[a]["linked_with"] == [b]
        assert got[c]["outcome"] == "dismissed" and "problem" not in got[c]
        _, text = await call("get_page", project=pid, page=PAGE)
        page = json.loads(text)
        assert next(r for r in page["regions"] if r["id"] == b)["ocr"] == "直した"
        _, text = await call("project_status", project=pid)
        entry = next(e for e in json.loads(text)["pages"] if e["page"] == PAGE)
        open_work = [r for r in page["regions"] if r.get("problem") or r["outcome"] == "empty"]
        assert entry["problems"] == len(open_work) and entry["dismissed"] == 1

        # reading order, script, glossary, history, export
        order = [r["id"] for r in page["regions"]]
        _, text = await call("set_order", project=pid, page=PAGE, order=order[::-1], worker="coordinator")
        assert json.loads(text)["order"] == order[::-1]
        _, text = await call("get_script", project=pid, speaker="thug")
        assert "[Thug]" in text and text.count("\n") == 1  # the page heading and one line
        await call(
            "set_translations",
            project=pid,
            page=PAGE,
            translations={a: "The Tortiyanos!"},
            worker="coordinator",
        )
        await call(
            "set_glossary",
            project=pid,
            entries=[{"source": "トルティヤーノ", "english": "Tortiyano", "kind": "name"}],
        )
        _, text = await call("check_consistency", project=pid)
        assert any("Tortiyanos" in v for v in json.loads(text)["variants"]["Tortiyano"])
        _, text = await call("region_history", project=pid, page=PAGE, region=a)
        assert [h["new"] for h in json.loads(text) if h["field"] == "translation"][-2:] == [
            "Fixed.",
            "The Tortiyanos!",
        ]
        _, text = await call("export_project", project=pid, cbz=True)
        out = json.loads(text)
        assert Path(out["script"]).exists() and Path(out["cbz"]).exists()
        assert any("not approved" in u for u in out["unresolved"])

    try:
        info = asyncio.run(run())
    finally:
        engine.close()
    assert info["translated"] == f"{len(translations)}/{len(translations)}"
    assert all(r["outcome"] in ("fit", "kept_original") for r in info["regions"]), info["regions"]
    project = next(iter(studio.projects.values()))
    assert [r["text"] for r in project.meta["pages"][PAGE]["reports"]] == ["done", "rougher now"]
    assert [a["tool"] for a in project.activity][:2] == ["open_project", "get_page"]
    assert info["same_as_harness"]


def test_a_long_strip_is_worked_section_by_section(tmp_path):
    """A webtoon-like strip (six om10 pages stacked) is drafted as sections; each is a page to
    the agent, its edits re-stitch the strip's page, and the export has the strip once."""
    import zipfile

    import numpy as np
    from mcp import Client
    from PIL import Image

    from mangatl.engine import Engine
    from mangatl.studio import tools
    from mangatl.studio.workspace import Studio

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    pages = [ROOT / f"eval/in/balloon_dream/00{n}.jpg" for n in (3, 4, 5)]
    pages += [ROOT / f"eval/in/tojime_no_siora/00{n}.jpg" for n in (2, 3, 4)]
    images = [Image.open(p).convert("RGB") for p in pages]
    strip = Image.new("RGB", (images[0].width, sum(im.height for im in images) + 60 * 5), "white")
    y = 0
    for im in images:
        strip.paste(im, (0, y))
        y += im.height + 60
    folder = tmp_path / "webtoon"
    folder.mkdir()
    strip.save(folder / "strip.png")

    engine = Engine()
    studio = Studio(engine, tmp_path / "ws")
    server = tools.build(studio)

    async def run() -> None:
        async with Client(server) as c:

            async def call(name: str, **args):
                result = await c.call_tool(name, args)
                text = next((x.text for x in result.content if x.type == "text"), "")
                assert not result.is_error, text
                return result, text

            _, text = await call("open_project", folder=str(folder))
            pid = json.loads(text)["project"]
            await call("draft", project=pid)
            _, text = await call("project_status", project=pid, wait_seconds=600)
            status = json.loads(text)
            sections = [p["page"] for p in status["pages"]]
            assert sections == ["strip.png#1", "strip.png#2"], status
            assert all(p["draft"] == "drafted" for p in status["pages"])
            out = Path(status["output"])
            stitched = out / "strip_translated.png"
            before = np.asarray(Image.open(stitched))
            assert before.shape[:2] == (strip.height, strip.width)

            # a section reads, renders and is viewed like a page
            _, text = await call("get_page", project=pid, page="strip.png#2")
            region = json.loads(text)["regions"][0]["id"]
            await call(
                "set_translations", project=pid, page="strip.png#2", translations={region: "Hey!"}, worker="w"
            )
            after = np.asarray(Image.open(stitched))
            assert not np.array_equal(before, after)  # the strip's page follows its sections
            parts = [np.asarray(Image.open(out / "sections" / f"strip_{n}.png")) for n in (1, 2)]
            assert np.array_equal(np.concatenate(parts, axis=0), after)
            result, _ = await call(
                "view_regions", project=pid, page="strip.png#2", regions=[region], layers=["original"]
            )
            assert [x.type for x in result.content] == ["text", "image"]
            _, text = await call("get_script", project=pid)
            assert "Hey!" in text and "strip.png#1" in text

            # redrafting a section redrafts its strip; the export has the strip as one page
            await call("draft", project=pid, pages=["strip.png#1"], redo=True)
            _, text = await call("project_status", project=pid, wait_seconds=600)
            assert [p["page"] for p in json.loads(text)["pages"]] == sections
            _, text = await call("export_project", project=pid, cbz=True)
            with zipfile.ZipFile(json.loads(text)["cbz"]) as z:
                assert z.namelist() == ["0001_strip.png"]

    try:
        asyncio.run(run())
    finally:
        engine.close()
