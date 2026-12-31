"""The studio over MCP, end to end on one om10 page: draft it, write the harness run's
translations through set_translations, and get exactly the harness run's page (with the studio's
lettering defaults off); then letter regions with styles and previews.

Needs the models, a GPU and a local harness run of om10 (see test_pipeline_gpu); skipped otherwise.
"""

import asyncio
import json
import re
import shutil
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
pytest.importorskip("mcp")

import numpy as np  # noqa: E402
from mcp import Client  # noqa: E402
from PIL import Image  # noqa: E402

from eval.harness import PLAIN  # noqa: E402
from mangatl.engine import Engine  # noqa: E402
from mangatl.pipeline.work import load  # noqa: E402
from mangatl.project.store import Project  # noqa: E402
from mangatl.studio import tools  # noqa: E402
from mangatl.studio.book import StudioError  # noqa: E402
from mangatl.studio.workspace import Studio  # noqa: E402
from mangatl.typeset.page import render  # noqa: E402
from tests.test_pipeline_gpu import PAGE, ROOT, source_project  # noqa: E402


@pytest.fixture
def engine():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    engine = Engine(ROOT / "models")
    yield engine
    engine.close()


def written(project, page: str) -> np.ndarray:
    """The page's render, which the project file alone gives again."""
    out = np.asarray(Image.open(project.output_path(page)).convert("RGBA"))
    rebuilt, _ = render(load(project.store, page, project.engine.models()))
    assert np.array_equal(np.asarray(rebuilt), out)
    return out


def test_an_agent_translates_a_page_over_mcp(engine, tmp_path):
    stored = Project(source_project(), create=False).load_page(PAGE)
    expected = np.asarray(Image.open(stored.output or "").convert("RGBA"))
    translations = {r.id: r.translation for r in stored.regions}
    studio = Studio(engine, tmp_path / "ws", PLAIN)  # the harness's lettering, so the page can match
    server = tools.build(studio)
    folder = tmp_path / "chapter"
    folder.mkdir()
    shutil.copy(ROOT / "eval/in/tojime_no_siora" / PAGE, folder)

    async def run() -> dict:
        async with Client(server) as c:

            async def call(name: str, **args):
                result = await c.call_tool(name, args)
                text = next((x.text for x in result.content if x.type == "text"), "")
                return result, text

            _, text = await call("start_chapter", folder=str(folder), wait_seconds=0)
            started = json.loads(text)
            pid = started["project"]
            assert started["page_names"] == [PAGE] and started["still_drafting"] == 1
            result, _ = await call("get_page", project=pid, page=PAGE)
            assert result.is_error  # not drafted yet
            _, text = await call("project_status", project=pid, wait_seconds=600)
            assert json.loads(text)["to translate"] == 1 and "still_drafting" not in json.loads(text)

            # the translator's pass: the script for the page, then what still needs work
            _, text = await call("get_script", project=pid, pages=[PAGE])
            assert "(panel" in text and " ~" in text
            narrow = re.search(r"\. (r\d+)[^~\n]* ~(\d+)/(\d+) ", text)  # its longest word, where that limits
            assert narrow and int(narrow[3]) < min(10, int(narrow[2])), text
            _, text = await call("get_script", project=pid, pages=[PAGE], source=False)
            assert f"~{narrow[2]}/{narrow[3]} " in text  # the editor sees it too
            _, text = await call("get_page", project=pid, page=PAGE)
            region = next(r for r in json.loads(text)["regions"] if r["id"] == narrow[1])
            assert (region["fits"], region["longest_word"]) == (int(narrow[2]), int(narrow[3]))
            first, second = list(translations)[:2]
            script = {"translations": translations, "links": [[first, second]]}
            _, text = await call("set_script", project=pid, pages={PAGE: script}, worker="translator")
            done = json.loads(text)[PAGE]
            assert done["translated"] == f"{len(translations)}/{len(translations)}"
            assert "untranslated" not in done and done["links"] == [[first, second]]
            wrong = {
                PAGE: {
                    "regions": {first: {"link": second}},
                    "presets": {first: "loud"},
                    "styles": {first: {"size": 40}},
                }
            }
            _, text = await call("set_script", project=pid, pages=wrong, worker="translator")
            ignored = "; ".join(json.loads(text)[PAGE]["ignored"])  # the rest of the call counts
            assert "the page's links" in ignored and "'loud'" in ignored and "styles" in ignored
            unlink = {PAGE: {"links": [[first], [second]]}}
            _, text = await call("set_script", project=pid, pages=unlink, worker="translator")
            assert json.loads(text)[PAGE]["links"] == []
            # small text is the letterers' to solve: the translator's result and the editor's
            # script leave it out, the letterers and the coordinator see it
            big = "r3"  # the page's biggest bubble: three times its line comes out small, and fits
            crowded = {PAGE: {"translations": {big: " ".join([translations[big]] * 3)}}}
            _, text = await call("set_script", project=pid, pages=crowded, worker="translator")
            assert "problems" not in json.loads(text)[PAGE]
            _, text = await call("get_page", project=pid, page=PAGE)
            assert next(r for r in json.loads(text)["regions"] if r["id"] == big)["problem"].startswith(
                "small text"
            )
            _, text = await call("get_script", project=pid, pages=[PAGE])
            assert "small text" in text
            _, text = await call("get_script", project=pid, pages=[PAGE], source=False)
            assert "small text" not in text
            await call(
                "set_script",
                project=pid,
                pages={PAGE: {"translations": {big: translations[big]}}},
                worker="translator",
            )

            # the critic: all it judges in one result; its verdict sends a region to a letterer
            _, text = await call("project_status", project=pid)
            assert (json.loads(text)["to review"], json.loads(text)["critics"]) == (1, 1)
            result, text = await call("start_review", project=pid, worker="critic")
            assert [x.type for x in result.content] == ["text", "image", "image"], text  # and the original
            assert next(t for t in translations.values() if t) in text
            rid = next(iter(translations))
            result, _ = await call(
                "set_translations", project=pid, page=PAGE, translations={}, worker="intruder"
            )
            assert result.is_error  # claimed by the critic
            result, text = await call(
                "review", project=pid, worker="critic", rejected={PAGE: {"r99": "no such region"}}
            )
            assert result.is_error and "r99" in text
            why = {PAGE: {rid: "a shout: bold, bigger"}}
            _, text = await call("review", project=pid, worker="critic", rejected=why)
            assert json.loads(text) == {"approved": 0, "rejected": {PAGE: [rid]}}
            _, text = await call("project_status", project=pid)
            status = json.loads(text)
            assert (status["rejected"], status["rejected_regions"], status["letterers"]) == (1, 1, 1)
            result, text = await call("start_fixes", project=pid, worker="page-002")
            assert [x.type for x in result.content] == ["text", "image"], text
            (batch,) = json.loads(text)["pages"][PAGE]["regions"]
            assert (batch["id"], batch["rejected"]) == (rid, "a shout: bold, bigger")
            result, text = await call("finish_fixes", project=pid, worker="page-002")
            assert result.is_error and f"{rid} not changed" in text
            _, text = await call(
                "set_translations", project=pid, page=PAGE, translations=translations, worker="page-002"
            )
            info = json.loads(text)
            result, text = await call("view_page", project=pid, page=PAGE)
            assert [x.type for x in result.content] == ["text", "image"]
            assert "px, shown at" in text and "ruler" in text  # boxes are read off it in page pixels
            result, _ = await call("view_regions", project=pid, page=PAGE, regions=list(translations)[:3])
            assert [x.type for x in result.content] == ["text", "image"]
            result, text = await call("view_page", project=pid, page=PAGE, layer="review")
            assert [x.type for x in result.content] == ["text", "image"], text
            result, _ = await call("view_pages", project=pid)
            assert [x.type for x in result.content] == ["image"]
            out = Path(json.loads((await call("project_status", project=pid))[1])["output"])
            page = Image.open(out / "002_translated.png").convert("RGBA")
            same = np.array_equal(np.asarray(page), expected)

            # lettering: a sheet, a style, a preview
            _, text = await call(
                "set_style_sheet", project=pid, presets={"shout": {"bold": True, "scale": 1.3}}
            )
            assert "shout" in json.loads(text)["presets"]
            result, text = await call(
                "set_translations",
                project=pid,
                page=PAGE,
                styles={rid: {"preset": "shout", "align": "left"}},
                worker="page-002",
            )
            assert not result.is_error, text
            assert [x.type for x in result.content] == ["text", "image"]  # close up, as it is now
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
            x1, y1, x2, y2 = region["bbox"]  # a box half outside its bubble: said before it is applied
            _, text = await call(
                "preview_region",
                project=pid,
                page=PAGE,
                region=region["id"],
                variants=[{"text": "Hm."}, {"text": "Hm.", "style": {"box": [x2 - 20, y1, x2 + 20, y2]}}],
            )
            inside, outside = json.loads(text)
            assert "problem" not in inside and outside["problem"].startswith("crosses the outline"), text
            assert "crosses" not in outside
            _, text = await call("get_page", project=pid, page=PAGE)
            assert next(r for r in json.loads(text)["regions"] if r["id"] == rid)["style"] == {
                "preset": "shout",
                "align": "left",
            }
            await call("finish_fixes", project=pid, worker="page-002")
            # only the fixed region comes back, and accepting it approves the page
            result, text = await call("start_review", project=pid, worker="critic-2")
            assert f"{rid}: rejected: a shout: bold, bigger → now" in text and "# Pages" not in text
            assert [x.type for x in result.content] == ["text", "image"]
            _, text = await call("review", project=pid, worker="critic-2", rejected={})
            assert json.loads(text) == {"approved": 1, "rejected": {}}
            _, text = await call("get_script", project=pid, source=False)
            assert "→" not in text and next(t for t in translations.values() if t) in text  # English alone
            await workflow(call, pid, list(translations))
            return {**info, "same_as_harness": same}

    async def workflow(call, pid: str, ids: list[str]) -> None:
        """The coordinator's and workers' bookkeeping (#31, #49)."""
        a, b, c = ids[1], ids[2], ids[3]
        # a touch-up doesn't claim; something no region has is rejected on the "page"
        result, _ = await call(
            "set_translations", project=pid, page=PAGE, translations={a: "Fixed."}, worker="coordinator"
        )
        assert not result.is_error
        await call("update_notes", project=pid, text="r1 is a pun", page=PAGE)
        await call("start_review", project=pid, pages=[PAGE], worker="critic-3")
        missed = {PAGE: {"page": "The sign on the left: 'Inn'."}}
        _, text = await call("review", project=pid, worker="critic-3", rejected=missed)
        assert json.loads(text)["rejected"] == {PAGE: ["page"]}
        result, text = await call("start_fixes", project=pid, worker="gone")
        page = json.loads(text)["pages"][PAGE]
        assert page["rejected"] == "The sign on the left: 'Inn'." and page["note"] == "r1 is a pun"
        assert [x.type for x in result.content] == ["text", "image"]  # the page, original beside render
        result, _ = await call("start_fixes", project=pid, worker="page-002b")
        assert result.is_error  # the other letterer has it, until it is said to be gone
        result, _ = await call("start_fixes", project=pid, worker="page-002b", instead_of="gone")
        assert not result.is_error
        result, _ = await call("finish_fixes", project=pid, worker="page-002b")
        assert result.is_error  # nothing done and nothing said
        await call("finish_fixes", project=pid, worker="page-002b", notes={PAGE: "no sign there"})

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
        (entry,) = studio.projects[pid].status()["pages"]  # what the inspector shows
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

    info = asyncio.run(run())
    assert info["translated"] == f"{len(translations)}/{len(translations)}"
    assert all(r["outcome"] in ("fit", "kept_original") for r in info["regions"]), info["regions"]
    project = next(iter(studio.projects.values()))
    written(project, PAGE)
    assert [r["text"] for r in project.meta["pages"][PAGE]["reports"]] == ["no sign there"]
    assert [a["tool"] for a in project.activity][:2] == ["start_chapter", "get_page"]
    assert info["same_as_harness"]


def test_a_long_strip_is_worked_section_by_section(engine, tmp_path):
    """A webtoon-like strip (six om10 pages stacked) is drafted as sections; each is a page to
    the agent, its edits re-stitch the strip's page, and the export has the strip once."""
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

    studio = Studio(engine, tmp_path / "ws")
    server = tools.build(studio)

    async def run() -> None:
        async with Client(server) as c:

            async def call(name: str, **args):
                result = await c.call_tool(name, args)
                text = next((x.text for x in result.content if x.type == "text"), "")
                assert not result.is_error, text
                return result, text

            _, text = await call("start_chapter", folder=str(folder))
            status = json.loads(text)
            pid, sections = status["project"], status["page_names"]
            assert sections == ["strip.png#1", "strip.png#2"] and "still_drafting" not in status, status
            out = Path(status["output"])
            stitched = out / "strip_translated.png"
            before = np.asarray(Image.open(stitched).convert("RGBA"))
            assert before.shape[:2] == (strip.height, strip.width)

            # a section reads, renders and is viewed like a page
            _, text = await call("get_page", project=pid, page="strip.png#2")
            region = json.loads(text)["regions"][0]["id"]
            await call(
                "set_translations", project=pid, page="strip.png#2", translations={region: "Hey!"}, worker="w"
            )
            after = np.asarray(Image.open(stitched).convert("RGBA"))
            assert not np.array_equal(before, after)  # the strip's page follows its sections
            project = studio.projects[pid]
            assert np.array_equal(np.concatenate([written(project, s) for s in sections]), after)
            result, _ = await call(
                "view_regions", project=pid, page="strip.png#2", regions=[region], layers=["original"]
            )
            assert [x.type for x in result.content] == ["text", "image"]
            _, text = await call("get_script", project=pid)
            assert "Hey!" in text and "strip.png#1" in text

            # redrafting a section redrafts its strip; the export has the strip as one page
            _, text = await call("redraft", project=pid, pages=["strip.png#1"])
            assert json.loads(text)["to translate"] == 2 and project.pages == sections
            _, text = await call("export_project", project=pid, cbz=True)
            with zipfile.ZipFile(json.loads(text)["cbz"]) as z:
                assert z.namelist() == ["0001_strip.png"]

    asyncio.run(run())


def test_regions_on_the_art_are_added_split_merged_and_cleaned(engine, tmp_path):
    """ch6 015 (run 3/4): the detector caught only ュウ of the sound effect シュゥゥ. A box over
    the whole effect replaces the fragment with a region read and erased like a detection;
    splitting and merging regions on the art, and a cleaning touch-up, keep the page rebuildable
    from the project file. The translator's reading order is left as it was."""
    src = ROOT / "eval/ch6/jp/015.jpg"
    if not src.exists():
        pytest.skip("no local ch6 chapter")
    folder = tmp_path / "ch6"
    folder.mkdir()
    shutil.copy(src, folder / "015.jpg")
    studio = Studio(engine, tmp_path / "ws")
    p = studio.open(folder)
    p.start_draft(None, False)
    p.wait_draft(600)
    page = "015.jpg"
    info = p.page_info(page)
    regions = {r["id"]: r for r in info["regions"]}
    fragment = next(
        r
        for r in info["regions"]
        if r["kind"] == "outside" and 700 < r["bbox"][0] < 780 and r["bbox"][1] > 600
    )
    order = [r["id"] for r in info["regions"]][::-1]  # a translator's order (not the automatic one)
    p.edit(page, "translator", order=order, translations={order[0]: "Fixed."})

    # add: the whole effect, over the fragment
    before = written(p, page)
    out = p.fix_regions(page, "letterer", add=[[640, 580, 835, 805]])
    (new,) = out["regions"]
    assert new["kind"] == "outside" and "シュ" in new["ocr"], new
    assert list(out["replaced"]) == [fragment["id"]]
    ids = [r["id"] for r in p.page_info(page)["regions"]]
    assert fragment["id"] not in ids and ids.index(new["id"]) == order.index(fragment["id"])
    assert [r for r in ids if r != new["id"]] == [r for r in order if r != fragment["id"]]
    x1, y1, x2, y2 = new["bbox"]
    after = written(p, page)
    assert not np.array_equal(before[y1:y2, x1:x2], after[y1:y2, x1:x2])  # the effect erased

    # split it in two, merge them back
    mid = (y1 + y2) // 2
    out = p.fix_regions(page, "letterer", split={new["id"]: [[x1, y1, x2, mid], [x1, mid, x2, y2]]})
    top, bottom = (r["id"] for r in out["regions"])
    written(p, page)
    out = p.fix_regions(page, "letterer", merge=[[top, bottom]])
    assert len(out["regions"]) == 1 and set(out["replaced"]) == {top, bottom}
    written(p, page)

    # adding it again brings back the art a touch-up took
    effect = [640, 580, 835, 805]
    p.fix_regions(page, "letterer", add=[effect])
    whole = np.asarray(p.image(page, "cleaned"))
    p.fix_regions(page, "letterer", clean=[[680, 640, 740, 700]])
    assert not np.array_equal(whole, np.asarray(p.image(page, "cleaned")))
    # restore: the original there, lettering and all
    p.fix_regions(page, "letterer", restore_art=[[680, 640, 740, 700]])
    drawn = np.asarray(p.image(page, "original").convert("RGB"))[640:700, 680:740]
    assert np.array_equal(np.asarray(p.image(page, "cleaned").convert("RGB"))[640:700, 680:740], drawn)
    written(p, page)
    (new,) = p.fix_regions(page, "letterer", add=[effect])["regions"]
    assert np.array_equal(whole, np.asarray(p.image(page, "cleaned")))

    # clean: a touch-up changes the page inside its box only
    bubble = next(r for r in regions.values() if r["kind"] == "bubble")
    bx1, by1, bx2, by2 = bubble["bbox"]
    box = [bx1 + 4, by1 + 4, bx1 + 40, by1 + 40]
    before = written(p, page)
    (cleaned_box,) = p.fix_regions(page, "letterer", clean=[box])["cleaned"]
    assert cleaned_box["box"] == box
    after = written(p, page)
    # where there is nothing to erase it says so: inside the bubble, cleaned while drafting
    mx, my = (bx1 + bx2) // 2, (by1 + by2) // 2
    empty = [mx - 20, my - 20, mx + 20, my + 20]
    (nothing,) = p.fix_regions(page, "letterer", clean=[empty])["cleaned"]
    assert nothing == {"box": empty, "changed": 0, "problem": "nothing changed"}
    assert np.array_equal(after, written(p, page))
    outside_box = np.ones(after.shape[:2], bool)
    outside_box[box[1] : box[3], box[0] : box[2]] = False
    assert np.array_equal(before[outside_box], after[outside_box])

    # a box moves the English off the art's column: it lands inside the box, and the original
    # lettering stays erased (run 3: the text stayed in the original column)
    column = next(r for r in p.page_info(page)["regions"] if r["kind"] == "outside" and r["id"] != new["id"])
    cx1, cy1, cx2, cy2 = column["bbox"]
    target = [max(0, cx1 - 330), cy1, max(60, cx1 - 30), cy1 + 160]
    original = np.asarray(Image.open(src).convert("RGB"))
    p.edit(
        page,
        "letterer",
        translations={column["id"]: "SO GOOD"},
        styles={column["id"]: {"box": target, "rotation": 0}},
    )
    text_box = p.page(page)["outcomes"][column["id"]]["text_box"]
    assert target[0] - 2 <= text_box[0] and text_box[2] <= target[2] + 2, (text_box, target)
    assert target[1] - 2 <= text_box[1] and text_box[3] <= target[3] + 2, (text_box, target)
    after = written(p, page)
    cleaned = np.asarray(p.image(page, "cleaned"))
    column_area = (slice(cy1, cy2), slice(cx1, cx2))
    assert not np.array_equal(cleaned[column_area], original[column_area])  # the lettering erased...
    assert np.array_equal(after[column_area][..., :3], cleaned[column_area])  # ...and nothing drawn there

    with pytest.raises(StudioError, match="only text on the art"):
        p.fix_regions(page, "letterer", split={bubble["id"]: [box, box]})
