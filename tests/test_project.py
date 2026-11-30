"""Page documents: the operation log, staleness, blobs."""

import copy
import threading

import numpy as np
import pytest
from PIL import Image

from mangatl.project import blobs
from mangatl.project import ops as oplog
from mangatl.project.model import Page, Region, SourceRef
from mangatl.project.store import Project


def _page(n_regions: int = 2) -> Page:
    regions = [
        Region(
            id=f"r{i}",
            order=i - 1,
            kind="bubble",
            bbox=(10 * i, 0, 10 * i + 8, 8),
            confidence=0.9,
            ocr=f"src{i}",
            translation=f"en{i}",
            status={"detect": "done", "ocr": "done", "translate": "done", "typeset": "done"},
        )
        for i in range(1, n_regions + 1)
    ]
    return Page(
        id="ch1/001.jpg",
        source=SourceRef(path="ch1/001.jpg", blob="0" * 64, w=100, h=100),
        work_mode="RGB",
        canvas_mode="RGB",
        target_mode="RGB",
        regions=regions,
        next_region=n_regions + 1,
        settings="s",
    )


@pytest.fixture
def project(tmp_path):
    p = Project(tmp_path / "p.mtl")
    p.save_page(_page())
    yield p
    p.close()


def test_edit_marks_downstream_stale_and_is_logged(project):
    doc = project.load_page("ch1/001.jpg").model_dump(mode="json")
    ops = oplog.set_op(doc, ("regions", "r1", "ocr"), "fixed", author="agent")
    project.apply("ch1/001.jpg", ops, author="agent", label="fix OCR")
    r1 = project.load_page("ch1/001.jpg").region("r1")
    assert r1.ocr == "fixed"
    assert r1.status == {"detect": "done", "ocr": "done", "translate": "stale", "typeset": "stale"}
    history = project.region_history("ch1/001.jpg", "r1")
    assert [(h["field"], h["old"], h["new"], h["author"]) for h in history if h["field"] == "ocr"] == [
        ("ocr", "src1", "fixed", "agent")
    ]


def test_region_ids_are_stable_when_order_and_membership_change(project):
    pid = "ch1/001.jpg"
    doc = project.load_page(pid).model_dump(mode="json")
    new = Region(id="r3", order=0, kind="outside", bbox=(0, 50, 9, 60), confidence=0.5).model_dump(
        mode="json"
    )
    ops = oplog.set_op(doc, ("regions", "r3"), new)
    ops += oplog.set_op(doc, ("regions", "r1", "order"), 1)
    ops += oplog.set_op(doc, ("regions", "r2", "order"), 2)
    ops += oplog.set_op(doc, ("next_region",), 4)
    project.apply(pid, ops)
    doc = project.load_page(pid).model_dump(mode="json")
    project.apply(pid, oplog.set_op(doc, ("regions", "r2", "translation"), "kept"))
    page = project.load_page(pid)
    assert [r.id for r in sorted(page.regions, key=lambda r: r.order)] == ["r3", "r1", "r2"]
    # removing a region doesn't disturb the others' ids or edits
    doc = page.model_dump(mode="json")
    project.apply(pid, oplog.set_op(doc, ("regions", "r1"), None))
    page = project.load_page(pid)
    assert {r.id for r in page.regions} == {"r2", "r3"} and page.region("r2").translation == "kept"


def test_invalid_edits_are_rejected_atomically(project):
    pid = "ch1/001.jpg"
    with pytest.raises(Exception):
        project.apply(pid, [oplog.Op(("regions", "r1", "kind"), "bubble", "nonsense")])
    assert project.load_page(pid).region("r1").kind == "bubble"
    assert project.region_history(pid, "r1") == []


def test_masks_and_patches_round_trip(project):
    mask = np.zeros((40, 30), np.uint8)
    mask[5:9, 3:20] = 255
    ref = blobs.put_mask(project, mask)
    assert (ref.x, ref.y, ref.w, ref.h) == (3, 5, 17, 4)
    back = blobs.get_mask(project, ref)
    assert back.dtype == np.uint8 and np.array_equal(back, mask)
    as_bool = blobs.get_mask(project, blobs.put_mask(project, mask > 0))
    assert as_bool.dtype == np.bool_ and np.array_equal(as_bool, mask > 0)
    empty = blobs.get_mask(project, blobs.put_mask(project, np.zeros((7, 9), np.uint8)))
    assert empty.shape == (7, 9) and not empty.any()
    with pytest.raises(ValueError):
        blobs.put_mask(project, np.array([[0, 1, 2]], np.uint8))

    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (200, 120, 4), dtype=np.uint8), "RGBA")
    edited = base.copy()
    edited.paste((1, 2, 3, 255), (10, 10, 30, 20))
    edited.paste((9, 9, 9, 255), (100, 150, 110, 190))
    patches = blobs.diff_patches(project, base, edited)
    assert len(patches) == 2
    assert np.array_equal(np.asarray(blobs.apply_patches(project, base, patches)), np.asarray(edited))
    img = blobs.get_image(project, blobs.put_image(project, base))
    assert img.mode == "RGBA" and np.array_equal(np.asarray(img), np.asarray(base))


def test_a_batch_writes_its_blobs_with_the_next_commit_or_not_at_all(project):
    pid = "ch1/001.jpg"
    gray = Image.fromarray(np.full((8, 8, 4), (90, 90, 90, 255), np.uint8), "RGBA")  # opaque gray
    with project.batch():
        ref = blobs.put_image(project, gray)
        assert project.has_blob(ref.blob)  # this thread sees its pending blob ...
        seen_elsewhere = []
        t = threading.Thread(target=lambda: seen_elsewhere.append(project.has_blob(ref.blob)))
        t.start()
        t.join()
        assert seen_elsewhere == [False]  # ... no other thread does before the commit
        doc = project.load_page(pid).model_dump(mode="json")
        project.apply(pid, oplog.set_op(doc, ("regions", "r1", "translation"), "x"))
    back = blobs.get_image(project, ref)  # stored as L, read back as the RGBA it was
    assert back.mode == "RGBA" and np.array_equal(np.asarray(back), np.asarray(gray))

    lost = Image.fromarray(np.full((5, 5), 7, np.uint8), "L")
    with pytest.raises(Exception):
        with project.batch():
            sha = blobs.put_image(project, lost).blob
            project.apply(pid, [oplog.Op(("regions", "r1", "kind"), "bubble", "nonsense")])  # rolls back
    assert not project.has_blob(sha)
    assert blobs.put_image(project, lost).blob == sha and project.has_blob(sha)  # the memo re-encodes it


def test_parallel_pages_write_concurrently(tmp_path):
    project = Project(tmp_path / "p.mtl")

    def save(i):
        page = _page().model_copy(update={"id": f"{i:03}.jpg"})
        project.save_page(page)
        blobs.put_mask(project, np.eye(20, dtype=np.uint8) * 255)
        project.close()

    threads = [threading.Thread(target=save, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert project.page_ids() == [f"{i:03}.jpg" for i in range(8)]
    reopened = Project(tmp_path / "p.mtl")
    assert reopened.load_page("003.jpg").region("r2").translation == "en2"


def test_the_round_trip_checks_every_region_key_typesetting_reads():
    """The round-trip check (tests/roundtrip.py) compares READ_KEYS; a key typesetting starts
    reading must be added there (and to the page document), or rebuilt pages could silently
    differ."""
    import re
    from pathlib import Path

    from tests.roundtrip import READ_KEYS as read_keys

    root = Path(__file__).resolve().parent.parent / "mangatl"
    pattern = re.compile(r'\b(?:bubble|item|b)(?:\.get\(|\.pop\(|\[)"(\w+)"|"(\w+)" in (?:bubble|item|b)\b')
    used = set()
    for f in ("typeset/page.py", "typeset/sfx_labels.py", "clean/outside_text.py"):
        text = (root / f).read_text()
        if f == "clean/outside_text.py":  # only the fills painted at render time
            text = text[text.index("def paint_pending_osb_fill(") : text.index("def _osb_fill_boxes(")]
        used |= {a or b for a, b in pattern.findall(text)}
    # translation, the SFX label mark, and how each region came out (stages.render outcomes)
    written_by_render = {
        "translation",
        "_sfx_label",
        "mt_outcome",
        "mt_font_size",
        "mt_max_font",
        "mt_layout",
    }
    assert used - written_by_render <= set(read_keys), used - written_by_render - set(read_keys)


def test_status_follows_author_and_what_ran():
    doc = _page().model_dump(mode="json")
    # a person's edit: their stage "user", later stages stale
    ops = oplog.set_op(doc, ("regions", "r1", "translation"), "Hi", author="user")
    oplog.apply(doc, ops)
    assert oplog.get(doc, ("regions", "r1", "status")) == {
        "detect": "done",
        "ocr": "done",
        "translate": "user",
        "typeset": "stale",
    }
    # the pipeline recomputing it: "done"
    oplog.apply(doc, oplog.set_op(doc, ("regions", "r1", "translation"), "Hello", author="pipeline"))
    assert oplog.get(doc, ("regions", "r1", "status", "translate")) == "done"


def test_diff_records_changes_by_region_with_statuses():
    old = _page(3).model_dump(mode="json")
    new = copy.deepcopy(old)
    regions = {r["id"]: r for r in new["regions"]}
    regions["r1"]["ocr"] = "better read"  # re-read: translate and typeset go stale...
    regions["r2"]["translation"] = "retranslated"  # ...re-translated and re-typeset: all done
    new["regions"] = [r for r in new["regions"] if r["id"] != "r3"]  # removed
    new["regions"].append({**regions["r1"], "id": "r4", "order": 2, "ocr": "new"})  # added
    new["next_region"] = 5
    ops = oplog.diff(old, new, "pipeline", {"r1": {"ocr"}, "r2": {"translate", "typeset"}})
    doc = copy.deepcopy(old)
    oplog.apply(doc, ops)
    got = {r["id"]: r for r in doc["regions"]}
    assert set(got) == {"r1", "r2", "r4"} and doc["next_region"] == 5
    assert got["r1"]["ocr"] == "better read"
    assert got["r1"]["status"] == {"detect": "done", "ocr": "done", "translate": "stale", "typeset": "stale"}
    assert got["r2"]["status"]["translate"] == "done" and got["r2"]["status"]["typeset"] == "done"
    assert oplog.diff(old, copy.deepcopy(old)) == []


def test_matching_keeps_ids_by_overlap():
    from mangatl.project.match import match, overlaps

    old = [
        ("r1", "bubble", (0, 0, 100, 100)),
        ("r2", "bubble", (200, 0, 300, 100)),
        ("r3", "outside", (0, 200, 50, 260)),
        ("r4", "bubble", (400, 400, 450, 450)),
    ]
    new = [
        ("bubble", (205, 2, 302, 98)),  # r2, moved a little
        ("bubble", (5, 5, 100, 104)),  # r1
        ("bubble", (0, 200, 50, 260)),  # where r3 was, but a bubble now: different text
        ("outside", (600, 0, 650, 40)),  # new
    ]
    m = match(old, new)
    assert {i: rid for i, (rid, _) in m.matched.items()} == {0: "r2", 1: "r1"}
    assert m.added == [2, 3] and sorted(m.vanished) == ["r3", "r4"]
    # each old region matches at most once, the best overlap first
    m = match(
        [("r1", "bubble", (0, 0, 100, 100))], [("bubble", (0, 0, 60, 100)), ("bubble", (0, 0, 98, 100))]
    )
    assert m.matched == {1: ("r1", 0.98)} and m.added == [0]
    assert overlaps((10, 10, 30, 30), (0, 0, 25, 100)) and not overlaps((10, 10, 30, 30), (0, 0, 15, 100))
