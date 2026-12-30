"""The project file: pages with their masks and pictures come back as they were stored, edits are
kept in the regions' history."""

import threading
from dataclasses import fields, replace
from functools import partial

import numpy as np
import pytest
from PIL import Image

from mangatl.project import blobs
from mangatl.project.model import Cleaning, Fill, OnArt, Page, Region, Source, map_masks
from mangatl.project.store import Project
from mangatl.settings import Settings
from mangatl.typeset.style import LetterStyle

PAGE = "ch1/001.jpg"


def _page() -> Page:
    regions = [Region((10 * i, 0, 10 * i + 8, 8), id=f"r{i}", ocr=f"src{i}") for i in (1, 2)]
    return Page(PAGE, Source(PAGE, "0" * 64), Settings(), regions=regions, next_region=3)


@pytest.fixture
def project(tmp_path):
    p = Project(tmp_path / "p.mtl")
    p.save_page(_page())
    yield p
    p.close()


def _mask(*box: int) -> np.ndarray:
    mask = np.zeros((40, 30), np.uint8)
    mask[box[1] : box[3], box[0] : box[2]] = 255
    return mask


def test_a_page_comes_back_as_it_was_stored(project):
    """Every field of a region, its masks included (a new field is set here, or this fails)."""
    region = Region(
        bbox=(1, 2, 30, 40),
        id="r1",
        confidence=0.5,
        label="bubble",
        panel=2,
        mask=_mask(3, 5, 20, 9),
        neighbors=[(5, 6, 7, 8)],
        cleaning=Cleaning(_mask(4, 6, 19, 8), (255, 254, 253), True, (1, 2, 3)),
        art=OnArt((2, 3, 29, 39), (9, 8, 7), -4.5, Fill((0, 0, 0), _mask(0, 0, 3, 3))),
        ocr="はい",
        ocr_alt="はぃ",
        glyph=(21.5, 7),
        translation="Yes.\nNo.",
        style=LetterStyle(preset="shout", box=(1, 2, 3, 4)),
        speaker="Leaf",
        dismissed="art",
        link="r1+r2",
    )
    empty = Region((0, 0, 1, 1))
    assert all(getattr(region, f.name) != getattr(empty, f.name) for f in fields(Region) if f.name != "mask")
    stored = map_masks(region, partial(blobs.put_mask, project))
    page = replace(_page(), regions=[stored], panels=[(0, 0, 9, 9)], dialogue_size=20, glyph_size=30.5)
    project.save_page(page)
    assert project.load_page(PAGE) == page
    back = map_masks(project.load_page(PAGE).regions[0], partial(blobs.get_mask, project))
    assert back.cleaning and back.art and back.art.fill and region.cleaning and region.art
    pairs = [(back.mask, region.mask), (back.cleaning.mask, region.cleaning.mask)]
    pairs.append((back.art.fill.keep_out, region.art.fill.keep_out if region.art.fill else None))
    assert all(a.dtype == np.uint8 and np.array_equal(a, b) for a, b in pairs)


def test_edits_are_kept_in_the_regions_history(project):
    page = project.load_page(PAGE)
    page.region("r1").ocr = "fixed"
    page.region("r1").style = LetterStyle(caps=True)
    page.region("r2").panel = 3  # nothing an agent sets
    page.regions.reverse()
    project.save_page(page, "fix OCR")
    assert [r.id for r in project.load_page(PAGE).regions] == ["r2", "r1"]
    history = [(h["label"], h["field"], h["old"], h["new"]) for h in project.region_history(PAGE, "r1")]
    assert history == [("fix OCR", "ocr", "src1", "fixed"), ("fix OCR", "style", None, {"caps": True})]
    assert project.region_history(PAGE, "r2") == []


def test_masks_and_patches_round_trip(project):
    ref = blobs.put_mask(project, _mask(3, 5, 20, 9))
    assert (ref.x, ref.y, ref.size) == (3, 5, (30, 40))
    empty = blobs.get_mask(project, blobs.put_mask(project, np.zeros((7, 9), np.uint8)))
    assert empty.shape == (7, 9) and not empty.any()

    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (200, 120, 4), dtype=np.uint8), "RGBA")
    edited = base.copy()
    edited.paste((1, 2, 3, 255), (10, 10, 30, 20))
    edited.paste((9, 9, 9, 255), (100, 150, 110, 190))
    patches = blobs.diff_patches(project, base, edited)
    assert len(patches) == 2
    assert np.array_equal(np.asarray(blobs.apply_patches(project, base, patches)), np.asarray(edited))


def test_a_batch_writes_its_blobs_with_the_next_commit_or_not_at_all(project):
    seen_elsewhere = []
    with project.batch():
        kept = project.put_blob(b"kept")
        assert project.has_blob(kept)  # this thread sees its pending blob, no other one does
        t = threading.Thread(target=lambda: seen_elsewhere.append(project.has_blob(kept)))
        t.start()
        t.join()
        project.save_page(_page())
    assert seen_elsewhere == [False] and project.get_blob(kept) == b"kept"
    with pytest.raises(RuntimeError), project.batch():
        lost = project.put_blob(b"lost")
        raise RuntimeError
    assert not project.has_blob(lost)


def test_parallel_pages_write_concurrently(tmp_path):
    project = Project(tmp_path / "p.mtl")

    def save(i):
        project.save_page(replace(_page(), id=f"{i:03}.jpg"))
        blobs.put_mask(project, np.eye(20, dtype=np.uint8) * 255)
        project.close()

    threads = [threading.Thread(target=save, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert project.page_ids() == [f"{i:03}.jpg" for i in range(8)]
    assert Project(tmp_path / "p.mtl", create=False).load_page("003.jpg").region("r2").ocr == "src2"
