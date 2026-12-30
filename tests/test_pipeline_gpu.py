"""The pipeline on a stored page: work on one region leaves the others alone, is fast enough for an
agent, and shares the engine with a chapter being drafted without changing its pages.

Needs the models, a GPU and a local harness run of om10 (its studio project); skipped otherwise (CI).
"""

import shutil
import time
from pathlib import Path

import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from eval.harness import PLAIN  # noqa: E402
from mangatl.common.boxes import bounds  # noqa: E402
from mangatl.engine import Engine, Priority  # noqa: E402
from mangatl.ocr.read import read  # noqa: E402
from mangatl.pipeline.draft import draft_file  # noqa: E402
from mangatl.pipeline.work import load, save  # noqa: E402
from mangatl.project.store import Project  # noqa: E402
from mangatl.settings import Settings  # noqa: E402
from mangatl.typeset.page import measure, render  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = "002.jpg"


def source_project() -> Path:
    """The newest harness run's studio project of om10 (tojime_no_siora) that this code reads, made
    without overrides: drafted, lettered with the fixtures, its rendered pages beside it."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    runs = ROOT.glob("eval/runs/*/_studio/tojime_no_siora-*/project.mtl")
    for run in sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True):
        project = Project(run, create=False)
        try:
            page = project.load_page(PAGE)
            if page.settings == Settings().overridden(PLAIN) and Path(page.output or "").is_file():
                return run
        except Exception:  # a run from before a change of the project file
            continue
        finally:
            project.close()
    pytest.skip("no stored om10 project (run eval/harness.py run --sets om10)")


@pytest.fixture(scope="module")
def engine():
    source_project()
    engine = Engine(ROOT / "models")
    yield engine
    engine.close()


@pytest.fixture
def project(tmp_path):
    shutil.copy(source_project(), tmp_path / "project.mtl")
    p = Project(tmp_path / "project.mtl", create=False)
    yield p
    p.close()


def test_reading_one_region_again_leaves_the_others_untouched(project, engine):
    before = project.load_page(PAGE)
    w = load(project, PAGE, engine.models(Priority.INTERACTIVE))
    region = next(r for r in w.regions if not r.art)
    region.ocr = "wrong read"
    read(w, [region])
    save(project, w, "read again")
    assert project.load_page(PAGE) == before
    assert "read again" not in [h["label"] for h in project.region_history(PAGE, region.id)]


def test_an_edited_translation_changes_only_that_regions_pixels(project, engine):
    w = load(project, PAGE, engine.models(Priority.INTERACTIVE))
    written = np.asarray(Image.open(w.page.output or "").convert("RGBA"))
    assert np.array_equal(np.asarray(render(w)[0]), written)  # rebuilt from the project file alone
    region = next(r for r in w.regions if not r.art)
    region.translation = "Hello there!"
    image, outcomes = render(w)
    ys, xs = np.nonzero((np.asarray(image) != written).any(axis=2))
    changed = xs.min(), ys.min(), xs.max(), ys.max()
    assert bounds([changed, region.bbox]) == region.bbox and outcomes[region.id]["outcome"] == "fit"


def test_warm_region_calls_take_under_300_ms(project, engine):
    w = load(project, PAGE, engine.models(Priority.INTERACTIVE))
    region = next(r for r in w.regions if not r.art)

    def letter():
        measure(w)
        render(w)

    for call in (lambda: read(w, [region]), letter):
        call()  # warm: models loaded
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            call()
            times.append(time.perf_counter() - t0)
        assert min(times) < 0.3


def test_a_draft_and_an_agents_requests_share_the_engine(project, engine, tmp_path):
    """A chapter is drafted as a job while an agent works on a page of another project: its requests
    finish while the draft runs, and the chapter's pages come out exactly as the harness run
    drafted them alone."""
    drafts = Project(tmp_path / "drafts.mtl")
    settings = project.load_page(PAGE).settings
    chapter = sorted((ROOT / "eval/in/tojime_no_siora").glob("*.jpg"))
    pages = {}

    def draft_chapter(cancel):
        models = engine.models(Priority.BATCH)
        for path in chapter:
            out = lambda page_id: tmp_path / page_id  # noqa: E731
            (w,) = draft_file(drafts, path.name, path, settings, out, models, cancel)
            pages[path.name] = np.asarray(w.canvas)

    job = engine.jobs.submit(draft_chapter, "chapter")
    w = load(project, PAGE, engine.models(Priority.INTERACTIVE))
    region = next(r for r in w.regions if not r.art)
    reference, waits = region.ocr, []
    while job.active:
        t0 = time.perf_counter()
        read(w, [region])
        measure(w)
        render(w)
        waits.append(time.perf_counter() - t0)
        assert region.ocr == reference
    job.future.result()
    assert len(waits) >= 5, "the draft finished before the requests could interleave"
    # a request waits for at most one model call of the draft (the longest: a page's text map)
    assert sorted(waits)[len(waits) // 2] < 1.5, waits
    for name, cleaned in pages.items():
        alone = load(project, name, engine.models())
        assert np.array_equal(cleaned, np.asarray(alone.canvas)), name
    drafts.close()
