"""Render every page again from its project file alone and compare it with the page written.

    uv run python eval/rebuild_check.py eval/runs/x          # every project.mtl under it
    uv run python eval/rebuild_check.py studio_data/<project>/project.mtl

Exit status 1 if a page differs or fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mangatl.engine import Engine, Models  # noqa: E402
from mangatl.pipeline.work import load  # noqa: E402
from mangatl.project.store import Project  # noqa: E402
from mangatl.typeset.fontconfig import start_fontconfig_quietly  # noqa: E402
from mangatl.typeset.page import render  # noqa: E402


def check(file: Path, models: Models) -> tuple[int, int]:
    """The pages of a project (a strip's sections among them), and how many of them differ."""
    project = Project(file, create=False)
    pages = [p for p in map(project.load_page, project.page_ids()) if not p.sections]
    bad = 0
    for page in pages:
        try:
            rebuilt = np.asarray(render(load(project, page.id, models))[0])
            changed = (rebuilt != np.asarray(Image.open(page.output or "").convert("RGBA"))).any(axis=2)
        except Exception as e:  # report and go on
            bad += 1
            print(f"  FAIL {page.id}: {e!r}")
            continue
        if changed.any():
            bad += 1
            ys, xs = np.nonzero(changed)
            box = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            print(f"  DIFF {page.id}: {len(xs)} px differ in {box}")
    print(f"{file}: {len(pages) - bad}/{len(pages)} pages identical, {file.stat().st_size / 1e6:.1f} MB")
    return len(pages), bad


def main() -> None:
    files = [f for arg in map(Path, sys.argv[1:]) for f in (sorted(arg.rglob("project.mtl")) or [arg])]
    if not files or not all(f.is_file() for f in files):
        sys.exit(f"{__doc__}\nno project file in {sys.argv[1:]}")
    start_fontconfig_quietly()
    models = Engine(ROOT / "models", offline=True).models()  # loaded only if a page needs one again
    counts = [check(f, models) for f in files]
    total, bad = (sum(c) for c in zip(*counts))
    print(f"TOTAL: {total - bad}/{total} identical")
    sys.exit(1 if bad or not total else 0)


if __name__ == "__main__":
    main()
