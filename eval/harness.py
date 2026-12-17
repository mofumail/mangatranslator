"""Regression harness: draft the eval pages through the studio, letter them with fixed
translations, and show exactly what changed against a saved run.

    uv run python eval/harness.py run --name ref                # draft + letter every set
    uv run python eval/harness.py check --against ref           # the same again, then the report
    uv run python eval/harness.py check --against ref --only om10 --name x --force
    uv run python eval/harness.py run --name redraw --set typesetting.sfx=redraw   # a variant
    uv run python eval/harness.py compare RUN_A RUN_B           # report on two existing runs
    uv run python eval/harness.py fixtures --from RUN           # fixtures from a run's projects

A run drafts every page as the studio does (detect, clean, OCR, size the lettering), then sets
each region's translation (style, dismissal) from the fixtures, eval/fixtures/<unit>.json, through the
studio's set_translations, so the page is rendered the way an agent's edit renders it. Fixture
regions are matched to the drafted regions by id and box, so a detection change shows up as
moved or missing regions in the report rather than as translations in the wrong bubbles.

Each unit of a run keeps: out/ (the rendered pages), cleaned/ (text removed, nothing drawn),
text/<page>.json (every region: id, kind, box, OCR, translation, outcome, font size) and the
studio project (project.mtl, for eval/rebuild_check.py). `check` reruns with the reference's
--set overrides. The studio's lettering defaults (presets, em dash, synthetic styles) are off
unless a run sets them, so fixture styles are the only styling.

Runs go to eval/runs/<name>/ (git-ignored). Sets whose pages are not on this machine are skipped.
Exit code of check/compare: 0 no differences, 1 differences, 2 error.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "eval" / "runs"
FIXTURES = ROOT / "eval" / "fixtures"
HARNESS = 2  # meta.json "harness": runs of this harness (older runs are never replaced)

# The pipeline's own lettering: the studio's defaults off, so fixtures decide all styling
PLAIN = [
    "typesetting.presets={}",
    "typesetting.em_dash=false",
    "typesetting.synthetic_styles=false",
    "typesetting.grow_short_text=false",
    "typesetting.hyphenate_before_scaling=true",
    "typesetting.hyphenate_narrow=false",
    "output.png_compression=0",  # pages are compared by their pixels: no time spent shrinking files
]


@dataclass
class Unit:
    """One chapter: a folder of pages, one studio project."""

    name: str
    input: str
    build: Callable[[Path], None] | None = None  # makes the input folder when it's missing

    def fixture(self, fixtures: Path) -> Path:
        return fixtures / f"{self.name.replace('/', '__')}.json"


def build_strip(folder: Path) -> None:
    """A long strip (webtoon-like): six om10 pages one under the other, 60 px apart, tall enough
    that drafting cuts it into sections."""
    pages = [ROOT / f"eval/in/balloon_dream/00{n}.jpg" for n in (3, 4, 5)]
    pages += [ROOT / f"eval/in/tojime_no_siora/00{n}.jpg" for n in (2, 3, 4)]
    images = [Image.open(p).convert("RGB") for p in pages]
    gap = 60
    strip = Image.new("RGB", (images[0].width, sum(im.height for im in images) + gap * 5), "white")
    y = 0
    for im in images:
        strip.paste(im, (0, y))
        y += im.height + gap
    folder.mkdir(parents=True, exist_ok=True)
    strip.save(folder / "strip.png")


SETS: dict[str, list[Unit]] = {
    # 10 OpenMantra pages tracked in git (CC BY-NC 4.0, eval only)
    "om10": [Unit(f"om10/{c}", f"eval/in/{c}") for c in ("tojime_no_siora", "balloon_dream", "tencho_isoro")],
    # shounen chapter with an English scanlation (local only)
    "ch6": [Unit("ch6", "eval/ch6/jp")],
    # doujin CG pages from 8 works (local only)
    "djn": [Unit("djn", "eval/djn/in")],
    # om10 pages stacked into one long strip, built on demand (git-ignored like the runs)
    "strip": [Unit("strip", "eval/runs/_inputs/strip", build_strip)],
}
DEFAULT_SETS = ["om10", "ch6", "djn", "strip"]

PIXEL_TOL = 0  # a pixel counts as changed when any channel differs by more than this
MATCH_IOU = 0.5  # a fixture region applies to a drafted region overlapping it this much


def log(msg: str) -> None:
    print(f"[harness] {msg}", flush=True)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def model_listing() -> list[list]:
    """Model files (> 1 MB) with sizes, so 'everything changed' can be traced to a model update."""
    out = []
    for f in sorted((ROOT / "models").rglob("*")):
        try:
            if f.is_file() and f.stat().st_size > 1 << 20 and "llm" not in f.parts:
                out.append([str(f.relative_to(ROOT)), f.stat().st_size])
        except OSError:
            pass
    return out


def units_for(sets: list[str]) -> list[Unit]:
    units = []
    for s in sets:
        if s not in SETS:
            sys.exit(f"unknown set {s!r}; known: {', '.join(SETS)}")
        units += [u for u in SETS[s] if available(u)]
    return units


def available(u: Unit) -> bool:
    src = ROOT / u.input
    if u.build is not None and not src.exists():
        u.build(src)
    if src.is_dir() and any(src.iterdir()):
        return True
    log(f"skip {u.name}: {u.input} not on this machine")
    return False


def iou(a, b) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


# ---------------------------------------------------------------- fixtures


def match_fixtures(fixed: list[dict], drafted: list[dict]) -> tuple[dict[str, dict], list[dict]]:
    """Fixture regions onto drafted ones ({"id", "bbox"}): the same id where the boxes still
    overlap, else the best-overlapping free region. Returns ({drafted id: fixture}, unmatched)."""
    by_id = {d["id"]: d for d in drafted}
    taken: dict[str, dict] = {}
    rest = []
    for f in fixed:
        d = by_id.get(f["id"])
        if d is not None and d["id"] not in taken and iou(d["bbox"], f["bbox"]) >= MATCH_IOU:
            taken[d["id"]] = f
        else:
            rest.append(f)
    unmatched = []
    for f in rest:
        score, best = max(
            ((iou(d["bbox"], f["bbox"]), d["id"]) for d in drafted if d["id"] not in taken),
            default=(0.0, None),
        )
        if best is not None and score >= MATCH_IOU:
            taken[best] = f
        else:
            unmatched.append(f)
    return taken, unmatched


def _fixture_json(source: str, pages: dict[str, list[dict]]) -> str:
    """One region per line, so a fixture's diff reads region by region."""
    body = ",\n".join(
        f"  {json.dumps(pid)}: [\n"
        + ",\n".join(f"   {json.dumps(r, ensure_ascii=False)}" for r in regions)
        + "\n  ]"
        for pid, regions in pages.items()
    )
    return f'{{\n "from": {json.dumps(source)},\n "pages": {{\n{body}\n }}\n}}\n'


def cmd_fixtures(a) -> int:
    """Each unit's translations (and styles, dismissals) from a run's project files."""
    from mangatl.project.store import Project

    src = RUNS / a.source
    a.to.mkdir(parents=True, exist_ok=True)
    for u in units_for(a.sets):
        own = src / u.name / "project" / "project.mtl"  # a run of this harness
        found = [own] if own.exists() else sorted((src / u.name).rglob("project.mtl"))
        if not found:
            log(f"skip {u.name}: no project.mtl under {src / u.name}")
            continue
        project = Project(found[0], create=False)
        pages = {}
        for pid in project.page_ids():
            page = project.load_page(pid)
            if page.sections:  # a strip: its sections carry the regions
                continue
            regions = []
            for r in sorted((r for r in page.regions if r.order is not None), key=lambda r: r.order or 0):
                f: dict = {"id": r.id, "bbox": [int(v) for v in r.bbox], "text": r.translation or ""}
                if r.style is not None:
                    f["style"] = r.style.model_dump(exclude_none=True)
                if r.dismissed:
                    f["dismissed"] = r.dismissed
                regions.append(f)
            pages[pid] = regions
        u.fixture(a.to).write_text(_fixture_json(a.source, pages))
        log(f"{u.name}: {len(pages)} pages -> {u.fixture(a.to)}")
    return 0


# ---------------------------------------------------------------- running


class Runner:
    """One engine for the whole run; one studio (workspace) per run."""

    def __init__(self, run_dir: Path, overrides: list[str], fixtures: Path):
        from mangatl.engine import Engine
        from mangatl.settings import Settings
        from mangatl.studio.workspace import Studio
        from mangatl.typeset.fontconfig import start_fontconfig_quietly

        start_fontconfig_quietly()
        self.fixtures = fixtures
        settings = Settings().resolve_secrets().overridden(overrides)
        self.engine = Engine.from_settings(settings, offline=True)
        self.studio = Studio(self.engine, run_dir / "_studio", [*PLAIN, *overrides])

    def close(self) -> None:
        from mangatl.project.capture import close_projects

        self.engine.close()  # drafts stopped first: nothing writes after the checkpoint
        close_projects()

    def start(self, unit: Unit):
        """Queue the unit's draft (drafts run one after another on the engine's batch thread)."""
        p = self.studio.open(ROOT / unit.input)
        p.start_draft(None, redo=True)
        return p

    def finish(self, unit: Unit, p, run_dir: Path) -> dict:
        """Letter each page as soon as its draft is over (while the rest draft)."""
        d = run_dir / unit.name
        d.mkdir(parents=True)
        t0 = time.time()
        path = unit.fixture(self.fixtures)
        fixtures = json.loads(path.read_text())["pages"] if path.exists() else {}
        if not fixtures:
            log(f"{unit.name}: no fixtures ({path}); pages stay untranslated")
        errors = {}
        for page in _drafted_pages(p):
            meta = p.page(page)
            if meta.get("draft") != "drafted":
                errors[page] = meta.get("error") or meta.get("draft")
                continue
            self._letter(p, page, fixtures.get(page, []), d)
        (d / "out").symlink_to(p.out.relative_to(d, walk_up=True))
        (d / "project").symlink_to(p.dir.relative_to(d, walk_up=True))
        secs = time.time() - t0
        log(f"{unit.name}: {len(p.pages)} pages, {len(errors)} errors, {secs:.0f}s")
        return {"unit": unit.name, "pages": len(p.pages), "errors": errors, "seconds": round(secs, 1)}

    def _letter(self, p, page: str, fixed: list[dict], d: Path) -> None:
        w = p.work(page)
        items = {item["region_id"]: item for item in w.ordered}
        drafted = [{"id": rid, "bbox": [int(v) for v in item["bbox"]]} for rid, item in items.items()]
        taken, unmatched = match_fixtures(fixed, drafted)
        dismissed = {rid: {"dismissed": f["dismissed"]} for rid, f in taken.items() if f.get("dismissed")}
        if dismissed:
            p.annotate(page, dismissed, "harness")
        styles = {rid: f["style"] for rid, f in taken.items() if f.get("style")}
        translations = {rid: f["text"] for rid, f in taken.items()}
        if translations or styles:
            p.set_translations(page, translations, "harness", styles=styles)
        stem = Path(page).with_suffix("").as_posix().replace("/", "__")
        (d / "cleaned").mkdir(exist_ok=True)
        p.image(page, "cleaned").save(d / "cleaned" / f"{stem}.png")
        info = p.page_info(page)
        regions = [
            {
                "id": r["id"],
                "kind": r["kind"],
                "bbox": r["bbox"],
                "ocr": r.get("ocr", ""),
                "tl": r.get("translation", ""),
                "outcome": r.get("outcome"),
                "font_size": r.get("font_size"),
            }
            for r in info["regions"]
        ]
        (d / "text").mkdir(exist_ok=True)
        dump = {"regions": regions, "unmatched_fixtures": unmatched}
        (d / "text" / f"{stem}.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1))


def _drafted_pages(p) -> Iterator[str]:
    """The project's pages, each as soon as its file's draft is over (the rest go on drafting)."""
    for f in p.files:
        while True:
            with p.lock:  # a draft's status and its sections change together under it
                meta = p.meta["pages"][f]
                done = meta.get("draft") not in ("queued", "drafting") or p.job.future.done()
                pages = meta.get("sections") or [f]
            if done:
                break
            time.sleep(0.05)
        yield from pages


def new_run_dir(name: str, force: bool) -> Path:
    d = RUNS / name
    if d.exists():
        if not force:
            sys.exit(f"{d.relative_to(ROOT)} exists; pick another --name or pass --force to replace it")
        meta = d / "meta.json"
        if not meta.exists() or json.loads(meta.read_text()).get("harness") != HARNESS:
            sys.exit(f"{d.relative_to(ROOT)} is not a run of this harness; not replacing it")
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def run(
    name: str, force: bool, units: list[Unit], overrides: list[str], fixtures: Path, against: str | None
) -> Path:
    run_dir = new_run_dir(name, force)
    runner = Runner(run_dir, overrides, fixtures)
    try:
        started = [(u, runner.start(u)) for u in units]
        results = [runner.finish(u, p, run_dir) for u, p in started]
    finally:
        runner.close()
    meta = {
        "harness": HARNESS,
        "against": against,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_rev": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "overrides": overrides,
        "fixtures": str(fixtures.relative_to(ROOT) if fixtures.is_relative_to(ROOT) else fixtures),
        "units": results,
        "models": model_listing(),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return run_dir


def cmd_run(a) -> int:
    run_dir = run(a.name, a.force, units_for(a.sets), a.set, a.fixtures or FIXTURES, None)
    meta = json.loads((run_dir / "meta.json").read_text())
    return 2 if any(u["errors"] for u in meta["units"]) else 0


def cmd_check(a) -> int:
    base = RUNS / a.against
    meta = json.loads((base / "meta.json").read_text())
    only = a.only.split(",") if a.only else None
    known = {u.name: u for s in SETS.values() for u in s}
    units = []
    for r in meta["units"]:
        u = known.get(r["unit"])
        if u is None:
            log(f"skip {r['unit']}: no longer defined in SETS")
        elif (not only or any(r["unit"] == o or r["unit"].startswith(o + "/") for o in only)) and available(
            u
        ):
            units.append(u)
    name = a.name or time.strftime("check-%Y%m%d-%H%M%S")
    fixtures = a.fixtures or ROOT / meta.get("fixtures", FIXTURES)
    run_dir = run(name, a.force, units, [*meta.get("overrides", []), *a.set], fixtures, a.against)
    return report(base, run_dir, a.tol, images_only=False)


def cmd_compare(a) -> int:
    return report(RUNS / a.a, RUNS / a.b, a.tol, images_only=a.images_only)


# ---------------------------------------------------------------- comparing


def load_dumps(d: Path) -> tuple[dict[str, list], dict[str, list]]:
    """Per page, its regions; and the fixture regions that matched no drafted region (an older
    harness's dump is the list of regions alone)."""
    regions, unmatched = {}, {}
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        data = json.loads(f.read_text())
        if isinstance(data, list):
            data = {"regions": data}
        regions[f.stem] = data["regions"]
        if data.get("unmatched_fixtures"):
            unmatched[f.stem] = data["unmatched_fixtures"]
    return regions, unmatched


TEXT_KEYS = (("ocr", "OCR"), ("tl", "TL"), ("outcome", "outcome"))


def text_changes(old: list, new: list) -> list[str]:
    """Region-by-region differences. Same count and boxes: by index; otherwise by box overlap."""
    lines = []
    if len(old) == len(new) and all(iou(o["bbox"], n["bbox"]) > 0.5 for o, n in zip(old, new)):
        pairs = list(zip(range(len(old)), old, new))
    else:
        lines.append(f"regions: {len(old)} -> {len(new)}")
        used, pairs = set(), []
        for i, o in enumerate(old):
            best = max(
                ((iou(o["bbox"], n["bbox"]), j) for j, n in enumerate(new) if j not in used), default=(0, -1)
            )
            if best[0] > 0.3:
                used.add(best[1])
                pairs.append((i, o, new[best[1]]))
            else:
                lines.append(f"  - region {i + 1} gone: {o.get('ocr')!r} -> {o.get('tl')!r}")
        for j, n in enumerate(new):
            if j not in used:
                lines.append(f"  + new region at {n['bbox']}: {n.get('ocr')!r} -> {n.get('tl')!r}")
    for i, o, n in pairs:
        if o["bbox"] != n["bbox"]:
            lines.append(f"  region {i + 1} box: {o['bbox']} -> {n['bbox']}")
        for k, label in TEXT_KEYS:
            if k in o and k in n and o[k] != n[k]:
                pad = " " * len(f"region {i + 1} {label}:")
                lines.append(f"  region {i + 1} {label}: {o[k]!r}\n  {pad} -> {n[k]!r}")
    return lines


def image_change(a: Path, b: Path, tol: int):
    ia, ib = np.asarray(Image.open(a).convert("RGB")), np.asarray(Image.open(b).convert("RGB"))
    if ia.shape != ib.shape:
        return None, ia, ib
    mask = np.abs(ia.astype(np.int16) - ib.astype(np.int16)).max(axis=2) > tol
    return mask, ia, ib


def diff_png(ia, ib, mask, path: Path) -> None:
    """baseline | new | new dimmed with changed pixels in red, scaled to at most 1600 px high."""
    hl = (ib * 0.35 + 165).astype(np.uint8)
    hl[mask] = (230, 0, 0)
    gap = np.full((ia.shape[0], 12, 3), 255, np.uint8)
    im = Image.fromarray(np.concatenate([ia, gap, ib, gap, hl], axis=1))
    if im.height > 1600:
        im = im.resize((round(im.width * 1600 / im.height), 1600), Image.Resampling.LANCZOS)
    im.save(path, quality=88)


def changed_regions(mask, regions: list) -> list[str]:
    out = []
    for i, r in enumerate(regions):
        if len(r.get("bbox", [])) != 4:
            continue
        x0, y0, x1, y1 = (max(0, v) for v in r["bbox"])
        sub = mask[y0:y1, x0:x1]
        if sub.size and sub.any():
            out.append(f"region {i + 1} ({100 * sub.mean():.1f}% of box): {r.get('tl')!r}")
    return out


def _pages(d: Path) -> dict[str, Path]:
    """The pages written (a strip's section renders, under sections/, are checked through it)."""
    if not d.exists():
        return {}
    return {p.name: p for p in d.rglob("*.png") if "sections" not in p.relative_to(d).parts[:-1]}


def _image_line(kind: str, a: Path, b: Path, tol: int, diffs: Path, tag: str, regions: list) -> list[str]:
    mask, ia, ib = image_change(a, b, tol)
    if mask is None:
        return [f"{kind}: size changed {ia.shape[1]}x{ia.shape[0]} -> {ib.shape[1]}x{ib.shape[0]}"]
    if not mask.any():
        return []
    diffs.mkdir(exist_ok=True)
    png = diffs / f"{tag}.jpg"
    diff_png(ia, ib, mask, png)
    return [
        f"{kind}: {int(mask.sum())} px changed ({100 * mask.mean():.2f}%) "
        f"[side by side]({png.relative_to(diffs.parent)})",
        *("  " + s for s in changed_regions(mask, regions)),
    ]


@dataclass
class _UnitRuns:
    """One unit's outputs in the reference (b*) and in the run (r*)."""

    name: str
    bpages: dict[str, Path]
    rpages: dict[str, Path]
    bclean: dict[str, Path]
    rclean: dict[str, Path]
    bdump: dict[str, list]
    rdump: dict[str, list]

    @classmethod
    def of(cls, name: str, bd: Path, rd: Path) -> tuple[_UnitRuns, dict[str, list]]:
        """Also the fixture regions this run placed differently from the reference: per page, those
        no drafted region took."""
        bdump, bunmatched = load_dumps(bd / "text")
        rdump, runmatched = load_dumps(rd / "text")
        # a fixture the reference couldn't place either is no change
        unmatched = {stem: m for stem, m in runmatched.items() if m != bunmatched.get(stem)}
        runs = cls(
            name,
            _pages(bd / "out"),
            _pages(rd / "out"),
            _pages(bd / "cleaned"),
            _pages(rd / "cleaned"),
            bdump,
            rdump,
        )
        return runs, unmatched

    def page_lines(
        self, page: str, tol: int, diffs: Path, images_only: bool
    ) -> tuple[str, list[str], bool, bool]:
        """(stem, what changed, image changed, text changed) for one page."""
        stem = page.removesuffix(".png").removesuffix("_translated")
        tag = f"{self.name.replace('/', '__')}__{stem}"
        regions = self.bdump.get(stem, [])
        lines, image_changed, text_changed = [], False, False
        if page not in self.rpages:
            lines.append("page missing in this run")
        elif page not in self.bpages:
            lines.append("page not in the reference")
        else:
            lines += _image_line("image", self.bpages[page], self.rpages[page], tol, diffs, tag, regions)
            image_changed = bool(lines)
        if not images_only:
            cpage = f"{stem}.png"
            if cpage in self.bclean and cpage in self.rclean:
                lines += _image_line(
                    "cleaned", self.bclean[cpage], self.rclean[cpage], tol, diffs, f"{tag}__cleaned", regions
                )
            if stem in self.bdump and stem in self.rdump:
                t = text_changes(self.bdump[stem], self.rdump[stem])
                text_changed = bool(t)
                lines += t
        return stem, lines, image_changed, text_changed


def _unit_report(
    pool: ThreadPoolExecutor, base: Path, run: Path, bu: dict, ru: dict, tol: int, images_only: bool
) -> tuple[str, list[str]]:
    """The unit's table row and its lines of differences."""
    name = bu["unit"]
    runs, unmatched = _UnitRuns.of(name, base / name, run / name)
    lines = [f"- `{page}`: **draft failed**: {err}" for page, err in (ru.get("errors") or {}).items()]
    for stem, missing in unmatched.items():
        ids = ", ".join(f"{f['id']} {f['bbox']}" for f in missing)
        lines.append(f"- `{stem}`: fixture regions with no drafted region: {ids}")
    pages = sorted(set(runs.bpages) | set(runs.rpages))
    found = list(pool.map(lambda page: runs.page_lines(page, tol, run / "diffs", images_only), pages))
    for stem, page_lines, _, _ in found:
        if page_lines:
            lines.append(f"- `{stem}`\n" + "\n".join(f"  {s}" for s in page_lines))
    row = (
        f"| {name} | {len(runs.bpages)} | {sum(f[2] for f in found)} | {sum(f[3] for f in found)} | "
        f"{bu.get('seconds', '?')}s / {ru.get('seconds', '?')}s |"
    )
    return row, lines


def _head(base: Path, run: Path, bmeta: dict, rmeta: dict, tol: int, images_only: bool) -> str:
    def rev(meta: dict) -> str:
        return f"{meta['git_rev'][:10]}{' (dirty)' if meta['git_dirty'] else ''}"

    head = (
        f"# {run.name} vs {base.name}\n\n"
        f"reference {rev(bmeta)}, this run {rev(rmeta)}; "
        f"pixel tolerance {tol}{'; images only' if images_only else ''}\n"
    )
    if bmeta.get("overrides") != rmeta.get("overrides"):
        head += f"\n--set overrides: {bmeta.get('overrides')} -> {rmeta.get('overrides')}\n"
    if "models" in bmeta and bmeta["models"] != rmeta.get("models"):
        head += "\n**Model files differ between the two runs** (meta.json `models`).\n"
    return head


def report(base: Path, run: Path, tol: int, images_only: bool) -> int:
    shutil.rmtree(run / "diffs", ignore_errors=True)
    bmeta = json.loads((base / "meta.json").read_text())
    rmeta = json.loads((run / "meta.json").read_text())
    runits = {u["unit"]: u for u in rmeta["units"]}
    rows, details, total = [], [], 0
    with ThreadPoolExecutor(8) as pool:  # decoding and comparing pages releases the GIL
        for bu in bmeta["units"]:
            if not (run / bu["unit"]).exists():
                continue
            row, lines = _unit_report(pool, base, run, bu, runits.get(bu["unit"], {}), tol, images_only)
            rows.append(row)
            total += len(lines)
            if lines:
                details.append(f"\n## {bu['unit']}\n\n" + "\n".join(lines))
    table = (
        "\n| unit | pages | image changed | text changed | time ref / run |\n"
        "|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
    )
    verdict = "\nNo differences.\n" if not total else ""
    text = _head(base, run, bmeta, rmeta, tol, images_only) + table + verdict + "".join(details) + "\n"
    (run / "report.md").write_text(text)
    print(text)
    log(f"report: {(run / 'report.md').relative_to(ROOT)}")
    return 1 if total else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sets = {
        "type": lambda s: s.split(","),
        "default": DEFAULT_SETS,
        "help": f"comma-separated, from: {', '.join(SETS)}",
    }
    setting = {
        "action": "append",
        "default": [],
        "metavar": "PATH=VALUE",
        "help": "settings override (repeatable)",
    }
    r = sub.add_parser("run", help="draft and letter the sets into a new run")
    r.add_argument("--name", required=True)
    r.add_argument("--sets", **sets)
    r.add_argument("--set", **setting)
    r.add_argument("--force", action="store_true", help="replace an existing run of that name")
    c = sub.add_parser("check", help="run again with the reference's overrides and report differences")
    c.add_argument("--against", required=True)
    c.add_argument("--name", default=None, help="default: check-<timestamp>")
    c.add_argument("--only", default=None, help="comma-separated units or sets, e.g. ch6,om10")
    c.add_argument("--set", **setting)
    c.add_argument("--force", action="store_true")
    m = sub.add_parser("compare", help="report differences between two existing runs")
    m.add_argument("a")
    m.add_argument("b")
    m.add_argument(
        "--images-only", action="store_true", help="only the rendered pages (e.g. against an old run)"
    )
    f = sub.add_parser("fixtures", help="write the fixtures from a run's project files")
    f.add_argument("--from", dest="source", required=True)
    f.add_argument("--sets", **sets)
    f.add_argument("--to", type=Path, default=FIXTURES, help=f"default: {FIXTURES.relative_to(ROOT)}")
    for q in (r, c):
        q.add_argument("--fixtures", type=Path, default=None, help="fixtures folder (default: eval/fixtures)")
    for q in (c, m):
        q.add_argument("--tol", type=int, default=PIXEL_TOL, help="per-channel pixel tolerance")
    a = p.parse_args()
    handlers = {"run": cmd_run, "check": cmd_check, "compare": cmd_compare, "fixtures": cmd_fixtures}
    sys.exit(handlers[a.cmd](a))


if __name__ == "__main__":
    main()
