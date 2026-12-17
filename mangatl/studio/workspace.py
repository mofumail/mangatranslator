"""The studio's state: one engine, the open projects, and per project its pages, claims, notes,
reports and activity. The MCP tools (mangatl.studio.tools) and the inspector UI
(mangatl.studio.web) are two views of this.

A project is a folder of page images. Its work lives in the studio's workspace, one directory
per project:

    project.mtl     the page documents (mangatl.project.store), with their history
    out/            the rendered pages (<name>_translated.png)
    studio.json     per page: draft status, last render's outcomes, reports, reviews; the
                    glossary, the style sheet, the page notes
    notes.md        the chapter notes every worker gets (characters, terms, style decisions)
    activity.jsonl  every tool call: who, what, on which page, how it went

Drafting runs the pipeline up to the translation (detect, clean, OCR, font sizes) and leaves
the text to the agent; set_translations draws it and measures how each region came out.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from mangatl.common.log import log_message
from mangatl.engine import Engine, Priority
from mangatl.engine.models import Model
from mangatl.settings import FONTS_DIR, Settings
from mangatl.typeset.style import SMALL_TEXT, LetterStyle, font_packs, resolve

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
WORK_CACHE = 8  # stored pages kept loaded (a page's working data: masks, crops, canvas)
CLAIM_TTL_S = 15 * 60  # a claim nobody renews lapses
ACTIVITY_KEPT = 5000  # in memory, for the UI (all of it stays in activity.jsonl)
# The problem of a bubble's text under SMALL_TEXT of its size cap (the source dialogue's size): it
# reads as crowded. Text on the art isn't held to it: its cap is a ceiling, not the source's size.
# Small text is the letterers' to solve (line breaks, room, size), not the words': the translator's
# and the editor's results leave it out (run 6: a fifth of the translator's turns reworked lines for
# it, and half the lines flagged were within their ~N).
SMALL = "small text"
UNDERFILLED = 0.2  # text at its size cap covering less of the bubble than this: a hint to go bigger
MAX_PREVIEWS = 4
PAGE_EDITS = {"set_translations", "fix_regions", "annotate_regions"}  # tools that change a page's look
TAKEN_OVER = 0.6  # a text-on-art region this much inside an added box is replaced by it
REGION_FIELDS = {"speaker", "source", "dismissed", "link"}  # what annotate / set_script regions set
SCRIPT_FIELDS = {"order", "regions", "links", "translations", "speakers", "styles"}
SCRIPT_REGION_FIELDS = REGION_FIELDS - {"link"}  # set_script links sentences with `links`
# About how many characters a bubble holds at its size cap: k * width * height / cap^2 (run 3:
# text that fitted at its cap had a median of 0.43; bubble shape matters as much as length)
FITS_PER_AREA = 0.45
# A bubble is too narrow for some words when fewer letters than this fit on one line at its size cap
# (2-3% of a script's words are longer); wider ones don't say (`longest_word`)
WIDE_WORD = 10

# The style sheet new projects start with: lettering in capitals, as in English manga
DEFAULT_PRESETS = {
    "dialogue": {"font": "CC Wild Words", "caps": True},
    "shout": {"font": "CC Wild Words", "caps": True, "bold": True, "scale": 1.3},
    "thought": {"font": "CC Wild Words", "caps": True, "italic": True},
    "whisper": {"font": "CC Wild Words", "caps": True, "scale": 0.85},
    "narration": {"font": "Anime Ace", "caps": True},
}

# How a region's text came out (stages.render outcomes); the ones that need work
# (problems and hints are short codes with their numbers: every later request re-reads them, and the
# playbook says what to do about each)
PROBLEMS = {
    "below_min_font": "below minimum size",
    "kept_original_no_fit": "doesn't fit, original kept",
    "failed": "not placed",
}


class StudioError(ValueError):
    """A request the studio refuses, with a message for the agent."""


def _natural_key(path: Path) -> tuple:
    """Paths in reading order: numbers by value (page 2 before page 10)."""
    return tuple(
        tuple((0, int(t), t) if t.isdigit() else (1, t.lower(), t) for t in re.split(r"(\d+)", part) if t)
        for part in path.parts
    )


def _slug(folder: Path) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", folder.name).strip("-") or "project"
    return f"{name}-{hashlib.sha1(str(folder).encode()).hexdigest()[:6]}"


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(path)


class Studio:
    def __init__(self, engine: Engine, workspace: Path, overrides: list[str] | None = None):
        self.engine = engine
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.overrides = overrides or []
        self.lock = threading.Lock()
        self.projects: dict[str, StudioProject] = {}
        for meta in sorted(self.workspace.glob("*/studio.json")):
            try:
                folder = Path(json.loads(meta.read_text())["folder"])
                self.projects[meta.parent.name] = StudioProject(self, meta.parent, folder)
            except Exception as e:  # a broken project shouldn't keep the studio from starting
                log_message(f"Studio: skipped {meta.parent.name}: {e!r}", always_print=True)

    def settings(self) -> Settings:
        """The settings drafts are made with: the defaults, the studio's style sheet, the
        overrides it was started with. Text on the art is drafted when its detector is here."""
        outside = self.engine.path(Model.OUTSIDE_TEXT).exists()
        settings = Settings().updated(
            **{
                "detection.outside_text.enabled": outside,
                "detection.outside_text.cover_with_bubbles": outside,
                "typesetting.presets": {k: LetterStyle.model_validate(v) for k, v in DEFAULT_PRESETS.items()},
                "typesetting.synthetic_styles": True,
                "typesetting.em_dash": True,
                "typesetting.grow_short_text": True,
                "typesetting.hyphenate_before_scaling": False,
                "typesetting.hyphenate_narrow": True,
            }
        )
        return settings.overridden(self.overrides)

    def open(self, folder: str | Path) -> StudioProject:
        path = Path(folder).expanduser().resolve()
        if not path.is_dir():
            raise StudioError(f"not a folder: {path}")
        with self.lock:
            for p in self.projects.values():
                if p.folder == path:
                    p.refresh_pages()
                    return p
            project = StudioProject(self, self.workspace / _slug(path), path)
            self.projects[project.id] = project
            return project

    def get(self, project_id: str | None) -> StudioProject:
        if project_id is None:
            if len(self.projects) == 1:
                return next(iter(self.projects.values()))
            raise StudioError(f"name the project; open ones: {sorted(self.projects)}")
        if project_id not in self.projects:
            raise StudioError(
                f"no open project {project_id!r}; open ones: {sorted(self.projects)} (open_project first)"
            )
        return self.projects[project_id]


class StudioProject:
    def __init__(self, studio: Studio, directory: Path, folder: Path):
        from mangatl.project import capture

        self.studio = studio
        self.engine = studio.engine
        self.dir = directory
        self.id = directory.name
        self.folder = folder
        self.out = directory / "out"
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()  # meta, claims, activity, notes
        self._page_locks: dict[str, threading.RLock] = defaultdict(threading.RLock)
        self._work: OrderedDict[str, Any] = OrderedDict()  # page id -> WorkPage
        self._work_lock = threading.Lock()  # the cache (a page's own use is under its page lock)
        self._shapes: dict[tuple, str | None] = {}  # bubble outlines, by page, region and box
        self._widths: dict[tuple, float | None] = {}  # bubbles' usable widths (_usable_width)
        self.claims: dict[str, tuple[str, float]] = {}
        self.job = None
        meta_path = directory / "studio.json"
        self.meta: dict[str, Any] = (
            json.loads(meta_path.read_text())
            if meta_path.exists()
            else {"folder": str(folder), "created": time.time(), "pages": {}}
        )
        for page in self.meta["pages"].values():
            if page.get("draft") in ("queued", "drafting"):  # a draft the last studio didn't finish
                page["draft"] = "pending"
            if "report" in page:  # one report per page, before reports accumulated
                page.setdefault("reports", []).append(page.pop("report"))
        self.activity: list[dict] = []
        log = directory / "activity.jsonl"
        if log.exists():
            self.activity = [
                json.loads(line) for line in log.read_text().splitlines()[-ACTIVITY_KEPT:] if line
            ]
        self.config = self._with_sheet(studio.settings())
        self.store = capture.open_project(directory / "project.mtl")
        self.refresh_pages()

    # ------------------------------------------------------------------ pages
    def refresh_pages(self) -> None:
        files = sorted(
            (p for p in self.folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=_natural_key,
        )
        with self.lock:
            self.files = [p.relative_to(self.folder).as_posix() for p in files]
            for pid in self.files:
                self.meta["pages"].setdefault(pid, {"draft": "pending"})
            self._list_pages()
            self._save_meta()

    def _list_pages(self) -> None:
        """The pages to work on: each image file, or a long strip's sections in its place."""
        self.pages = [s for f in self.files for s in (self.meta["pages"][f].get("sections") or [f])]

    def _file_of(self, page_id: str) -> str:
        """The image file a page comes from (a strip's section: the strip)."""
        meta = self.meta["pages"].get(page_id)
        if meta is None or (page_id not in self.files and "strip" not in meta):
            raise StudioError(f"no page {page_id!r} in {self.id}; pages: {self.pages}")
        return meta.get("strip", page_id)

    def page(self, page_id: str) -> dict:
        if page_id not in self.meta["pages"] or page_id not in self.pages:
            raise StudioError(f"no page {page_id!r} in {self.id}; pages: {self.pages}")
        return self.meta["pages"][page_id]

    def _drafted(self, page_id: str) -> dict:
        page = self.page(page_id)
        if page.get("draft") != "drafted":
            raise StudioError(f"page {page_id} isn't drafted yet ({page.get('draft')}); draft it first")
        return page

    def output_path(self, page_id: str) -> Path:
        """The rendered page (a strip's section: out/sections/, the strip's own output stitched
        from them)."""
        if "#" in page_id:
            file, n = page_id.rsplit("#", 1)
            p = Path(file)
            return self.out / "sections" / p.parent / f"{p.stem}_{n}.png"
        p = Path(page_id)
        return self.out / p.parent / f"{p.stem}_translated.png"

    def _save_meta(self) -> None:
        with self.lock:
            _write_json(self.dir / "studio.json", self.meta)

    # ------------------------------------------------------------------ activity, claims, notes
    def log(self, worker: str, tool: str, page: str | None, ok: bool, summary: str, ms: float) -> None:
        with self.lock:
            entry = {
                "seq": (self.activity[-1]["seq"] + 1) if self.activity else 1,
                "t": time.time(),
                "worker": worker or "?",
                "tool": tool,
                "page": page,
                "ok": ok,
                "summary": summary[:500],
                "ms": round(ms),
            }
            self.activity.append(entry)
            del self.activity[:-ACTIVITY_KEPT]
            with open(self.dir / "activity.jsonl", "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def claimed_by(self, page_id: str) -> str | None:
        claim = self.claims.get(page_id)
        if claim and time.time() - claim[1] < CLAIM_TTL_S:
            return claim[0]
        return None

    def claim(self, page_id: str, worker: str, take_over: bool = False) -> str | None:
        """Claim a page for `worker`; returns the holder it took over from (take_over), if any."""
        if not worker:
            raise StudioError("say who you are: pass worker (e.g. 'page-3')")
        self.page(page_id)
        with self.lock:
            holder = self.claimed_by(page_id)
            if holder and holder != worker and not take_over:
                left = CLAIM_TTL_S - (time.time() - self.claims[page_id][1])
                raise StudioError(
                    f"page {page_id} is claimed by {holder} (lapses in {left:.0f} s unless renewed; "
                    "start_pages with take_over=true once that worker has finished)"
                )
            self.claims[page_id] = (worker, time.time())
            page = self.page(page_id)
            if page.get("state") in (None, "drafted", "changes_requested"):
                page["state"] = "in_progress"
                self._save_meta()
            return holder if holder != worker else None

    def _may_edit(self, page_id: str, worker: str) -> None:
        """Anyone may change a page nobody holds (a coordinator's touch-up doesn't claim it);
        a page held by another worker is theirs until released or taken over."""
        if not worker:
            raise StudioError("say who you are: pass worker (e.g. 'page-3')")
        holder = self.claimed_by(page_id)
        if holder and holder != worker:
            raise StudioError(
                f"page {page_id} is claimed by {holder}; start_pages with take_over=true once that worker has finished"
            )
        self.renew(worker)

    def renew(self, worker: str) -> None:
        """Any call by a worker renews every claim it holds (a batch's later pages wait while it
        works on the first)."""
        if not worker:
            return
        now = time.time()
        with self.lock:
            for page_id, (holder, t) in list(self.claims.items()):
                if holder == worker and now - t < CLAIM_TTL_S:
                    self.claims[page_id] = (worker, now)

    def start(self, pages: list[str], worker: str, take_over: bool = False) -> dict:
        """Claim a batch of pages for a letterer (all or none) and return what it needs: the notes
        for letterers and these pages' notes, the style sheet's presets, and each page (regions
        with their translations, reviews, reports)."""
        if not pages:
            raise StudioError("give the pages to work on")
        for page_id in pages:
            self._drafted(page_id)
        with self.lock:
            if not take_over:
                for page_id in pages:
                    holder = self.claimed_by(page_id)
                    if holder and holder != worker:
                        raise StudioError(
                            f"page {page_id} is claimed by {holder}; take_over=true once that worker has finished"
                        )
            taken = [h for p in pages if (h := self.claim(p, worker, take_over))]
        out: dict[str, Any] = {"worker": worker, "notes": self.notes() or "(no notes yet)"}
        page_notes = {p: n for p, n in self.page_notes().items() if p in pages}
        if page_notes:
            out["page_notes"] = page_notes
        out["presets"] = sorted(self.config.typesetting.presets)
        out["pages"] = {p: agent_page(self.page_info(p), full=True) for p in pages}
        if taken:
            out["taken_over_from"] = sorted(set(taken))
        return out

    def release_all(self, reports: dict[str, str], worker: str) -> None:
        """Release a letterer's pages, each with its report (all checked first). A page the worker
        hasn't looked at since its last change is refused (run 6: a letterer skipped a page)."""
        for page_id in reports:
            self.page(page_id)
            holder = self.claimed_by(page_id)
            if holder and holder != worker:
                raise StudioError(f"page {page_id} is claimed by {holder}, not {worker}")
        if unseen := [page_id for page_id in reports if not self._checked(page_id, worker)]:
            raise StudioError(
                f'look at {", ".join(unseen)} first: view_page(page, layer="review", worker="{worker}") '
                "after your last change"
            )
        for page_id, report in reports.items():
            self.release(page_id, worker, report)

    def _checked(self, page_id: str, worker: str) -> bool:
        """Whether the worker's last look at the page (view_page) came after its last change."""
        with self.lock:
            for e in reversed(self.activity):
                if e["worker"] == worker and e["page"] == page_id and e["ok"]:
                    if e["tool"] == "view_page":
                        return True
                    if e["tool"] in PAGE_EDITS:
                        return False
        return False

    def release(self, page_id: str, worker: str, report: str) -> None:
        self.claim(page_id, worker)  # only the holder releases
        with self.lock:
            del self.claims[page_id]
            page = self.page(page_id)
            if report:
                page.setdefault("reports", []).append({"worker": worker, "text": report, "t": time.time()})
            if page.get("state") in (None, "drafted", "in_progress", "changes_requested"):
                page["state"] = "translated"
            self._save_meta()

    def review(self, approved: list[str], changes: dict[str, str], worker: str) -> dict[str, str]:
        """Approve pages, or ask for changes with notes the next worker on the page reads; all
        or nothing. Returns each page's state."""
        if not approved and not changes:
            raise StudioError("name the pages: approved and/or changes")
        if set(approved) & set(changes):
            raise StudioError(f"approved and changes both name {sorted(set(approved) & set(changes))}")
        if empty := [page for page, notes in changes.items() if not notes.strip()]:
            raise StudioError(f"say what to change on {', '.join(empty)}")
        verdicts = {
            **{page: ("approved", "") for page in approved},
            **{page: ("changes_requested", n) for page, n in changes.items()},
        }
        for page_id in verdicts:
            self._drafted(page_id)
        with self.lock:
            now = time.time()
            for page_id, (verdict, notes) in verdicts.items():
                page = self.page(page_id)
                page.setdefault("reviews", []).append(
                    {"worker": worker, "verdict": verdict, "notes": notes, "t": now}
                )
                page["state"] = verdict
            self._save_meta()
        return {page_id: verdict for page_id, (verdict, _) in verdicts.items()}

    def notes(self) -> str:
        path = self.dir / "notes.md"
        return path.read_text() if path.exists() else ""

    def page_notes(self) -> dict[str, str]:
        """Notes for single pages (OCR fixes, links, which effects to dismiss), in page order."""
        notes = self.meta.get("page_notes") or {}
        return {p: notes[p] for p in self.pages if p in notes}

    def update_notes(self, text: str, mode: str, page: str | None = None) -> str:
        """The chapter notes (notes.md), or with `page` that page's notes; "" clears a page's."""
        if mode not in ("replace", "append"):
            raise StudioError("mode is 'replace' or 'append'")
        with self.lock:
            if page is not None:
                self.page(page)
                notes = self.meta.setdefault("page_notes", {})
                old = notes.get(page, "")
                new = (text if mode == "replace" else (old.rstrip() + "\n" + text)).strip()
                if new:
                    notes[page] = new
                else:
                    notes.pop(page, None)
                self._save_meta()
                return new
            new = text if mode == "replace" else (self.notes().rstrip() + "\n\n" + text).strip()
            (self.dir / "notes.md").write_text(new + "\n")
            return new

    # ------------------------------------------------------------------ drafting
    def start_draft(self, pages: list[str] | None, redo: bool) -> None:
        with self.lock:
            if self.job is not None and self.job.status in ("queued", "running"):
                return
            files = list(dict.fromkeys(self._file_of(p) for p in (pages or self.files)))
            todo = [f for f in files if redo or self.meta["pages"][f].get("draft") != "drafted"]
            for f in todo:
                for p in [f, *(self.meta["pages"][f].get("sections") or [])]:
                    self.meta["pages"][p].update(draft="queued", error=None)
            self._save_meta()
            if todo:
                self.job = self.engine.jobs.submit(
                    lambda cancel: self._draft_all(todo, cancel), Priority.BATCH, label=f"draft {self.id}"
                )

    def _draft_all(self, pages: list[str], cancel) -> None:
        for page_id in pages:
            if cancel.is_cancelled():
                with self.lock:
                    for p in pages:
                        if self.meta["pages"][p]["draft"] == "queued":
                            self.meta["pages"][p]["draft"] = "pending"
                    self._save_meta()
                return
            with self.lock:
                for p in [page_id, *(self.meta["pages"][page_id].get("sections") or [])]:
                    self.meta["pages"][p]["draft"] = "drafting"
                self._save_meta()
            t0 = time.time()
            try:
                with self._page_locks[page_id]:
                    regions = self._draft(page_id, cancel)
                self.log("studio", "draft", page_id, True, f"{regions} regions", (time.time() - t0) * 1000)
            except Exception as e:
                with self.lock:
                    for p in [page_id, *(self.meta["pages"][page_id].get("sections") or [])]:
                        self.meta["pages"][p].update(draft="error", error=f"{type(e).__name__}: {e}")
                    self._save_meta()
                self.log(
                    "studio", "draft", page_id, False, f"{type(e).__name__}: {e}", (time.time() - t0) * 1000
                )

    def _draft(self, file: str, cancel) -> int:
        """Detect, clean, read and size one image file (a long strip: its sections); record it;
        render it (no text yet). Returns the number of regions."""
        from mangatl.pipeline import draft

        config = self.config.with_models(self.engine.models(Priority.BATCH))
        drafted = draft.draft_file(
            self.store,
            file,
            self.folder / file,
            config,
            self.output_path(file),
            section_output=self.output_path,
            cancel=cancel,
        )
        for d in drafted:
            self._write(self.output_path(d.page_id), d.image, d.work.target_mode)
        sections = [d.page_id for d in drafted] if drafted[0].page_id != file else []
        if sections:
            self._stitch(sections, file, drafted[0].work.target_mode)
        with self._work_lock:
            for d in drafted:
                self._work.pop(d.page_id, None)
            redrawn = {d.page_id for d in drafted}
            self._shapes = {k: v for k, v in self._shapes.items() if k[0] not in redrawn}
            self._widths = {k: v for k, v in self._widths.items() if k[0] not in redrawn}
        with self.lock:
            pages = self.meta["pages"]
            for gone in set(pages[file].get("sections") or []) - set(sections):
                pages.pop(gone, None)
            for d in drafted:
                page = pages.setdefault(d.page_id, {})
                page.update(
                    draft="drafted",
                    error=None,
                    outcomes=d.outcomes,
                    version=page.get("version", 0) + 1,
                    state="drafted",
                )
                if sections:
                    page["strip"] = file
            pages[file].update(draft="drafted", error=None)
            if sections:
                pages[file]["sections"] = sections
            else:
                pages[file].pop("sections", None)
            self._list_pages()
            self._save_meta()
        for d in drafted:
            self._summarize(d.page_id)
        return sum(len(d.work.ordered) for d in drafted)

    def _stitch(self, sections: list[str], file: str, mode: str) -> None:
        """A strip's output: its sections' renders, top to bottom."""
        from mangatl.pipeline import draft

        images = []
        for sid in sections:
            with Image.open(self.output_path(sid)) as im:
                images.append(im.convert(mode))
        self._write(self.output_path(file), draft.stitch(images, mode), mode)

    def _write(self, out: Path, image: Image.Image, mode: str) -> None:
        from mangatl.common.image_utils import save_image_with_compression

        out.parent.mkdir(parents=True, exist_ok=True)
        save_image_with_compression(
            image if image.mode == mode else image.convert(mode),
            out,
            jpeg_quality=self.config.output.jpeg_quality,
            png_compression=self.config.output.png_compression,
            verbose=False,
        )

    def wait_draft(self, seconds: float) -> None:
        job = self.job
        if job is None or seconds <= 0:
            return
        try:
            job.result(timeout=seconds)
        except Exception:  # timeout, or a failed job: the pages say which
            pass

    # ------------------------------------------------------------------ editing
    def work(self, page_id: str):
        """The stored page, loaded for the stages (cached)."""
        from mangatl.pipeline import stored

        with self._work_lock:
            w = self._work.get(page_id)
            if w is not None:
                self._work.move_to_end(page_id)
                return w
        # the studio only edits text and lettering after drafting: no OCR crops needed
        w = stored.load(self.store, page_id, self.engine.models(Priority.INTERACTIVE), crops=False)
        # the project's style sheet is the one every page follows (pages keep the settings they
        # were drafted with otherwise)
        ts = self.config.typesetting
        drafted_base = w.config.typesetting.base_size
        w.config = w.config.updated(
            **{
                "runtime.verbose": False,
                "typesetting.presets": ts.presets,
                "typesetting.base_size": ts.base_size,
                "typesetting.synthetic_styles": ts.synthetic_styles,
                "typesetting.em_dash": ts.em_dash,
                "typesetting.grow_short_text": ts.grow_short_text,
                "typesetting.hyphenate_before_scaling": ts.hyphenate_before_scaling,
                "typesetting.hyphenate_narrow": ts.hyphenate_narrow,
            }
        )
        if w.typeset_done and drafted_base != ts.base_size:
            from mangatl.pipeline import stages

            stages.typeset(w)
        with self._work_lock:
            self._work[page_id] = w
            while len(self._work) > WORK_CACHE:
                self._work.popitem(last=False)
        return w

    def edit(
        self,
        page_id: str,
        worker: str,
        *,
        order: list[str] | None = None,
        regions: dict[str, dict] | None = None,
        translations: dict[str, str] | None = None,
        styles: dict | None = None,
        speakers: dict[str, str] | None = None,
        links: list[list[str]] | None = None,
    ) -> dict:
        """Every change to a page's text in one render: the reading order (every translatable
        region, once), region fields (speaker; source: the corrected Japanese; dismissed: why it
        isn't text, "" restores it; link: a name shared by the bubbles of one sentence, "" unlinks),
        links (the bubbles of each sentence split across bubbles, in reading order; a group of one
        unlinks it), translations, styles (merged into each region's) and speakers. Everything is
        checked before anything changes."""
        regions, translations, styles, speakers = (
            regions or {},
            translations or {},
            styles or {},
            speakers or {},
        )
        self._drafted(page_id)
        self._may_edit(page_id, worker)
        linked = [r for group in links or [] for r in group]
        with self._page_locks[page_id]:
            w = self.work(page_id)
            ids = [item["region_id"] for item in w.ordered]
            _check_edit(page_id, ids, order, regions, [*regions, *translations, *styles, *speakers, *linked])
            new_styles = {
                rid: self._merged_style(w.ordered[ids.index(rid)], st) for rid, st in styles.items()
            }
            n = len(ids)
            if len(w.translations) != n:
                w.translations = [""] * n
            if len(w.ocr_texts) != n:
                w.ocr_texts = [item.get("ocr_text") or "" for item in w.ordered]
            if order is not None:
                pick = [ids.index(r) for r in order]
                w.ordered = [w.ordered[k] for k in pick]
                w.translations = [w.translations[k] for k in pick]
                w.ocr_texts = [w.ocr_texts[k] for k in pick]
            at = {item["region_id"]: k for k, item in enumerate(w.ordered)}
            ran = _apply_regions(w, at, regions)
            for rid, name in speakers.items():
                _set_field(w.ordered[at[rid]], "speaker", name)
            for group in links or []:
                for rid in group:
                    _set_field(w.ordered[at[rid]], "link", "+".join(group) if len(group) > 1 else None)
            for rid, text in translations.items():
                w.translations[at[rid]] = text.strip()
            if translations:
                ran.add("translate")
            for rid, st in new_styles.items():
                _set_style(w.ordered[at[rid]], st)
            changed = list(dict.fromkeys([*regions, *linked, *speakers, *translations, *new_styles]))
            label = _edit_label(worker, order, regions, bool(translations), bool(new_styles or speakers))
            self._commit(page_id, w, worker, label, ran, None if order is not None else changed)
        return self.page_info(page_id, only=None if order is not None else changed)

    def set_translations(
        self,
        page_id: str,
        translations: dict[str, str],
        worker: str,
        styles: dict | None = None,
        speakers: dict[str, str] | None = None,
    ) -> dict:
        """Set translations, styles (merged into each region's) and speakers, and re-render."""
        return self.edit(page_id, worker, translations=translations, styles=styles, speakers=speakers)

    def set_script(self, pages: dict[str, dict], worker: str) -> dict:
        """The translator's pass over several pages: per page any of order, regions (speaker,
        source, dismissed), links, translations, speakers (as edit), one render each. Returns per
        page only what the words still need: the regions untranslated and those whose text doesn't
        fit (small text is the letterers'); and the page's sentence links when they were set."""
        for page_id, change in pages.items():
            self._drafted(page_id)
            extra = set(change) - SCRIPT_FIELDS
            if extra:
                raise StudioError(
                    f"{page_id}: unknown fields {sorted(extra)}; allowed: {sorted(SCRIPT_FIELDS)}"
                )
            for rid, fields in (change.get("regions") or {}).items():
                bad = set(fields) - SCRIPT_REGION_FIELDS
                if bad:
                    raise StudioError(
                        f"{page_id} {rid}: unknown fields {sorted(bad)}; allowed: {sorted(SCRIPT_REGION_FIELDS)}"
                        + (
                            "; link sentences with the page's links: [[ids in reading order]]"
                            if "link" in bad
                            else ""
                        )
                    )
        out = {}
        for page_id, change in pages.items():
            self.edit(page_id, worker, **change)
            info = self.page_info(page_id)
            entry: dict[str, Any] = {"translated": f"{info['translated']}/{info['regions_total']}"}
            untranslated = [e.split(": ", 1)[0] for e in info["problems"] if e.endswith(": not translated")]
            problems = {
                rid: left
                for rid, text in (e.split(": ", 1) for e in info["problems"])
                if text != "not translated" and (left := _for_the_words(text))
            }
            if untranslated:
                entry["untranslated"] = untranslated
            if problems:
                entry["problems"] = problems
            if "links" in change:
                groups: dict[str, list[str]] = {}
                for r in info["regions"]:
                    if r.get("linked_with"):
                        key = "+".join(sorted([r["id"], *r["linked_with"]]))
                        groups.setdefault(key, [r["id"], *r["linked_with"]])
                entry["links"] = list(groups.values())
            out[page_id] = entry
        return out

    def _merged_style(self, item: dict, change: dict | None) -> dict | None:
        """A region's own style with `change` merged in (a field set to None is cleared; None for
        the whole change clears the style); validated against the fonts and the sheet."""
        if change is None:
            return None
        style = {**(item.get("style") or {}), **change}
        style = {k: v for k, v in style.items() if v is not None}
        try:
            checked = LetterStyle.model_validate(style)
        except ValueError as e:
            raise StudioError(f"bad style for {item['region_id']}: {e}") from e
        self._check_style(checked, item["region_id"])
        return checked.model_dump(exclude_none=True) or None

    def _check_style(self, style: LetterStyle, where: str) -> None:
        if style.font and style.font not in font_packs(FONTS_DIR):
            raise StudioError(f"{where}: no font {style.font!r}; fonts: {sorted(font_packs(FONTS_DIR))}")
        presets = self.config.typesetting.presets
        if style.preset and style.preset not in presets:
            raise StudioError(f"{where}: no preset {style.preset!r}; the sheet has {sorted(presets)}")

    def _commit(
        self, page_id: str, w, worker: str, label: str, ran: set[str], regions: list[str] | None
    ) -> None:
        """Render the working page, record its changes, write the output (the page lock is held)."""
        from mangatl.pipeline import stages, stored

        if not w.typeset_done:
            stages.typeset(w)
        outcomes: dict = {}
        image = stages.render(w, outcomes=outcomes)
        stored.save(self.store, page_id, w, author="agent", label=label, ran=ran, region_ids=regions)
        self._write(self.output_path(page_id), image, w.target_mode)
        with self.lock:
            page = self.page(page_id)
            page.update(outcomes=outcomes, version=page.get("version", 0) + 1, rendered=time.time())
            self._save_meta()
            strip = page.get("strip")
        if strip:
            self._stitch(self.meta["pages"][strip]["sections"], strip, w.target_mode)
        self._summarize(page_id)

    def _summarize(self, page_id: str) -> None:
        """The page's counts as get_page computes them, for project_status (one source of truth)."""
        info = self.page_info(page_id)
        with self.lock:
            self.page(page_id)["summary"] = {
                k: info[k] if k != "problems" else len(info[k])
                for k in ("regions_total", "translated", "dismissed", "problems", "hints")
            }
            self._save_meta()

    def annotate(self, page_id: str, regions: dict[str, dict], worker: str) -> dict:
        """Region fields (speaker, source, dismissed, link: see edit), and re-render."""
        return self.edit(page_id, worker, regions=regions)

    def set_order(self, page_id: str, order: list[str], worker: str) -> dict:
        """Put the page's regions in this reading order (every translatable region, once)."""
        return self.edit(page_id, worker, order=order)

    def fix_regions(
        self,
        page_id: str,
        worker: str,
        *,
        add: list[list[int]] | None = None,
        split: dict[str, list[list[int]]] | None = None,
        merge: list[list[str]] | None = None,
        clean: list[list[int]] | None = None,
    ) -> dict:
        """Region editing on the art, in one render: `add` text the detector missed (one box per
        text; text-on-art regions mostly inside the box are replaced), `split` a text-on-art region into several boxes, `merge` text-on-art regions into
        one, `clean` leftover lettering in boxes. Boxes are page pixels [x1, y1, x2, y2].
        Everything is checked before anything changes. Returns the new regions (read, not yet
        translated) and what the replaced ones carried."""
        from mangatl.pipeline import regions as edit

        add, split, merge, clean = add or [], split or {}, merge or [], clean or []
        if not (add or split or merge or clean):
            raise StudioError("give add, split, merge or clean")
        self._drafted(page_id)
        self._may_edit(page_id, worker)
        with self._page_locks[page_id]:
            w = self.work(page_id)
            plan = _RegionPlan.of(page_id, w, add, split, merge, clean)
            ordered = {item["region_id"]: k for k, item in enumerate(w.ordered)}
            replaced = {}
            for rid in plan.used:
                k = ordered.get(rid)
                if k is not None:
                    text = w.translations[k] if k < len(w.translations) else ""
                    replaced[rid] = {"ocr": w.ordered[k].get("ocr_text") or "", "translation": text}
            new: list[str] = []
            if plan.added:
                new += edit.add_text(w, plan.added, remove=plan.taken)
            for rid, parts in plan.splits.items():
                new += edit.add_text(w, parts, remove=[rid])
            for group, union in plan.merges:
                new += edit.add_text(w, union, remove=group)
            changed = edit.clean_up(w, plan.cleans) if plan.cleans else []
            label = f"regions {plan.summary()} by {worker}"
            self._commit(page_id, w, worker, label, {"detect", "clean", "ocr", "typeset"}, new)
        info = self.page_info(page_id, only=new)
        if replaced:
            info["replaced"] = replaced
        if plan.cleans:
            info["cleaned"] = [_cleaned(box, share) for box, share in zip(plan.cleans, changed, strict=True)]
        return info

    def history(self, page_id: str, region_id: str) -> list[dict]:
        """A region's past translations, source reads, speakers, styles and dismissals."""
        self._drafted(page_id)
        keep = {"translation", "ocr", "speaker", "style", "dismissed", "link"}
        return [
            {"t": round(h["t"]), "by": h["label"], "field": h["field"], "old": h["old"], "new": h["new"]}
            for h in self.store.region_history(page_id, region_id)
            if h["field"] in keep
        ]

    def preview(self, page_id: str, region_id: str, variants: list[dict]) -> tuple[Image.Image, list[dict]]:
        """Render up to MAX_PREVIEWS variants ({"text", "style"}: the style merges into the region's
        own) of one region without keeping any; returns them side by side, and their outcomes."""
        from mangatl.pipeline import stages

        self._drafted(page_id)
        if not variants:
            raise StudioError("give at least one variant ({text, style})")
        variants = variants[:MAX_PREVIEWS]
        with self._page_locks[page_id]:
            w = self.work(page_id)
            ids = [item["region_id"] for item in w.ordered]
            if region_id not in ids:
                raise StudioError(f"no translatable region {region_id} on {page_id}; its regions: {ids}")
            idx = ids.index(region_id)
            item = w.ordered[idx]
            if len(w.translations) != len(ids):
                w.translations = [""] * len(ids)
            if not w.typeset_done:
                stages.typeset(w)
            text0, style0 = w.translations[idx], item.get("style")
            crops, results = [], []
            try:
                for v in variants:
                    w.translations[idx] = str(v.get("text", text0)).strip()
                    _set_style(item, style0)  # each variant starts from the region's own style
                    _set_style(
                        item, self._merged_style(item, v.get("style") or {}) if "style" in v else style0
                    )
                    outcomes: dict = {}
                    image = stages.render(w, outcomes=outcomes)
                    o = outcomes.get(region_id, {})
                    kind = "outside" if item.get("is_outside_text") else "bubble"
                    tried = {"translation": w.translations[idx], "kind": kind, **o}
                    problem = _problem(tried, bool(o.get("rewrapped")), bool(o.get("crosses")))
                    results.append(
                        {
                            "variant": len(results) + 1,
                            **{k: v for k, v in o.items() if k not in ("rewrapped", "crosses", "auto_font")},
                            "problem": problem,
                            "hint": _hint(tried, o.get("auto_font"), bool(problem)) if o else None,
                        }
                    )
                    crops.append(
                        _crop_around(
                            image, item["bbox"], o.get("text_box"), (item.get("style") or {}).get("box")
                        )
                    )
            finally:
                w.translations[idx] = text0
                _set_style(item, style0)
        return _side_by_side(crops, [str(r["variant"]) for r in results]), results

    # ------------------------------------------------------------------ style sheet
    def _with_sheet(self, config: Settings) -> Settings:
        sheet = self.meta.get("style_sheet") or {}
        changes: dict[str, Any] = {}
        if "presets" in sheet:
            changes["typesetting.presets"] = {
                k: LetterStyle.model_validate(v) for k, v in sheet["presets"].items()
            }
        if "base_size" in sheet:
            changes["typesetting.base_size"] = sheet["base_size"]
        return config.updated(**changes) if changes else config

    def style_sheet(self) -> dict:
        ts = self.config.typesetting
        return {
            "base_size": ts.base_size,
            "presets": {k: v.model_dump(exclude_none=True) for k, v in ts.presets.items()},
            "fonts": font_packs(FONTS_DIR),
            "note": "bubbles use the 'dialogue' preset and text on the art 'outside' (if the sheet has it) "
            "unless a region names another; base_size None: each page's dialogue size from its lettering",
        }

    def set_style_sheet(
        self, presets: dict | None, base_size: float | None, replace: bool, worker: str
    ) -> dict:
        """Change the chapter's presets (merged, a preset set to None is removed; replace: these
        only) and base size (0: back to each page's own), then re-render every drafted page."""
        from mangatl.pipeline import stages

        ts = self.config.typesetting
        current = {} if replace else {k: v.model_dump(exclude_none=True) for k, v in ts.presets.items()}
        for name, value in (presets or {}).items():
            if value is None:
                current.pop(name, None)
                continue
            try:
                style = LetterStyle.model_validate(value)
            except ValueError as e:
                raise StudioError(f"bad preset {name!r}: {e}") from e
            if style.preset or style.box or style.offset:
                raise StudioError(f"preset {name!r}: presets can't name a preset or place text (box, offset)")
            if style.font and style.font not in font_packs(FONTS_DIR):
                raise StudioError(
                    f"preset {name!r}: no font {style.font!r}; fonts: {sorted(font_packs(FONTS_DIR))}"
                )
            current[name] = style.model_dump(exclude_none=True)
        base = ts.base_size if base_size is None else (base_size or None)
        with self.lock:
            self.meta["style_sheet"] = {"presets": current, "base_size": base}
            self._save_meta()
            self.config = self._with_sheet(self.config)
        typeset_again = base != ts.base_size
        changes = {
            "typesetting.presets": {k: LetterStyle.model_validate(v) for k, v in current.items()},
            "typesetting.base_size": base,
        }
        pages = {}
        for page_id in self.pages:
            if self.page(page_id).get("draft") != "drafted":
                continue
            with self._page_locks[page_id]:
                w = self.work(page_id)
                w.config = w.config.updated(**changes)
                if typeset_again and w.typeset_done:
                    stages.typeset(w)
                self._commit(page_id, w, worker, f"style sheet by {worker}", {"typeset"}, None)
            pages[page_id] = len(self.page_info(page_id)["problems"])
        return {**self.style_sheet(), "problems_per_page": pages}

    # ------------------------------------------------------------------ reading
    def page_info(self, page_id: str, only: list[str] | None = None) -> dict:
        """The page as an agent reads it: regions in reading order with their source text,
        translation and how the translation came out."""
        page = self._drafted(page_id)
        with self._page_locks[page_id]:
            w = self.work(page_id)
            ordered = list(w.ordered)
            translations = (
                list(w.translations) if len(w.translations) == len(ordered) else [""] * len(ordered)
            )
            ocr = list(w.ocr_texts) if len(w.ocr_texts) == len(ordered) else [""] * len(ordered)
            size = w.image.size
            dialogue = getattr(w.sizes, "main_max_font", None)
            config = w.config
            glyphs = dict(w.glyphs or {})
            masks = {
                tuple(c["bbox"]): c.get("base_mask") for c in w.cleaning if c.get("base_mask") is not None
            }
            shapes = {
                item["region_id"]: self._shape(
                    page_id, item, masks.get(tuple(item["bbox"]), item.get("seg_mask"))
                )
                for item in ordered
                if not item.get("is_outside_text")
            }
            cleaned = {tuple(c["bbox"]): c.get("mask") for c in w.cleaning if c.get("mask") is not None}
            padding = getattr(w.sizes, "padding_pixels", None) or config.typesetting.bubbles.padding
            widths = {
                item["region_id"]: self._width(
                    page_id, item, cleaned.get(tuple(item["bbox"])), style, padding
                )
                for item in ordered
                if not item.get("is_outside_text")
                for style in [resolve(item.get("style"), config.typesetting.presets, "bubble")]
            }
        view = _PageView(
            outcomes=page.get("outcomes") or {},
            links=defaultdict(list),
            shapes=shapes,
            glyphs=glyphs,
            presets=config.typesetting.presets,
            dialogue=dialogue,
            widths=widths,
            font=config.typesetting.bubbles.font_dir,
        )
        for item in ordered:
            if item.get("link"):
                view.links[item["link"]].append(item["region_id"])
        regions, problems, hints = [], [], 0
        for n, (item, text, read) in enumerate(zip(ordered, translations, ocr, strict=True), 1):
            region = view.region(n, item, text, read)
            if region.get("problem"):
                problems.append(f"{region['id']}: {region['problem']}")
            hints += "hint" in region
            if only is None or region["id"] in only:
                regions.append(region)
        dismissed = sum(1 for item in ordered if item.get("dismissed"))
        info = {
            "project": self.id,
            "page": page_id,
            "state": page.get("state", "drafted"),
            "size": list(size),
            "dialogue_font_size": dialogue,
            "claimed_by": self.claimed_by(page_id),
            "translated": sum(
                1 for t, item in zip(translations, ordered, strict=True) if t and not item.get("dismissed")
            ),
            "regions_total": len(ordered) - dismissed,
            "dismissed": dismissed,
            "problems": problems,
            "hints": hints,
            "regions": regions,
            "output": str(self.output_path(page_id)),
        }
        if page.get("reviews"):
            info["reviews"] = page["reviews"]
        if page.get("reports"):
            info["reports"] = page["reports"]
        if only is not None:
            info["note"] = "only the regions just changed are listed; get_page shows all"
        return info

    def _shape(self, page_id: str, item: dict, mask) -> str | None:
        """A bubble's outline when it says something about the lettering (cached per box)."""
        key = (page_id, item["region_id"], tuple(item["bbox"]))
        if key not in self._shapes:
            self._shapes[key] = bubble_shape(mask)
        return self._shapes[key]

    def _width(self, page_id: str, item: dict, mask, style, padding: float) -> float | None:
        """The width (px) a bubble's lines have, in its style's box or its mask (cached)."""
        if style is not None and style.padding is not None:
            padding = style.padding
        if style is not None and style.box:
            return max(0.0, style.box[2] - style.box[0] - 2 * padding)
        key = (page_id, item["region_id"], tuple(item["bbox"]), padding)
        if key not in self._widths:
            self._widths[key] = _usable_width(mask, padding)
        return self._widths[key]

    def status(self) -> dict:
        pages = []
        for pid in self.pages:
            page = self.meta["pages"][pid]
            outcomes = page.get("outcomes") or {}
            entry: dict[str, Any] = {"page": pid, "draft": page.get("draft")}
            if page.get("error"):
                entry["error"] = page["error"]
            if page.get("draft") == "drafted":
                entry["state"] = page.get("state", "drafted")
                summary = page.get("summary") or {
                    "regions_total": len(outcomes),
                    "translated": sum(1 for o in outcomes.values() if o.get("outcome") != "empty"),
                    "problems": sum(1 for o in outcomes.values() if o.get("outcome") in PROBLEMS),
                }
                entry.update(summary)
            holder = self.claimed_by(pid)
            if holder:
                entry["claimed_by"] = holder
            if page.get("reports"):
                entry["reports"] = [r["worker"] for r in page["reports"]]
            pages.append(entry)
        job = self.job.info() if self.job is not None else None
        return {
            "project": self.id,
            "folder": str(self.folder),
            "output": str(self.out),
            "draft_job": job,
            "pages": pages,
            "notes_chars": len(self.notes()),
        }

    # ------------------------------------------------------------------ the chapter as text
    def script(
        self,
        pages: list[str] | None = None,
        speaker: str | None = None,
        budgets: bool = False,
        source: bool = True,
    ) -> str:
        """The chapter as a script: per page, each region in reading order on one line:
        number, id, [speaker], source → translation, and what's wrong with it; a line where a
        new panel starts. budgets: each bubble's `~N` (about how many characters fit at full
        size), `~N/W` in a narrow one (W: the longest word that fits on a line). source=False: the
        English alone, as an editor reads it, with only the problems the words must solve (not small
        text, the letterers')."""
        lines = []
        for page_id in pages or self.pages:
            if self.page(page_id).get("draft") != "drafted":
                if speaker is None:
                    lines.append(f"## {page_id} (not drafted)")
                continue
            info = self.page_info(page_id)
            rows = [
                r
                for r in info["regions"]
                if speaker is None or (r.get("speaker") or "").lower() == speaker.lower()
            ]
            if speaker is not None and not rows:
                continue
            lines.append(
                f"## {page_id} ({info['state']}, {info['translated']}/{info['regions_total']} translated)"
            )
            panel = None
            for r in rows:
                if speaker is None and r.get("panel") is not None and r["panel"] != panel:
                    panel = r["panel"]
                    lines.append(f"(panel {panel})")
                who = f"[{r['speaker']}] " if r.get("speaker") else ""
                kind = " (art)" if r["kind"] == "outside" else f" ({r['shape']})" if r.get("shape") else ""
                link = f" (+{','.join(r['linked_with'])})" if r.get("linked_with") else ""
                if r.get("dismissed"):
                    lines.append(f"{r['order']}. {r['id']}{kind}: dismissed ({r['dismissed']})")
                    continue
                fits = f" ~{r['fits']}" if budgets and r.get("fits") else ""
                if fits and r.get("longest_word"):
                    fits += f"/{r['longest_word']}"
                problem = r.get("problem")
                if not source and problem:
                    problem = _for_the_words(problem)
                tail = f"   !! {problem}" if problem else ""
                alt = f" (or {r['ocr_alt']}?)" if r.get("ocr_alt") else ""
                said = f"{r['ocr']}{alt} → " if source else ""
                lines.append(
                    f"{r['order']}. {r['id']}{kind}{fits}{link} {who}{said}{r['translation'] or '—'}{tail}"
                )
        return "\n".join(lines)

    # ------------------------------------------------------------------ glossary
    def glossary(self) -> list[dict]:
        return list(self.meta.get("glossary") or [])

    def set_glossary(self, entries: list[dict], replace: bool) -> list[dict]:
        """Entries {source, english, kind?, note?} by source term; english None removes one."""
        current = {} if replace else {e["source"]: e for e in self.glossary()}
        for e in entries:
            if not isinstance(e, dict) or not e.get("source"):
                raise StudioError("each entry needs 'source' (the Japanese) and 'english'")
            if e.get("english") in (None, ""):
                current.pop(e["source"], None)
                continue
            extra = set(e) - {"source", "english", "kind", "note"}
            if extra:
                raise StudioError(f"unknown entry fields {sorted(extra)}")
            current[e["source"]] = {k: e[k] for k in ("source", "english", "kind", "note") if e.get(k)}
        with self.lock:
            self.meta["glossary"] = list(current.values())
            self._save_meta()
        return self.glossary()

    def check_consistency(self) -> dict:
        """What a consistency pass looks for: glossary terms whose chosen English is missing where
        the source has them, variants of a chosen English (Tortiyanos vs Tortiyano), honorifics
        left in, lines without a speaker, and the open problems."""
        import re

        regions = []
        for page_id in self.pages:
            if self.page(page_id).get("draft") == "drafted":
                regions += [
                    (page_id, r) for r in self.page_info(page_id)["regions"] if not r.get("dismissed")
                ]
        missing, variants, honorifics, problems = [], defaultdict(set), [], []
        no_speaker = [f"{p} {r['id']}" for p, r in regions if r["kind"] == "bubble" and not r.get("speaker")]
        units = sentences(regions)
        for e in self.glossary():
            english = e["english"]
            word = re.compile(rf"\b{re.escape(english)}\b", re.I)
            variant = re.compile(rf"\b{re.escape(english)}(\w+)\b", re.I)
            for p, ids, source, text in units:
                if e["source"] in source and text and not word.search(text):
                    missing.append(f"{p} {ids}: source has {e['source']} but not '{english}': {text}")
                for m in variant.finditer(text):
                    variants[english].add(f"{m.group(0)} ({p} {ids})")
        hon = re.compile(r"\b\w+-(san|kun|chan|sama|senpai|sensei|dono|tan)\b", re.I)
        for p, ids, _, text in units:
            for m in hon.finditer(text):
                honorifics.append(f"{p} {ids}: {m.group(0)}")
        for p, r in regions:
            if r.get("problem"):
                problems.append(f"{p} {r['id']}: {r['problem']}")
        speakers: dict[str, int] = defaultdict(int)
        for _, r in regions:
            if r.get("speaker"):
                speakers[r["speaker"]] += 1
        return {
            "glossary_missing": missing,
            "variants": {k: sorted(v) for k, v in variants.items()},
            "honorifics": honorifics,
            "speakers": dict(sorted(speakers.items(), key=lambda kv: -kv[1])),
            "bubbles_without_speaker": no_speaker,
            "problems": problems,
        }

    # ------------------------------------------------------------------ finishing
    def export(self, cbz: bool) -> dict:
        """The script (script.md beside the pages) and optionally a .cbz of the rendered pages,
        and what is still unresolved."""
        import zipfile

        script = self.dir / "script.md"
        script.write_text(f"# {self.folder.name}\n\n{self.script()}\n")
        out: dict[str, Any] = {"pages": str(self.out), "script": str(script)}
        if cbz:
            archive = self.dir / f"{self.folder.name}.cbz"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
                for n, page_id in enumerate(self.files, 1):  # a strip: its stitched page
                    path = self.output_path(page_id)
                    if path.exists():
                        z.write(path, f"{n:04d}_{Path(page_id).stem}.png")
            out["cbz"] = str(archive)
        unresolved = []
        for entry in self.status()["pages"]:
            if entry["draft"] != "drafted":
                unresolved.append(f"{entry['page']}: not drafted ({entry['draft']})")
                continue
            if entry.get("problems"):
                unresolved.append(f"{entry['page']}: {entry['problems']} problems")
            if entry.get("state") != "approved":
                unresolved.append(f"{entry['page']}: {entry.get('state')}, not approved")
            if entry.get("claimed_by"):
                unresolved.append(f"{entry['page']}: still claimed by {entry['claimed_by']}")
        out["unresolved"] = unresolved
        return out

    def image(self, page_id: str, layer: str) -> Image.Image:
        """original: the source; cleaned: text removed, nothing drawn; rendered: the latest render."""
        if layer == "original":
            file = self._file_of(page_id)
            with Image.open(self.folder / file) as im:
                original = im.convert("RGB")
            crop = self.store.load_page(page_id).source.crop if file != page_id else None
            return original.crop((crop[0], crop[1], crop[2], crop[3])) if crop else original
        self._drafted(page_id)
        if layer == "rendered" and self.output_path(page_id).exists():
            with Image.open(self.output_path(page_id)) as im:
                return im.convert("RGB")
        if layer not in ("cleaned", "rendered"):
            raise StudioError("layer is 'original', 'cleaned' or 'rendered'")
        from mangatl.clean.outside_text import paint_pending_osb_fills

        with self._page_locks[page_id]:
            w = self.work(page_id)
            if w.canvas is None:
                return w.image.convert("RGB")
            return paint_pending_osb_fills(w.canvas.copy(), [dict(i) for i in w.outside]).convert("RGB")

    def regions_for_overlay(self, page_id: str) -> tuple[tuple[int, int], list[dict]]:
        info = self.page_info(page_id)
        return tuple(info["size"]), info["regions"]  # type: ignore[return-value]


# A bubble's outline (its cleaning mask): spiky when its area fills less of its convex hull than
# this (run 3's letterers: 6 of 15 shouts below it, 1 of 93 other bubbles); a rectangle (a
# caption box) when it fills this much of its bounding box
SPIKY_SOLIDITY = 0.88
RECTANGLE_FILL = 0.95


def bubble_shape(mask) -> str | None:
    """ "spiky", "rectangle" or None (a round or unremarkable outline, or no mask)."""
    import cv2
    import numpy as np

    if mask is None:
        return None
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.ndim == 3:
        m = m[..., 0]
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    _, _, w, h = cv2.boundingRect(c)
    if area <= 0 or hull <= 0:
        return None
    if area / (w * h) >= RECTANGLE_FILL:
        return "rectangle"
    if area / hull < SPIKY_SOLIDITY:
        return "spiky"
    return None


def sentences(regions: list[tuple[str, dict]]) -> list[tuple[str, str, str, str]]:
    """(page, ids, source, English) per sentence: linked bubbles together, in reading order, line
    breaks read as spaces; what the consistency pass checks names and terms in."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for page, r in regions:
        key = "+".join(sorted([r["id"], *r.get("linked_with", [])]))
        groups.setdefault((page, key), []).append(r)
    return [
        (
            page,
            "+".join(r["id"] for r in rs),
            "".join(r["ocr"] or "" for r in rs),
            re.sub(r"\s+", " ", " ".join(r["translation"] or "" for r in rs)).strip(),
        )
        for (page, _), rs in groups.items()
    ]


def _bounds(item: dict) -> tuple:
    """A text-on-art region's lettering (its detection, before the box grew for rendering)."""
    return tuple(item.get("original_bbox") or item["bbox"])


def _inside(box, outer, share: float = TAKEN_OVER) -> bool:
    """Whether at least `share` of `box` lies inside `outer`."""
    ix = max(0, min(box[2], outer[2]) - max(box[0], outer[0]))
    iy = max(0, min(box[3], outer[3]) - max(box[1], outer[1]))
    area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    return ix * iy >= share * area


@dataclass
class _RegionPlan:
    """fix_regions' changes, checked: boxes on the page, only text on the art split or merged,
    each region changed once."""

    added: list
    splits: dict[str, list]
    merges: list[tuple[list[str], list]]
    taken: list[str]  # text-on-art regions an added box takes over (mostly inside it)
    cleans: list

    @classmethod
    def of(cls, page_id: str, w, add: list, split: dict, merge: list, clean: list) -> _RegionPlan:
        from mangatl.pipeline import regions as edit

        size = w.image.size
        outside = {i["region_id"]: i for i in w.outside}
        ordered = {item["region_id"] for item in w.ordered}

        def boxes(values: list, where: str) -> list:
            try:
                return [edit.check_box(b, size) for b in values]
            except (TypeError, ValueError) as e:
                raise StudioError(f"{page_id} {where}: {e}") from e

        def on_art(rids, where: str) -> None:
            for rid in rids:
                if rid not in outside:
                    kind = "a bubble" if rid in ordered else "not a region of this page"
                    raise StudioError(
                        f"{page_id} {where}: {rid} is {kind}; only text on the art (kind outside) "
                        "can be split or merged (bubbles of one sentence: link them)"
                    )

        added = boxes(add, "add")
        splits = {}
        for rid, parts in split.items():
            on_art([rid], "split")
            if len(parts) < 2:
                raise StudioError(f"{page_id} split {rid}: give two or more boxes")
            splits[rid] = boxes(parts, f"split {rid}")
        merges = []
        for group in merge:
            on_art(group, "merge")
            if len(set(group)) < 2:
                raise StudioError(f"{page_id} merge: give two or more regions per group")
            bounds = [_bounds(outside[r]) for r in group]
            union = tuple(f(b[k] for b in bounds) for k, f in enumerate((min, min, max, max)))
            merges.append((list(group), boxes([union], "merge")))
        taken = [rid for rid, item in outside.items() if any(_inside(_bounds(item), b) for b in added)]
        plan = cls(added, splits, merges, taken, [])
        if len(plan.used) != len(set(plan.used)):
            raise StudioError(f"{page_id}: a region can be added over, split or merged once per call")
        plan.cleans = boxes(clean, "clean")
        return plan

    @property
    def used(self) -> list[str]:
        """The regions replaced: taken over, split or merged."""
        return [*self.taken, *self.splits, *(r for g, _ in self.merges for r in g)]

    def summary(self) -> str:
        counts = zip(
            ("added", "split", "merged", "cleaned"), (self.added, self.splits, self.merges, self.cleans)
        )
        return ", ".join(f"{len(v)} {what}" for what, v in counts if v)


def _check_edit(
    page_id: str, ids: list[str], order: list[str] | None, regions: dict[str, dict], named: list[str]
) -> None:
    """Refuse an edit naming regions the page doesn't have, a reading order that doesn't give
    every region once, or region fields that don't exist."""
    if order is not None and sorted(order) != sorted(ids):
        missing, extra = set(ids) - set(order), set(order) - set(ids)
        raise StudioError(
            f"{page_id}: give every region once; missing {sorted(missing)}, unknown {sorted(extra)}"
        )
    unknown = [r for r in named if r not in ids]
    if unknown:
        raise StudioError(f"no translatable region {unknown} on {page_id}; its regions: {ids}")
    for rid, fields in regions.items():
        extra = set(fields) - REGION_FIELDS
        if extra:
            raise StudioError(f"{rid}: unknown fields {sorted(extra)}; allowed: {sorted(REGION_FIELDS)}")


def _edit_label(worker: str, order, regions, translations: bool, styled: bool) -> str:
    """The history's name for an edit: what it changed, "script" when several kinds."""
    kinds = [k for k, v in (("order", order), ("regions", regions), ("text", translations or styled)) if v]
    if len(kinds) > 1:
        return f"script by {worker}"
    if kinds and kinds[0] == "order":
        return f"reading order by {worker}"
    if kinds and kinds[0] == "regions":
        return f"regions annotated by {worker}"
    return f"{'translations' if translations else 'styles'} by {worker}"


def _apply_regions(w, at: dict[str, int], regions: dict[str, dict]) -> set[str]:
    """Set the regions' fields (speaker, dismissed, link; source: the corrected read). Returns
    the stages that ran (typeset, and ocr for a corrected read)."""
    ran = {"typeset"}
    for rid, fields in regions.items():
        item = w.ordered[at[rid]]
        for key in ("speaker", "dismissed", "link"):
            if key in fields:
                _set_field(item, key, fields[key])
        if "source" in fields:
            text = (fields["source"] or "").strip()
            w.ocr_texts[at[rid]] = text
            item["ocr_text"] = text
            item.pop("ocr_alt", None)  # the doubt is settled
            ran.add("ocr")
    return ran


def _set_field(item: dict, key: str, value) -> None:
    if value in (None, ""):
        item.pop(key, None)
    else:
        item[key] = str(value).strip()


def _set_style(item: dict, style: dict | None) -> None:
    if style:
        item["style"] = style
    else:
        item.pop("style", None)


@dataclass
class _PageView:
    """What page_info reads a region's entry from."""

    outcomes: dict
    links: dict[str, list[str]]
    shapes: dict[str, str | None]
    glyphs: dict
    presets: dict
    dialogue: float | None
    widths: dict[str, float | None]
    font: str  # the bubbles' font folder, where the style has none

    def region(self, n: int, item: dict, text: str, read: str) -> dict:
        """A region as the agent reads it: what it is, how its lettering came out, and the
        problem (or else the hint) it has."""
        rid = item["region_id"]
        o = self.outcomes.get(rid, {})
        region = {
            "id": rid,
            "order": n,
            "kind": "outside" if item.get("is_outside_text") else "bubble",
            "bbox": [int(v) for v in item["bbox"]],
            "ocr": read,
            "ocr_alt": item.get("ocr_alt"),
            "translation": text,
            "outcome": "dismissed" if item.get("dismissed") else o.get("outcome", "empty"),
            "font_size": o.get("font_size"),
            "max_font": o.get("max_font"),
        }
        if item.get("panel_id") is not None:
            region["panel"] = int(item["panel_id"])
        if item.get("class"):
            region["detected_as"] = item["class"]
        if self.shapes.get(rid):
            region["shape"] = self.shapes[rid]
        source_size = _source_size(self.glyphs, item["bbox"])
        if source_size:
            region["source_size"] = source_size
        for key in ("speaker", "dismissed"):
            if item.get(key):
                region[key] = item[key]
        if item.get("link"):
            region["linked_with"] = [r for r in self.links[item["link"]] if r != rid]
        region.update({key: o[key] for key in ("fill", "margin", "lines") if o.get(key) is not None})
        own = item.get("style")
        style = resolve(own, self.presets, region["kind"])
        if style is not None:
            region["preset"] = style.preset or ("outside" if region["kind"] == "outside" else "dialogue")
        cap = o.get("max_font") or _size_cap(style, self.dialogue, source_size)
        if region["kind"] == "bubble" and cap:
            x1, y1, x2, y2 = region["bbox"]
            region["fits"] = round(FITS_PER_AREA * (x2 - x1) * (y2 - y1) / cap**2)
            width = self.widths.get(rid)
            if width is not None and not (style is not None and style.layout == "stacked"):
                word = _longest_word(width, cap, style, self.font)
                if word < min(WIDE_WORD, region["fits"]):
                    region["longest_word"] = word
        if own:
            region["style"] = own
        if item.get("dismissed"):
            return region
        problem = _problem(region, bool(o.get("rewrapped")), bool(o.get("crosses")))
        if problem:
            region["problem"] = problem
        if hint := _hint(region, o.get("auto_font"), bool(problem)):
            region["hint"] = hint
        return region


def _usable_width(mask, padding: float) -> float | None:
    """The width of the area the renderer fits a bubble's text in; None without a usable mask."""
    from mangatl.common.exceptions import ImageProcessingError
    from mangatl.common.image_utils import calculate_centroid_expansion_box

    if mask is None:
        return None
    try:
        (_, _, width, _), _ = calculate_centroid_expansion_box(mask, padding_pixels=padding)
    except ImageProcessingError:
        return None
    return float(width)


def _longest_word(width: float, size: float, style: LetterStyle | None, font_dir: str) -> int:
    """How many letters of a word fit in `width` px at this size, in the style's font and case."""
    font = str(FONTS_DIR / style.font) if style is not None and style.font else font_dir
    em = _letter_em(font, bool(style is not None and style.caps), bool(style is not None and style.bold))
    return max(1, int(width / (em * size)))


# English letters by how often they come (per 100)
LETTERS = "e12t9a8o8i7n7s6h6r6d4l4c3u3m2w2f2g2y2p2b1v1"


@lru_cache(maxsize=64)
def _letter_em(font_dir: str, caps: bool, bold: bool) -> float:
    """The average letter's width in a font, in em."""
    from mangatl.typeset.fonts import find_font_variants

    variants = find_font_variants(font_dir, verbose=False)
    font = ImageFont.truetype(str((bold and variants.get("bold")) or variants["regular"]), 200)
    counts = [(ch.upper() if caps else ch, int(n)) for ch, n in re.findall(r"([a-z])(\d+)", LETTERS)]
    return sum(font.getlength(ch) * n for ch, n in counts) / sum(n for _, n in counts) / 200


def _cleaned(box: tuple, share: float) -> dict:
    """What cleaning did in a box: the share of its pixels that changed."""
    if share == 0:
        return {"box": list(box), "changed": 0, "problem": "nothing changed"}
    return {"box": list(box), "changed": max(0.01, round(share, 2))}


def _source_size(glyphs: dict, bbox) -> float | None:
    """The source lettering's size in this region relative to the page's typical size."""
    from mangatl.typeset.page import _lookup_bubble_glyph

    page, own = glyphs.get("page"), glyphs.get("own")
    if not page or not own:
        return None
    est = _lookup_bubble_glyph(own, bbox)
    return round(est[0] / page, 2) if est and est[1] >= 3 else None


def _size_cap(style, dialogue: float | None, source_size: float | None) -> float | None:
    """A bubble's size cap before it is first rendered, by the renderer's rule (typeset.page
    _render_bubble): the style's size or scale of the dialogue size, else the dialogue size grown
    with loud source lettering (_emphasis_sizes)."""
    from mangatl.typeset.page import EMPHASIS_MAX_SCALE, EMPHASIS_MIN_RATIO

    if not dialogue:
        return None
    if style is not None and style.size:
        return style.size
    if style is not None and style.scale:
        return dialogue * style.scale
    if source_size and source_size >= EMPHASIS_MIN_RATIO:
        return dialogue * min(source_size**1.5, EMPHASIS_MAX_SCALE)
    return dialogue


def _hint(region: dict, auto_font: float | None = None, has_problem: bool = False) -> str | None:
    """Not a problem, but worth a look: line breaks that cost size (also beside a problem: they may
    be its cause), text touching a bubble's edge, short text left small in a big bubble."""
    if auto_font:
        return f"without line breaks: {auto_font:.0f}px"
    if has_problem or region["outcome"] != "fit":
        return None
    if region["kind"] == "bubble" and region.get("margin") == 0:
        return "touches the edge"
    fill, size, cap = region.get("fill"), region.get("font_size"), region.get("max_font")
    if fill is not None and size and cap and fill < UNDERFILLED and size >= cap - 0.5:
        return f"fills {fill:.0%} at full size"
    return None


def _crop_around(image: Image.Image, bbox, text_box=None, box=None, pad: int = 16) -> Image.Image:
    xs, ys = [bbox[0], bbox[2]], [bbox[1], bbox[3]]
    for b in (text_box, box):
        if b:
            xs += [b[0], b[2]]
            ys += [b[1], b[3]]
    return image.crop(
        (
            max(0, min(xs) - pad),
            max(0, min(ys) - pad),
            min(image.width, max(xs) + pad),
            min(image.height, max(ys) + pad),
        )
    ).convert("RGB")


def _side_by_side(images: list[Image.Image], labels: list[str], max_side: int = 900) -> Image.Image:
    gap, label_h = 10, 22
    h = max(im.height for im in images)
    out = Image.new(
        "RGB", (sum(im.width for im in images) + gap * (len(images) - 1), h + label_h), (128, 128, 128)
    )
    draw = ImageDraw.Draw(out)
    x = 0
    for im, label in zip(images, labels, strict=True):
        out.paste(im, (x, label_h))
        draw.text((x + 4, 2), label, fill=(255, 255, 255), font=_font(16))
        x += im.width + gap
    scale = min(max_side / max(out.size), 3.0)  # small regions are enlarged, up to 3x
    if scale != 1:
        out = out.resize((round(out.width * scale), round(out.height * scale)), Image.Resampling.LANCZOS)
    return out


def font_samples(max_width: int = 900) -> Image.Image:
    """One line of sample lettering per font pack, with the styles it has."""
    from PIL import ImageFont as F

    from mangatl.typeset.fonts import find_font_variants

    rows = []
    for name, styles in font_packs(FONTS_DIR).items():
        regular = find_font_variants(str(FONTS_DIR / name), verbose=False)["regular"]
        font = F.truetype(str(regular), 34)
        row = Image.new("RGB", (max_width, 76), "white")
        d = ImageDraw.Draw(row)
        d.text((10, 4), f"{name}  ({', '.join(styles)})", fill=(110, 110, 110), font=_font(14))
        d.text((10, 26), "WHAT?! I'm not going... Hey, wait!", fill=(0, 0, 0), font=font)
        rows.append(row)
    out = Image.new("RGB", (max_width, sum(r.height for r in rows)), "white")
    for k, r in enumerate(rows):
        out.paste(r, (0, k * 76))
    return out


# What an edit doesn't change (the agent has it from start_pages / get_page, or just sent it)
STATIC = (
    "kind",
    "bbox",
    "ocr",
    "ocr_alt",
    "shape",
    "panel",
    "detected_as",
    "source_size",
    "fits",
    "longest_word",
)
SENT = ("translation", "speaker")


def agent_region(region: dict, drop: tuple[str, ...] = ()) -> dict:
    """A region as tool results show it: no empty fields, no defaults (the preset a kind takes
    anyway or its own style names, an untranslated region's "not translated"), nothing in
    `drop`; the list order is the reading order."""
    out = {}
    for key, value in region.items():
        if value in (None, "", []) or key == "order" or key in drop:
            continue
        if key == "preset" and (
            value == ("outside" if region["kind"] == "outside" else "dialogue")
            or (region.get("style") or {}).get("preset") == value
        ):
            continue
        if key == "problem" and not region.get("translation"):
            continue
        if key in ("font_size", "max_font") and isinstance(value, float):
            value = round(value, 1)
        out[key] = value
    return out


def agent_page(info: dict, full: bool = False, drop: tuple[str, ...] = ()) -> dict:
    """A page as tool results show it (page_info stays whole for the studio's own use).
    full: every region, the page's size and dialogue size, reviews and reports. Otherwise only
    the regions in `info` (the ones just changed) and, for the rest, which are untranslated
    and which have problems: each problem appears once."""
    shown = {r["id"] for r in info["regions"]}
    out: dict[str, Any] = {
        "page": info["page"],
        "translated": f"{info['translated']}/{info['regions_total']}",
    }
    if full:
        out.update(state=info["state"], size=info["size"], dialogue_font_size=info["dialogue_font_size"])
        if info.get("claimed_by"):
            out["claimed_by"] = info["claimed_by"]
    out["regions"] = [agent_region(r, drop) for r in info["regions"]]
    untranslated, problems = [], {}
    for entry in info["problems"]:
        rid, text = entry.split(": ", 1)
        if rid in shown:
            continue
        if text == "not translated":
            untranslated.append(rid)
        else:
            problems[rid] = text
    if untranslated:
        out["untranslated_elsewhere"] = untranslated
    if problems:
        out["problems_elsewhere"] = problems
    if full:
        if info.get("reviews"):
            out["reviews"] = [
                {"by": r["worker"], "verdict": r["verdict"], **({"notes": r["notes"]} if r["notes"] else {})}
                for r in info["reviews"]
            ]
        if info.get("reports"):
            out["reports"] = [{"by": r["worker"], "text": r["text"]} for r in info["reports"]]
    return out


def _problem(region: dict, rewrapped: bool = False, crosses: bool = False) -> str | None:
    """What needs work, as short codes ("; " between two)."""
    if not region["translation"]:
        return "not translated"
    if region["outcome"] in PROBLEMS:
        return PROBLEMS[region["outcome"]]
    found = []
    if crosses:
        found.append("crosses the outline")
    size, cap = region.get("font_size"), region.get("max_font")
    if rewrapped:
        found.append("line breaks re-wrapped")
    elif region.get("kind") == "bubble" and size and cap and size < SMALL_TEXT * cap:
        found.append(f"{SMALL}: {size:.0f}px of {cap:.0f}px")
    return "; ".join(found) or None


def _for_the_words(problem: str) -> str | None:
    """A problem without its small text, which the letterers solve, not the words."""
    return "; ".join(p for p in problem.split("; ") if not p.startswith(SMALL)) or None


# --------------------------------------------------------------------------- images
OUTCOME_COLORS = {
    "fit": (46, 160, 67),
    "below_min_font": (230, 140, 20),
    "kept_original_no_fit": (220, 40, 40),
    "failed": (220, 40, 40),
    "kept_original": (140, 90, 200),
    "empty": (90, 140, 230),
}


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def overlay(image: Image.Image, work_size: tuple[int, int], regions: list[dict]) -> Image.Image:
    """Region boxes with their reading order and id, coloured by outcome."""
    image = image.convert("RGB")
    sx, sy = image.width / work_size[0], image.height / work_size[1]
    draw = ImageDraw.Draw(image)
    width = max(2, round(image.width / 400))
    font = _font(max(14, round(image.width / 55)))
    for r in regions:
        x1, y1, x2, y2 = r["bbox"]
        box = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        color = (
            OUTCOME_COLORS.get(r["outcome"], (200, 200, 200)) if r["translation"] else OUTCOME_COLORS["empty"]
        )
        draw.rectangle(box, outline=color, width=width)
        label = f"{r['order']} {r['id']}"
        tb = draw.textbbox((box[0], box[1]), label, font=font)
        draw.rectangle((tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2), fill=color)
        draw.text((box[0], box[1]), label, fill=(255, 255, 255), font=font)
    return ruler(image, work_size)


RULER_STEP = 100  # page px between ruler ticks (labelled every other tick)


def ruler(image: Image.Image, work_size: tuple[int, int]) -> Image.Image:
    """Ticks in page pixels along the top and left edges, so boxes for fix_regions and styles
    can be read off a scaled view."""
    sx, sy = image.width / work_size[0], image.height / work_size[1]
    draw = ImageDraw.Draw(image)
    font = _font(max(11, round(image.width / 80)))
    long_tick = max(8, round(image.width / 90))
    for x in range(RULER_STEP, work_size[0], RULER_STEP):
        labelled = x % (2 * RULER_STEP) == 0
        n = long_tick if labelled else long_tick // 2
        draw.line((x * sx, 0, x * sx, n), fill=(255, 0, 255), width=2)
        if labelled:
            draw.text(
                (x * sx + 2, n - 2),
                str(x),
                fill=(255, 0, 255),
                font=font,
                stroke_width=2,
                stroke_fill="white",
            )
    for y in range(RULER_STEP, work_size[1], RULER_STEP):
        labelled = y % (2 * RULER_STEP) == 0
        n = long_tick if labelled else long_tick // 2
        draw.line((0, y * sy, n, y * sy), fill=(255, 0, 255), width=2)
        if labelled:
            draw.text(
                (n + 2, y * sy - 6),
                str(y),
                fill=(255, 0, 255),
                font=font,
                stroke_width=2,
                stroke_fill="white",
            )
    return image


def fit(image: Image.Image, max_side: int) -> Image.Image:
    scale = max_side / max(image.size)
    if scale >= 1:
        return image
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)


def encode(image: Image.Image, fmt: str = "JPEG", quality: int = 88) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format=fmt, quality=quality)
    return buf.getvalue()


MAX_VIEW_REGIONS = 8
FLAG_COLORS = {"problem": (220, 40, 40), "hint": (230, 140, 20), "untranslated": (90, 140, 230)}


def regions_view(
    project: StudioProject,
    page_id: str,
    region_ids: list[str],
    layers: tuple[str, ...] = ("original", "rendered"),
    zoom: float = 1.0,
    boxes: bool = False,
) -> tuple[Image.Image, list[dict]]:
    """Each region close up, with some context, in each layer side by side, one row per region;
    `boxes` draws the region's box (blue) and where its text landed (green)."""
    info = project.page_info(page_id)
    by_id = {r["id"]: r for r in info["regions"]}
    missing = [r for r in region_ids if r not in by_id]
    if missing or not region_ids:
        raise StudioError(f"no region {missing} on {page_id}; regions: {list(by_id)}")
    if len(region_ids) > MAX_VIEW_REGIONS:
        raise StudioError(f"at most {MAX_VIEW_REGIONS} regions per view")
    bad = [layer for layer in layers if layer not in ("original", "cleaned", "rendered")]
    if bad or not layers:
        raise StudioError("layers are 'original', 'cleaned', 'rendered'")
    work_w, work_h = info["size"]
    images = {layer: project.image(page_id, layer) for layer in layers}
    outcomes = project.page(page_id).get("outcomes") or {}
    rows = []
    for rid in region_ids:
        region = by_id[rid]
        x1, y1, x2, y2 = region["bbox"]
        pad = max(16, round(0.15 * max(x2 - x1, y2 - y1)))
        text_box = outcomes.get(rid, {}).get("text_box")
        crops = []
        for layer, im in images.items():
            sx, sy = im.width / work_w, im.height / work_h
            box = (
                max(0, round((x1 - pad) * sx)),
                max(0, round((y1 - pad) * sy)),
                min(im.width, round((x2 + pad) * sx)),
                min(im.height, round((y2 + pad) * sy)),
            )
            crop = im.crop(box)
            if boxes:
                d = ImageDraw.Draw(crop)
                for b, color in ((region["bbox"], (60, 120, 255)), (text_box, (40, 180, 70))):
                    if b and (color[0] == 60 or layer == "rendered"):
                        d.rectangle(
                            (b[0] * sx - box[0], b[1] * sy - box[1], b[2] * sx - box[0], b[3] * sy - box[1]),
                            outline=color,
                            width=1,
                        )
            crops.append(crop)
        labels = [f"{rid} {layer}" if k == 0 else layer for k, layer in enumerate(layers)]
        rows.append(_side_by_side(crops, labels, max_side=round(640 * max(0.5, min(zoom, 3.0)))))
    image = _stack(rows)
    return image, [by_id[r] for r in region_ids]


def _stack(rows: list[Image.Image], gap: int = 10, max_side: int = 1568) -> Image.Image:
    """The rows one under another, in two columns when one would be much taller than wide."""
    cols = 2 if len(rows) > 1 and sum(r.height for r in rows) > 1.5 * max(r.width for r in rows) else 1
    columns = [rows]
    if cols == 2:  # the split that makes the taller column shortest
        hs = [r.height for r in rows]
        k = min(range(1, len(rows)), key=lambda k: max(sum(hs[:k]), sum(hs[k:])))
        columns = [rows[:k], rows[k:]]
    widths = [max(r.width for r in c) for c in columns]
    height = max(sum(r.height for r in c) + gap * (len(c) - 1) for c in columns)
    out = Image.new("RGB", (sum(widths) + gap * (len(columns) - 1), height), (128, 128, 128))
    x = 0
    for c, w in zip(columns, widths, strict=True):
        y = 0
        for r in c:
            out.paste(r, (x, y))
            y += r.height + gap
        x += w + gap
    return fit(out, max_side)


def _flag(region: dict) -> str | None:
    if region.get("dismissed"):
        return None
    if not region["translation"]:
        return "untranslated"
    return "problem" if region.get("problem") else "hint" if region.get("hint") else None


REVIEW_AREA = 450_000  # px per side: a 1125x1600 page at 562x800; a strip section stays readable


def review_image(project: StudioProject, page_id: str) -> tuple[Image.Image, dict]:
    """The original beside the rendered page at a reviewing size: on the original every region
    boxed with its reading order and id, and the ruler; on the rendered side the regions that need
    a look (red problem, orange hint, blue untranslated). One image for lettering a page and for
    checking it."""
    info = project.page_info(page_id)
    original = project.image(page_id, "original")
    rendered = project.image(page_id, "rendered")
    scale = min(1.0, (REVIEW_AREA / (rendered.width * rendered.height)) ** 0.5, 1568 / rendered.height)
    size = (round(rendered.width * scale), round(rendered.height * scale))
    height = size[1]
    original = overlay(original.resize(size, Image.Resampling.LANCZOS), tuple(info["size"]), info["regions"])
    rendered = rendered.resize(size, Image.Resampling.LANCZOS)
    flagged = {r["id"]: (f, r) for r in info["regions"] if (f := _flag(r))}
    sx, sy = size[0] / info["size"][0], size[1] / info["size"][1]
    draw = ImageDraw.Draw(rendered)
    font = _font(14)
    for rid, (flag, r) in flagged.items():
        x1, y1, x2, y2 = r["bbox"]
        color = FLAG_COLORS[flag]
        draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline=color, width=2)
        tb = draw.textbbox((x1 * sx, y1 * sy), rid, font=font)
        draw.rectangle((tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2), fill=color)
        draw.text((x1 * sx, y1 * sy), rid, fill=(255, 255, 255), font=font)
    out = Image.new("RGB", (size[0] * 2 + 10, height), (128, 128, 128))
    out.paste(original, (0, 0))
    out.paste(rendered, (size[0] + 10, 0))
    flags: dict[str, list[str]] = defaultdict(list)
    for rid, (flag, _) in flagged.items():
        flags[flag].append(rid)
    return out, dict(flags)


SHEET_WIDTH, SHEET_COLS = 1568, 6


def contact_sheet(
    project: StudioProject, pages: list[str], layer: str = "original", per_image: int = 12
) -> list[Image.Image]:
    """The pages side by side, `per_image` per image (12: thumbnails, the chapter's layout at a
    glance; 3: big enough to read faces and follow the action), each drafted page's regions
    boxed and labelled by id (the text itself is in get_script)."""
    per_image = max(1, min(per_image, 12))
    cols = min(per_image, SHEET_COLS)
    thumb_w = (SHEET_WIDTH - 8 * (cols - 1)) // cols
    font = _font(max(13, thumb_w // 28))
    sheets = []
    for start in range(0, len(pages), per_image):
        thumbs = []
        for page_id in pages[start : start + per_image]:
            im = project.image(page_id, layer)
            scale = thumb_w / im.width
            th = im.resize((thumb_w, max(1, round(im.height * scale))), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(th)
            if project.page(page_id).get("draft") == "drafted":
                info = project.page_info(page_id)
                sx, sy = th.width / info["size"][0], th.height / info["size"][1]
                for r in info["regions"]:
                    x1, y1, x2, y2 = r["bbox"]
                    color = (140, 140, 140) if r.get("dismissed") else OUTCOME_COLORS["empty"]
                    d.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline=color, width=1)
                    d.text(
                        (x1 * sx + 1, y1 * sy),
                        r["id"],
                        fill=color,
                        font=font,
                        stroke_width=2,
                        stroke_fill=(255, 255, 255),
                    )
            d.rectangle((0, 0, thumb_w, 20), fill=(0, 0, 0))
            d.text((4, 2), page_id, fill=(255, 255, 255), font=_font(15))
            thumbs.append(th)
        rows = [thumbs[k : k + cols] for k in range(0, len(thumbs), cols)]
        row_h = [max(t.height for t in row) for row in rows]
        sheet = Image.new("RGB", (SHEET_WIDTH, sum(row_h) + 8 * (len(rows) - 1)), (128, 128, 128))
        y = 0
        for row, h in zip(rows, row_h, strict=True):
            for k, t in enumerate(row):
                sheet.paste(t, (k * (thumb_w + 8), y))
            y += h + 8
        sheets.append(fit(sheet, SHEET_WIDTH))
    return sheets
