"""The studio's state: one engine and the open projects. The MCP tools (mangatl.studio.tools) and
the inspector UI (mangatl.studio.web) are two views of it.

Drafting runs the pipeline up to the translation (detect, clean, OCR, font sizes) and leaves the
text to the agent; every edit draws the page again and measures how each region came out.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import zipfile
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image

from mangatl.clean.outside_text import paint_fill
from mangatl.common.boxes import bounds, overlap, share_in
from mangatl.common.images import save_png
from mangatl.common.log import log_message
from mangatl.engine import Engine, Priority
from mangatl.engine.jobs import Cancelled, Job
from mangatl.pipeline.draft import draft_file
from mangatl.pipeline.regions import add_text, check_box, clean_up, restore
from mangatl.pipeline.work import WorkPage, load, save
from mangatl.project.model import Region
from mangatl.project.store import open_project
from mangatl.settings import Settings
from mangatl.studio.book import (
    FIX_ROUNDS,
    MAX_FIXES,
    MAX_REVIEW_PAGES,
    WHOLE_PAGE,
    Book,
    StudioError,
    even_share,
)
from mangatl.studio.images import LAYERS, closeups, contact_sheet, crop_around, review_image, side_by_side
from mangatl.studio.report import (
    agent_region,
    consistency,
    fixed_page,
    hint_of,
    longest_word,
    plainly_wrong,
    problem_of,
    script_page,
    words_left,
)
from mangatl.typeset.fonts import font_packs
from mangatl.typeset.page import line_width, measure, render, size_cap, source_ratio
from mangatl.typeset.style import LetterStyle, default_preset, resolve

WORK_CACHE = 8  # stored pages kept loaded (a page's images and masks)
MAX_PREVIEWS = 4
TAKEN_OVER = 0.6  # a text-on-art region this much inside an added box is replaced by it
REGION_FIELDS = {"speaker", "source", "dismissed", "link"}  # what annotate_regions sets
SCRIPT_FIELDS = {"order", "regions", "links", "translations", "speakers", "presets"}
SCRIPT_REGION_FIELDS = REGION_FIELDS - {"link"}  # set_script links sentences with `links`

# What a render says of a region that only its problem and hint tell an agent
FLAGS = {"rewrapped", "auto_font", "crosses", "covers", "off_page", "off_panel"}

# About how many characters a bubble holds at its size cap: k * width * height / cap^2 (run 3:
# text that fitted at its cap had a median of 0.43; bubble shape matters as much as length)
FITS_PER_AREA = 0.45
# A bubble is too narrow for some words when fewer letters than this fit on one line at its size cap
# (2-3% of a script's words are longer); wider ones don't say (`longest_word`)
WIDE_WORD = 10
# A bubble's outline: spiky when its area fills less of its convex hull than this (run 3's
# letterers: 6 of 15 shouts below it, 1 of 93 other bubbles); a rectangle (a caption box) when it
# fills this much of its bounding box
SPIKY_SOLIDITY, RECTANGLE_FILL = 0.88, 0.95


def slug(folder: Path) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", folder.name).strip("-") or "project"
    return f"{name}-{hashlib.sha1(str(folder).encode()).hexdigest()[:6]}"


class Studio:
    def __init__(self, engine: Engine, workspace: Path, overrides: Sequence[str] = ()):
        self.engine = engine
        self.settings = Settings().overridden(list(overrides))  # what pages are drafted with
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.projects: dict[str, StudioProject] = {}
        for meta in sorted(self.workspace.glob("*/studio.json")):
            try:
                folder = Path(json.loads(meta.read_text())["folder"])
                self.projects[meta.parent.name] = StudioProject(self, meta.parent, folder)
            except Exception as e:  # a broken project shouldn't keep the studio from starting
                log_message(f"Studio: skipped {meta.parent.name}: {e!r}", show=True)

    def open(self, folder: str | Path) -> StudioProject:
        path = Path(folder).expanduser().resolve()
        if not path.is_dir():
            raise StudioError(f"not a folder: {path}")
        with self.lock:
            for p in self.projects.values():
                if p.folder == path:
                    p.refresh_pages()
                    return p
            project = StudioProject(self, self.workspace / slug(path), path)
            self.projects[project.id] = project
            return project

    def get(self, project_id: str) -> StudioProject:
        if project_id not in self.projects:
            raise StudioError(
                f"no open project {project_id!r}; open ones: {sorted(self.projects)} (start_chapter first)"
            )
        return self.projects[project_id]


class StudioProject(Book):
    def __init__(self, studio: Studio, directory: Path, folder: Path):
        super().__init__(directory, folder)
        self.engine = studio.engine
        sheet = self.meta.get("style_sheet") or {}
        self.config = studio.settings.updated({f"typesetting.{k}": v for k, v in sheet.items()})
        self.store = open_project(directory / "project.mtl")
        self.job: Job | None = None
        self._locks: dict[str, threading.RLock] = defaultdict(threading.RLock)  # per image file
        self._work: OrderedDict[str, WorkPage] = OrderedDict()
        self._work_lock = threading.Lock()  # the cache (a page's own use is under its file's lock)

    # ------------------------------------------------------------------ drafting
    def start_draft(self, pages: list[str] | None, redo: bool) -> None:
        with self.lock:
            if self.job is not None and self.job.active:
                return
            files = list(dict.fromkeys(self.file_of(p) for p in (pages or self.files)))
            todo = [f for f in files if redo or self.meta["pages"][f].get("draft") != "drafted"]
            self.mark(todo, draft="queued", error=None)
            if todo:
                self.job = self.engine.jobs.submit(
                    lambda cancel: self._draft_all(todo, cancel), f"draft {self.id}"
                )

    def wait_draft(self, seconds: float) -> None:
        if self.job is not None and seconds > 0:
            try:
                self.job.future.result(timeout=seconds)
            except Exception:  # timeout, or a failed job: the pages say which
                pass

    def _draft_all(self, files: list[str], cancel: threading.Event) -> None:
        for k, file in enumerate(files):
            t0 = time.time()
            try:
                with self._locks[file]:
                    self.mark([file], draft="drafting")
                    regions = self._draft(file, cancel)
                self.log("studio", "draft", file, True, f"{regions} regions", t0)
            except Cancelled:
                self.mark(files[k:], draft="pending")
                return
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                self.mark([file], draft="error", error=error)
                self.log("studio", "draft", file, False, error, t0)

    def _draft(self, file: str, cancel: threading.Event) -> int:
        """Detect, clean, read and size one image file (a long strip: its sections); record it;
        render it (no text yet). Returns the number of regions."""
        models = self.engine.models(Priority.BATCH)
        path = self.folder / file
        drafted = draft_file(self.store, file, path, self.config, self.output_path, models, cancel)
        outcomes = {}
        for w in drafted:
            image, outcomes[w.page.id] = render(w)
            self._write(w.page.id, image)
        with self._work_lock:
            for page_id in outcomes:
                self._work.pop(page_id, None)
        self.record_draft(file, outcomes)
        self._stitch(file)
        return sum(self._summarized(page_id)["regions_total"] for page_id in outcomes)

    def _write(self, page_id: str, image: Image.Image) -> None:
        save_png(image, self.output_path(page_id), self.config.output.png_compression)

    def _stitch(self, file: str) -> None:
        """A strip's output: its sections' renders, top to bottom."""
        if sections := self.meta["pages"][file].get("sections"):
            parts = []
            for page_id in sections:
                with Image.open(self.output_path(page_id)) as im:
                    parts.append(np.asarray(im.convert("RGBA")))
            self._write(file, Image.fromarray(np.concatenate(parts)))

    # ------------------------------------------------------------------ a stored page
    def work(self, page_id: str) -> WorkPage:
        """The stored page, loaded (cached) and lettered with the project's settings, which every
        page follows whatever it was drafted with."""
        with self._work_lock:
            if w := self._work.get(page_id):
                self._work.move_to_end(page_id)
        if w is None:
            w = load(self.store, page_id, self.engine.models(Priority.INTERACTIVE))
        if w.config != self.config:
            resize = w.config.typesetting.base_size != self.config.typesetting.base_size
            w.page.settings = self.config
            if resize:
                measure(w, w.page.glyph_size)
        with self._work_lock:
            self._work[page_id] = w
            while len(self._work) > WORK_CACHE:
                self._work.popitem(last=False)
        return w

    @contextmanager
    def _editing(self, page_id: str, worker: str) -> Iterator[WorkPage]:
        """The page for one edit by `worker`. An edit that fails leaves nothing of itself behind."""
        self.drafted(page_id)
        self.may_edit(page_id, worker)
        with self._locks[self.file_of(page_id)]:
            try:
                yield self.work(page_id)
            except BaseException:
                with self._work_lock:
                    self._work.pop(page_id, None)
                raise

    def _commit(self, w: WorkPage, label: str) -> dict:
        """Render the edited page, record its changes, write the output; the page as it is now."""
        page_id = w.page.id
        image, outcomes = render(w)
        save(self.store, w, label)
        self._write(page_id, image)
        with self.lock:
            page = self.page(page_id)
            page.update(outcomes=outcomes, version=page.get("version", 0) + 1, rendered=time.time())
        self._stitch(self.file_of(page_id))
        return self._summarized(page_id)

    def _summarized(self, page_id: str) -> dict:
        """The page's info, its counts noted for the chapter's progress."""
        info = self.page_info(page_id)
        with self.lock:
            self.page(page_id)["summary"] = {
                **{k: info[k] for k in ("regions_total", "translated", "dismissed", "hints")},
                "problems": len(info["problems"]),
            }
            self.save()
        return info

    # ------------------------------------------------------------------ editing
    def edit(
        self,
        page_id: str,
        worker: str,
        *,
        order: list[str] | None = None,
        regions: dict[str, dict] | None = None,
        translations: dict[str, str] | None = None,
        styles: dict[str, dict | None] | None = None,
        speakers: dict[str, str] | None = None,
        links: list[list[str]] | None = None,
    ) -> dict:
        """Every change to a page's text in one render: the reading order (every translatable
        region, once), region fields (speaker; source: the corrected Japanese; dismissed: why it
        isn't text, "" restores it; link: a name shared by the bubbles of one sentence, "" unlinks),
        links (the bubbles of each sentence split across bubbles, in reading order; a group of one
        unlinks it), translations, styles (merged into each region's) and speakers. Everything is
        checked before anything changes. Returns the page's info with the regions changed (all of
        them for a new order or links)."""
        regions, translations, styles = regions or {}, translations or {}, styles or {}
        speakers, links = speakers or {}, links or []
        changed = {*regions, *translations, *styles, *speakers, *(r for group in links for r in group)}
        with self._editing(page_id, worker) as w:
            by_id = {r.id: r for r in w.regions}
            _check_edit(page_id, list(by_id), order, regions, changed)
            new_styles = {rid: self._merged_style(by_id[rid], change) for rid, change in styles.items()}
            if order is not None:
                w.page.regions = [by_id[rid] for rid in order]
            for rid, fields in regions.items():
                for key in fields.keys() & {"speaker", "dismissed", "link"}:
                    setattr(by_id[rid], key, _text(fields[key]))
                if "source" in fields:  # the doubt is settled
                    by_id[rid].ocr, by_id[rid].ocr_alt = _text(fields["source"]) or "", None
            for rid, name in speakers.items():
                by_id[rid].speaker = _text(name)
            for group in links:
                for rid in group:
                    by_id[rid].link = "+".join(group) if len(group) > 1 else None
            for rid, text in translations.items():
                by_id[rid].translation = text.strip()
            for rid, style in new_styles.items():
                by_id[rid].style = style
            done = {
                "reading order": order,
                "regions annotated": regions or links,
                "translations": translations,
                "styles": not translations and (styles or speakers),
            }
            kinds = [kind for kind, given in done.items() if given]
            info = self._commit(w, f"{kinds[0] if len(kinds) == 1 else 'script'} by {worker}")
            self.edited(page_id, list(changed))
        return info if order or links else _only(info, changed)

    def set_script(self, pages: dict[str, dict], worker: str) -> dict:
        """The translator's pass over several pages: per page any of order, regions (speaker,
        source, dismissed), links, translations, speakers (as edit) and presets ({region: name}: how
        it is lettered beyond that isn't the script's), one render each. What isn't among these is
        left out and said, not refused: the script of six pages was sent twice for a preset's name.
        Returns per page only what the words still need (report.words_left)."""
        for page_id in pages:
            self.drafted(page_id)
        out, known = {}, self.config.typesetting.presets
        for page_id, change in pages.items():
            ignored = [
                f"{key}: a page takes {sorted(SCRIPT_FIELDS)}" for key in change.keys() - SCRIPT_FIELDS
            ]
            regions = {}
            for rid, fields in (change.get("regions") or {}).items():
                for key in fields.keys() - SCRIPT_REGION_FIELDS:
                    instead = "the page's links" if key == "link" else sorted(SCRIPT_REGION_FIELDS)
                    ignored.append(f"{rid} {key}: use {instead}")
                if kept := {key: v for key, v in fields.items() if key in SCRIPT_REGION_FIELDS}:
                    regions[rid] = kept
            styles = {}
            for rid, preset in (change.get("presets") or {}).items():
                if preset is None or preset in known:
                    styles[rid] = {"preset": preset}
                else:
                    ignored.append(f"{rid} preset {preset!r}: the sheet has {sorted(known)}")
            given = {key: change[key] for key in SCRIPT_FIELDS - {"presets", "regions"} if key in change}
            self.edit(page_id, worker, **given, regions=regions, styles=styles)
            out[page_id] = words_left(self.page_info(page_id), "links" in change)
            if ignored:
                out[page_id]["ignored"] = ignored
        return out

    def _merged_style(self, r: Region, change: dict | None) -> LetterStyle | None:
        """A region's own style with `change` merged in (a field set to None is cleared; None for
        the whole change clears the style); validated against the fonts and the sheet."""
        if change is None:
            return None
        own = r.style.model_dump(exclude_none=True) if r.style else {}
        style = self._checked_style({**own, **change}, f"style for {r.id}")
        presets = self.config.typesetting.presets
        if style.preset and style.preset not in presets:
            raise StudioError(f"{r.id}: no preset {style.preset!r}; the sheet has {sorted(presets)}")
        if style.backing and not r.art:
            raise StudioError(f"{r.id}: a backing goes under text on the art, not in a bubble")
        return None if style == LetterStyle() else style

    @staticmethod
    def _checked_style(fields: dict, what: str) -> LetterStyle:
        try:
            style = LetterStyle.model_validate({k: v for k, v in fields.items() if v is not None})
        except ValueError as e:
            raise StudioError(f"bad {what}: {e}") from e
        if style.font and style.font not in font_packs():
            raise StudioError(f"{what}: no font {style.font!r}; fonts: {sorted(font_packs())}")
        return style

    def fix_regions(
        self,
        page_id: str,
        worker: str,
        *,
        add: list[list[int]] | None = None,
        split: dict[str, list[list[int]]] | None = None,
        merge: list[list[str]] | None = None,
        restore_art: list[list[int]] | None = None,
        clean: list[list[int]] | None = None,
    ) -> dict:
        """Region editing on the art, in one render: `add` text the detector missed (one box per
        text; text-on-art regions mostly inside the box are replaced), `split` a text-on-art
        region into several boxes, `merge` text-on-art regions into one, `restore_art` the original
        in boxes, `clean` leftover lettering in boxes, in that order. Boxes are page pixels
        [x1, y1, x2, y2]. Everything is checked before anything changes. Returns the page's info
        with the new regions (read, not yet translated), what the replaced ones carried and what
        cleaning did."""
        if not (add or split or merge or restore_art or clean):
            raise StudioError("give add, split, merge, restore or clean")
        with self._editing(page_id, worker) as w:
            by_id = {r.id: r for r in w.regions}

            def boxes(values: Sequence, where: str) -> list:
                try:
                    return [check_box(b, w.image.size) for b in values]
                except (TypeError, ValueError) as e:
                    raise StudioError(f"{page_id} {where}: {e}") from e

            def detected(rid: str, where: str) -> tuple:
                r = by_id.get(rid)
                if r and r.art:
                    return r.art.detected
                kind = "a bubble" if r else "not a region of this page"
                raise StudioError(
                    f"{page_id} {where}: {rid} is {kind}; only text on the art (kind outside) "
                    "can be split or merged (bubbles of one sentence: link them)"
                )

            jobs: list[tuple[list, list[str]]] = []  # new boxes, and the regions they replace
            if added := boxes(add or [], "add"):
                art = {r.id: r.art.detected for r in w.regions if r.art}
                taken = [rid for rid, b in art.items() if any(share_in(b, a) >= TAKEN_OVER for a in added)]
                jobs.append((added, taken))
            for rid, parts in (split or {}).items():
                detected(rid, "split")
                if len(parts) < 2:
                    raise StudioError(f"{page_id} split {rid}: give two or more boxes")
                jobs.append((boxes(parts, f"split {rid}"), [rid]))
            for group in merge or []:
                union = bounds([detected(rid, "merge") for rid in group]) if group else None
                if len(set(group)) < 2:
                    raise StudioError(f"{page_id} merge: give two or more regions per group")
                jobs.append((boxes([union], "merge"), group))
            used = [rid for _, replaced in jobs for rid in replaced]
            if len(used) != len(set(used)):
                raise StudioError(f"{page_id}: a region can be added over, split or merged once per call")
            restores, cleans = boxes(restore_art or [], "restore"), boxes(clean or [], "clean")
            for r in w.regions:  # (redrawing between them took a drawing with it: run 11's cat ear)
                if r.art and r.style and r.style.backing:
                    if any(share_in(r.art.detected, box) >= TAKEN_OVER for box in cleans):
                        raise StudioError(
                            f"{page_id} clean: {r.id} stands on dark strips its backing covers; "
                            "nothing to clean there"
                        )

            replaced = {rid: {"ocr": by_id[rid].ocr, "translation": by_id[rid].translation} for rid in used}
            new = [rid for places, gone in jobs for rid in add_text(w, places, gone)]
            if restores:
                restore(w, restores)
            cleaned = [_cleaned(box, share) for box, share in zip(cleans, clean_up(w, cleans), strict=True)]
            done = {"added": added, "split": split, "merged": merge, "restored": restores, "cleaned": cleans}
            what = ", ".join(f"{len(v)} {k}" for k, v in done.items() if v)
            info = self._commit(w, f"regions {what} by {worker}")
            under = [r.id for r in w.regions if any(overlap(r.bbox, box) > 0 for box in restores + cleans)]
            self.edited(page_id, used + under, art=True)
        return {**_only(info, new), "replaced": replaced, "cleaned": cleaned}

    def _trials(
        self, page_id: str, region_id: str, variants: Sequence[dict]
    ) -> Iterator[tuple[WorkPage, Image.Image, dict[str, dict]]]:
        """The page rendered with each variant ({"text", "style"}: the style merges into the region's
        own) of one region, and every region's outcome in it. Nothing is kept."""
        self.drafted(page_id)
        with self._locks[self.file_of(page_id)]:
            w = self.work(page_id)
            ids = [r.id for r in w.regions]
            if region_id not in ids:
                raise StudioError(f"no translatable region {region_id} on {page_id}; its regions: {ids}")
            region = w.page.region(region_id)
            for variant in variants:
                r = replace(
                    region,
                    translation=str(variant.get("text", region.translation)).strip(),
                    style=self._merged_style(region, variant.get("style") or {}),
                )
                page = replace(w.page, regions=[r if other is region else other for other in w.regions])
                tried = replace(w, page=page)
                yield tried, *render(tried)

    def preview(self, page_id: str, region_id: str, variants: list[dict]) -> tuple[Image.Image, list[dict]]:
        """Up to MAX_PREVIEWS variants of one region (_trials), side by side, and their outcomes."""
        if not variants:
            raise StudioError("give at least one variant ({text, style})")
        crops, results = [], []
        trials = self._trials(page_id, region_id, variants[:MAX_PREVIEWS])
        for n, (w, image, outcomes) in enumerate(trials, 1):
            r, o = w.page.region(region_id), outcomes[region_id]
            problem, hint = _judged(w, r, o)
            measured = {k: v for k, v in o.items() if k not in FLAGS}
            results.append({"variant": n, **measured, "problem": problem, "hint": hint})
            shown = [r.bbox, o.get("text_box"), r.style and r.style.box]
            crops.append(crop_around(image, [b for b in shown if b]))
        return side_by_side(crops, [str(r["variant"]) for r in results]), results

    def try_variants(self, page_id: str, region_id: str, variants: Sequence[dict]) -> list[dict]:
        """How each variant of one region (_trials) would come out: its outcome, `problem` and `hint`,
        and under `others` what is plainly wrong with the page's other regions then."""
        results = []
        for w, _, outcomes in self._trials(page_id, region_id, variants):
            judged = {r.id: _judged(w, r, outcomes[r.id]) for r in w.regions if not r.dismissed}
            problem, hint = judged.pop(region_id)
            others = {rid: wrong for rid, (found, _) in judged.items() if (wrong := plainly_wrong(found))}
            results.append({**outcomes[region_id], "problem": problem, "hint": hint, "others": others})
        return results

    # ------------------------------------------------------------------ style sheet
    def style_sheet(self) -> dict:
        ts = self.config.typesetting
        return {
            "base_size": ts.base_size,
            "presets": {k: v.model_dump(exclude_none=True) for k, v in ts.presets.items()},
            "fonts": font_packs(),
            "note": "bubbles use the 'dialogue' preset and text on the art 'outside' (if the sheet has it) "
            "unless a region names another; base_size None: each page's dialogue size from its lettering",
        }

    def set_style_sheet(
        self, presets: dict | None, base_size: float | None, replace: bool, worker: str
    ) -> dict:
        """Change the chapter's presets (merged, a preset set to None is removed; replace: these
        only) and base size (0: back to each page's own), then re-render every drafted page."""
        ts = self.config.typesetting
        current = {} if replace else {k: v.model_dump(exclude_none=True) for k, v in ts.presets.items()}
        for name, fields in (presets or {}).items():
            if fields is None:
                current.pop(name, None)
                continue
            style = self._checked_style(fields, f"preset {name!r}")
            if style.preset or style.box or style.offset:
                raise StudioError(f"preset {name!r}: presets can't name a preset or place text (box, offset)")
            current[name] = style.model_dump(exclude_none=True)
        sheet = {"presets": current, "base_size": ts.base_size if base_size is None else (base_size or None)}
        with self.lock:
            self.config = self.config.updated({f"typesetting.{k}": v for k, v in sheet.items()})
            self.meta["style_sheet"] = sheet
            self.save()
        problems = {}
        for page_id in filter(self.is_drafted, self.pages):
            with self._locks[self.file_of(page_id)]:
                info = self._commit(self.work(page_id), f"style sheet by {worker}")
            problems[page_id] = len(info["problems"])
        return {**self.style_sheet(), "problems_per_page": problems}

    # ------------------------------------------------------------------ reading
    def page_info(self, page_id: str) -> dict:
        """The page as an agent reads it: regions in reading order with their source text,
        translation and how the translation came out."""
        page = self.drafted(page_id)
        with self._locks[self.file_of(page_id)]:
            w = self.work(page_id)
            links = defaultdict(list)
            for r in w.regions:
                links[r.link].append(r.id)
            outcomes = page.get("outcomes") or {}
            regions = [
                region_info(w, r, n, outcomes.get(r.id, {}), links[r.link] if r.link else [])
                for n, r in enumerate(w.regions, 1)
            ]
        text = [r for r in regions if "dismissed" not in r]
        return {
            "page": page_id,
            "state": page.get("state", "drafted"),
            "size": list(w.image.size),
            "dialogue_font_size": w.page.dialogue_size,
            "claimed_by": self.claimed_by(page_id),
            "translated": sum(1 for r in text if r["translation"]),
            "regions_total": len(text),
            "dismissed": len(regions) - len(text),
            "problems": {r["id"]: r["problem"] for r in regions if "problem" in r},
            "hints": sum("hint" in r for r in regions),
            "regions": regions,
            "reviews": page.get("reviews") or [],
            "reports": page.get("reports") or [],
        }

    # ------------------------------------------------------------------ the critic and the letterers
    def start_review(
        self, pages: list[str] | None, worker: str, instead_of: str = ""
    ) -> tuple[str, list[Image.Image]]:
        """What the critic judges, in one go: the notes, the English of the pages with what the
        studio measured, and the rendered pages, three to an image, each image followed by one of
        their originals; of pages a letterer fixed without touching the art, only the regions it had
        rejected, close up. The pages are its own until its verdict (review). Default: its share of
        the translated pages nobody has judged since their last fixes."""
        if instead_of:
            self.let_go(instead_of)
        if pages and len(pages) > MAX_REVIEW_PAGES:
            raise StudioError(f"at most {MAX_REVIEW_PAGES} pages for one critic")
        with self.lock:
            waiting = [
                p
                for p in self.pages
                if self.is_drafted(p)
                and self.page(p).get("state") not in ("approved", "rejected")
                and self._written(p)
                and self.claimed_by(p) in (None, worker)
            ]
            chosen = pages or waiting[: math.ceil(even_share(len(waiting), MAX_REVIEW_PAGES))]
            if not chosen:
                raise StudioError("no page waits for a review")
            for page_id in chosen:
                self.drafted(page_id)
            self.claim(chosen, worker)
        with self.handing_out(worker):
            return self._review_of(chosen, len(set(waiting) - set(chosen)))

    def _review_of(self, chosen: list[str], left: int) -> tuple[str, list[Image.Image]]:
        whole, fixed, close = [], [], []
        for page_id in chosen:
            page, info = self.page(page_id), self.page_info(page_id)
            rejected, ids = page.get("rejected") or {}, {r["id"] for r in info["regions"]}
            note = (page.get("reports") or [{}])[-1].get("text")
            again = page.get("state") == "fixed"
            if again:
                fixed += fixed_page(info, rejected, note)
            if again and rejected.keys() <= ids and not page.get("art_changed"):
                close += [(page_id, rid) for rid in rejected]
            else:
                whole.append(page_id)
        script = self.script(whole, source=False, flags="all") if whole else ""
        text = [f"# Notes\n{self.notes() or '(none)'}"] if whole else []
        text += [f"# Pages\n{script}"] if whole else []
        text += ["# Fixed since you rejected them\n" + "\n".join(fixed)] if fixed else []
        text += [f"({left} more pages wait for a review)"] if left else []
        layers = [contact_sheet(self, whole, layer, per_image=3) for layer in ("rendered", "original")]
        pairs = [image for pair in zip(*layers, strict=True) for image in pair]
        return "\n\n".join(text), [*pairs, *closeups(self, close)]

    def _written(self, page_id: str) -> bool:
        """Whether the page has its English (or no text at all)."""
        summary = self.page(page_id).get("summary") or {}
        return bool(summary.get("translated") or not summary.get("regions_total"))

    def judge(self, rejected: dict[str, dict[str, str]], worker: str) -> dict:
        """The critic's verdict (Book.review). On a page's first one, regions that measure as plainly
        wrong are rejected with it when the critic doesn't name them."""
        verdict = {page_id: dict(regions) for page_id, regions in rejected.items()}
        added = defaultdict(dict)
        for page_id in self.held(worker):
            info = self.page_info(page_id)
            ids = [r["id"] for r in info["regions"]]
            if unknown := sorted(set(verdict.get(page_id, {})) - {*ids, WHOLE_PAGE}):
                raise StudioError(f"no region {unknown} on {page_id}; its regions: {ids}, or {WHOLE_PAGE!r}")
            for rid, problem in info["problems"].items() if not self.page(page_id).get("rounds") else ():
                if rid not in verdict.get(page_id, {}) and (wrong := plainly_wrong(problem)):
                    added[page_id][rid] = verdict.setdefault(page_id, {})[rid] = wrong
        states = self.review(verdict, worker)
        out: dict[str, Any] = {"approved": sum(s == "approved" for s in states.values())}
        out["rejected"] = {p: list(regions) for p, regions in verdict.items() if regions}
        return {**out, "added_by_the_studio": dict(added)} if added else out

    def start_fixes(self, worker: str, instead_of: str = "") -> tuple[dict, list[Image.Image]]:
        """A letterer's batch of rejected regions, in one go: why each was, what it is and measures,
        and the original beside the render, close up (the whole page where the critic rejected
        something no region has). The pages are the worker's until finish_fixes."""
        if instead_of:
            self.let_go(instead_of)
        with self.lock:
            batch = [p for p in self.held(worker) if self.page(p).get("state") == "rejected"]
            waiting, batch = self.to_fix(), batch or self.batch_to_fix()
            if not batch:
                raise StudioError("nothing is rejected, or other workers have it")
            self.claim(batch, worker)  # in one step with the choice: letterers start at the same time
        others = sum(len(regions) for page_id, regions in waiting.items() if page_id not in batch)
        with self.handing_out(worker):
            out, images = self._fixes(batch)
        return {**out, **({"left_for_other_letterers": others} if others else {})}, images

    def _fixes(self, batch: list[str]) -> tuple[dict, list[Image.Image]]:
        pages, close, whole = {}, [], []
        for page_id in batch:
            info, rejected = self.page_info(page_id), self.page(page_id)["rejected"]
            regions = [r for r in info["regions"] if r["id"] in rejected]
            pages[page_id] = {k: info[k] for k in ("size", "dialogue_font_size")}
            pages[page_id]["regions"] = [
                {"id": r["id"], "rejected": rejected[r["id"]]["why"], **agent_region(r)} for r in regions
            ]
            if WHOLE_PAGE in rejected:
                pages[page_id]["rejected"] = rejected[WHOLE_PAGE]["why"]
                whole.append(page_id)
            if note := self.page_notes().get(page_id):
                pages[page_id]["note"] = note
            close += [(page_id, r["id"]) for r in regions]
        out: dict[str, Any] = {"notes": self.notes() or "(no notes)", "pages": pages}
        out["presets"] = sorted(self.config.typesetting.presets)
        return out, [*closeups(self, close), *(review_image(self, p)[0] for p in whole)]

    def progress(self) -> dict:
        """How far the chapter is: counts, how many critics or letterers that takes, and only the
        pages that need something."""
        pages = {p: self.meta["pages"][p] for p in self.pages}
        done = {p: page for p, page in pages.items() if page.get("draft") == "drafted"}
        states = defaultdict(list)
        for p, page in done.items():
            state = page.get("state")
            if state not in ("approved", "rejected"):
                state = "to review" if self._written(p) else "to translate"
            elif state == "rejected" and page["rounds"] > FIX_ROUNDS:
                state = "left to the user"
            states[state].append(p)
        out: dict[str, Any] = {"project": self.id, "output": str(self.out), "pages": len(pages)}
        if errors := {p: page["error"] for p, page in pages.items() if page.get("draft") == "error"}:
            out["errors"] = errors
        if drafting := len(pages) - len(done) - len(errors):
            out["still_drafting"] = drafting
        out.update({state: len(found) for state, found in states.items()})
        if waiting := sum(1 for p in states["to review"] if not self.claimed_by(p)):
            out["critics"] = math.ceil(waiting / MAX_REVIEW_PAGES)
        if fixes := sum(len(regions) for regions in self.to_fix().values()):
            out.update(rejected_regions=fixes, letterers=math.ceil(fixes / MAX_FIXES))
        holders = defaultdict(list)
        for p in pages:
            if holder := self.claimed_by(p):
                holders[holder].append(p)
        return {**out, "working": dict(holders)} if holders else out

    def status(self) -> dict:
        pages = []
        for page_id in self.pages:
            page = self.meta["pages"][page_id]
            entry: dict[str, Any] = {"page": page_id, "draft": page.get("draft")}
            if page.get("error"):
                entry["error"] = page["error"]
            if page.get("draft") == "drafted":
                entry.update(state=page.get("state", "drafted"), **page.get("summary", {}))
            if holder := self.claimed_by(page_id):
                entry["claimed_by"] = holder
            if page.get("reports"):
                entry["reports"] = [r["worker"] for r in page["reports"]]
            pages.append(entry)
        return {
            "project": self.id,
            "folder": str(self.folder),
            "output": str(self.out),
            "draft_job": self.job.info() if self.job else None,
            "pages": pages,
            "notes_chars": len(self.notes()),
        }

    def script(
        self,
        pages: list[str] | None = None,
        speaker: str | None = None,
        budgets: bool = False,
        source: bool = True,
        flags: Literal["problems", "words", "all"] = "problems",
    ) -> str:
        """The chapter as a script (report.script_page)."""
        lines = []
        for page_id in pages or self.pages:
            if self.is_drafted(page_id):
                lines += script_page(self.page_info(page_id), speaker, budgets, source, flags)
            elif speaker is None:
                lines.append(f"## {page_id} (not drafted)")
        return "\n".join(lines)

    def check_consistency(self) -> dict:
        infos = [self.page_info(page_id) for page_id in self.pages if self.is_drafted(page_id)]
        return consistency(self.glossary(), infos)

    def history(self, page_id: str, region_id: str) -> list[dict]:
        """A region's past translations, source reads, speakers, styles and dismissals."""
        self.drafted(page_id)
        return [
            {"t": round(h["t"]), "by": h["label"], "field": h["field"], "old": h["old"], "new": h["new"]}
            for h in self.store.region_history(page_id, region_id)
        ]

    def image(self, page_id: str, layer: str) -> Image.Image:
        """original: the source; cleaned: text removed, nothing drawn; rendered: the latest render."""
        if layer not in LAYERS:
            raise StudioError(f"layer is {', '.join(map(repr, LAYERS))}")
        if layer == "original":
            file = self.file_of(page_id)
            with Image.open(self.folder / file) as im:
                image = im.convert("RGB")
            return image if file == page_id else image.crop(self.store.load_page(page_id).source.crop)
        self.drafted(page_id)
        if layer == "rendered" and self.output_path(page_id).exists():
            with Image.open(self.output_path(page_id)) as im:
                return im.convert("RGB")
        with self._locks[self.file_of(page_id)]:
            w = self.work(page_id)
            image = w.canvas or w.image
            for r in w.regions:
                if r.art and r.art.fill:
                    image = paint_fill(image, r)
            return image.convert("RGB")

    # ------------------------------------------------------------------ finishing
    def export(self, cbz: bool) -> dict:
        """The script (script.md beside the pages) and optionally a .cbz of the rendered pages,
        and what is still unresolved."""
        script = self.dir / "script.md"
        script.write_text(f"# {self.folder.name}\n\n{self.script()}\n")
        out: dict[str, Any] = {"pages": str(self.out), "script": str(script)}
        if cbz:
            archive = self.dir / f"{self.folder.name}.cbz"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
                for n, file in enumerate(self.files, 1):  # a strip: its stitched page
                    if (path := self.output_path(file)).exists():
                        z.write(path, f"{n:04d}_{Path(file).stem}.png")
            out["cbz"] = str(archive)
        unresolved = []
        for entry in self.status()["pages"]:
            page_id = entry["page"]
            if entry["draft"] != "drafted":
                unresolved.append(f"{page_id}: not drafted ({entry['draft']})")
                continue
            if entry["state"] == "rejected":
                rejected = self.page(page_id)["rejected"]
                unresolved += [f"{page_id} {rid}: {r['why']}" for rid, r in rejected.items()]
            elif entry["state"] != "approved":
                unresolved.append(f"{page_id}: {entry['state']}, not approved")
            if entry.get("claimed_by"):
                unresolved.append(f"{page_id}: still claimed by {entry['claimed_by']}")
        return {**out, "unresolved": unresolved}


# --- a region, as an agent reads it ---------------------------------------------------------------
def region_info(w: WorkPage, r: Region, order: int, o: dict, linked: list[str]) -> dict:
    """What a region is, how its lettering came out (`o`: its outcome from the last render), and the
    problem (or else the hint) it has. `linked`: the regions of its sentence."""
    region: dict[str, Any] = {
        "id": r.id,
        "order": order,
        "kind": r.kind,
        "bbox": list(r.bbox),
        "ocr": r.ocr,
        "ocr_alt": r.ocr_alt,
        "translation": r.translation,
        "outcome": "dismissed" if r.dismissed else o.get("outcome", "empty"),
        "font_size": o.get("font_size"),
        "max_font": o.get("max_font"),
    }
    ratio = source_ratio(w.page, r)
    told = {
        "panel": r.panel,
        "detected_as": r.label,
        "shape": None if r.art else bubble_shape(r.mask),
        "source_size": ratio and round(ratio, 2),
        "speaker": r.speaker,
        "dismissed": r.dismissed,
        "linked_with": [other for other in linked if other != r.id] if r.link else None,
        **{key: o.get(key) for key in ("fill", "margin", "lines", "piece_of")},
    }
    region.update({key: value for key, value in told.items() if value is not None})
    ts = w.config.typesetting
    style = resolve(r.style, ts.presets, r.kind, r.speaker, r.ocr)
    region["preset"] = style.preset or default_preset(r.kind, r.speaker, r.ocr)
    if not r.art:
        x1, y1, x2, y2 = r.bbox
        cap = o.get("max_font") or size_cap(w.page, r, style)
        region["fits"] = round(FITS_PER_AREA * (x2 - x1) * (y2 - y1) / cap**2)
        if style.layout != "stacked" and (width := line_width(w, r, style)) is not None:
            word = longest_word(width, cap, style, ts.bubbles.font)
            if word < min(WIDE_WORD, region["fits"]):
                region["longest_word"] = word
    if r.style:
        region["style"] = r.style.model_dump(exclude_none=True)
    if r.dismissed:
        return region
    problem = problem_of(region, o, w.page.dialogue_size)
    if problem:
        region["problem"] = problem
    if hint := hint_of(region, o, bool(problem)):
        region["hint"] = hint
    return region


def _judged(w: WorkPage, r: Region, o: dict) -> tuple[str | None, str | None]:
    """The problem and the hint of a region's outcome."""
    told = {"translation": r.translation, "kind": r.kind, **o}
    problem = problem_of(told, o, w.page.dialogue_size)
    return problem, hint_of(told, o, bool(problem))


def bubble_shape(mask: np.ndarray | None) -> str | None:
    """ "spiky", "rectangle" or None (a round or unremarkable outline, or no mask)."""
    if mask is None:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea, default=None)
    if outline is None or not (area := cv2.contourArea(outline)):
        return None
    _, _, w, h = cv2.boundingRect(outline)
    if area / (w * h) >= RECTANGLE_FILL:
        return "rectangle"
    return "spiky" if area / cv2.contourArea(cv2.convexHull(outline)) < SPIKY_SOLIDITY else None


# --- edits ----------------------------------------------------------------------------------------
def _only(info: dict, ids) -> dict:
    """A page's info with these regions alone."""
    return {**info, "regions": [r for r in info["regions"] if r["id"] in ids]}


def _text(value) -> str | None:
    return str(value or "").strip() or None


def _check_edit(
    page_id: str, ids: list[str], order: list[str] | None, regions: dict[str, dict], named
) -> None:
    """Refuse an edit naming regions the page doesn't have, a reading order that doesn't give
    every region once, or region fields that don't exist."""
    if order is not None and sorted(order) != sorted(ids):
        missing, extra = set(ids) - set(order), set(order) - set(ids)
        raise StudioError(
            f"{page_id}: give every region once; missing {sorted(missing)}, unknown {sorted(extra)}"
        )
    if unknown := sorted(set(named) - set(ids)):
        raise StudioError(f"no translatable region {unknown} on {page_id}; its regions: {ids}")
    for rid, fields in regions.items():
        if extra := set(fields) - REGION_FIELDS:
            raise StudioError(f"{rid}: unknown fields {sorted(extra)}; allowed: {sorted(REGION_FIELDS)}")


def _cleaned(box: tuple, share: float) -> dict:
    """What cleaning did in a box: the share of its pixels that changed."""
    if share == 0:
        return {"box": list(box), "changed": 0, "problem": "nothing changed"}
    return {"box": list(box), "changed": max(0.01, round(share, 2))}
