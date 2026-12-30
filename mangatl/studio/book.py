"""A project's records: its pages and how far each is, who works on them, the notes, the glossary
and everything the agents did. Nothing here touches an image (mangatl.studio.workspace does).

A project is a folder of page images. Its work lives in the studio's workspace, one directory per
project:

    project.mtl     the page documents (mangatl.project.store), with their history
    out/            the rendered pages (<name>_translated.png)
    studio.json     per page: draft status, last render's outcomes, state, what the critic
                    rejected, reviews and reports; the glossary, the style sheet, the page notes
    notes.md        the chapter notes every worker gets (characters, terms, style decisions)
    activity.jsonl  every tool call: who, what, on which page, how it went

A page's state: "drafted", until the critic has seen it; then "approved", or "rejected" when it
sent regions back (page["rejected"]: what to change, per region); "fixed" when a letterer is done
with those, until the critic has seen them again.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CLAIM_TTL_S = 15 * 60  # a claim nobody renews lapses
ACTIVITY_KEPT = 5000  # in memory, for the UI (all of it stays in activity.jsonl)
FIX_ROUNDS = 2  # a page the critic rejects more often than this is left to the user
MAX_REVIEW_PAGES = 18  # what one critic judges: twelve images, half of them the originals
MAX_FIXES = 24  # rejected regions in one letterer's batch, about
WHOLE_PAGE = "page"  # what the critic rejects instead of a region: something no region has


def even_share(total: int, most: int) -> float:
    """What each gets of `total` when as few as can be share it and nobody takes more than `most`."""
    return total / max(1, math.ceil(total / most))


class StudioError(ValueError):
    """A request the studio refuses, with a message for the agent."""


def natural_key(path: Path) -> tuple:
    """Paths in reading order: numbers by value (page 2 before page 10)."""
    return tuple(
        tuple((0, int(t), t) if t.isdigit() else (1, t.lower(), t) for t in re.split(r"(\d+)", part) if t)
        for part in path.parts
    )


class Book:
    def __init__(self, directory: Path, folder: Path):
        self.dir, self.id, self.folder = directory, directory.name, folder
        self.out = directory / "out"
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()  # everything below
        self.claims: dict[str, tuple[str, float]] = {}  # page -> its worker, and the last sign of them
        meta = directory / "studio.json"
        self.meta: dict[str, Any] = (
            json.loads(meta.read_text())
            if meta.exists()
            else {"folder": str(folder), "created": time.time(), "pages": {}}
        )
        for page in self.meta["pages"].values():
            if page.get("draft") in ("queued", "drafting"):  # a draft the last studio didn't finish
                page["draft"] = "pending"
        log = directory / "activity.jsonl"
        lines = log.read_text().splitlines()[-ACTIVITY_KEPT:] if log.exists() else []
        self.activity: list[dict] = [json.loads(line) for line in lines if line]
        self.refresh_pages()

    # ------------------------------------------------------------------ pages
    def refresh_pages(self) -> None:
        files = (p for p in self.folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        with self.lock:
            self.files = [p.relative_to(self.folder).as_posix() for p in sorted(files, key=natural_key)]
            for file in self.files:
                self.meta["pages"].setdefault(file, {"draft": "pending"})
            self.save()

    @property
    def pages(self) -> list[str]:
        """The pages to work on: each image file, or a long strip's sections in its place."""
        return [p for f in self.files for p in (self.meta["pages"][f].get("sections") or [f])]

    def page(self, page_id: str) -> dict:
        if page_id not in self.pages:
            raise StudioError(f"no page {page_id!r} in {self.id}; pages: {self.pages}")
        return self.meta["pages"][page_id]

    def drafted(self, page_id: str) -> dict:
        page = self.page(page_id)
        if page.get("draft") != "drafted":
            raise StudioError(f"page {page_id} isn't drafted yet ({page.get('draft')}); draft it first")
        return page

    def is_drafted(self, page_id: str) -> bool:
        return self.page(page_id).get("draft") == "drafted"

    def file_of(self, page_id: str) -> str:
        """The image file a page comes from (a strip's section: the strip)."""
        return page_id if page_id in self.files else self.page(page_id)["strip"]

    def output_path(self, page_id: str) -> Path:
        """The rendered page (a strip's section: out/sections/, the strip's own output stitched
        from them)."""
        file, _, n = page_id.partition("#")
        p = Path(file)
        return self.out / (
            Path("sections", p.parent, f"{p.stem}_{n}.png") if n else p.parent / f"{p.stem}_translated.png"
        )

    def save(self) -> None:
        with self.lock:
            path = self.dir / "studio.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1))
            tmp.replace(path)

    def mark(self, files: list[str], **changes) -> None:
        """Note a draft's progress on image files (and a strip's sections)."""
        with self.lock:
            for f in files:
                for p in [f, *(self.meta["pages"][f].get("sections") or [])]:
                    self.meta["pages"][p].update(changes)
            self.save()

    def record_draft(self, file: str, outcomes: dict[str, dict]) -> None:
        """Note a drafted file: its page's outcomes, or those of the sections it was cut into."""
        sections = [] if list(outcomes) == [file] else list(outcomes)
        with self.lock:
            pages = self.meta["pages"]
            for gone in set(pages[file].get("sections") or []) - set(sections):
                del pages[gone]
            for page_id, came_out in outcomes.items():
                page = pages.setdefault(page_id, {})
                page.update(state="drafted", outcomes=came_out, version=page.get("version", 0) + 1)
                page.update(rejected={}, rounds=0)
                if sections:
                    page["strip"] = file
            pages[file]["sections"] = sections
            self.mark([file], draft="drafted", error=None)

    # ------------------------------------------------------------------ activity
    def log(self, worker: str, tool: str, page: str | None, ok: bool, summary: str, since: float) -> None:
        """Note a tool call that began at `since`."""
        with self.lock:
            entry = {
                "seq": self.activity[-1]["seq"] + 1 if self.activity else 1,
                "t": time.time(),
                "worker": worker or "?",
                "tool": tool,
                "page": page,
                "ok": ok,
                "summary": summary[:500],
                "ms": round((time.time() - since) * 1000),
            }
            self.activity.append(entry)
            del self.activity[:-ACTIVITY_KEPT]
            with open(self.dir / "activity.jsonl", "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ claims
    def claimed_by(self, page_id: str) -> str | None:
        holder, t = self.claims.get(page_id, (None, 0.0))
        return holder if time.time() - t < CLAIM_TTL_S else None

    def _held_by_another(self, page_id: str, worker: str) -> str | None:
        if not worker:
            raise StudioError("say who you are: pass worker (e.g. 'page-3')")
        holder = self.claimed_by(page_id)
        return holder if holder != worker else None

    def may_edit(self, page_id: str, worker: str) -> None:
        """Anyone may change a page nobody holds (it doesn't claim it); a page held by another
        worker is theirs until they hand it back."""
        if holder := self._held_by_another(page_id, worker):
            raise StudioError(f"page {page_id} is claimed by {holder}; wait until that worker is done")
        self.renew(worker)

    def renew(self, worker: str) -> None:
        """Any call by a worker renews every claim it holds (a batch's later pages wait while it
        works on the first)."""
        with self.lock:
            for page_id in list(self.claims):
                if worker and self.claimed_by(page_id) == worker:
                    self.claims[page_id] = (worker, time.time())

    def claim(self, pages: list[str], worker: str) -> None:
        """Claim pages, all or none."""
        with self.lock:
            for page_id in pages:
                if holder := self._held_by_another(page_id, worker):
                    raise StudioError(f"page {page_id} is claimed by {holder}")
            for page_id in pages:
                self.claims[page_id] = (worker, time.time())

    @contextmanager
    def handing_out(self, worker: str) -> Iterator[None]:
        """While what a worker claimed is put together for it. If that fails its pages are free
        again: a verdict only counts on pages that were seen."""
        try:
            yield
        except BaseException:
            self.let_go(worker)
            raise

    def held(self, worker: str) -> list[str]:
        """The pages a worker claimed (also when that lapsed, as long as nobody else took them)."""
        with self.lock:
            return [p for p in self.pages if self.claims.get(p, ("", 0))[0] == worker]

    def let_go(self, worker: str) -> None:
        """Free the pages of a worker that returned without handing them back."""
        with self.lock:
            for page_id in self.held(worker):
                del self.claims[page_id]

    # ------------------------------------------------------------------ the critic and the letterers
    def to_fix(self) -> dict[str, dict]:
        """The rejected pages a letterer can take: {page: {region (or WHOLE_PAGE): why}}."""
        pages = {p: self.meta["pages"][p] for p in self.pages}
        return {
            page_id: page["rejected"]
            for page_id, page in pages.items()
            if page.get("state") == "rejected"
            and page["rounds"] <= FIX_ROUNDS
            and not self.claimed_by(page_id)
        }

    def batch_to_fix(self) -> list[str]:
        """The pages a letterer gets: an even share of the rejected regions."""
        waiting, batch, size = self.to_fix(), [], 0
        share = even_share(sum(len(regions) for regions in waiting.values()), MAX_FIXES)
        for page_id, regions in waiting.items():
            if size >= share:
                break
            batch.append(page_id)
            size += len(regions)
        return batch

    def review(self, rejected: dict[str, dict[str, str]], worker: str) -> dict[str, str]:
        """The critic's verdict on the pages it holds: what it rejects, per region with what to
        change; the pages with nothing rejected are approved. Returns each page's state."""
        with self.lock:
            pages = self.held(worker)
            if other := [p for p in rejected if p not in pages]:
                raise StudioError(f"{', '.join(other)}: not in your review; start_review gives you pages")
            if not pages:
                raise StudioError("you have no pages to review: start_review first")
            for page_id, regions in rejected.items():
                if empty := [rid for rid, why in regions.items() if not str(why).strip()]:
                    raise StudioError(f"{page_id}: say what to change on {', '.join(empty)}")
            for page_id in pages:
                page, regions = self.page(page_id), rejected.get(page_id) or {}
                page["state"] = "rejected" if regions else "approved"
                page["rejected"] = {rid: {"why": str(why).strip()} for rid, why in regions.items()}
                page["art_changed"] = False
                if regions:
                    page["rounds"] = page.get("rounds", 0) + 1
                notes = "\n".join(f"{rid}: {r['why']}" for rid, r in page["rejected"].items())
                entry = {"worker": worker, "verdict": page["state"], "notes": notes, "t": time.time()}
                page.setdefault("reviews", []).append(entry)
                del self.claims[page_id]
            self.save()
            return {p: self.page(p)["state"] for p in pages}

    def edited(self, page_id: str, regions: list[str], art: bool = False) -> None:
        """Note which rejected regions were worked on (any edit is one of the whole page), and
        whether the `art` changed, outside them too: the critic then sees the whole page again."""
        with self.lock:
            if art:
                self.page(page_id)["art_changed"] = True
            for rid, r in (self.page(page_id).get("rejected") or {}).items():
                if rid in regions or rid == WHOLE_PAGE:
                    r["edited"] = True

    def finish_fixes(self, notes: dict[str, str], worker: str) -> list[str]:
        """Hand a letterer's pages back to the critic. A rejected region it neither changed nor
        said anything about is refused: `notes` says, per page, why."""
        with self.lock:
            pages = self.held(worker)
            if not pages:
                raise StudioError("you have no pages: start_fixes first")
            if other := [p for p in notes if p not in pages]:
                raise StudioError(f"{', '.join(other)}: not your pages; yours: {', '.join(pages)}")
            for page_id in pages:
                rejected = self.page(page_id).get("rejected") or {}
                untouched = [rid for rid, r in rejected.items() if not r.get("edited")]
                if untouched and not notes.get(page_id, "").strip():
                    raise StudioError(
                        f"{page_id}: {', '.join(untouched)} not changed: fix it, or say why in notes"
                    )
            for page_id in pages:
                page = self.page(page_id)
                page["state"] = "fixed"
                if note := notes.get(page_id, "").strip():
                    entry = {"worker": worker, "text": note, "t": time.time()}
                    page.setdefault("reports", []).append(entry)
                del self.claims[page_id]
            self.save()
            return pages

    # ------------------------------------------------------------------ notes, glossary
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
            if page is None:
                new = text if mode == "replace" else (self.notes().rstrip() + "\n\n" + text).strip()
                (self.dir / "notes.md").write_text(new + "\n")
                return new
            self.page(page)
            notes = self.meta.setdefault("page_notes", {})
            new = (text if mode == "replace" else notes.get(page, "").rstrip() + "\n" + text).strip()
            notes[page] = new
            if not new:
                del notes[page]
            self.save()
            return new

    def glossary(self) -> list[dict]:
        return list(self.meta.get("glossary") or [])

    def set_glossary(self, entries: list[dict], replace: bool) -> list[dict]:
        """Entries {source, english, kind?, note?} by source term; english None removes one."""
        fields = ("source", "english", "kind", "note")
        current = {} if replace else {e["source"]: e for e in self.glossary()}
        for e in entries:
            if not isinstance(e, dict) or not e.get("source"):
                raise StudioError("each entry needs 'source' (the Japanese) and 'english'")
            if not e.get("english"):
                current.pop(e["source"], None)
                continue
            if extra := set(e) - set(fields):
                raise StudioError(f"unknown entry fields {sorted(extra)}")
            current[e["source"]] = {k: e[k] for k in fields if e.get(k)}
        with self.lock:
            self.meta["glossary"] = list(current.values())
            self.save()
        return self.glossary()
