"""A project's records: its pages and how far each is, who works on them, the notes, the glossary
and everything the agents did. Nothing here touches an image (mangatl.studio.workspace does).

A project is a folder of page images. Its work lives in the studio's workspace, one directory per
project:

    project.mtl     the page documents (mangatl.project.store), with their history
    out/            the rendered pages (<name>_translated.png)
    studio.json     per page: draft status, last render's outcomes, reports, reviews; the
                    glossary, the style sheet, the page notes
    notes.md        the chapter notes every worker gets (characters, terms, style decisions)
    activity.jsonl  every tool call: who, what, on which page, how it went
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CLAIM_TTL_S = 15 * 60  # a claim nobody renews lapses
ACTIVITY_KEPT = 5000  # in memory, for the UI (all of it stays in activity.jsonl)
PAGE_EDITS = {"set_translations", "fix_regions", "annotate_regions"}  # tools that change a page's look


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

    def checked(self, page_id: str, worker: str) -> bool:
        """Whether the worker's last look at the page (view_page) came after its last change."""
        with self.lock:
            for e in reversed(self.activity):
                if e["worker"] == worker and e["page"] == page_id and e["ok"]:
                    if e["tool"] == "view_page":
                        return True
                    if e["tool"] in PAGE_EDITS:
                        return False
        return False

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
        """Anyone may change a page nobody holds (a coordinator's touch-up doesn't claim it);
        a page held by another worker is theirs until released or taken over."""
        if holder := self._held_by_another(page_id, worker):
            raise StudioError(
                f"page {page_id} is claimed by {holder}; start_pages with take_over=true once that worker has finished"
            )
        self.renew(worker)

    def renew(self, worker: str) -> None:
        """Any call by a worker renews every claim it holds (a batch's later pages wait while it
        works on the first)."""
        with self.lock:
            for page_id in list(self.claims):
                if worker and self.claimed_by(page_id) == worker:
                    self.claims[page_id] = (worker, time.time())

    def claim(self, pages: list[str], worker: str, take_over: bool = False) -> list[str]:
        """Claim pages, all or none; returns the workers they were taken over from."""
        with self.lock:
            held = {p: holder for p in pages if (holder := self._held_by_another(p, worker))}
            if held and not take_over:
                page_id, holder = next(iter(held.items()))
                raise StudioError(
                    f"page {page_id} is claimed by {holder}; take_over=true once that worker has finished"
                )
            for page_id in pages:
                self.claims[page_id] = (worker, time.time())
                if self.page(page_id).get("state") in (None, "drafted", "changes_requested"):
                    self.page(page_id)["state"] = "in_progress"
            self.save()
            return sorted(set(held.values()))

    def release(self, reports: dict[str, str], worker: str) -> None:
        """Release a letterer's pages, each with its report (all checked first). A page the worker
        hasn't looked at since its last change is refused (run 6: a letterer skipped a page)."""
        with self.lock:
            for page_id in reports:
                self.page(page_id)
                if holder := self._held_by_another(page_id, worker):
                    raise StudioError(f"page {page_id} is claimed by {holder}, not {worker}")
            if unseen := [page_id for page_id in reports if not self.checked(page_id, worker)]:
                raise StudioError(
                    f'look at {", ".join(unseen)} first: view_page(page, layer="review", worker="{worker}") '
                    "after your last change"
                )
            for page_id, report in reports.items():
                self.claims.pop(page_id, None)
                page = self.page(page_id)
                if report:
                    entry = {"worker": worker, "text": report, "t": time.time()}
                    page.setdefault("reports", []).append(entry)
                if page.get("state") != "approved":
                    page["state"] = "translated"
            self.save()

    def review(self, approved: list[str], changes: dict[str, str], worker: str) -> dict[str, str]:
        """Approve pages, or ask for changes with notes the next worker on the page reads; all
        or nothing. Returns each page's state."""
        if not approved and not changes:
            raise StudioError("name the pages: approved and/or changes")
        if both := set(approved) & set(changes):
            raise StudioError(f"approved and changes both name {sorted(both)}")
        if empty := [page for page, notes in changes.items() if not notes.strip()]:
            raise StudioError(f"say what to change on {', '.join(empty)}")
        verdicts = {**dict.fromkeys(approved, "approved"), **dict.fromkeys(changes, "changes_requested")}
        with self.lock:
            pages = {page_id: self.drafted(page_id) for page_id in verdicts}
            for page_id, verdict in verdicts.items():
                notes = changes.get(page_id, "")
                pages[page_id].setdefault("reviews", []).append(
                    {"worker": worker, "verdict": verdict, "notes": notes, "t": time.time()}
                )
                pages[page_id]["state"] = verdict
            self.save()
        return verdicts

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
