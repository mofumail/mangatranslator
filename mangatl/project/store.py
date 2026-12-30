"""A project file: one SQLite database holding pages, their history and their images.

Share / back up / resume a project by copying / opening this one file. Tables:
- pages: the current document of each page (mangatl.project.model)
- blobs: images and masks by content hash (an image stored twice is stored once)
- history: every change to what an agent sets on a region: when, by which action, old, new

WAL mode and one connection per thread, so a request can write while a chapter drafts. Blobs put
inside `batch()` wait in memory for the thread's next transaction, so storing a page and its
images is one commit (one sync to disk), not one per image.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from mangatl.project.model import Page, Region, from_json, to_json

SCHEMA = """
create table if not exists blobs (sha text primary key, data blob not null);
create table if not exists pages (id text primary key, doc text not null, updated real not null);
create table if not exists history (
    seq integer primary key, t real not null, label text not null, page text not null,
    region text not null, field text not null, old text not null, new text not null);
create index if not exists history_by_region on history(page, region, seq);
"""
HISTORY = ("ocr", "translation", "speaker", "style", "dismissed", "link")


def _value(region: Region, field: str):
    value = getattr(region, field)
    return value.model_dump(mode="json", exclude_none=True) if field == "style" and value else value


class Project:
    def __init__(self, path: str | Path, create: bool = True):
        self.path = Path(path)
        if not create and not self.path.is_file():
            raise FileNotFoundError(f"no project file at {self.path}")
        self._local = threading.local()
        self.encoded: dict[bytes, str] = {}  # blobs.py: raw pixels' digest -> the blob they encoded to
        if create:
            self._db().executescript(SCHEMA)

    # --- connection ---------------------------------------------------------------------------
    def _db(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=60, isolation_level=None)
            db.execute("pragma journal_mode=wal")
            self._local.db = db
        return db

    @property
    def _pending(self) -> dict[str, bytes] | None:
        return getattr(self._local, "pending", None)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One write transaction (taking the write lock up front, so parallel writers queue)."""
        db = self._db()
        pending = self._pending
        db.execute("begin immediate")
        try:
            db.executemany("insert or ignore into blobs values (?, ?)", (pending or {}).items())
            yield db
        except BaseException:
            db.execute("rollback")
            raise
        db.execute("commit")
        if pending:
            pending.clear()

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Hold this thread's new blobs until its next transaction (or drop them on an error)."""
        self._local.pending = {}
        try:
            yield
            if self._pending:
                with self._tx():
                    pass
        finally:
            self._local.pending = None

    def checkpoint(self) -> None:
        """Fold the write-ahead log into the file (a copied project is then complete)."""
        self._db().execute("pragma wal_checkpoint(truncate)")

    def close(self) -> None:
        db = getattr(self._local, "db", None)
        if db is not None:
            db.close()
            self._local.db = None

    # --- blobs --------------------------------------------------------------------------------
    def put_blob(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        if self._pending is not None:
            self._pending[sha] = data
        else:
            with self._tx() as db:
                db.execute("insert or ignore into blobs values (?, ?)", (sha, data))
        return sha

    def has_blob(self, sha: str) -> bool:
        if sha in (self._pending or {}):
            return True
        return self._db().execute("select 1 from blobs where sha = ?", (sha,)).fetchone() is not None

    def get_blob(self, sha: str) -> bytes:
        row = self._db().execute("select data from blobs where sha = ?", (sha,)).fetchone()
        if row is None:
            raise KeyError(f"blob {sha}")
        return row[0]

    # --- pages --------------------------------------------------------------------------------
    def page_ids(self) -> list[str]:
        return [r[0] for r in self._db().execute("select id from pages order by id")]

    def load_page(self, page_id: str) -> Page:
        row = self._db().execute("select doc from pages where id = ?", (page_id,)).fetchone()
        if row is None:
            raise KeyError(f"page {page_id}")
        return from_json(row[0])

    def save_page(self, page: Page, label: str | None = None) -> None:
        """Store a page. `label`: what an edit is called in the history of the regions it changed
        (None: a draft, which starts the page over)."""
        doc, now = to_json(page), time.time()
        old = {r.id: r for r in self.load_page(page.id).regions} if label else {}
        changes = [
            (now, label, page.id, r.id, f, json.dumps(a), json.dumps(b))
            for r in page.regions
            if r.id in old
            for f in HISTORY
            if (a := _value(old[r.id], f)) != (b := _value(r, f))
        ]
        with self._tx() as db:
            db.execute("insert or replace into pages values (?, ?, ?)", (page.id, doc, now))
            db.executemany(
                "insert into history (t, label, page, region, field, old, new) values (?, ?, ?, ?, ?, ?, ?)",
                changes,
            )

    def region_history(self, page_id: str, region_id: str) -> list[dict]:
        """Every change to what a region reads, says and looks like, oldest first."""
        rows = self._db().execute(
            "select t, label, field, old, new from history where page = ? and region = ? order by seq",
            (page_id, region_id),
        )
        return [
            {"t": t, "label": label, "field": f, "old": json.loads(old), "new": json.loads(new)}
            for t, label, f, old, new in rows
        ]


_projects: dict[Path, Project] = {}
_projects_lock = threading.Lock()


def open_project(path: str | Path) -> Project:
    """The process's Project for `path` (one per file; its connections are per thread)."""
    key = Path(path).resolve()
    with _projects_lock:
        return _projects.get(key) or _projects.setdefault(key, Project(key))


def close_projects() -> None:
    """Fold the write-ahead log into the project files, so each is one self-contained file."""
    with _projects_lock:
        for project in _projects.values():
            project.checkpoint()
            project.close()
        _projects.clear()
