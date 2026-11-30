"""A project file: one SQLite database holding pages, their history and their images.

Share / back up / resume a project by copying / opening this one file. Tables:
- pages: the current document of each page (opening never replays history)
- blobs: images and masks by content hash (an image stored twice is stored once)
- settings: the settings documents pages were made with (secrets excluded)
- groups / ops: the operation log. A group is one action (by the user, the pipeline or the
  agent), its operations what it changed (a region's history is read from them).

WAL mode and one connection per thread, so parallel batch pages can write at the same time.
Blobs put inside `batch()` wait in memory for the thread's next transaction, so storing a page
and its images is one commit (one sync to disk), not one per image.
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
from typing import Literal

from mangatl.project import ops as oplog
from mangatl.project.model import Page

Author = Literal["user", "pipeline", "agent"]
SCHEMA = """
create table if not exists meta (key text primary key, value text not null);
create table if not exists blobs (sha text primary key, mime text not null, data blob not null);
create table if not exists settings (id text primary key, doc text not null);
create table if not exists pages (id text primary key, doc text not null, updated real not null);
create table if not exists groups (
    id integer primary key, page text not null, label text not null, author text not null,
    status text not null, created real not null);
create table if not exists ops (
    seq integer primary key, grp integer not null references groups(id), page text not null,
    path text not null, old text, new text, state text not null default 'applied');
create index if not exists ops_by_page on ops(page, seq);
"""
FORMAT_VERSION = "1"


class Project:
    def __init__(self, path: str | Path, create: bool = True):
        self.path = Path(path)
        if not create and not self.path.is_file():
            raise FileNotFoundError(f"no project file at {self.path}")
        self._local = threading.local()
        self._settings: set[str] = set()  # settings ids known to be stored
        self.encoded: dict[bytes, str] = {}  # blobs.py: raw pixels' digest -> the blob they encoded to
        self._db().executescript(SCHEMA)  # executescript commits on its own: outside a transaction
        with self._tx() as db:
            db.execute("insert or ignore into meta values ('format', ?)", (FORMAT_VERSION,))

    # --- connection ---------------------------------------------------------------------------
    def _db(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=60, isolation_level=None)
            db.execute("pragma journal_mode=wal")
            db.execute("pragma foreign_keys=on")
            self._local.db = db
        return db

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One write transaction (taking the write lock up front, so parallel writers queue)."""
        db = self._db()
        pending = self._pending()
        db.execute("begin immediate")
        try:
            if pending:
                db.executemany(
                    "insert or ignore into blobs values (?, ?, ?)",
                    [(sha, mime, data) for sha, (mime, data) in pending.items()],
                )
            yield db
        except BaseException:
            db.execute("rollback")
            raise
        db.execute("commit")
        if pending:
            pending.clear()

    def _pending(self) -> dict[str, tuple[str, bytes]] | None:
        return getattr(self._local, "pending", None)

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Hold this thread's new blobs until its next transaction (written at the end at the
        latest)."""
        if self._pending() is not None:  # already batching
            yield
            return
        self._local.pending = {}
        try:
            yield
            if self._local.pending:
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

    # --- blobs and settings ---------------------------------------------------------------------
    def put_blob(self, data: bytes, mime: str = "image/png") -> str:
        sha = hashlib.sha256(data).hexdigest()
        pending = self._pending()
        if pending is not None:
            pending[sha] = (mime, data)
            return sha
        with self._tx() as db:
            db.execute("insert or ignore into blobs values (?, ?, ?)", (sha, mime, data))
        return sha

    def has_blob(self, sha: str) -> bool:
        pending = self._pending()
        if pending and sha in pending:
            return True
        return self._db().execute("select 1 from blobs where sha = ?", (sha,)).fetchone() is not None

    def get_blob(self, sha: str) -> bytes:
        pending = self._pending()
        if pending and sha in pending:
            return pending[sha][1]
        row = self._db().execute("select data from blobs where sha = ?", (sha,)).fetchone()
        if row is None:
            raise KeyError(f"blob {sha}")
        return row[0]

    def put_settings(self, doc: str) -> str:
        sid = hashlib.sha256(doc.encode()).hexdigest()[:16]
        if sid not in self._settings:
            with self._tx() as db:
                db.execute("insert or ignore into settings values (?, ?)", (sid, doc))
            self._settings.add(sid)
        return sid

    def get_settings(self, sid: str) -> str:
        row = self._db().execute("select doc from settings where id = ?", (sid,)).fetchone()
        if row is None:
            raise KeyError(f"settings {sid}")
        return row[0]

    # --- pages ----------------------------------------------------------------------------------
    def page_ids(self) -> list[str]:
        return [r[0] for r in self._db().execute("select id from pages order by id")]

    def load_page(self, page_id: str) -> Page:
        row = self._db().execute("select doc from pages where id = ?", (page_id,)).fetchone()
        if row is None:
            raise KeyError(f"page {page_id}")
        return Page.model_validate_json(row[0])

    def save_page(self, page: Page, author: Author = "pipeline", label: str = "translated") -> int:
        """Store a whole page (the pipeline's capture): replaces the document, logs one group.
        Returns the group id."""
        now = time.time()
        with self._tx() as db:
            db.execute(
                "insert or replace into pages values (?, ?, ?)", (page.id, page.model_dump_json(), now)
            )
            return self._group(db, page.id, label, author, now)

    def _group(self, db: sqlite3.Connection, page_id: str, label: str, author: str, now: float) -> int:
        gid = db.execute(
            "insert into groups (page, label, author, status, created) values (?, ?, ?, 'applied', ?)",
            (page_id, label, author, now),
        ).lastrowid
        return int(gid or 0)

    def export_json(self, page_id: str) -> str:
        return self.load_page(page_id).model_dump_json(indent=1)

    # --- operations -----------------------------------------------------------------------------
    def apply(self, page_id: str, ops: list[oplog.Op], author: Author = "user", label: str = "edit") -> int:
        """Apply operations to a page as one group (the page stays a valid page document, or
        nothing changes); returns the group id."""
        now = time.time()
        with self._tx() as db:
            row = db.execute("select doc from pages where id = ?", (page_id,)).fetchone()
            if row is None:
                raise KeyError(f"page {page_id}")
            doc = json.loads(row[0])
            oplog.apply(doc, ops)
            text = Page.model_validate(doc).model_dump_json()
            db.execute("update pages set doc = ?, updated = ? where id = ?", (text, now, page_id))
            gid = self._group(db, page_id, label, author, now)
            db.executemany(
                "insert into ops (grp, page, path, old, new) values (?, ?, ?, ?, ?)",
                [
                    (gid, page_id, json.dumps(list(op.path)), json.dumps(op.old), json.dumps(op.new))
                    for op in ops
                ],
            )
        return gid

    def region_history(self, page_id: str, region_id: str) -> list[dict]:
        """Every change to one region, oldest first: when, by whom, the group's label, the field
        (None: the whole region, added or removed), the value before and after."""
        rows = self._db().execute(
            "select o.path, o.old, o.new, g.author, g.label, g.created from ops o join groups g on g.id = o.grp"
            " where o.page = ? order by o.seq",
            (page_id,),
        )
        out = []
        for path, old, new, author, label, created in rows:
            p = json.loads(path)
            if len(p) >= 2 and p[0] == "regions" and p[1] == region_id:
                out.append(
                    dict(
                        t=created,
                        author=author,
                        label=label,
                        field=".".join(p[2:]) or None,
                        old=json.loads(old),
                        new=json.loads(new),
                    )
                )
        return out
