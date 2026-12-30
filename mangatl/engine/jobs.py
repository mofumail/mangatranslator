"""The engine's job queue: batch jobs (drafting a chapter) run one at a time, in submission order.

An agent's request on one page runs on its own thread meanwhile. Both share the GPU through the
engine's slot, where the request's model calls go ahead of the batch's, so it waits for at most
one model call, never for a page. A job checks its `cancel` event between steps; a cancelled draft
is resumed by submitting it again (the studio drafts only the pages not drafted yet).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any


class Cancelled(Exception):
    """A job stopped at its cancel event."""


def check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("cancelled")


@dataclass
class Job:
    fn: Callable[[threading.Event], Any]
    label: str = ""
    status: str = "queued"  # queued, running, done, failed, cancelled
    cancelled: threading.Event = field(default_factory=threading.Event)
    submitted: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    future: Future = field(default_factory=Future)

    def run(self) -> Any:
        if self.status == "cancelled":
            return None
        self.status, self.started = "running", time.time()
        try:
            result = self.fn(self.cancelled)
            self.status = "cancelled" if self.cancelled.is_set() else "done"
            return result
        except BaseException:
            self.status = "cancelled" if self.cancelled.is_set() else "failed"
            raise
        finally:
            self.finished = time.time()

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")

    def cancel(self) -> None:
        self.cancelled.set()
        if self.status == "queued":
            self.status = "cancelled"

    def info(self) -> dict:
        return {k: getattr(self, k) for k in ("label", "status", "submitted", "started", "finished")}


class JobQueue:
    def __init__(self) -> None:
        self._jobs: list[Job] = []
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="batch-jobs")

    def submit(self, fn: Callable[[threading.Event], Any], label: str = "") -> Job:
        job = Job(fn, label)
        self._jobs.append(job)
        job.future = self._pool.submit(job.run)
        return job

    def close(self) -> None:
        """Cancel every job; a running one stops at its next check."""
        for job in self._jobs:
            if job.active:
                job.cancel()
        self._pool.shutdown()
