"""How far an offline run is, on the terminal: its steps, with a bar for the one that runs, what it is
at this moment, and how much of the chapter is left. Every step goes through all pages before the next
one starts (several pages at a time), so no page is finished until the last of them.

While it is shown, what libraries print goes to the log, and warnings stand above it. Where there is no
terminal (a pipe, a file) each step is one line when it is done."""

from __future__ import annotations

import io
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from mangatl.common.log import log_message, show_on

# what each step is called, and its usual share of a run: its seconds for 16 pages on a 12 GB card
STEPS = {
    "draft": ("Draft the pages", 53),
    "start the model": ("Start the model", 5),
    "stories": ("Find the stories", 5),
    "meet": ("Meet the characters", 9),
    "look": ("Look at each page", 46),
    "notes": ("Write the notes", 33),
    "translate": ("Translate", 28),
    "edit": ("Edit the English", 31),
    "letter": ("Letter the pages", 4),
    "put right": ("Fix the lettering", 12),
}
BAR, WHOLE_BAR, REFRESHES = 26, 42, 8  # characters (it fits a terminal of 80); a second
TOLD_FROM = 0.05  # of the run done, before the time left is guessed
GUESSED_MOST = 0.9  # how full a step that can't be counted is shown, until it is done


@dataclass
class Step:
    """A step of the run. `total`: how many pages it goes through; None: it can't be counted."""

    label: str
    share: float
    total: int | None = None
    done: float = 0
    before: float = 0  # done by an earlier run
    counted: bool = True  # whether `done` of `total` are pages, worth showing as numbers
    hears: bool = False  # whether the log's messages say what it is doing
    now: str = ""  # what it is doing
    result: str = ""  # what came of it
    started: float | None = None
    ended: float | None = None
    stopped: bool = False  # before its end
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, now: str = "", pages: float = 1) -> None:
        """So many pages more are done. From any thread."""
        with self._lock:
            self.at(self.done + pages, now=now)

    def at(self, done: float, total: int | None = None, now: str = "") -> None:
        self.done, self.total, self.now = done, total or self.total, now or self.now

    @property
    def seconds(self) -> float:
        if self.started is None:
            return 0.0
        return (self.ended or time.monotonic()) - self.started

    @property
    def part(self) -> float | None:
        """How much of it is done (0 to 1); None: it runs and can't say."""
        if self.ended is not None:
            return 1.0
        if self.started is None:
            return 0.0
        return min(1.0, self.done / self.total) if self.total else None


class Progress:
    """The steps of a run, shown while it is entered. `step` runs one of them."""

    def __init__(
        self, console: Console | None = None, began: Callable[[str, float], object] = lambda step, far: None
    ):
        """`began`: told each step that begins, and how much of the run is done by then."""
        self.console = console or Console(file=sys.stdout)
        self._began = began
        self.title = "Starting"
        self.steps = {key: Step(label, share) for key, (label, share) in STEPS.items()}
        self._started = time.monotonic()
        self._running: Step | None = None
        self._spinner = Spinner("dots", style="cyan")
        self._live = Live(
            console=self.console,
            get_renderable=self._shown,
            refresh_per_second=REFRESHES,
            redirect_stdout=False,  # (they go to the log)
            redirect_stderr=False,
        )
        self._away = (redirect_stdout(_Log()), redirect_stderr(_Log()))

    def __enter__(self) -> Progress:
        show_on(self._tell)
        for away in self._away:
            away.__enter__()
        if self.console.is_terminal:
            self._live.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._live.stop()
        for away in reversed(self._away):
            away.__exit__(None, None, None)
        show_on(None)

    @contextmanager
    def step(self, key: str, total: int | None = None, done: int = 0, **about: bool) -> Iterator[Step]:
        """Run a step of STEPS; `done`: how many of its `total` pages an earlier run did."""
        step = self._running = self.steps[key]
        step.total, step.done, step.before = total, done, done / total if total else 0
        for name, value in about.items():
            setattr(step, name, value)
        self._began(step.label, self.far()[0])
        step.started = time.monotonic()
        try:
            yield step
        except BaseException:
            step.stopped = True  # (shown as far as it was)
            raise
        step.ended, self._running = time.monotonic(), None
        line = f"{step.label}: {', '.join(filter(None, (_count(step), step.result, _clock(step.seconds))))}"
        log_message(line)
        if not self.console.is_terminal:
            self._print(line)

    def seconds(self) -> dict[str, float]:
        return {key: round(step.seconds, 1) for key, step in self.steps.items()}

    # ------------------------------------------------------------------ how far it is
    def _pace(self) -> float | None:
        """Seconds that a second of STEPS takes here, by what this run has done; None: too early."""
        worked = [(s, s.share * (part - s.before)) for s in self.steps.values() if (part := s.part)]
        worked = [(s.seconds, share) for s, share in worked if share > 0]
        share = sum(share for _, share in worked)
        whole = sum(step.share for step in self.steps.values())
        return sum(seconds for seconds, _ in worked) / share if share >= TOLD_FROM * whole else None

    def far(self) -> tuple[float, float | None]:
        """How much of the run is done (0 to 1), and about how many seconds are left (None: too early)."""
        pace, done, left = self._pace(), 0.0, 0.0
        for step in self.steps.values():
            if (part := step.part) is None:
                part = min(GUESSED_MOST, step.seconds / (step.share * pace)) if pace else 0.0
            done += step.share * part
            left += step.share * (1 - part)
        return done / (done + left), pace * left if pace is not None else None

    # ------------------------------------------------------------------ what is seen
    def _tell(self, message: str, warning: bool) -> None:
        if warning:
            self._print(f"! {message}", "yellow")
        elif self._running and self._running.hears:
            self._running.now = message

    def _print(self, text: str, style: str = "") -> None:
        self.console.print(Text(text, style), soft_wrap=not self.console.is_terminal)

    def _shown(self) -> RenderableType:
        steps = Table.grid(padding=(0, 2, 0, 0))
        steps.add_column(width=1)
        steps.add_column(no_wrap=True)
        steps.add_column(width=BAR)
        steps.add_column(justify="right", no_wrap=True)
        steps.add_column(justify="right", no_wrap=True, style="dim")
        for step in self.steps.values():
            steps.add_row(*self._row(step))
        part, left = self.far()
        over = all(step.ended is not None for step in self.steps.values())
        clock = _clock(time.monotonic() - self._started)
        whole = Table.grid(padding=(0, 2, 0, 0))
        about = "" if over or left is None else f", about {_clock(left)} left"
        whole.add_row(ProgressBar(1.0, part, width=WHOLE_BAR), f"{part:.0%}", Text(clock + about, "dim"))
        now = self._running.now if self._running else ""
        doing = Text(" ".join(now.split()), "italic cyan", no_wrap=True, overflow="ellipsis")
        rows = [Text(self.title, "bold"), Text(""), steps, Text("")]
        return Group(*rows, *([] if over else [doing, Text("")]), whole)

    def _row(self, step: Step) -> list[RenderableType]:
        if step.ended is not None:
            return [
                Text("✓", "green"),
                step.label,
                Text(step.result, "dim"),
                _count(step),
                _clock(step.seconds),
            ]
        if step.started is None:
            return [" ", Text(step.label, "dim"), "", "", ""]
        bar = ProgressBar(step.total or 1, step.done, width=BAR, pulse=step.part is None)
        mark = Text("✗", "red") if step.stopped else self._spinner
        return [mark, Text(step.label, "bold"), bar, _count(step), _clock(step.seconds)]


def _count(step: Step) -> str:
    if not step.total or not step.counted:
        return ""
    done = int(step.done)
    return f"{step.total} pages" if step.ended is not None else f"{done}/{step.total} pages"


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}:{seconds:02}" if minutes else f"{seconds}s"


class _Log(io.TextIOBase):
    """Where a library's prints go: to the log, line by line (of a bar that redraws itself, the last)."""

    def __init__(self) -> None:
        self._rest, self._lock = "", threading.Lock()

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        with self._lock:
            *lines, self._rest = (self._rest + text).split("\n")
            self._rest = self._rest.rpartition("\r")[2]
        for line in lines:
            if line := line.rstrip("\r").rpartition("\r")[2].rstrip():
                log_message(line)
        return len(text)
