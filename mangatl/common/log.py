"""The log: every message in logs/mangatranslator.log (the last run's kept as .prev.log), the ones
worth seeing printed too, or shown by whatever has the screen (show_on)."""

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

LOG = Path(__file__).resolve().parent.parent.parent / "logs" / "mangatranslator.log"
_lock = threading.Lock()
_file: TextIO | None = None
Screen = Callable[[str, bool], None]  # a message, and whether it is a warning


def _printed(message: str, warning: bool) -> None:
    print(message, flush=True)


_screen: Screen = _printed


def show_on(screen: Screen | None) -> None:
    """Have the messages worth seeing shown by `screen`; None: printed, as they are otherwise."""
    global _screen
    _screen = screen or _printed


def log_message(message: str, show: bool = False, warn: bool = False) -> None:
    """show: worth seeing as it happens; warn: worth seeing afterwards too."""
    global _file
    with _lock:
        if _file is None:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            if LOG.exists():
                LOG.replace(LOG.with_suffix(".prev.log"))
            _file = open(LOG, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        _file.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
    if show or warn:
        _screen(message, warn)
