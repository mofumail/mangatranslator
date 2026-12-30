"""The log: every message in logs/mangatranslator.log (the last run's kept as .prev.log), the ones
worth seeing printed too."""

import threading
import time
from pathlib import Path
from typing import TextIO

LOG = Path(__file__).resolve().parent.parent.parent / "logs" / "mangatranslator.log"
_lock = threading.Lock()
_file: TextIO | None = None


def log_message(message: str, show: bool = False) -> None:
    global _file
    with _lock:
        if _file is None:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            if LOG.exists():
                LOG.replace(LOG.with_suffix(".prev.log"))
            _file = open(LOG, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        _file.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
        if show:
            print(message, flush=True)
