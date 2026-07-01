"""Small logging helpers for friendly, informative terminal output.

Provides timestamped step banners, a running stopwatch, and an estimated-time-
remaining (ETA) helper used by the resumable pipeline. Messages are echoed to a
log file under outputs/logs/ as well as to the console.
"""
from __future__ import annotations

import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Optional

import config as C

_LOG_FILE: Optional[Path] = None
_T0 = time.time()


def init_log_file(name: str = "run_all.log") -> Path:
    """Open (truncate) a log file in outputs/logs/ that mirrors console output."""
    global _LOG_FILE, _T0
    _LOG_FILE = C.LOG_DIR / name
    _T0 = time.time()
    _LOG_FILE.write_text("")  # start fresh each full run
    return _LOG_FILE


def _emit(line: str) -> None:
    print(line, flush=True)
    if _LOG_FILE is not None:
        with open(_LOG_FILE, "a") as fh:
            fh.write(line + "\n")


def _stamp() -> str:
    return f"[{timedelta(seconds=int(time.time() - _T0))}]"


def log(msg: str) -> None:
    """Log a normal progress line, e.g. ``Loading dataset...``."""
    _emit(f"{_stamp()} {msg}")


def step(title: str) -> None:
    """Log a bold-looking section banner for a major pipeline stage."""
    bar = "=" * 64
    _emit("")
    _emit(bar)
    _emit(f"{_stamp()} >>> {title}")
    _emit(bar)


def done(msg: str = "Done.") -> None:
    _emit(f"{_stamp()} {msg}")


def warn(msg: str) -> None:
    _emit(f"{_stamp()} [warning] {msg}")


def fmt_eta(done_count: int, total: int, elapsed: float) -> str:
    """Return a human-readable ETA string from work completed so far.

    Parameters
    ----------
    done_count : jobs finished in the current session
    total      : jobs still outstanding (including the ones just done)
    elapsed    : seconds spent on the ``done_count`` finished jobs
    """
    if done_count <= 0:
        return "estimating..."
    per_job = elapsed / done_count
    remaining = max(total - done_count, 0)
    return f"~{timedelta(seconds=int(per_job * remaining))} remaining"


class Stopwatch:
    """Context manager that logs how long a block took."""

    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        log(f"{self.label}...")
        return self

    def __exit__(self, *exc):
        done(f"{self.label} finished in {time.time() - self.t:.1f}s")
        return False
