"""Download the UCI 'default of credit card clients' (Taiwan) dataset.

Saves to ``data/UCI_Credit_Card.csv``. Idempotent: if the file already exists and
has the expected row count it is left untouched, so re-running the pipeline never
re-downloads. The download URL and expected size live in ``config.py``.
"""
from __future__ import annotations

import hashlib
import urllib.error
import urllib.request

import config as C

try:
    import logging_utils as L
    _log = L.log
except Exception:  # logging is optional when run stand-alone
    _log = print


def _row_count(path) -> int:
    with open(path) as fh:
        return sum(1 for _ in fh) - 1  # minus header


def fetch(force: bool = False) -> None:
    """Ensure the dataset is present locally, downloading it only if needed."""
    if C.DATA_PATH.exists() and not force:
        try:
            n = _row_count(C.DATA_PATH)
        except Exception:
            n = -1
        if n == C.EXPECTED_ROWS:
            _log(f"Dataset already present ({n} rows): {C.DATA_PATH}")
            return
        _log("Existing dataset looks incomplete; re-downloading.")

    C.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading dataset -> {C.DATA_PATH}")
    try:
        urllib.request.urlretrieve(C.DATA_URL, C.DATA_PATH)
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(
            f"Could not download the dataset from {C.DATA_URL}. "
            f"Check your internet connection or place the CSV manually at "
            f"{C.DATA_PATH}. Original error: {exc}"
        ) from exc

    n = _row_count(C.DATA_PATH)
    md5 = hashlib.md5(C.DATA_PATH.read_bytes()).hexdigest()
    _log(f"Downloaded {n} rows  (md5={md5})")
    if n != C.EXPECTED_ROWS:
        raise RuntimeError(
            f"Unexpected row count {n} (expected {C.EXPECTED_ROWS}); download may be corrupt."
        )


def main() -> None:
    fetch()


if __name__ == "__main__":
    main()
