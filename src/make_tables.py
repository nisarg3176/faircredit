"""Build the human-readable result tables from the raw experiment artifacts.

Reads outputs/metrics/methods.jsonl (one row per method, written by the pipeline)
and writes, into outputs/tables/:

* main_results.csv         performance + fairness for every method, with family
* fairness_comparison.csv  fairness gaps and % reduction vs the baseline

Everything here is *computed from saved predictions*, never hard-coded.
"""
from __future__ import annotations

import json

import pandas as pd

import config as C

try:
    import logging_utils as L
    _say = L.log
except Exception:  # pragma: no cover
    _say = print

METHODS_JL = C.METRIC_DIR / "methods.jsonl"
MAIN_CSV = C.TABLE_DIR / "main_results.csv"
FAIR_CSV = C.TABLE_DIR / "fairness_comparison.csv"

BASELINE = "Baseline XGBoost"


def _load_methods() -> dict[str, dict]:
    by = {}
    with open(METHODS_JL) as fh:
        for line in fh:
            line = line.strip()
            if line:
                m = json.loads(line)
                by[m["method"]] = m
    return by


def _ordered(by: dict) -> list[str]:
    """Canonical order from config, then any extras, keeping only present methods."""
    order = [m for m in C.METHOD_ORDER if m in by]
    order += [m for m in by if m not in order]
    return order


def build() -> pd.DataFrame:
    by = _load_methods()
    order = _ordered(by)

    # ---- main results table ----------------------------------------------- #
    cols = ["accuracy", "balanced_accuracy", "roc_auc", "f1", "dp_diff", "eo_diff"]
    main_rows = []
    for name in order:
        m = by[name]
        row = {"method": name, "family": C.METHOD_FAMILY.get(name, "—")}
        row.update({k: m[k] for k in cols})
        main_rows.append(row)
    main = pd.DataFrame(main_rows)
    main.to_csv(MAIN_CSV, index=False)

    # ---- fairness comparison table (gap reduction vs baseline) ------------- #
    base_dp = by[BASELINE]["dp_diff"]
    base_eo = by[BASELINE]["eo_diff"]

    def reduction(base: float, val: float) -> float:
        return round(100.0 * (base - val) / base, 1) if base else 0.0

    fair_rows = []
    for name in order:
        m = by[name]
        fair_rows.append({
            "method": name,
            "family": C.METHOD_FAMILY.get(name, "—"),
            "dp_gap": round(m["dp_diff"], 4),
            "eo_gap": round(m["eo_diff"], 4),
            "dp_gap_reduction_%": reduction(base_dp, m["dp_diff"]),
            "eo_gap_reduction_%": reduction(base_eo, m["eo_diff"]),
            "balanced_accuracy": round(m["balanced_accuracy"], 4),
            "accuracy": round(m["accuracy"], 4),
        })
    pd.DataFrame(fair_rows).to_csv(FAIR_CSV, index=False)

    _say(f"  wrote {MAIN_CSV.name} and {FAIR_CSV.name}")
    return main


if __name__ == "__main__":
    print(build().round(4).to_string(index=False))
