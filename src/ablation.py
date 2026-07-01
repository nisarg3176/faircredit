"""Ablation: how much does *fairness-through-unawareness* actually buy?

The main study removes the protected attribute (SEX) from the features. This
ablation re-runs the baseline and the demographic-parity threshold optimiser with
SEX **included** as a feature, so we can quantify how much excluding it attenuates
the disparity (and confirm that post-processing closes the gap either way).

Runs automatically as part of ``run_all.py`` and writes:
    outputs/tables/ablation_sex_included.json   (structured result)
    outputs/tables/ablation_comparison.csv      (tidy side-by-side table)
"""
from __future__ import annotations

import json

import pandas as pd

import config as C
import data as D
import metrics as MT
import models as M

try:
    import logging_utils as L
    _say = L.log
except Exception:  # pragma: no cover
    _say = print

JSON_PATH = C.TABLE_DIR / "ablation_sex_included.json"
CSV_PATH = C.TABLE_DIR / "ablation_comparison.csv"

NOTE = (
    "Unawareness (SEX removed from features) is the main setting; this ablation "
    "shows that including SEX widens the gap, while post-processing closes it "
    "either way. Excluding the protected attribute only attenuates disparity, it "
    "does not remove it (proxies remain)."
)


def _evaluate(include_sensitive: bool) -> dict:
    """Fit baseline + DP threshold optimiser for one feature set; return metrics."""
    d = D.get_split(include_sensitive=include_sensitive)
    X_tr, y_tr, s_tr = d["X_train"], d["y_train"], d["s_train"]
    X_te, y_te, s_te = d["X_test"], d["y_test"], d["s_test"]

    base = M.fit_baseline(X_tr, y_tr)
    b_pred, b_score = M.predict_baseline(base, X_te)
    base_perf = MT.performance(y_te, b_pred, b_score)
    base_fair = MT.fairness(y_te, b_pred, s_te)

    post = M.fit_threshold(base, X_tr, y_tr, s_tr, "demographic_parity")
    t_pred = M.predict_threshold(post, X_te, s_te)
    thr_perf = MT.performance(y_te, t_pred, b_score)
    thr_fair = MT.fairness(y_te, t_pred, s_te)

    return {
        "baseline": {
            "accuracy": round(base_perf["accuracy"], 4),
            "roc_auc": round(base_perf["roc_auc"], 4),
            "dp_diff": round(base_fair["dp_diff"], 4),
            "eo_diff": round(base_fair["eo_diff"], 4),
        },
        "threshold_dp": {
            "accuracy": round(thr_perf["accuracy"], 4),
            "dp_diff": round(thr_fair["dp_diff"], 4),
            "eo_diff": round(thr_fair["eo_diff"], 4),
        },
    }


def run() -> dict:
    """Generate the ablation artifacts and return the structured result."""
    _say("Ablation: evaluating SEX-excluded (main) vs SEX-included feature sets...")
    sex_excluded = _evaluate(include_sensitive=False)
    sex_included = _evaluate(include_sensitive=True)

    result = {
        "sex_excluded_main": sex_excluded,
        "sex_included": sex_included,
        "note": NOTE,
    }
    with open(JSON_PATH, "w") as fh:
        json.dump(result, fh, indent=2)

    # Tidy CSV for quick human comparison.
    rows = []
    for setting, block in (("SEX excluded (main)", sex_excluded),
                           ("SEX included (ablation)", sex_included)):
        for stage, m in block.items():
            rows.append({
                "feature_set": setting,
                "stage": "baseline" if stage == "baseline" else "threshold-opt (DP)",
                "accuracy": m["accuracy"],
                "dp_gap": m["dp_diff"],
                "eo_gap": m["eo_diff"],
            })
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False)
    _say(f"  wrote {JSON_PATH.name} and {CSV_PATH.name}")
    return result


if __name__ == "__main__":
    run()
