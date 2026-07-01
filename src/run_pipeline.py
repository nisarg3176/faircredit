"""Resumable, time-budgeted experiment runner.

Each invocation runs as many outstanding jobs as fit in ``config.TIME_BUDGET``
seconds, appends results to JSONL (append + skip-if-already-done), and prints how
many jobs remain plus an ETA. Re-run until it prints ``ALL DONE``. This makes the
long ExponentiatedGradient sweep robust to per-call time limits and lets the whole
study resume after an interruption without recomputing finished work.

Jobs
----
* discrete : baseline, reweighing, threshold(EO/DP), ExpGrad reference points
* sweep    : ExponentiatedGradient over (constraint in {dp, eo}) x EPS_GRID

Artifacts (written to outputs/metrics/)
---------------------------------------
* methods.jsonl              one row per discrete method (predictions + per-group)
* sweep.jsonl                one row per (constraint, epsilon) sweep point
* test_truth.json            y_test, s_test, feature_names (shared ground truth)
* baseline_bootstrap_ci.json bootstrap CIs for the baseline DP/EO gaps
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np

import config as C
import data as D
import metrics as MT
import models as M

try:
    import logging_utils as L
except Exception:  # pragma: no cover - logging is optional
    L = None

warnings.filterwarnings("ignore")

METHODS_JL = C.METRIC_DIR / "methods.jsonl"
SWEEP_JL = C.METRIC_DIR / "sweep.jsonl"
TRUTH_JS = C.METRIC_DIR / "test_truth.json"
BOOT_JS = C.METRIC_DIR / "baseline_bootstrap_ci.json"


def _say(msg: str) -> None:
    (L.log if L else print)(msg)


def _append(path, obj) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(obj) + "\n")


def _done_keys(path, key) -> set:
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.add(json.loads(line)[key])
    return out


def _record(name, y_true, pred, score, sensitive) -> dict:
    row = MT.summary(name, y_true, pred, score, sensitive)
    per_group = MT.per_group(y_true, pred, sensitive).reset_index()
    row["pred"] = np.asarray(pred).astype(int).tolist()
    row["score"] = np.asarray(score).astype(float).tolist()
    row["per_group"] = per_group.to_dict(orient="list")
    return row


def main() -> bool:
    """Run outstanding jobs within the time budget. Returns True iff all done."""
    t0 = time.time()
    d = D.get_split()
    X_tr, y_tr, s_tr = d["X_train"], d["y_train"], d["s_train"]
    X_te, y_te, s_te = d["X_test"], d["y_test"], d["s_test"]

    if not os.path.exists(TRUTH_JS):
        with open(TRUTH_JS, "w") as fh:
            json.dump({"y_test": y_te.tolist(),
                       "s_test": s_te.astype(str).tolist(),
                       "feature_names": d["feature_names"]}, fh)

    done_methods = _done_keys(METHODS_JL, "method")
    done_sweep = _done_keys(SWEEP_JL, "key")

    # Cache the baseline fit so the threshold/baseline jobs reuse one model.
    base = None

    def get_base():
        nonlocal base
        if base is None:
            base = M.fit_baseline(X_tr, y_tr)
        return base

    discrete_jobs = ["Baseline XGBoost", "Reweighing",
                     "ThresholdOpt (EO)", "ThresholdOpt (DP)",
                     "ExpGrad (DP)", "ExpGrad (EO)"]
    sweep_jobs = [(c, e) for c in ("dp", "eo") for e in C.EPS_GRID]

    remaining_start = ([j for j in discrete_jobs if j not in done_methods]
                       + [f"{c}|{e}" for (c, e) in sweep_jobs
                          if f"{c}|{e}" not in done_sweep])
    total_outstanding = len(remaining_start)
    _say(f"Outstanding jobs: {total_outstanding} "
         f"(time budget {C.TIME_BUDGET}s this call)")

    completed = 0

    def report_eta() -> None:
        if L and completed:
            _say("  " + L.fmt_eta(completed, total_outstanding, time.time() - t0))

    # ----- discrete methods ------------------------------------------------- #
    for name in discrete_jobs:
        if name in done_methods:
            continue
        if time.time() - t0 > C.TIME_BUDGET:
            break
        ts = time.time()
        if name == "Baseline XGBoost":
            pred, score = M.predict_baseline(get_base(), X_te)
            dp_ci = MT.bootstrap_gap(y_te, pred, s_te, "dp")
            eo_ci = MT.bootstrap_gap(y_te, pred, s_te, "eo")
            with open(BOOT_JS, "w") as fh:
                json.dump({"dp_diff_mean_lo_hi": dp_ci,
                           "eo_diff_mean_lo_hi": eo_ci}, fh, indent=2)
        elif name == "Reweighing":
            rw = M.fit_reweighing(X_tr, y_tr, s_tr)
            pred, score = M.predict_baseline(rw, X_te)
        elif name == "ThresholdOpt (EO)":
            post = M.fit_threshold(get_base(), X_tr, y_tr, s_tr, "equalized_odds")
            pred = M.predict_threshold(post, X_te, s_te)
            _, score = M.predict_baseline(get_base(), X_te)
        elif name == "ThresholdOpt (DP)":
            post = M.fit_threshold(get_base(), X_tr, y_tr, s_tr, "demographic_parity")
            pred = M.predict_threshold(post, X_te, s_te)
            _, score = M.predict_baseline(get_base(), X_te)
        elif name == "ExpGrad (DP)":
            mit = M.fit_expgrad(X_tr, y_tr, s_tr, "dp")
            pred, score = M.predict_expgrad(mit, X_te)
        elif name == "ExpGrad (EO)":
            mit = M.fit_expgrad(X_tr, y_tr, s_tr, "eo")
            pred, score = M.predict_expgrad(mit, X_te)
        _append(METHODS_JL, _record(name, y_te, pred, score, s_te))
        completed += 1
        _say(f"  done: {name}  ({time.time() - ts:.0f}s)")
        report_eta()

    # ----- ExponentiatedGradient sweep -------------------------------------- #
    for (c, e) in sweep_jobs:
        key = f"{c}|{e}"
        if key in done_sweep:
            continue
        if time.time() - t0 > C.TIME_BUDGET:
            break
        ts = time.time()
        mit = M.fit_expgrad(X_tr, y_tr, s_tr, c, eps=e)
        pred, score = M.predict_expgrad(mit, X_te)
        row = MT.summary(f"ExpGrad-{c}-eps{e}", y_te, pred, score, s_te)
        row.update(key=key, constraint=c, eps=e)
        _append(SWEEP_JL, row)
        completed += 1
        _say(f"  done: sweep {key}  acc={row['accuracy']:.3f} "
             f"dp={row['dp_diff']:.3f} eo={row['eo_diff']:.3f} "
             f"({time.time() - ts:.0f}s)")
        report_eta()

    # ----- status ----------------------------------------------------------- #
    done_methods = _done_keys(METHODS_JL, "method")
    done_sweep = _done_keys(SWEEP_JL, "key")
    left = ([j for j in discrete_jobs if j not in done_methods]
            + [f"{c}|{e}" for (c, e) in sweep_jobs if f"{c}|{e}" not in done_sweep])
    if left:
        _say(f"REMAINING: {len(left)} -> {left}")
        return False
    _say("ALL DONE")
    return True


if __name__ == "__main__":
    main()
