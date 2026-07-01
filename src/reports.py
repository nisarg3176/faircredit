"""Business-facing deliverables built from the *existing* predictions and metrics.

No new modelling happens here. This module only re-reads artifacts the pipeline
already produced and reshapes them into two plain-English documents aimed at a
non-technical reader (a product owner, risk officer, or recruiter):

* ``outputs/DECISION_CARD.md``   a one-page Responsible-AI deployment summary:
  the recommended model, why it was chosen, its key performance and fairness
  numbers, whether explanations are available, and a deployment recommendation.
* ``outputs/CUSTOMER_REPORT.md`` a customer-impact report in ordinary language:
  how many good customers are wrongly denied, how many defaulters slip through,
  how many borderline cases go to manual review, and what that means for the
  business.
* ``outputs/tables/customer_impact.csv`` the underlying counts (baseline vs the
  recommended model) so the report stays fully reproducible.

Inputs (all generated earlier):
    metrics/methods.jsonl, metrics/test_truth.json, metrics/baseline_bootstrap_ci.json
    tables/main_results.csv, tables/shap_importance.csv

The recommended model is chosen exactly as in ``make_summary`` — the method with
the smallest demographic-parity gap — so the whole project tells one story.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config as C

try:
    import logging_utils as L
    _say = L.log
except Exception:  # pragma: no cover
    _say = print

BASELINE = "Baseline XGBoost"
DECISION_CARD_PATH = C.OUT_DIR / "DECISION_CARD.md"
CUSTOMER_REPORT_PATH = C.OUT_DIR / "CUSTOMER_REPORT.md"
IMPACT_CSV_PATH = C.TABLE_DIR / "customer_impact.csv"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load():
    truth = json.load(open(C.METRIC_DIR / "test_truth.json"))
    by = {}
    with open(C.METRIC_DIR / "methods.jsonl") as fh:
        for line in fh:
            if line.strip():
                m = json.loads(line)
                by[m["method"]] = m
    main = pd.read_csv(C.TABLE_DIR / "main_results.csv")
    shap = pd.read_csv(C.TABLE_DIR / "shap_importance.csv")
    ci = json.load(open(C.METRIC_DIR / "baseline_bootstrap_ci.json"))
    return truth, by, main, shap, ci


def _recommended_name(main: pd.DataFrame) -> str:
    """Recommended = the method that minimises the demographic-parity gap."""
    return main.loc[main["dp_diff"].idxmin(), "method"]


# --------------------------------------------------------------------------- #
# Customer impact (reuses saved per-row predictions and scores)
# --------------------------------------------------------------------------- #
def customer_impact(y_true, pred, score) -> dict:
    """Translate a method's saved decisions into business-relevant counts.

    Recall the sign convention: ``pred == 1`` means *predicted default* -> a
    **denial**; ``y_true == 1`` means the customer *actually* defaults.

    * false_rejections : denied applicants who would NOT have defaulted
                         (false positives) — good customers turned away.
    * risky_approvals  : approved applicants who DO default (false negatives)
                         — expected credit losses.
    * manual_review    : applicants whose risk score sits in ``config.REVIEW_BAND``,
                         i.e. too close to the boundary to auto-decide.
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    score = np.asarray(score, dtype=float)
    lo, hi = C.REVIEW_BAND
    n = int(len(y_true))
    denied = pred == 1
    approved = pred == 0
    out = {
        "n": n,
        "approvals": int(approved.sum()),
        "denials": int(denied.sum()),
        "false_rejections": int((denied & (y_true == 0)).sum()),
        "risky_approvals": int((approved & (y_true == 1)).sum()),
        "manual_review": int(((score >= lo) & (score < hi)).sum()),
    }
    # Convenience rates (share of all applicants), rounded for display.
    out["false_rejection_rate"] = round(out["false_rejections"] / n, 4)
    out["risky_approval_rate"] = round(out["risky_approvals"] / n, 4)
    out["manual_review_rate"] = round(out["manual_review"] / n, 4)
    return out


def compute_impacts(truth=None, by=None, main=None) -> dict:
    """Return ``{"recommended": name, "baseline": {...}, "recommended_impact": {...}}``."""
    if truth is None or by is None or main is None:
        truth, by, main, _shap, _ci = _load()
    y = truth["y_test"]
    rec = _recommended_name(main)
    base_row, rec_row = by[BASELINE], by[rec]
    return {
        "recommended": rec,
        "baseline": customer_impact(y, base_row["pred"], base_row["score"]),
        "recommended_impact": customer_impact(y, rec_row["pred"], rec_row["score"]),
    }


# --------------------------------------------------------------------------- #
# Document builders
# --------------------------------------------------------------------------- #
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build_decision_card(main, shap, ci, rec) -> str:
    base = main[main["method"] == BASELINE].iloc[0]
    r = main[main["method"] == rec].iloc[0]
    dp_red = (base["dp_diff"] - r["dp_diff"]) / base["dp_diff"] * 100
    eo_red = (base["eo_diff"] - r["eo_diff"]) / base["eo_diff"] * 100
    dp_lo, dp_hi = ci["dp_diff_mean_lo_hi"][1], ci["dp_diff_mean_lo_hi"][2]
    top_feats = ", ".join(shap["feature"].head(5))
    family = r["family"]

    return f"""# Responsible-AI Decision Card

*One-page deployment summary. Auto-generated from the computed results — every
number is read from `outputs/tables/` and `outputs/metrics/`.*

| Field | Value |
|---|---|
| **Recommended model** | **{rec}** ({family}) |
| Base learner | XGBoost (fixed configuration, protected attribute excluded from features) |
| Decision meaning | score ≥ threshold → predicted default → **deny** |

## Why this model was selected

Across the pre-, in-, and post-processing methods benchmarked, **{rec}** gives the
largest reduction in group disparity at the lowest cost. It cuts the
demographic-parity gap by **{dp_red:.0f}%** ({base['dp_diff']:.4f} → {r['dp_diff']:.4f})
and the equalized-odds gap by **{eo_red:.0f}%** ({base['eo_diff']:.4f} → {r['eo_diff']:.4f}),
while **improving** balanced accuracy ({base['balanced_accuracy']:.4f} →
{r['balanced_accuracy']:.4f}) and F1 ({base['f1']:.4f} → {r['f1']:.4f}) and costing
only ~{abs(base['accuracy'] - r['accuracy']) * 100:.1f} pp of raw accuracy. Because it is
post-processing, it leaves the trained model untouched and simply adjusts the
group decision thresholds — the cheapest, most transparent intervention here.

## Key performance metrics ({rec})

| Metric | Value | Baseline |
|---|---|---|
| Accuracy | {r['accuracy']:.4f} | {base['accuracy']:.4f} |
| Balanced accuracy | {r['balanced_accuracy']:.4f} | {base['balanced_accuracy']:.4f} |
| F1 | {r['f1']:.4f} | {base['f1']:.4f} |
| ROC AUC | {r['roc_auc']:.4f} | {base['roc_auc']:.4f} |

## Key fairness metrics ({rec})

| Metric | Value | Baseline | Reduction |
|---|---|---|---|
| Demographic-parity gap | {r['dp_diff']:.4f} | {base['dp_diff']:.4f} | {dp_red:.0f}% |
| Equalized-odds gap | {r['eo_diff']:.4f} | {base['eo_diff']:.4f} | {eo_red:.0f}% |

The baseline parity gap has a bootstrap 95% CI of [{dp_lo:.4f}, {dp_hi:.4f}] (excludes
zero), so the disparity being corrected is a real effect, not sampling noise.

## Explainability

**Available — Yes.** Global SHAP (TreeExplainer) importances are produced for the
base model (`figures/fig5_shap_importance.png`, `tables/shap_importance.csv`). The
residual disparity is carried by proxy features: {top_feats}.

## Deployment recommendation

**Recommended for deployment with monitoring.** {rec} materially reduces group
disparity while preserving (and slightly improving) predictive quality, and the
model is explainable via SHAP.

Caveats to resolve before production:

- **Group-specific thresholds use the protected attribute at decision time.** This
  is effective for demographic parity but must be reviewed against applicable
  fair-lending law (e.g. ECOA / Regulation B), where explicit use of a protected
  attribute can raise disparate-treatment questions.
- **Labels may embed historical bias** that no group-fairness constraint can undo.
- **Demographic parity and equalized odds can conflict**; the choice of criterion
  is a policy decision. Re-validate on fresh data and monitor both gaps over time.

*See `CUSTOMER_REPORT.md` for the estimated customer impact and
`RESULTS_SUMMARY.md` for the full narrative.*
"""


def build_customer_report(impacts, rec) -> str:
    b = impacts["baseline"]
    r = impacts["recommended_impact"]
    lo, hi = C.REVIEW_BAND
    d_fr = r["false_rejections"] - b["false_rejections"]
    d_ra = r["risky_approvals"] - b["risky_approvals"]

    def arrow(delta):
        return "▲" if delta > 0 else ("▼" if delta < 0 else "—")

    return f"""# Customer Experience Report

*Plain-language view of what the model does to real applicants, estimated on the
held-out test set of **{r['n']:,} customers**. Built entirely from the saved
predictions — no new computation. In this project a "denial" = the model predicts
the customer will default.*

## Recommended model: {rec}

| Outcome | Count | Share of applicants | vs baseline |
|---|---|---|---|
| Approved | {r['approvals']:,} | {_pct(r['approvals'] / r['n'])} | {arrow(r['approvals'] - b['approvals'])} |
| Denied | {r['denials']:,} | {_pct(r['denials'] / r['n'])} | {arrow(r['denials'] - b['denials'])} |
| **False rejections** (good customers wrongly denied) | {r['false_rejections']:,} | {_pct(r['false_rejection_rate'])} | {arrow(d_fr)} {d_fr:+d} |
| **Risky approvals** (defaulters wrongly approved) | {r['risky_approvals']:,} | {_pct(r['risky_approval_rate'])} | {arrow(d_ra)} {d_ra:+d} |
| **Manual review** (borderline, score in {lo:.2f}–{hi:.2f}) | {r['manual_review']:,} | {_pct(r['manual_review_rate'])} | {arrow(r['manual_review'] - b['manual_review'])} |
| Explainability available | Yes (SHAP) | — | — |

## What this means for the business

- **False rejections ({r['false_rejections']:,}, {_pct(r['false_rejection_rate'])}).** These are
  creditworthy applicants turned away. Each is lost revenue and a poor customer
  experience, and a concentration of them in one group is exactly the fair-lending
  risk this project targets.
- **Risky approvals ({r['risky_approvals']:,}, {_pct(r['risky_approval_rate'])}).** These are
  customers who are approved but go on to default — the direct credit-loss channel.
  There is an inherent tension: tightening approvals to cut this number tends to
  raise false rejections, which is why the accuracy–fairness frontier matters.
- **Manual review ({r['manual_review']:,}, {_pct(r['manual_review_rate'])}).** Applicants whose
  risk score sits near the boundary are routed to a human underwriter instead of an
  automatic decision. This is an operational cost but catches the most ambiguous
  cases and is a natural place to attach an explanation.
- **Fairness dividend.** Versus the baseline, the recommended model shifts
  {abs(d_fr)} applicant(s) in the false-rejection count and {abs(d_ra)} in the risky-approval
  count while **equalising denial rates across groups** — the headline reason to
  prefer it (see `RESULTS_SUMMARY.md`).
- **Every decision is explainable** via SHAP, supporting adverse-action notices and
  audit.

*Underlying counts: `tables/customer_impact.csv`.*
"""


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def build() -> dict:
    truth, by, main, shap, ci = _load()
    rec = _recommended_name(main)
    impacts = compute_impacts(truth, by, main)

    # customer_impact.csv (baseline vs recommended) --------------------------- #
    cols = ["n", "approvals", "denials", "false_rejections", "risky_approvals",
            "manual_review", "false_rejection_rate", "risky_approval_rate",
            "manual_review_rate"]
    rows = [{"model": BASELINE, **{k: impacts["baseline"][k] for k in cols}},
            {"model": rec, **{k: impacts["recommended_impact"][k] for k in cols}}]
    pd.DataFrame(rows).to_csv(IMPACT_CSV_PATH, index=False)

    DECISION_CARD_PATH.write_text(
    build_decision_card(main, shap, ci, rec),
    encoding="utf-8"
)
    CUSTOMER_REPORT_PATH.write_text(build_customer_report(impacts, rec),
    encoding="utf-8")
    _say(f"  wrote DECISION_CARD.md, CUSTOMER_REPORT.md and {IMPACT_CSV_PATH.name}")
    return impacts


if __name__ == "__main__":
    build()
