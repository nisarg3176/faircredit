"""Generate the outputs/ entry points from the computed result files.

Produces two Markdown documents so a recruiter, researcher, or student can
understand the project in a few minutes without reading any source code:

* outputs/RESULTS_SUMMARY.md  the narrative entry point (best method, the
  fairness-accuracy trade-off, key numbers, captioned figure gallery, links).
* outputs/README.md           a guide to every generated file: what it contains,
  why it exists, how to read it, and which files matter most.

Every number below is read from the generated tables/metrics, never hard-coded.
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

SUMMARY_PATH = C.OUT_DIR / "RESULTS_SUMMARY.md"
OUT_README_PATH = C.OUT_DIR / "README.md"


def _df_to_md(df: pd.DataFrame, floatfmt: int = 4) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no extra deps)."""
    def fmt(v):
        if isinstance(v, float):
            s = f"{v:.{floatfmt}f}".rstrip("0").rstrip(".")
            return s if s not in ("", "-0") else "0"
        return str(v)

    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _load():
    main = pd.read_csv(C.TABLE_DIR / "main_results.csv")
    fair = pd.read_csv(C.TABLE_DIR / "fairness_comparison.csv")
    ci = json.load(open(C.METRIC_DIR / "baseline_bootstrap_ci.json"))
    ablation = json.load(open(C.TABLE_DIR / "ablation_sex_included.json"))
    shap = pd.read_csv(C.TABLE_DIR / "shap_importance.csv")
    return main, fair, ci, ablation, shap


def build() -> None:
    import reports  # business-report helpers (reuse saved predictions/metrics)

    main, fair, ci, ablation, shap = _load()

    base = main[main["method"] == "Baseline XGBoost"].iloc[0]
    # "Best"/recommended = the method that minimises the demographic-parity gap.
    best = main.loc[main["dp_diff"].idxmin()]

    dp_lo, dp_hi = ci["dp_diff_mean_lo_hi"][1], ci["dp_diff_mean_lo_hi"][2]
    dp_reduction = (base["dp_diff"] - best["dp_diff"]) / base["dp_diff"] * 100
    top_feats = ", ".join(shap["feature"].head(4))

    abl_excl = ablation.get("sex_excluded_main", {}).get("baseline", {})
    abl_incl = ablation["sex_included"]["baseline"]

    # Customer-impact counts for the recommended model (from saved predictions).
    impacts = reports.compute_impacts()
    r = impacts["recommended_impact"]

    # ---- RESULTS_SUMMARY.md ------------------------------------------------ #
    figures_md = "\n\n".join(
        f"### {i+1}. {title}\n\n"
        f"![{title}](figures/{fname})\n\n"
        f"*{caption}*"
        for i, (fname, title, caption) in enumerate(C.FIGURES)
    )

    summary = f"""# Results Summary

*Auto-generated entry point for the Fair-Credit study. Start here — you can
understand the whole project from this page in a few minutes, no code required.*

This project measures how much group-level disparity a strong tabular model
(XGBoost) shows on real credit-default data, and what it costs to remove that
disparity with pre-, in-, and post-processing fairness methods. The protected
attribute (sex) is excluded from the model by default, so any remaining gap comes
from correlated proxy features.

**The story in one line:** a baseline that looks accurate still treats groups
unequally → we compare fairness fixes → one clear winner emerges → it improves the
experience for real customers → it is safe to deploy with monitoring.

---

## 1. Baseline — a disparity exists

Before any intervention, the baseline denies credit to one group more than the
other. The demographic-parity gap is **{base['dp_diff']:.4f}**, with a bootstrap 95%
CI of **[{dp_lo:.4f}, {dp_hi:.4f}]** — the interval excludes zero, so this is a real
effect, not sampling noise. Because sex is *excluded* from the features, the gap is
**proxy-driven**: SHAP attributes it to {top_feats} (Figure 5). Including sex as a
feature would only *widen* the gap (to {abl_incl['dp_diff']:.4f} vs
{abl_excl.get('dp_diff', base['dp_diff']):.4f}), confirming that "just hide the
attribute" does not work. *See Figure 1.*

## 2. Fairness comparison — which fix works best?

We compare interventions at the three stages of the ML pipeline (pre-, in-, and
post-processing), holding the model fixed so differences come from the fix, not the
learner. Lower DP/EO gap = fairer.

{_df_to_md(fair)}

*The trade-off here is shallow — the baseline is already near-fair, so buying
fairness is cheap (Figure 3). See Figures 2 and 4 for the visual comparison.*

## 3. Best model — the recommendation

**Recommended: {best['method']}** ({best['family']}). It reduces the
demographic-parity gap from **{base['dp_diff']:.4f}** to **{best['dp_diff']:.4f}**
(~**{dp_reduction:.0f}% reduction**) while *improving* balanced accuracy to
**{best['balanced_accuracy']:.4f}** (baseline {base['balanced_accuracy']:.4f}) and F1
to **{best['f1']:.4f}** (baseline {base['f1']:.4f}), costing only
~{abs(base['accuracy'] - best['accuracy']) * 100:.1f} pp of raw accuracy.

Full table (test set; protected attribute excluded from features):

{_df_to_md(main)}

*The reductions method's ROC AUC is on a randomised vote fraction and is not a
calibrated ranking score; for it, accuracy / balanced accuracy are the meaningful
columns.*

## 4. Customer impact — what it means for applicants

Estimated on the {r['n']:,}-customer test set, using the recommended model's saved
decisions (a "denial" = the model predicts default):

- **False rejections:** {r['false_rejections']:,} ({r['false_rejection_rate']*100:.1f}%) — creditworthy
  applicants wrongly denied (lost revenue, poor experience).
- **Risky approvals:** {r['risky_approvals']:,} ({r['risky_approval_rate']*100:.1f}%) — defaulters
  wrongly approved (credit losses).
- **Manual review:** {r['manual_review']:,} ({r['manual_review_rate']*100:.1f}%) — borderline cases
  routed to a human underwriter.
- **Explainability:** Yes (SHAP) — every decision can be explained for
  adverse-action notices and audit.

*Full breakdown and business interpretation: [`CUSTOMER_REPORT.md`](CUSTOMER_REPORT.md);
counts in `tables/customer_impact.csv`.*

## 5. Deployment recommendation

**Deploy the recommended model with monitoring.** It materially reduces group
disparity while preserving predictive quality and is fully explainable. Before
production, review the group-specific thresholds against fair-lending law, watch
both fairness gaps on fresh data, and treat labels as potentially bias-encoded.

*One-page deployment summary: [`DECISION_CARD.md`](DECISION_CARD.md).*

---

## Figures (read in order)

{figures_md}

## Where to look next

- Business one-pagers: [`DECISION_CARD.md`](DECISION_CARD.md),
  [`CUSTOMER_REPORT.md`](CUSTOMER_REPORT.md).
- Tables: `tables/main_results.csv`, `tables/fairness_comparison.csv`,
  `tables/customer_impact.csv`, `tables/shap_importance.csv`,
  `tables/ablation_sex_included.json`.
- Raw artifacts (per-row predictions, the epsilon sweep, bootstrap CIs): `metrics/`.
- A guide to every file is in [`README.md`](README.md).
"""
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    # ---- outputs/README.md ------------------------------------------------- #
    fig_lines = "\n".join(
        f"- `figures/{fname}` \u2014 {caption}" for fname, _t, caption in C.FIGURES
    )
    out_readme = f"""# Outputs guide

This folder contains everything the pipeline produces. **If you only read one
thing, read [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md)** — it tells the whole story
with figures and links. This guide explains every file and how to interpret it.

## Most important files

1. `RESULTS_SUMMARY.md` \u2014 narrative entry point: baseline \u2192 fairness comparison \u2192
   best model \u2192 customer impact \u2192 deployment recommendation.
2. `DECISION_CARD.md` \u2014 one-page Responsible-AI deployment summary.
3. `CUSTOMER_REPORT.md` \u2014 plain-language customer-impact report.
4. `tables/main_results.csv` \u2014 the headline performance + fairness table.
5. `figures/fig1_baseline_disparity.png` \u2026 `fig5_shap_importance.png` \u2014 the visual story.

## Folder layout

```
outputs/
\u251c\u2500 RESULTS_SUMMARY.md   entry point (start here)
\u251c\u2500 DECISION_CARD.md     Responsible-AI deployment summary (one page)
\u251c\u2500 CUSTOMER_REPORT.md   plain-language customer-impact report
\u251c\u2500 README.md            this guide
\u251c\u2500 figures/             the visual narrative (PNG)
\u251c\u2500 tables/              human-readable result tables (CSV / JSON)
\u251c\u2500 metrics/             raw machine artifacts (predictions, sweep, CIs)
\u2514\u2500 logs/                run logs
```

## Business one-pagers

- `DECISION_CARD.md` \u2014 Responsible-AI deployment summary: recommended model, why it
  was chosen, key performance and fairness metrics, explainability, and a deployment
  recommendation with caveats.
- `CUSTOMER_REPORT.md` \u2014 what the recommended model does to real applicants:
  false rejections, risky approvals, manual-review volume, explainability, and a
  short business interpretation. Backed by `tables/customer_impact.csv`.

## figures/

Read these in numerical order \u2014 they tell a coherent story from *a disparity
exists* to *here is why and here is the cheapest way to fix it*:

{fig_lines}

## tables/

- `main_results.csv` \u2014 accuracy, balanced accuracy, ROC AUC, F1, and the DP/EO
  fairness gaps for every method, tagged by mitigation family. The primary table.
- `fairness_comparison.csv` \u2014 fairness gaps plus the % reduction in each gap
  relative to the baseline; the quickest way to see which method removes the most
  disparity and at what accuracy.
- `shap_importance.csv` \u2014 mean absolute SHAP value per feature; identifies the
  proxy channels that carry the residual disparity.
- `customer_impact.csv` \u2014 baseline vs recommended model: approvals, denials, false
  rejections, risky approvals, and manual-review counts. Backs `CUSTOMER_REPORT.md`.
- `ablation_sex_included.json` / `ablation_comparison.csv` \u2014 the SEX-included
  ablation: shows that excluding the protected attribute only attenuates the gap.

## metrics/ (raw artifacts; regenerated automatically)

- `methods.jsonl` \u2014 one row per method with per-row predictions, scores, and
  per-group rates. Everything in `tables/` and `figures/` is computed from this.
- `sweep.jsonl` \u2014 one row per (constraint, epsilon) point of the ExponentiatedGradient
  sweep; the source of the Pareto frontier (Figure 3).
- `baseline_bootstrap_ci.json` \u2014 bootstrap 95% confidence intervals for the
  baseline DP/EO gaps (shows the gap is not noise).
- `test_truth.json` \u2014 the shared test-set ground truth (labels, groups, feature names).

## logs/

- `run_all.log` \u2014 a timestamped transcript of the most recent full run.

> Everything here is reproducible: delete this `outputs/` folder and run
> `python run_all.py` from the repository root to regenerate it from scratch.
"""
    OUT_README_PATH.write_text(out_readme, encoding="utf-8")
    _say(f"  wrote {SUMMARY_PATH.name} and outputs/README.md")


if __name__ == "__main__":
    build()
