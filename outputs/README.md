# Outputs guide

This folder contains everything the pipeline produces. **If you only read one
thing, read [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md)** — it tells the whole story
with figures and links. This guide explains every file and how to interpret it.

## Most important files

1. `RESULTS_SUMMARY.md` — narrative entry point: baseline → fairness comparison →
   best model → customer impact → deployment recommendation.
2. `DECISION_CARD.md` — one-page Responsible-AI deployment summary.
3. `CUSTOMER_REPORT.md` — plain-language customer-impact report.
4. `tables/main_results.csv` — the headline performance + fairness table.
5. `figures/fig1_baseline_disparity.png` … `fig5_shap_importance.png` — the visual story.

## Folder layout

```
outputs/
├─ RESULTS_SUMMARY.md   entry point (start here)
├─ DECISION_CARD.md     Responsible-AI deployment summary (one page)
├─ CUSTOMER_REPORT.md   plain-language customer-impact report
├─ README.md            this guide
├─ figures/             the visual narrative (PNG)
├─ tables/              human-readable result tables (CSV / JSON)
├─ metrics/             raw machine artifacts (predictions, sweep, CIs)
└─ logs/                run logs
```

## Business one-pagers

- `DECISION_CARD.md` — Responsible-AI deployment summary: recommended model, why it
  was chosen, key performance and fairness metrics, explainability, and a deployment
  recommendation with caveats.
- `CUSTOMER_REPORT.md` — what the recommended model does to real applicants:
  false rejections, risky approvals, manual-review volume, explainability, and a
  short business interpretation. Backed by `tables/customer_impact.csv`.

## figures/

Read these in numerical order — they tell a coherent story from *a disparity
exists* to *here is why and here is the cheapest way to fix it*:

- `figures/fig1_baseline_disparity.png` — Group-conditional decision rates of the unmitigated model. Establishes that a disparity exists before any fairness intervention is applied.
- `figures/fig2_method_tradeoff.png` — Balanced accuracy versus the demographic-parity and equalized-odds gaps for every method. Points toward the upper-right (high accuracy, small gap) are best.
- `figures/fig3_pareto_frontier.png` — Accuracy-fairness Pareto frontier from the epsilon sweep. Its shallow slope shows how little accuracy must be traded for a given reduction in disparity.
- `figures/fig4_gap_reduction.png` — Demographic-parity and equalized-odds gaps per method against the baseline, showing which intervention removes the most disparity.
- `figures/fig5_shap_importance.png` — Global SHAP feature importance for the baseline. Identifies the proxy features (age, repayment history) that carry the disparity even when sex is excluded.

## tables/

- `main_results.csv` — accuracy, balanced accuracy, ROC AUC, F1, and the DP/EO
  fairness gaps for every method, tagged by mitigation family. The primary table.
- `fairness_comparison.csv` — fairness gaps plus the % reduction in each gap
  relative to the baseline; the quickest way to see which method removes the most
  disparity and at what accuracy.
- `shap_importance.csv` — mean absolute SHAP value per feature; identifies the
  proxy channels that carry the residual disparity.
- `customer_impact.csv` — baseline vs recommended model: approvals, denials, false
  rejections, risky approvals, and manual-review counts. Backs `CUSTOMER_REPORT.md`.
- `ablation_sex_included.json` / `ablation_comparison.csv` — the SEX-included
  ablation: shows that excluding the protected attribute only attenuates the gap.

## metrics/ (raw artifacts; regenerated automatically)

- `methods.jsonl` — one row per method with per-row predictions, scores, and
  per-group rates. Everything in `tables/` and `figures/` is computed from this.
- `sweep.jsonl` — one row per (constraint, epsilon) point of the ExponentiatedGradient
  sweep; the source of the Pareto frontier (Figure 3).
- `baseline_bootstrap_ci.json` — bootstrap 95% confidence intervals for the
  baseline DP/EO gaps (shows the gap is not noise).
- `test_truth.json` — the shared test-set ground truth (labels, groups, feature names).

## logs/

- `run_all.log` — a timestamped transcript of the most recent full run.

> Everything here is reproducible: delete this `outputs/` folder and run
> `python run_all.py` from the repository root to regenerate it from scratch.
