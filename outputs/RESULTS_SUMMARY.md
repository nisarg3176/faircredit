# Results Summary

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
other. The demographic-parity gap is **0.0282**, with a bootstrap 95%
CI of **[0.0125, 0.0438]** — the interval excludes zero, so this is a real
effect, not sampling noise. Because sex is *excluded* from the features, the gap is
**proxy-driven**: SHAP attributes it to PAY_1, LIMIT_BAL, BILL_AMT1, PAY_AMT2 (Figure 5). Including sex as a
feature would only *widen* the gap (to 0.0321 vs
0.0282), confirming that "just hide the
attribute" does not work. *See Figure 1.*

## 2. Fairness comparison — which fix works best?

We compare interventions at the three stages of the ML pipeline (pre-, in-, and
post-processing), holding the model fixed so differences come from the fix, not the
learner. Lower DP/EO gap = fairer.

| method | family | dp_gap | eo_gap | dp_gap_reduction_% | eo_gap_reduction_% | balanced_accuracy | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline XGBoost | — | 0.0282 | 0.0343 | 0 | 0 | 0.6607 | 0.8217 |
| Reweighing | pre-processing | 0.0243 | 0.0218 | 13.9 | 36.5 | 0.6581 | 0.8207 |
| ExpGrad (DP) | in-processing | 0.0229 | 0.0159 | 18.8 | 53.8 | 0.6578 | 0.8223 |
| ExpGrad (EO) | in-processing | 0.0241 | 0.0186 | 14.4 | 45.6 | 0.658 | 0.8219 |
| ThresholdOpt (EO) | post-processing | 0.0148 | 0.0338 | 47.5 | 1.6 | 0.6763 | 0.8171 |
| ThresholdOpt (DP) | post-processing | 0 | 0.0163 | 99.8 | 52.4 | 0.676 | 0.8187 |

*The trade-off here is shallow — the baseline is already near-fair, so buying
fairness is cheap (Figure 3). See Figures 2 and 4 for the visual comparison.*

## 3. Best model — the recommendation

**Recommended: ThresholdOpt (DP)** (post-processing). It reduces the
demographic-parity gap from **0.0282** to **0.0000**
(~**100% reduction**) while *improving* balanced accuracy to
**0.6760** (baseline 0.6607) and F1
to **0.5062** (baseline 0.4800), costing only
~0.3 pp of raw accuracy.

Full table (test set; protected attribute excluded from features):

| method | family | accuracy | balanced_accuracy | roc_auc | f1 | dp_diff | eo_diff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline XGBoost | — | 0.8217 | 0.6607 | 0.7856 | 0.48 | 0.0282 | 0.0343 |
| Reweighing | pre-processing | 0.8207 | 0.6581 | 0.7854 | 0.4748 | 0.0243 | 0.0218 |
| ExpGrad (DP) | in-processing | 0.8223 | 0.6578 | 0.6642 | 0.4746 | 0.0229 | 0.0159 |
| ExpGrad (EO) | in-processing | 0.8219 | 0.658 | 0.667 | 0.4748 | 0.0241 | 0.0186 |
| ThresholdOpt (EO) | post-processing | 0.8171 | 0.6763 | 0.7856 | 0.5061 | 0.0148 | 0.0338 |
| ThresholdOpt (DP) | post-processing | 0.8187 | 0.676 | 0.7856 | 0.5062 | 0 | 0.0163 |

*The reductions method's ROC AUC is on a randomised vote fraction and is not a
calibrated ranking score; for it, accuracy / balanced accuracy are the meaningful
columns.*

## 4. Customer impact — what it means for applicants

Estimated on the 7,500-customer test set, using the recommended model's saved
decisions (a "denial" = the model predicts default):

- **False rejections:** 398 (5.3%) — creditworthy
  applicants wrongly denied (lost revenue, poor experience).
- **Risky approvals:** 962 (12.8%) — defaulters
  wrongly approved (credit losses).
- **Manual review:** 484 (6.5%) — borderline cases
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

### 1. Baseline disparity

![Baseline disparity](figures/fig1_baseline_disparity.png)

*Group-conditional decision rates of the unmitigated model. Establishes that a disparity exists before any fairness intervention is applied.*

### 2. Accuracy-fairness trade-off

![Accuracy-fairness trade-off](figures/fig2_method_tradeoff.png)

*Balanced accuracy versus the demographic-parity and equalized-odds gaps for every method. Points toward the upper-right (high accuracy, small gap) are best.*

### 3. Cost-of-fairness frontier

![Cost-of-fairness frontier](figures/fig3_pareto_frontier.png)

*Accuracy-fairness Pareto frontier from the epsilon sweep. Its shallow slope shows how little accuracy must be traded for a given reduction in disparity.*

### 4. Gap reduction by method

![Gap reduction by method](figures/fig4_gap_reduction.png)

*Demographic-parity and equalized-odds gaps per method against the baseline, showing which intervention removes the most disparity.*

### 5. SHAP proxy diagnosis

![SHAP proxy diagnosis](figures/fig5_shap_importance.png)

*Global SHAP feature importance for the baseline. Identifies the proxy features (age, repayment history) that carry the disparity even when sex is excluded.*

## Where to look next

- Business one-pagers: [`DECISION_CARD.md`](DECISION_CARD.md),
  [`CUSTOMER_REPORT.md`](CUSTOMER_REPORT.md).
- Tables: `tables/main_results.csv`, `tables/fairness_comparison.csv`,
  `tables/customer_impact.csv`, `tables/shap_importance.csv`,
  `tables/ablation_sex_included.json`.
- Raw artifacts (per-row predictions, the epsilon sweep, bootstrap CIs): `metrics/`.
- A guide to every file is in [`README.md`](README.md).
