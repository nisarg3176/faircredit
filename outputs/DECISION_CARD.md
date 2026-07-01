# Responsible-AI Decision Card

*One-page deployment summary. Auto-generated from the computed results — every
number is read from `outputs/tables/` and `outputs/metrics/`.*

| Field | Value |
|---|---|
| **Recommended model** | **ThresholdOpt (DP)** (post-processing) |
| Base learner | XGBoost (fixed configuration, protected attribute excluded from features) |
| Decision meaning | score ≥ threshold → predicted default → **deny** |

## Why this model was selected

Across the pre-, in-, and post-processing methods benchmarked, **ThresholdOpt (DP)** gives the
largest reduction in group disparity at the lowest cost. It cuts the
demographic-parity gap by **100%** (0.0282 → 0.0000)
and the equalized-odds gap by **52%** (0.0343 → 0.0163),
while **improving** balanced accuracy (0.6607 →
0.6760) and F1 (0.4800 → 0.5062) and costing
only ~0.3 pp of raw accuracy. Because it is
post-processing, it leaves the trained model untouched and simply adjusts the
group decision thresholds — the cheapest, most transparent intervention here.

## Key performance metrics (ThresholdOpt (DP))

| Metric | Value | Baseline |
|---|---|---|
| Accuracy | 0.8187 | 0.8217 |
| Balanced accuracy | 0.6760 | 0.6607 |
| F1 | 0.5062 | 0.4800 |
| ROC AUC | 0.7856 | 0.7856 |

## Key fairness metrics (ThresholdOpt (DP))

| Metric | Value | Baseline | Reduction |
|---|---|---|---|
| Demographic-parity gap | 0.0000 | 0.0282 | 100% |
| Equalized-odds gap | 0.0163 | 0.0343 | 52% |

The baseline parity gap has a bootstrap 95% CI of [0.0125, 0.0438] (excludes
zero), so the disparity being corrected is a real effect, not sampling noise.

## Explainability

**Available — Yes.** Global SHAP (TreeExplainer) importances are produced for the
base model (`figures/fig5_shap_importance.png`, `tables/shap_importance.csv`). The
residual disparity is carried by proxy features: PAY_1, LIMIT_BAL, BILL_AMT1, PAY_AMT2, PAY_AMT1.

## Deployment recommendation

**Recommended for deployment with monitoring.** ThresholdOpt (DP) materially reduces group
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
