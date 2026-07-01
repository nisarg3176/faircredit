"""Performance and group-fairness metrics.

Fairness definitions
--------------------
* Demographic Parity (DP) gap  : | P(Yhat=1 | A=a) - P(Yhat=1 | A=b) |
* Equalized Odds (EO) gap       : max( |TPR_a - TPR_b| , |FPR_a - FPR_b| )

Here Yhat=1 means "predicted default" -> a *denial* decision, so a DP gap is the
gap in denial rates across groups (equivalently, the gap in approval rates).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score,
    recall_score,
)
from fairlearn.metrics import (
    MetricFrame, selection_rate, true_positive_rate, false_positive_rate,
    demographic_parity_difference, equalized_odds_difference,
)

import config as C


def performance(y_true, y_pred, y_score) -> dict[str, float]:
    return dict(
        accuracy=accuracy_score(y_true, y_pred),
        balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_score),
        f1=f1_score(y_true, y_pred),
        recall=recall_score(y_true, y_pred),
    )


def fairness(y_true, y_pred, sensitive) -> dict[str, float]:
    dp = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
    eo = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
    return dict(dp_diff=float(dp), eo_diff=float(eo))


def per_group(y_true, y_pred, sensitive) -> pd.DataFrame:
    mf = MetricFrame(
        metrics=dict(
            selection_rate=selection_rate,
            tpr=true_positive_rate,
            fpr=false_positive_rate,
            accuracy=accuracy_score,
        ),
        y_true=y_true, y_pred=y_pred, sensitive_features=sensitive,
    )
    return mf.by_group


def summary(name: str, y_true, y_pred, y_score, sensitive) -> dict:
    row = {"method": name}
    row.update(performance(y_true, y_pred, y_score))
    row.update(fairness(y_true, y_pred, sensitive))
    return row


def bootstrap_gap(y_true, y_pred, sensitive, metric: str = "dp", n: int = C.N_BOOTSTRAP,
                  seed: int = C.RANDOM_STATE) -> tuple[float, float, float]:
    """Percentile bootstrap CI for a fairness gap, to show it is not sampling noise."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    sensitive = np.asarray(sensitive)
    n_obs = len(y_true); vals = []
    fn = demographic_parity_difference if metric == "dp" else equalized_odds_difference
    for _ in range(n):
        b = rng.integers(0, n_obs, n_obs)
        try:
            vals.append(fn(y_true[b], y_pred[b], sensitive_features=sensitive[b]))
        except Exception:
            continue
    vals = np.array(vals)
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
