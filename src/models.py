"""Models: a fixed-hyperparameter XGBoost baseline and four fairness mitigators.

Mitigators
----------
1. Reweighing (pre-processing)         -- Kamiran & Calders (2012)
2. ExponentiatedGradient + DemographicParity (in-processing) -- Agarwal et al. (2018)
3. ExponentiatedGradient + EqualizedOdds   (in-processing)   -- Agarwal et al. (2018)
4. ThresholdOptimizer (post-processing)     -- Hardt et al. (2016)

All methods wrap the *same* XGBoost base learner so that differences in the
accuracy-fairness trade-off are attributable to the intervention, not the model.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from fairlearn.reductions import (
    ExponentiatedGradient, DemographicParity, EqualizedOdds,
)
from fairlearn.postprocessing import ThresholdOptimizer

import config as C


class XGBFloat64(XGBClassifier):
    """XGBoost whose predict_proba returns float64.

    fairlearn's ThresholdOptimizer assigns float64 interpolated scores into the
    Series built from the base estimator's probabilities; XGBoost natively returns
    float32, which trips a LossySetitemError under recent pandas. Casting here keeps
    the whole pipeline on float64 and avoids that interaction.
    """

    def predict_proba(self, X, *args, **kwargs):
        return np.asarray(super().predict_proba(X, *args, **kwargs), dtype=np.float64)


def make_base():
    return XGBFloat64(**C.XGB_PARAMS)


# ----------------------------------------------------------------------------- #
# 0. Baseline
# ----------------------------------------------------------------------------- #
def fit_baseline(X_train, y_train):
    clf = make_base()
    clf.fit(X_train, y_train)
    return clf


def predict_baseline(clf, X):
    """Return ``(pred, score)`` where ``pred = 1`` (predicted default) iff the
    probability of default is at least ``config.DECISION_THRESHOLD``."""
    score = clf.predict_proba(X)[:, 1]
    pred = (score >= C.DECISION_THRESHOLD).astype(int)
    return pred, score


# ----------------------------------------------------------------------------- #
# 1. Reweighing (Kamiran & Calders 2012)
# ----------------------------------------------------------------------------- #
def reweighing_weights(y, s):
    y = np.asarray(y); s = np.asarray(s)
    n = len(y); w = np.ones(n, dtype=float)
    for a in np.unique(s):
        for yy in np.unique(y):
            mask = (s == a) & (y == yy)
            n_ay = mask.sum()
            if n_ay == 0:
                continue
            expected = (s == a).sum() * (y == yy).sum() / n
            w[mask] = expected / n_ay
    return w


def fit_reweighing(X_train, y_train, s_train):
    w = reweighing_weights(y_train, s_train)
    clf = make_base()
    clf.fit(X_train, y_train, sample_weight=w)
    return clf


# ----------------------------------------------------------------------------- #
# 2 & 3. ExponentiatedGradient reductions
# ----------------------------------------------------------------------------- #
def fit_expgrad(X_train, y_train, s_train, constraint="dp",
                eps=C.EXPGRAD_REF_EPS, max_iter=C.EXPGRAD_MAX_ITER):
    cons = DemographicParity(difference_bound=eps) if constraint == "dp" \
        else EqualizedOdds(difference_bound=eps)
    mitigator = ExponentiatedGradient(
        estimator=make_base(), constraints=cons, max_iter=max_iter,
    )
    mitigator.fit(X_train, y_train, sensitive_features=s_train)
    return mitigator


def predict_expgrad(mitigator, X):
    pred = np.asarray(mitigator.predict(X)).astype(int)
    # Weighted ensemble vote fraction for label 1 -> a usable probability score.
    try:
        score = mitigator._pmf_predict(X)[:, 1]
    except Exception:
        score = pred.astype(float)
    return pred, score


# ----------------------------------------------------------------------------- #
# 4. ThresholdOptimizer post-processing (uses a prefit baseline)
# ----------------------------------------------------------------------------- #
def fit_threshold(base_clf, X_train, y_train, s_train, constraint="equalized_odds"):
    post = ThresholdOptimizer(
        estimator=base_clf,
        constraints=constraint,
        objective="accuracy_score",
        prefit=True,
        predict_method="predict_proba",
    )
    post.fit(X_train, y_train, sensitive_features=s_train)
    return post


def predict_threshold(post, X, s, seed=C.RANDOM_STATE):
    rng = np.random.RandomState(seed)
    pred = np.asarray(
        post.predict(X, sensitive_features=s, random_state=rng)
    ).astype(int)
    # ThresholdOptimizer is a randomized rule; reuse the base score for AUC ranking.
    return pred
