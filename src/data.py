"""Data loading, cleaning and train/test splitting for the UCI Taiwan credit dataset.

The same cleaning and stratified split are reused everywhere. By default the
protected attribute (``SEX``) is kept **out** of the model features
(fairness-through-unawareness); the ``include_sensitive`` flag re-adds it so the
ablation can measure how much that choice matters.

Reference
---------
Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the
predictive accuracy of probability of default of credit card clients.
Expert Systems with Applications, 36(2), 2473-2480.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C


def load_raw() -> pd.DataFrame:
    """Read the raw CSV, normalising the repayment-status column name across mirrors."""
    df = pd.read_csv(C.DATA_PATH)
    # Some mirrors name the first repayment column PAY_0, others PAY_1 -> normalise.
    if "PAY_0" in df.columns and "PAY_1" not in df.columns:
        df = df.rename(columns={"PAY_0": "PAY_1"})
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse undocumented categorical codes into the documented 'others' bucket.

    EDUCATION documented values are 1-4; the raw data also contains {0, 5, 6}.
    MARRIAGE documented values are 1-3; the raw data also contains {0}.
    These are folded into the 'others' category to avoid leaking tiny, noisy groups.
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def build_xy(df: pd.DataFrame, include_sensitive: bool = False):
    """Return ``(X, y, sensitive)`` ready for modelling.

    Parameters
    ----------
    include_sensitive : if ``False`` (default) the protected attribute is removed
        from ``X`` (the *unawareness* setting, so any residual gap is proxy-driven);
        if ``True`` it is one-hot encoded into ``X`` for the ablation.
    """
    df = clean(df)
    y = df[C.TARGET_COL].astype(int)
    sensitive = df[C.SENSITIVE_COL].map(C.SENSITIVE_MAP).astype("category")

    drop_cols = [C.ID_COL, C.TARGET_COL]
    if not include_sensitive:
        drop_cols.append(C.SENSITIVE_COL)
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # One-hot the small categorical fields; keep the rest numeric.
    cat_cols = ["EDUCATION", "MARRIAGE"]
    if include_sensitive and C.SENSITIVE_COL in X.columns:
        cat_cols.append(C.SENSITIVE_COL)
    X = pd.get_dummies(X, columns=cat_cols, drop_first=False)
    X = X.astype(float)
    return X, y, sensitive


def get_split(include_sensitive: bool = False) -> dict[str, Any]:
    """Stratified split jointly on (label, sensitive) so both stay balanced.

    Returns a dict of train/test frames plus ``s_train``/``s_test`` (the protected
    attribute, always available for evaluation) and ``feature_names``.
    """
    X, y, s = build_xy(load_raw(), include_sensitive=include_sensitive)
    strat = y.astype(str) + "_" + s.astype(str)
    idx = np.arange(len(X))
    tr, te = train_test_split(
        idx, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=strat
    )
    return dict(
        X_train=X.iloc[tr].reset_index(drop=True),
        X_test=X.iloc[te].reset_index(drop=True),
        y_train=y.iloc[tr].reset_index(drop=True),
        y_test=y.iloc[te].reset_index(drop=True),
        s_train=s.iloc[tr].reset_index(drop=True),
        s_test=s.iloc[te].reset_index(drop=True),
        feature_names=list(X.columns),
    )


if __name__ == "__main__":
    d = get_split()
    print("Features:", len(d["feature_names"]))
    print("Train:", d["X_train"].shape, "Test:", d["X_test"].shape)
    print("Train default rate:", round(d["y_train"].mean(), 4))
    print("Test default rate :", round(d["y_test"].mean(), 4))
    print("Groups (test):", d["s_test"].value_counts().to_dict())
