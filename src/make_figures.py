"""Generate all figures (and the SHAP importance table) from saved artifacts.

Figures are produced in a deliberate narrative order so a newcomer can read the
story top-to-bottom: baseline disparity -> trade-off -> cost-of-fairness frontier
-> gap reduction -> SHAP proxy diagnosis. Styling (colours, fonts, resolution) is
driven entirely by ``config.py`` so every figure looks consistent.

Inputs : outputs/metrics/{methods.jsonl, sweep.jsonl, test_truth.json, baseline_bootstrap_ci.json}
Outputs: outputs/figures/fig1..fig5.png  and  outputs/tables/shap_importance.csv
"""
from __future__ import annotations

import json
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402

try:
    import logging_utils as L
    _say = L.log
except Exception:  # pragma: no cover
    _say = print

warnings.filterwarnings("ignore")

# Consistent house style for every figure.
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": C.SAVEFIG_DPI,
    "font.size": C.FONT_SIZE,
    "axes.titlesize": C.FONT_SIZE + 2,
    "axes.labelsize": C.FONT_SIZE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.axisbelow": True,
    "legend.frameon": False,
})

INK = C.COLORS["ink"]
ACC = C.COLORS["accent"]
ALT = C.COLORS["alt"]
MUT = C.COLORS["muted"]
OK = C.COLORS["ok"]


def _load():
    methods = [json.loads(l) for l in open(C.METRIC_DIR / "methods.jsonl") if l.strip()]
    sweep = pd.DataFrame(
        [json.loads(l) for l in open(C.METRIC_DIR / "sweep.jsonl") if l.strip()]
    )
    by = {m["method"]: m for m in methods}
    return by, sweep


def fig_disparity(by) -> None:
    base = by["Baseline XGBoost"]
    pg = pd.DataFrame(base["per_group"]).set_index("SEX")
    groups = list(pg.index)
    mets = ["selection_rate", "tpr", "fpr"]
    labels = ["Denial rate\n(P[ŷ=default])", "True positive\nrate", "False positive\nrate"]
    x = np.arange(len(mets))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, g in enumerate(groups):
        vals = [pg.loc[g, m] for m in mets]
        ax.bar(x + (i - 0.5) * width, vals, width, label=g,
               color=[ACC, ALT][i], edgecolor="white")
        for xi, v in zip(x + (i - 0.5) * width, vals):
            ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, max(pg[mets].max()) * 1.28)
    ax.set_title("Baseline XGBoost: group-conditional decision rates (by SEX)",
                 fontweight="bold")
    ax.legend(title="Group")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig1_baseline_disparity.png")
    plt.close(fig)


def fig_tradeoff(by) -> None:
    order = [m for m in C.METHOD_ORDER if m in by]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, gap, gname in zip(axes, ["dp_diff", "eo_diff"],
                              ["Demographic-parity gap", "Equalized-odds gap"]):
        for name in order:
            m = by[name]
            is_base = name == "Baseline XGBoost"
            ax.scatter(m[gap], m["balanced_accuracy"],
                       s=200 if is_base else 110,
                       color=ACC if is_base else ALT,
                       marker="*" if is_base else "o",
                       edgecolor=INK, zorder=3)
            ax.annotate(name, (m[gap], m["balanced_accuracy"]),
                        textcoords="offset points", xytext=(7, 5), fontsize=10)
        ax.set_xlabel(f"{gname}  (\u2192 fairer)")
        ax.set_ylabel("Balanced accuracy")
        ax.set_title(gname, fontweight="bold")
        ax.invert_xaxis()
    fig.suptitle("Accuracy\u2013fairness trade-off across mitigation methods",
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig2_method_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def _pareto_front(xs, ys):
    """Non-dominated set: minimise gap (x), maximise accuracy (y)."""
    pts = sorted(zip(xs, ys), key=lambda t: (t[0], -t[1]))
    front, best = [], -np.inf
    for gx, gy in pts:
        if gy > best:
            front.append((gx, gy))
            best = gy
    return front


def fig_pareto(sweep, by) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), constrained_layout=True)
    for ax, cons, gap, title in zip(
            axes, ["dp", "eo"], ["dp_diff", "eo_diff"],
            ["Demographic parity", "Equalized odds"]):
        sub = sweep[sweep["constraint"] == cons]
        sc = ax.scatter(sub[gap], sub["accuracy"], c=sub["eps"], cmap="viridis",
                        s=90, edgecolor=INK, zorder=3, label="ExpGrad sweep")
        front = _pareto_front(sub[gap].values, sub["accuracy"].values)
        fx, fy = zip(*front)
        ax.plot(fx, fy, color=ACC, lw=2.2, zorder=2, label="Pareto frontier")
        b = by["Baseline XGBoost"]
        ax.scatter([b[gap]], [b["accuracy"]], marker="*", s=240, color=OK,
                   edgecolor=INK, zorder=4, label="Baseline")
        ax.set_xlabel(f"{title} gap  (\u2192 fairer)")
        ax.set_ylabel("Accuracy")
        ax.set_title(title, fontweight="bold")
        ax.invert_xaxis()
        ax.legend(fontsize=10)
    fig.colorbar(sc, ax=axes, label="constraint slack \u03b5", shrink=0.85, pad=0.02)
    fig.suptitle("Cost-of-fairness frontier (ExpGrad \u03b5-sweep)",
                 fontweight="bold", y=1.04)
    fig.savefig(C.FIG_DIR / "fig3_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)


def fig_gap_reduction(by) -> None:
    order = ["Baseline XGBoost", "Reweighing", "ExpGrad (DP)", "ExpGrad (EO)",
             "ThresholdOpt (EO)", "ThresholdOpt (DP)"]
    order = [m for m in order if m in by]
    dp = [by[m]["dp_diff"] for m in order]
    eo = [by[m]["eo_diff"] for m in order]
    x = np.arange(len(order))
    width = 0.4
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - width / 2, dp, width, label="DP gap", color=ACC, edgecolor="white")
    ax.bar(x + width / 2, eo, width, label="EO gap", color=ALT, edgecolor="white")
    ax.axhline(by["Baseline XGBoost"]["dp_diff"], color=ACC, ls="--", lw=1.2, alpha=.6)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=18, ha="right")
    ax.set_ylabel("Fairness gap (lower = fairer)")
    ax.set_title("Fairness gaps by method (dashed line = baseline DP gap)",
                 fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig4_gap_reduction.png")
    plt.close(fig)


def fig_shap() -> None:
    import shap
    d = D.get_split()
    base = M.fit_baseline(d["X_train"], d["y_train"])
    Xs = d["X_test"].sample(C.SHAP_SAMPLE, random_state=C.RANDOM_STATE)
    explainer = shap.TreeExplainer(base)
    shap_values = explainer.shap_values(Xs)

    plt.figure(figsize=(8, 6.5))
    shap.summary_plot(shap_values, Xs, plot_type="bar", max_display=14, show=False)
    plt.title("SHAP global feature importance (baseline XGBoost)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "fig5_shap_importance.png", bbox_inches="tight")
    plt.close()

    importance = (pd.DataFrame({"feature": Xs.columns,
                                "mean_abs_shap": np.abs(shap_values).mean(0)})
                  .sort_values("mean_abs_shap", ascending=False))
    importance.to_csv(C.TABLE_DIR / "shap_importance.csv", index=False)


def main() -> None:
    by, sweep = _load()
    fig_disparity(by); _say("  fig1 baseline disparity")
    fig_tradeoff(by); _say("  fig2 accuracy-fairness trade-off")
    fig_pareto(sweep, by); _say("  fig3 Pareto frontier")
    fig_gap_reduction(by); _say("  fig4 gap reduction")
    fig_shap(); _say("  fig5 SHAP importance (+ shap_importance.csv)")


if __name__ == "__main__":
    main()
