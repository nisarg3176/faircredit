"""Central configuration for the fair-credit pipeline.

Every tunable value lives here so the rest of the codebase contains no magic
numbers or hard-coded paths.  Importing this module also creates the output
directory tree, so any script can write results without extra boilerplate.

Output layout
-------------
outputs/
    figures/   PNG figures (the visual story: baseline -> diagnosis -> fix)
    tables/    human-readable CSV/JSON result tables
    metrics/   raw machine artifacts (per-row predictions, sweep, bootstrap CIs)
    logs/      run logs
    README.md, RESULTS_SUMMARY.md  (generated entry points)
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "UCI_Credit_Card.csv"

OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"      # .png figures
TABLE_DIR = OUT_DIR / "tables"     # .csv / .json result tables for humans
METRIC_DIR = OUT_DIR / "metrics"   # raw artifacts: predictions, sweep, CIs
LOG_DIR = OUT_DIR / "logs"         # run logs

for _d in (FIG_DIR, TABLE_DIR, METRIC_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
# UCI "default of credit card clients" (Taiwan); 30,000 cardholders, Yeh & Lien (2009).
DATA_URL = (
    "https://raw.githubusercontent.com/YuChenAmberLu/"
    "Data-Science--Credit-Card-Default/master/UCI_Credit_Card.csv"
)
EXPECTED_ROWS = 30_000

SENSITIVE_COL = "SEX"                       # 1 = male, 2 = female -> {"male","female"}
SENSITIVE_MAP = {1: "male", 2: "female"}
TARGET_COL = "default.payment.next.month"  # 1 = defaults next month (a "denial")
ID_COL = "ID"

# Reproducibility ----------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.25
DECISION_THRESHOLD = 0.5  # score >= threshold -> predicted default (denial)

# --------------------------------------------------------------------------- #
# Model: a single XGBoost configuration, held fixed across every condition so
# that trade-off differences are attributable to the *intervention*, not the
# model.
# --------------------------------------------------------------------------- #
XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=2,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)

# --------------------------------------------------------------------------- #
# Experiment knobs
# --------------------------------------------------------------------------- #
# Slack (epsilon) grid swept for the ExponentiatedGradient reductions method;
# this traces the accuracy-fairness Pareto frontier.
EPS_GRID = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
EXPGRAD_REF_EPS = 0.01   # epsilon used for the single reference ExpGrad points
EXPGRAD_MAX_ITER = 30
N_BOOTSTRAP = 1000       # bootstrap replicates for the baseline-gap CIs
SHAP_SAMPLE = 1500       # test rows sampled for the SHAP explanation
TIME_BUDGET = 220        # seconds of new experiment work per pipeline invocation

# Applicants whose risk score falls inside this band sit close to the decision
# boundary; the customer-impact report routes them to a human underwriter rather
# than to an automatic accept/deny. Purely a reporting lens over existing scores.
REVIEW_BAND = (0.40, 0.60)

# --------------------------------------------------------------------------- #
# Plot styling (single source of truth for a consistent look)
# --------------------------------------------------------------------------- #
SAVEFIG_DPI = 200
FONT_SIZE = 13
COLORS = dict(
    ink="#1b1b1f",     # near-black text / outlines
    accent="#c0392b",  # primary series / highlight (red)
    alt="#2c7fb8",     # secondary series (blue)
    muted="#8a8a8a",   # de-emphasised
    ok="#27ae60",      # baseline / positive reference (green)
)

# Canonical method order + family labels, reused by every table and figure.
METHOD_FAMILY = {
    "Baseline XGBoost": "—",
    "Reweighing": "pre-processing",
    "ExpGrad (DP)": "in-processing",
    "ExpGrad (EO)": "in-processing",
    "ThresholdOpt (EO)": "post-processing",
    "ThresholdOpt (DP)": "post-processing",
}
METHOD_ORDER = list(METHOD_FAMILY)

# Figure metadata: drives the narrative ordering and the auto-generated captions.
FIGURES = [
    ("fig1_baseline_disparity.png",
     "Baseline disparity",
     "Group-conditional decision rates of the unmitigated model. Establishes that "
     "a disparity exists before any fairness intervention is applied."),
    ("fig2_method_tradeoff.png",
     "Accuracy-fairness trade-off",
     "Balanced accuracy versus the demographic-parity and equalized-odds gaps for "
     "every method. Points toward the upper-right (high accuracy, small gap) are best."),
    ("fig3_pareto_frontier.png",
     "Cost-of-fairness frontier",
     "Accuracy-fairness Pareto frontier from the epsilon sweep. Its shallow slope "
     "shows how little accuracy must be traded for a given reduction in disparity."),
    ("fig4_gap_reduction.png",
     "Gap reduction by method",
     "Demographic-parity and equalized-odds gaps per method against the baseline, "
     "showing which intervention removes the most disparity."),
    ("fig5_shap_importance.png",
     "SHAP proxy diagnosis",
     "Global SHAP feature importance for the baseline. Identifies the proxy features "
     "(age, repayment history) that carry the disparity even when sex is excluded."),
]
