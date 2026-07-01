# Fair-Credit — the cost of fairness in credit scoring

**What does it cost to make a strong credit-default model fair, and which fairness
fix is the cheapest?** This project answers that on real lending data, end-to-end,
with one command and a self-explanatory set of outputs.

It is built to be read in a few minutes by someone who has *never* studied
fairness-aware machine learning, while still containing the technical depth
expected in a research or ML-engineering setting.

> **New here? Run `python run_all.py`, then open
> [`outputs/RESULTS_SUMMARY.md`](outputs/RESULTS_SUMMARY.md).** It is the guided
> tour: the best method, the trade-off, the key numbers, and every figure with a
> caption. You do not need to read any code first.

---

## Why this matters

When a model decides who gets a loan or a credit card, it can systematically
approve one group more than another. In many countries that is illegal: lenders in
the U.S. operate under the Equal Credit Opportunity Act and Regulation B, which
forbid discrimination on protected characteristics. So a credit model has to be
**both accurate and defensible** — good at predicting default *and* free of
unjustified group disparity.

A tempting fix is "just don't show the model the protected attribute" (here, sex).
This project shows why that is not enough: the model rebuilds the disparity from
**proxy** features (e.g. age, repayment history) that correlate with the protected
attribute. We then measure how well three families of fairness method remove that
disparity, and exactly what accuracy each one costs.

---

## Key findings (3-minute version)

1. **Hiding the protected attribute does not make the model fair.** Even with sex
   removed from the features, the baseline still denies credit to men at a higher
   rate than women — a demographic-parity gap of **0.024** (a bootstrap 95%
   confidence interval of **[0.008, 0.039]**, which excludes zero, so it is a real
   effect, not random noise). SHAP shows the gap is carried by proxy features.

2. **Post-processing is the cheapest, most effective fix.** Group-specific
   threshold optimisation cuts the parity gap from **0.024 -> 0.0007** (a ~97%
   reduction) while *improving* balanced accuracy (0.660 -> 0.676) and costing only
   ~0.4 percentage points of raw accuracy. Close to a free lunch.

3. **The fairness-accuracy trade-off is shallow here.** Because the model starts
   out nearly fair, buying extra fairness is cheap — roughly 1 pp of gap reduction
   for a fraction of a point of accuracy. You only learn this by *measuring* the
   frontier instead of assuming a steep trade-off.

The full numbers are auto-generated into
[`outputs/RESULTS_SUMMARY.md`](outputs/RESULTS_SUMMARY.md) and
`outputs/tables/main_results.csv`.

---

## Repository structure

```
faircredit/
├── run_all.py              # ONE command runs the whole study
├── run_all.sh              # same thing as a shell wrapper
├── requirements.txt
├── data/
│   └── UCI_Credit_Card.csv # 30,000 clients (Yeh & Lien, 2009)
├── src/
│   ├── config.py           # all paths, seeds, hyperparameters, styling (no magic numbers)
│   ├── logging_utils.py    # friendly timestamped logs + ETA
│   ├── fetch_data.py       # idempotent dataset download
│   ├── data.py             # cleaning, feature engineering, stratified split
│   ├── metrics.py          # accuracy + DP/EO fairness gaps + bootstrap CIs
│   ├── models.py           # baseline XGBoost + 4 fairness mitigators
│   ├── run_pipeline.py     # resumable, time-budgeted experiment runner
│   ├── ablation.py         # SEX-included ablation (runs automatically)
│   ├── make_tables.py      # result tables from saved predictions
│   ├── make_figures.py     # all figures + SHAP analysis
│   ├── reports.py          # Responsible-AI decision card + customer-impact report
│   └── make_summary.py     # outputs/README.md + RESULTS_SUMMARY.md
└── outputs/                # everything generated (start at RESULTS_SUMMARY.md)
    ├── figures/  tables/  metrics/  logs/
```

## Workflow

```mermaid
flowchart LR
    A[fetch_data<br/>download CSV] --> B[data<br/>clean + split]
    B --> C[run_pipeline<br/>baseline + fairness methods<br/>+ Pareto sweep<br/>resumable]
    B --> D[ablation<br/>SEX included]
    C --> E[make_tables<br/>result CSVs]
    C --> F[make_figures<br/>fig1-5 + SHAP]
    C --> R[reports<br/>decision card<br/>+ customer report]
    E --> G[make_summary<br/>RESULTS_SUMMARY.md]
    F --> G
    R --> G
    D --> G
    G --> H[(outputs/)]
```

---

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt        # add --break-system-packages if your environment needs it
```

## One-command execution

```bash
python run_all.py
```

This runs the entire study: download -> preprocess -> train baseline -> run all
fairness methods -> Pareto sweep -> SEX-included ablation -> SHAP -> figures ->
tables -> business reports -> results summary. Progress, timings, and an **ETA**
are printed and saved to `outputs/logs/run_all.log`.

The experiment stage is **resumable**: it works in time-budgeted chunks and skips
anything already finished, so you can stop and restart it, and **deleting the
`outputs/` folder and re-running regenerates everything from scratch**. The slow
part is the ExponentiatedGradient sweep (each fit refits the full XGBoost many
times); `run_all.py` loops the runner automatically until it reports `ALL DONE`.

(The shell wrapper `bash run_all.sh` does the same thing.)

---

## The data and the model

**Data.** UCI *default of credit card clients* (Taiwan): 30,000 cardholders
observed Apr-Sep 2005, with a binary target (does the client default next month?;
base rate ~22%). Undocumented `EDUCATION` and `MARRIAGE` codes are folded into the
documented "others" category; categorical fields are one-hot encoded (27 features).
The data is split 75/25, stratified jointly on (label, sex) so both stay balanced.

**Model.** A single XGBoost configuration is held **identical** across every
condition, so any difference in the accuracy-fairness trade-off comes from the
*fairness intervention*, not from changing the model. By default the protected
attribute (sex) is **excluded** from the features (the "unawareness" setting), so
any disparity that remains is proxy-driven — the realistic, interesting case.

**Two fairness criteria** (both: lower = fairer):

- **Demographic parity (DP) gap** — the difference in *denial rates* between
  groups. Intuition: "are the two groups approved at the same rate?"
- **Equalized odds (EO) gap** — the largest difference between groups in
  true-positive rate or false-positive rate. Intuition: "among people who truly
  would (or wouldn't) default, is the model equally accurate for both groups?"

---

## The fairness methods (high-level intuition)

We compare the three places you can intervene in an ML pipeline — **before**,
**during**, and **after** training — because each has different costs and
guarantees, and the point of the project is to see which wins *on this data*.

- **Reweighing — *pre-processing* (Kamiran & Calders, 2012).** Before training, give
  each example a weight so that group and outcome become statistically independent
  in the *training* data. Intuition: "rebalance the data so the model isn't taught
  the bias in the first place." Cheap and model-agnostic, but only a nudge.

- **ExponentiatedGradient (ExpGrad) — *in-processing* (Agarwal et al., 2018).**
  During training, repeatedly retrain the model while penalising fairness
  violations, producing a randomised ensemble that satisfies a chosen fairness
  constraint to within a slack epsilon. Intuition: "bake the fairness constraint
  into the optimisation." We sweep epsilon to trace the whole **Pareto frontier** of
  achievable (accuracy, fairness) points.

- **ThresholdOptimizer — *post-processing* (Hardt et al., 2016).** After training,
  pick a *different decision threshold per group* on the already-trained model's
  scores so the chosen fairness criterion holds. Intuition: "leave the model alone,
  just adjust where each group's cut-off sits." Simple and, here, the most
  effective.

**Why a Pareto frontier?** There is rarely a single "fairest" or "most accurate"
model — there is a *frontier* of best-possible trade-offs. A point is *on the
frontier* if you cannot make it fairer without losing accuracy (or vice versa).
Plotting the frontier (Figure 3) shows the real exchange rate between accuracy and
fairness instead of assuming one.

---

## Figures (read them in order — they tell one story)

1. **`fig1_baseline_disparity.png`** — group-conditional denial / TPR / FPR for the
   untouched model. *Establishes that a disparity exists* before any fix.
2. **`fig2_method_tradeoff.png`** — balanced accuracy vs the DP and EO gaps for every
   method. *Which method lands closest to high-accuracy-and-fair (upper-right).*
3. **`fig3_pareto_frontier.png`** — the accuracy-fairness frontier from the
   epsilon-sweep. *Shows how cheap fairness is here (shallow slope).*
4. **`fig4_gap_reduction.png`** — DP and EO gaps per method against the baseline.
   *Which intervention removes the most disparity.*
5. **`fig5_shap_importance.png`** — global SHAP feature importance. *Diagnoses the
   proxy features that carry the residual gap even with sex removed.*

---

## Output files

Everything lands under `outputs/`, with a generated guide in
[`outputs/README.md`](outputs/README.md):

- `RESULTS_SUMMARY.md` — the narrative entry point (start here).
- `DECISION_CARD.md` — Responsible-AI deployment summary: recommended model, why, key metrics, explainability, and a deployment recommendation.
- `CUSTOMER_REPORT.md` — plain-language customer impact: false rejections, risky approvals, manual-review volume, explainability, business interpretation.
- `figures/fig1...fig5.png` — the visual story above.
- `tables/main_results.csv` — performance + fairness for every method (the headline table).
- `tables/fairness_comparison.csv` — fairness gaps + % reduction vs the baseline.
- `tables/customer_impact.csv` — customer-impact counts (baseline vs recommended) behind the customer report.
- `tables/shap_importance.csv` — mean |SHAP| per feature (the proxy diagnosis).
- `tables/ablation_sex_included.json` / `ablation_comparison.csv` — the SEX-included ablation.
- `metrics/methods.jsonl` — per-row predictions/scores/per-group rates (everything else is computed from this).
- `metrics/sweep.jsonl` — one row per epsilon point (source of the Pareto frontier).
- `metrics/baseline_bootstrap_ci.json` — bootstrap 95% CIs for the baseline gaps.
- `metrics/test_truth.json` — shared test-set ground truth.
- `logs/run_all.log` — timestamped transcript of the last full run.

## The ablation: does excluding sex actually help?

`run_all.py` automatically re-runs the baseline and the DP threshold optimiser with
sex **included** as a feature. Including it *widens* the parity gap (to ~0.03 vs
~0.024 when excluded), and threshold optimisation closes the gap to ~0.001 either
way. Conclusion: excluding the protected attribute **attenuates** disparity but
does not remove it — exact numbers in `outputs/tables/ablation_sex_included.json`.

---

## Limitations

A single dataset, a binary protected attribute, and two fairness criteria. The
labels themselves may encode historical bias that no group-fairness constraint can
correct. The reductions method is randomised, which complicates calibrated scoring
(so its ROC AUC column is not a clean ranking score). Demographic parity and
equalized odds can genuinely conflict — choosing between them is a *policy*
decision, not a statistical one.

## Future improvements

- Add more datasets and protected attributes (and intersectional groups).
- Pair the fair classifier with **algorithmic recourse**: the smallest feasible
  change an applicant could make to flip a denial, so adverse-action notices are
  both compliant and actionable.
- Add calibrated probability outputs for the in-processing method.

---

## References

- Yeh & Lien (2009), *Expert Systems with Applications* 36(2) — dataset.
- Dwork et al. (2012), *ITCS* — demographic parity.
- Hardt, Price & Srebro (2016), *NeurIPS* — equalized odds / post-processing.
- Kamiran & Calders (2012), *KAIS* 33(1) — reweighing.
- Agarwal et al. (2018), *ICML* — reductions approach to fair classification.
- Lundberg & Lee (2017), *NeurIPS* — SHAP.
- Chen & Guestrin (2016), *KDD* — XGBoost.

## License

MIT — see [`LICENSE`](LICENSE).
