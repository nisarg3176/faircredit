# Customer Experience Report

*Plain-language view of what the model does to real applicants, estimated on the
held-out test set of **7,500 customers**. Built entirely from the saved
predictions — no new computation. In this project a "denial" = the model predicts
the customer will default.*

## Recommended model: ThresholdOpt (DP)

| Outcome | Count | Share of applicants | vs baseline |
|---|---|---|---|
| Approved | 6,405 | 85.4% | ▼ |
| Denied | 1,095 | 14.6% | ▲ |
| **False rejections** (good customers wrongly denied) | 398 | 5.3% | ▲ +103 |
| **Risky approvals** (defaulters wrongly approved) | 962 | 12.8% | ▼ -80 |
| **Manual review** (borderline, score in 0.40–0.60) | 484 | 6.5% | — |
| Explainability available | Yes (SHAP) | — | — |

## What this means for the business

- **False rejections (398, 5.3%).** These are
  creditworthy applicants turned away. Each is lost revenue and a poor customer
  experience, and a concentration of them in one group is exactly the fair-lending
  risk this project targets.
- **Risky approvals (962, 12.8%).** These are
  customers who are approved but go on to default — the direct credit-loss channel.
  There is an inherent tension: tightening approvals to cut this number tends to
  raise false rejections, which is why the accuracy–fairness frontier matters.
- **Manual review (484, 6.5%).** Applicants whose
  risk score sits near the boundary are routed to a human underwriter instead of an
  automatic decision. This is an operational cost but catches the most ambiguous
  cases and is a natural place to attach an explanation.
- **Fairness dividend.** Versus the baseline, the recommended model shifts
  103 applicant(s) in the false-rejection count and 80 in the risky-approval
  count while **equalising denial rates across groups** — the headline reason to
  prefer it (see `RESULTS_SUMMARY.md`).
- **Every decision is explainable** via SHAP, supporting adverse-action notices and
  audit.

*Underlying counts: `tables/customer_impact.csv`.*
