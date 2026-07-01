#!/usr/bin/env python3
"""Fair-Credit: one-command, end-to-end reproduction.

    python run_all.py

runs the whole study from scratch:

    data download -> preprocessing -> baseline + fairness experiments ->
    Pareto sweep -> SEX-included ablation -> SHAP analysis -> figures ->
    result tables -> results summary.

The experiment stage is **resumable**: it runs in time-budgeted chunks and skips
work that is already finished, so re-running continues where it left off and
deleting the ``outputs/`` folder regenerates everything. Progress, timings, and an
ETA are printed to the console and mirrored to ``outputs/logs/run_all.log``.

Useful flags:
    --max-pipeline-passes N   safety cap on resumable passes (default 200)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make the src/ package importable regardless of the working directory.
SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

import logging_utils as L  # noqa: E402


def _run() -> int:
    parser = argparse.ArgumentParser(description="Reproduce the Fair-Credit study.")
    parser.add_argument("--max-pipeline-passes", type=int, default=200,
                        help="safety cap on resumable experiment passes")
    args = parser.parse_args()

    L.init_log_file("run_all.log")
    t0 = time.time()
    L.step("Fair-Credit \u2014 full reproduction")

    # 1. Data ---------------------------------------------------------------- #
    L.step("1/7  Loading dataset")
    import fetch_data
    fetch_data.fetch()

    # 2. Experiments (resumable) -------------------------------------------- #
    L.step("2/7  Running experiments (baseline, fairness methods, Pareto sweep)")
    L.log("This stage is resumable; long sweeps run in time-budgeted chunks.")
    import run_pipeline
    all_done = False
    for pass_i in range(1, args.max_pipeline_passes + 1):
        L.log(f"Experiment pass {pass_i}...")
        all_done = run_pipeline.main()
        if all_done:
            break
    if not all_done:
        L.warn("Pipeline did not finish within the pass cap; re-run `python run_all.py` "
               "to continue. Downstream steps will use whatever has completed so far.")

    # 3. Ablation ------------------------------------------------------------ #
    L.step("3/7  Running SEX-included ablation")
    import ablation
    ablation.run()

    # 4. Tables -------------------------------------------------------------- #
    L.step("4/7  Building result tables")
    import make_tables
    make_tables.build()

    # 5. Figures + SHAP ------------------------------------------------------ #
    L.step("5/7  Generating figures and SHAP analysis")
    import make_figures
    make_figures.main()

    # 6. Business reports ---------------------------------------------------- #
    L.step("6/7  Building business reports (decision card + customer report)")
    import reports
    reports.build()

    # 7. Summary ------------------------------------------------------------- #
    L.step("7/7  Writing results summary")
    import make_summary
    make_summary.build()

    L.step("Done")
    L.done(f"Total time: {time.time() - t0:.0f}s")
    L.log("Entry point  -> outputs/RESULTS_SUMMARY.md")
    L.log("File guide   -> outputs/README.md")
    return 0


def main() -> int:
    try:
        return _run()
    except KeyboardInterrupt:
        L.warn("Interrupted. Re-run `python run_all.py` to resume.")
        return 130
    except Exception as exc:  # graceful, informative failure
        L.warn(f"Run failed: {type(exc).__name__}: {exc}")
        L.warn("If this is a dependency error, run: "
               "pip install -r requirements.txt --break-system-packages")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
