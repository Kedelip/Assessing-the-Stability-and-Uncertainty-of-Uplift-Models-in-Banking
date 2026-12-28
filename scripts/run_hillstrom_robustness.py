# Robustness checks for part 1: do the conclusions survive a change of the setting?
# Run from the repository root:  python scripts/run_hillstrom_robustness.py
# Quick check (about 1 minute):  python scripts/run_hillstrom_robustness.py --quick
#
# The same cross-validation as in run_hillstrom.py is repeated for two variants:
#   mens_email          - the men's e-mail is the treatment instead of the women's e-mail
#   no_history_segment  - the main setting without the feature history_segment,
#                         which repeats the feature history in a binned form
#
# Saved to results/hillstrom/:
#   robustness_cv_metrics.csv  - metrics of every method on every split, for each variant
#   robustness_summary.csv     - mean and spread of the metrics, for each variant
#   robustness_balance.csv     - randomization check for the men's e-mail
#   robustness_run_info.json   - run parameters

import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                       # makes "from src ..." work
from src.checks import balance_table                # noqa: E402
from src.data import load_hillstrom                 # noqa: E402
from src.evaluation import cross_validate, summarize  # noqa: E402
from src.runconfig import MODE, N_JOBS, PUBLIC, pick   # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

QUICK = MODE != "full"
N_SPLITS = 5
N_REPEATS = pick(10, 1, 1)
N_ROWS = pick(None, None, 5000)     # the smoke run uses a small random part of the data
SEED = 0          # same seed as in run_hillstrom.py, so the splits of the main setting are reused

# variant name -> arguments of load_hillstrom
VARIANTS = {
    "mens_email": dict(treatment="mens"),
    "no_history_segment": dict(treatment="womens", drop_features=("history_segment",)),
}

OUT = PUBLIC / "hillstrom"
OUT.mkdir(parents=True, exist_ok=True)



def main():
    t0 = time.time()

    all_metrics, all_summaries, sizes = [], [], {}
    for name, args in VARIANTS.items():
        X, y, t = load_hillstrom(**args, n_rows=N_ROWS)
        sizes[name] = {"n_customers": int(len(y)), "n_features": int(X.shape[1])}
        print(f"\n{name}: customers {len(y)} | features {X.shape[1]} | share treated {t.mean():.3f} | "
              f"average effect {y[t == 1].mean() - y[t == 0].mean():.4f}")

        if name == "mens_email":
            balance = balance_table(X, t)
            balance.to_csv(OUT / "robustness_balance.csv", index=False)
            print(f"  balance check: largest |SMD| = {balance['smd'].abs().max():.4f}")

        cv_metrics = cross_validate(X, y, t, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=SEED, n_jobs=N_JOBS)
        summary = summarize(cv_metrics)
        cv_metrics.insert(0, "variant", name)
        summary.insert(0, "variant", name)
        all_metrics.append(cv_metrics)
        all_summaries.append(summary)
        print(summary[["method", "qini_mean", "qini_std"]].round(4).to_string(index=False))
        print(f"  ({time.time() - t0:.0f} s)")

    pd.concat(all_metrics).to_csv(OUT / "robustness_cv_metrics.csv", index=False)
    pd.concat(all_summaries).to_csv(OUT / "robustness_summary.csv", index=False)

    info = {"quick": QUICK, "mode": MODE, "seed": SEED, "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
            "variants": sizes, "seconds": round(time.time() - t0)}
    (OUT / "robustness_run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.0f} s. Tables are in {OUT}")
    if QUICK:
        print("This was a short run: run without --quick and --smoke for the final tables.")


if __name__ == "__main__":          # required for parallel runs on Windows
    main()
