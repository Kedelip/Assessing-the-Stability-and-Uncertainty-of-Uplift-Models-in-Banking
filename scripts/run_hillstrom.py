# Part 1: comparison of uplift methods on Hillstrom (main setting: women's e-mail).
# Run from the repository root:  python scripts/run_hillstrom.py
# Quick check that everything works (1-2 minutes):  python scripts/run_hillstrom.py --quick
# (a quick run writes to results_quick/, so it never replaces the final tables)
#
# The script saves to results/hillstrom/ the tables that the figures are built from:
#   balance.csv         - check that the treatment was assigned at random
#   qini_curves.csv     - Qini curves of the methods on the base split           (figure 1)
#   cv_metrics.csv      - metrics of every method on every split                 (figure 2)
#   cv_summary.csv      - mean and spread of the metrics over the splits         (table for the paper)
#   spread_sources.csv  - spread of Qini from the test sample and from training  (figure 3)
#   run_info.json       - run parameters, so that the result can be reproduced

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklift.metrics import qini_auc_score, qini_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                       # makes "from src ..." work
from src.checks import balance_table                # noqa: E402
from src.data import load_hillstrom                 # noqa: E402
from src.evaluation import cross_validate, summarize  # noqa: E402
from src.models import METHODS, fit_predict         # noqa: E402
from src.runconfig import MODE, N_JOBS, PUBLIC, pick  # noqa: E402

# scikit-uplift prints many warnings about a deprecated function on recent scikit-learn
warnings.filterwarnings("ignore", category=FutureWarning)

QUICK = MODE != "full"
N_SPLITS = 5                          # number of parts in cross-validation
N_REPEATS = pick(10, 2, 1)            # how many times cross-validation is repeated with a new seed
N_BOOT_TEST = pick(1000, 200, 50)     # bootstrap repetitions of the test sample
N_BOOT_TRAIN = pick(100, 10, 3)       # trainings on a bootstrap of the training sample
N_ROWS = pick(None, None, 5000)       # the smoke run uses a small random part of the data
SEED = 0

OUT = PUBLIC / "hillstrom"
OUT.mkdir(parents=True, exist_ok=True)


def retrain_qini(method_names, X_tr, y_tr, t_tr, rows, X_te, y_te, t_te, seed):
    """Train the methods on the given rows of the training sample; Qini on the fixed test set."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    return {m: qini_auc_score(y_te, fit_predict(m, X_tr.iloc[rows], y_tr[rows], t_tr[rows], X_te, seed=seed), t_te)
            for m in method_names}


def main():
    t0 = time.time()

    X, y, t = load_hillstrom(n_rows=N_ROWS)
    print(f"Customers: {len(y)} | features: {X.shape[1]} | share treated: {t.mean():.3f}")
    print(f"visit rate, control: {y[t == 0].mean():.4f} | treated: {y[t == 1].mean():.4f} | "
          f"average effect: {y[t == 1].mean() - y[t == 0].mean():.4f}")

    # ------------------------------------------------------------------
    # 0. Randomization check: features of treated and control customers must be alike
    # ------------------------------------------------------------------
    balance = balance_table(X, t)
    balance.to_csv(OUT / "balance.csv", index=False)
    print(f"\n0. Balance check: largest |SMD| = {balance['smd'].abs().max():.4f} "
          f"(below 0.1 means the groups are balanced)")

    # ------------------------------------------------------------------
    # 1. Base split 70/30: Qini curves
    # ------------------------------------------------------------------
    strata = t * 2 + y            # 4 groups by (treatment, outcome): their shares are kept in every part
    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.3,
                                           random_state=SEED, stratify=strata)
    X_tr, y_tr, t_tr = X.iloc[idx_train], y[idx_train], t[idx_train]
    X_te, y_te, t_te = X.iloc[idx_test], y[idx_test], t[idx_test]

    base_scores = {m: fit_predict(m, X_tr, y_tr, t_tr, X_te, seed=SEED) for m in METHODS}

    grid = np.linspace(0, 1, 101)         # share of customers targeted: 0%, 1%, ..., 100%
    rows = []
    for m in METHODS:
        n_selected, extra_visits = qini_curve(y_te, base_scores[m], t_te)
        curve = np.interp(grid, n_selected / n_selected[-1], extra_visits)
        rows += [{"method": m, "share": s, "extra_visits": v} for s, v in zip(grid, curve)]
    pd.DataFrame(rows).to_csv(OUT / "qini_curves.csv", index=False)
    print(f"\n1. Qini curves saved ({time.time() - t0:.0f} s)")

    # ------------------------------------------------------------------
    # 2. Repeated cross-validation: metrics on every split
    # ------------------------------------------------------------------
    cv_metrics = cross_validate(X, y, t, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=SEED, n_jobs=N_JOBS)
    cv_metrics.to_csv(OUT / "cv_metrics.csv", index=False)
    summary = summarize(cv_metrics)
    summary.to_csv(OUT / "cv_summary.csv", index=False)
    print(f"\n2. Cross-validation {N_SPLITS} x {N_REPEATS} ({time.time() - t0:.0f} s). Mean and spread:")
    print(summary[["method", "qini_mean", "qini_std", "uplift_at_30_mean", "uplift_at_30_std"]]
          .round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Two sources of spread of Qini on the base split
    # ------------------------------------------------------------------
    trained = [m for m in METHODS if m != "Random"]     # random order has no training
    n_test, n_train = len(idx_test), len(idx_train)

    # 3a. Spread from the test sample: the model is frozen, test customers are drawn with replacement
    rng = np.random.default_rng(SEED + 1)
    qini_test = {m: [] for m in trained}
    for b in range(N_BOOT_TEST):
        i = rng.integers(0, n_test, n_test)
        for m in trained:
            qini_test[m].append(qini_auc_score(y_te[i], base_scores[m][i], t_te[i]))

    # 3b. Spread from training: the test set is frozen, the model is trained again each time
    #     on a training sample drawn with replacement
    #     (the trainings do not depend on each other and run in parallel)
    rng = np.random.default_rng(SEED + 2)
    draws = [rng.integers(0, n_train, n_train) for _ in range(N_BOOT_TRAIN)]
    retrained = Parallel(n_jobs=N_JOBS)(
        delayed(retrain_qini)(trained, X_tr, y_tr, t_tr, rows, X_te, y_te, t_te, r)
        for r, rows in enumerate(draws))
    qini_train = {m: [result[m] for result in retrained] for m in trained}

    spread = pd.DataFrame([{
        "method": m,
        "qini": qini_auc_score(y_te, base_scores[m], t_te),
        "sd_test": np.std(qini_test[m], ddof=1),
        "sd_train": np.std(qini_train[m], ddof=1),
    } for m in trained])
    spread.to_csv(OUT / "spread_sources.csv", index=False)
    print(f"\n3. Sources of spread of Qini ({time.time() - t0:.0f} s):")
    print(spread.round(4).to_string(index=False))

    # ------------------------------------------------------------------
    info = {
        "quick": QUICK, "mode": MODE, "seed": SEED, "treatment": "womens", "n_customers": int(len(y)),
        "n_train": int(n_train), "n_test": int(n_test),
        "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
        "n_boot_test": N_BOOT_TEST, "n_boot_train": N_BOOT_TRAIN,
        "methods": METHODS, "seconds": round(time.time() - t0),
    }
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.0f} s. Tables are in {OUT}")
    if QUICK:
        print("This was a short run: run without --quick and --smoke for the final tables.")


if __name__ == "__main__":          # required for parallel runs on Windows
    main()
