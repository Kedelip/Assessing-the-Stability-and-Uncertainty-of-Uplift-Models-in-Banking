# Part 1, intervals on open data: how uncertain is the quality of a method, and of the
# difference between two methods, on Hillstrom (main setting, base split 70/30)?
# Run after run_hillstrom.py:  python scripts/run_hillstrom_intervals.py   (add --quick for a short run)
#
# Three intervals of the form  estimate +/- 1.96 * standard error  (see src/intervals.py):
#   plain  - bootstrap of the test sample;
#   half   - half-sample bootstrap (the scheme of causalml);
#   train  - plain bootstrap plus the spread from training (the method is trained again
#            on bootstrap copies of the training sample).
# The metrics are the own ones from src/metrics.py: unnormalized Qini and uplift in the top
# 10/20/30%. The same metrics and intervals are used in part 2, where their coverage is checked.
#
# Saved to results/hillstrom/:
#   intervals.csv           - every method: estimate, three standard errors, three intervals,
#                             Bayesian interval for uplift in the top group
#   intervals_pairs.csv     - the same for differences of two methods
#   intervals_causalml.csv  - for reference: the interval that causalml itself reports for its
#                             own (normalized) Qini coefficient
#   nadeau_bengio.csv       - interval for the mean Qini over the 50 cross-validation splits
#                             of run_hillstrom.py, naive and with the Nadeau-Bengio correction

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_hillstrom                                             # noqa: E402
from src.intervals import (INTERVALS, beta_interval, bootstrap_weights,         # noqa: E402
                           half_sample_weights, half_widths, nadeau_bengio)
from src.metrics import METRICS, TOP_SHARES, sample_metrics, top_counts         # noqa: E402
from src.models import METHODS, fit_predict                                     # noqa: E402
from src.runconfig import N_JOBS, PUBLIC, pick                                  # noqa: E402
from src.simulation import PAIR_INDEX, PAIRS                                    # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

N_BOOT = pick(1000, 200, 40)          # resamples of the test sample (plain and half-sample)
N_RETRAIN = pick(100, 10, 3)          # trainings on bootstrap copies of the training sample
N_ROWS = pick(None, None, 5000)       # the smoke run uses a small random part of the data
BATCH = 100                           # resamples processed at once (keeps memory use small)
SEED = 0
OUT = PUBLIC / "hillstrom"
OUT.mkdir(parents=True, exist_ok=True)


def metrics_after_retraining(X_tr, y_tr, t_tr, rows, X_te, y_te, t_te, seed):
    """Train all methods on the given rows; own metrics on the fixed test set (methods x metrics)."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    return np.stack([sample_metrics(y_te, t_te, fit_predict(m, X_tr.iloc[rows], y_tr[rows], t_tr[rows],
                                                            X_te, seed=seed)) for m in METHODS])


def resampled(y, t, scores, make_weights, rng):
    """Own metrics of all methods on the same resamples: methods x resamples x metrics."""
    parts = []
    for start in range(0, N_BOOT, BATCH):
        weights = make_weights(rng, len(y), min(BATCH, N_BOOT - start))
        parts.append(np.stack([sample_metrics(y, t, scores[m], weights) for m in METHODS]))
    return np.concatenate(parts, axis=1)


def interval_columns(estimate, widths):
    columns = {}
    for name, width in zip(INTERVALS, widths):
        columns[f"low_{name}"], columns[f"high_{name}"] = estimate - width, estimate + width
    return columns


def main():
    t0 = time.time()
    X, y, t = load_hillstrom(n_rows=N_ROWS)
    strata = t * 2 + y                                    # the same base split as in run_hillstrom.py
    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=SEED, stratify=strata)
    X_tr, y_tr, t_tr = X.iloc[idx_train], y[idx_train], t[idx_train]
    X_te, y_te, t_te = X.iloc[idx_test], y[idx_test], t[idx_test]
    scores = {m: fit_predict(m, X_tr, y_tr, t_tr, X_te, seed=SEED) for m in METHODS}

    rng = np.random.default_rng(SEED + 3)
    est = np.stack([sample_metrics(y_te, t_te, scores[m]) for m in METHODS])      # methods x metrics
    boot = resampled(y_te, t_te, scores, bootstrap_weights, rng)
    half = resampled(y_te, t_te, scores, half_sample_weights, rng)
    draws = [rng.integers(0, len(idx_train), len(idx_train)) for _ in range(N_RETRAIN)]
    again = np.stack(Parallel(n_jobs=N_JOBS)(
        delayed(metrics_after_retraining)(X_tr, y_tr, t_tr, rows, X_te, y_te, t_te, r)
        for r, rows in enumerate(draws)), axis=1)                                   # methods x retrainings x metrics
    print(f"Resampling and {N_RETRAIN} retrainings done ({time.time() - t0:.0f} s)")

    # every method on its own
    se = (boot.std(axis=1, ddof=1), half.std(axis=1, ddof=1), again.std(axis=1, ddof=1))
    widths = half_widths(*se)
    rows = []
    for m, method in enumerate(METHODS):
        for k, metric in enumerate(METRICS):
            row = {"method": method, "metric": metric, "estimate": est[m, k], "se_plain": se[0][m, k],
                   "se_half": se[1][m, k], "sd_train": se[2][m, k],
                   **interval_columns(est[m, k], widths[:, m, k])}
            if k > 0:                                     # Bayesian interval for uplift in the top group
                row["low_beta"], row["high_beta"] = beta_interval(
                    rng, *top_counts(y_te, t_te, scores[method], TOP_SHARES[k - 1]))
            rows.append(row)
    intervals = pd.DataFrame(rows)
    intervals.to_csv(OUT / "intervals.csv", index=False)

    # differences of two methods, computed on the same resamples and the same retrainings
    rows = []
    for (first, second), (a, b) in zip(PAIRS, PAIR_INDEX):
        diff_se = ((boot[a] - boot[b]).std(axis=0, ddof=1), (half[a] - half[b]).std(axis=0, ddof=1),
                   (again[a] - again[b]).std(axis=0, ddof=1))
        diff_widths = half_widths(*diff_se)
        for k, metric in enumerate(METRICS):
            rows.append({"pair": f"{first} - {second}", "metric": metric, "difference": est[a, k] - est[b, k],
                         "se_plain": diff_se[0][k], "se_half": diff_se[1][k], "sd_train": diff_se[2][k],
                         **interval_columns(est[a, k] - est[b, k], diff_widths[:, k])})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / "intervals_pairs.csv", index=False)

    # for reference: the interval causalml reports for its own Qini coefficient
    from causalml.metrics import qini_score
    frame = pd.DataFrame({**scores, "y": y_te, "w": t_te})
    library = qini_score(frame, outcome_col="y", treatment_col="w", return_ci=True,
                         n_bootstrap=min(N_BOOT, 200), random_state=SEED).reset_index()
    library.to_csv(OUT / "intervals_causalml.csv", index=False)

    # Nadeau-Bengio on the cross-validation splits saved by run_hillstrom.py
    nb = pd.DataFrame()
    if (OUT / "cv_metrics.csv").exists():
        cv = pd.read_csv(OUT / "cv_metrics.csv")
        wide = cv.pivot_table(index=["repeat", "fold"], columns="method", values="qini")
        n_folds = cv["fold"].nunique()
        targets = {m: wide[m] for m in METHODS}
        targets.update({f"{a} - {b}": wide[a] - wide[b] for a, b in PAIRS})
        rows = []
        for name, values in targets.items():
            # in k-fold cross-validation the test part is 1/(k-1) of the training part
            mean, naive = nadeau_bengio(values.to_numpy(), n_folds - 1, 1, corrected=False)
            _, corrected = nadeau_bengio(values.to_numpy(), n_folds - 1, 1, corrected=True)
            rows.append({"what": name, "metric": "qini (scikit-uplift, normalized)", "splits": len(values),
                         "mean": mean, "low_naive": mean - naive, "high_naive": mean + naive,
                         "low_corrected": mean - corrected, "high_corrected": mean + corrected})
        nb = pd.DataFrame(rows)
        nb.to_csv(OUT / "nadeau_bengio.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nQini (own, unnormalized) with three intervals:\n"
          + intervals[intervals["metric"] == "qini"].drop(columns=["metric", "low_beta", "high_beta"],
                                                           errors="ignore").round(5).to_string(index=False))
    print("\nDifferences of two methods, Qini:\n"
          + pairs[pairs["metric"] == "qini"].drop(columns="metric").round(5).to_string(index=False))
    print("\ncausalml, its own Qini coefficient with a half-sample interval:\n" + library.round(4).to_string(index=False))
    if len(nb):
        print("\nNadeau-Bengio on the cross-validation splits:\n" + nb.drop(columns="metric").round(4).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f} s. Tables are in {OUT}")


if __name__ == "__main__":          # required for parallel runs on Windows
    main()
