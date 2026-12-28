# Part 2, last step: turn the saved pieces of the simulation into summary tables.
# Run:  python scripts/summarize_bank.py            (add --quick or --smoke to read a short run)
#
# Tables in results_private/reports/ (one row = one configuration x test size x method ...):
#   bank_truth.csv      - true quality of every method ("truth B") and its spread over trainings
#   bank_coverage.csv   - how often each interval covers truth A and truth B, and its width
#   bank_accuracy.csv   - estimates against the truth: bias, real spread, estimated spread
#   bank_pairs.csv      - the same for differences of two methods, plus how often the
#                         comparison picks the truly better method
#   bank_beta.csv       - coverage of the Bayesian interval for uplift in the top group
#   bank_nb.csv         - coverage of the Nadeau-Bengio interval (corrected and naive)
#   bank_deciles.csv    - predicted and true effect in ten groups by score (figure 8)
#   bank_progress.csv   - how many repetitions are on disk for every configuration

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.intervals import INTERVALS, half_widths, nadeau_bengio          # noqa: E402
from src.metrics import METRICS, TOP_SHARES                             # noqa: E402
from src.models import BASELINES, METHODS                               # noqa: E402
from src.runconfig import PRIVATE                                       # noqa: E402
from src.simulation import PAIR_INDEX, PAIRS                            # noqa: E402

SIM, OUT = PRIVATE / "sim", PRIVATE / "reports"
OUT.mkdir(parents=True, exist_ok=True)
SIM.mkdir(parents=True, exist_ok=True)          # an empty folder simply gives empty tables
UPLIFT = [m for m, name in enumerate(METHODS) if name not in BASELINES]
GROUP = "uplift methods"            # extra "method": average over the five uplift methods
KEYS = ["date", "scenario", "strength", "share", "n_train", "main"]


def load(folder):
    """All saved pieces of one configuration, joined along the repetitions."""
    files = sorted(folder.glob("reps_*.npz"))
    if not files:
        return None
    pieces = [np.load(f) for f in files]
    data = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0].files if k != "deciles"}
    if "deciles" in pieces[0].files:
        data["deciles"] = pieces[0]["deciles"]
    return data


def share(flags):
    """Share of repetitions where the flag is true, and its simulation error.

    flags: repetitions x ... (NaN where a method failed). Repetitions are independent,
    so the error is the standard deviation over repetitions divided by sqrt(R).
    """
    n = np.sum(~np.isnan(flags), axis=0)
    mean = np.nanmean(flags, axis=0)
    return mean, np.nanstd(flags, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))


def covered(error, width):
    """1 if the interval covers the truth, 0 if not, NaN if the method failed."""
    return np.where(np.isnan(error) | np.isnan(width), np.nan, (np.abs(error) <= width).astype(float))


def with_group(values, axis):
    """Append the average over the uplift methods along the method axis."""
    group = np.nanmean(np.take(values, UPLIFT, axis=axis), axis=axis, keepdims=True)
    return np.concatenate([values, group], axis=axis)


truth_rows, coverage_rows, accuracy_rows, pair_rows = [], [], [], []
beta_rows, nb_rows, decile_rows, progress_rows = [], [], [], []
names = METHODS + [GROUP]
truth_b_by_id = {}

for folder in sorted(p for p in SIM.iterdir() if p.is_dir() and not p.name.startswith("nb_")):
    cfg, d = json.loads((folder / "config.json").read_text()), load(folder)
    if d is None:
        continue
    key = {k: cfg[k] for k in KEYS}
    R = len(d["reps"])
    progress_rows.append({**key, "kind": "main", "repetitions": R, "planned": cfg["n_reps"]})

    truth_a = d["truth"]                                   # repetitions x methods x metrics
    truth_b = np.nanmean(truth_a, axis=0)                  # methods x metrics
    truth_b_by_id[cfg["id"]] = truth_b
    sd_truth = np.nanstd(truth_a, axis=0, ddof=1)
    for m, method in enumerate(METHODS):
        for k, metric in enumerate(METRICS):
            truth_rows.append({**key, "method": method, "metric": metric, "truth_b": truth_b[m, k],
                               "sd_over_trainings": sd_truth[m, k],
                               "mc_error": sd_truth[m, k] / np.sqrt(R),
                               "failed_trainings": int(np.isnan(truth_a[:, m, k]).sum())})

    est = d["est"]                                         # repetitions x sizes x methods x metrics
    widths = half_widths(d["se_boot"], d["se_half"], d["sd_train"])     # intervals x (same shape)
    error_a = est - truth_a[:, None]
    error_b = est - truth_b
    for i, interval in enumerate(INTERVALS):
        cov_a, se_a = share(with_group(covered(error_a, widths[i]), 2))
        cov_b, se_b = share(with_group(covered(error_b, widths[i]), 2))
        width = with_group(np.nanmean(2 * widths[i], axis=0), 1)
        for s, n_test in enumerate(cfg["test_sizes"]):
            for m, method in enumerate(names):
                for k, metric in enumerate(METRICS):
                    coverage_rows.append({
                        **key, "n_test": n_test, "method": method, "metric": metric, "interval": interval,
                        "coverage_a": cov_a[s, m, k], "mc_error_a": se_a[s, m, k],
                        "coverage_b": cov_b[s, m, k], "mc_error_b": se_b[s, m, k],
                        "mean_width": width[s, m, k], "repetitions": R})

    for s, n_test in enumerate(cfg["test_sizes"]):
        for m, method in enumerate(METHODS):
            for k, metric in enumerate(METRICS):
                accuracy_rows.append({
                    **key, "n_test": n_test, "method": method, "metric": metric,
                    "truth_b": truth_b[m, k], "mean_estimate": np.nanmean(est[:, s, m, k]),
                    "bias": np.nanmean(error_b[:, s, m, k]),
                    "sd_test_real": np.nanstd(error_a[:, s, m, k], ddof=1),
                    "se_plain_mean": np.nanmean(d["se_boot"][:, s, m, k]),
                    "se_half_mean": np.nanmean(d["se_half"][:, s, m, k]),
                    "sd_train_real": sd_truth[m, k],
                    "sd_train_estimated_mean": np.nanmean(d["sd_train"][:, s, m, k])})

    # differences of two methods
    pair_truth_a = np.stack([truth_a[:, a] - truth_a[:, b] for a, b in PAIR_INDEX], axis=1)
    pair_truth_b = np.nanmean(pair_truth_a, axis=0)
    pair_mc = np.nanstd(pair_truth_a, axis=0, ddof=1) / np.sqrt(R)
    pair_widths = half_widths(d["pair_se_boot"], d["pair_se_half"], d["pair_sd_train"])
    pair_est = d["pair_est"]
    agree = np.where(np.isnan(pair_est), np.nan, (np.sign(pair_est) == np.sign(pair_truth_b)).astype(float))
    for s, n_test in enumerate(cfg["test_sizes"]):
        for p, (first, second) in enumerate(PAIRS):
            for k, metric in enumerate(METRICS):
                row = {**key, "n_test": n_test, "pair": f"{first} - {second}", "metric": metric,
                       "true_difference": pair_truth_b[p, k], "mc_error_truth": pair_mc[p, k],
                       "mean_estimate": np.nanmean(pair_est[:, s, p, k]),
                       "picks_truly_better": np.nanmean(agree[:, s, p, k]),
                       "mc_error_picks": share(agree[:, s, p, k])[1], "repetitions": R}
                for i, interval in enumerate(INTERVALS):
                    w = pair_widths[i][:, s, p, k]
                    e = pair_est[:, s, p, k]
                    significant = np.where(np.isnan(e) | np.isnan(w), np.nan, (np.abs(e) > w).astype(float))
                    row[f"coverage_a_{interval}"] = np.nanmean(covered(e - pair_truth_a[:, p, k], w))
                    row[f"coverage_b_{interval}"] = np.nanmean(covered(e - pair_truth_b[p, k], w))
                    row[f"width_{interval}"] = np.nanmean(2 * w)
                    row[f"significant_{interval}"] = np.nanmean(significant)
                    row[f"significant_wrong_{interval}"] = np.nanmean(significant * (1 - agree[:, s, p, k]))
                pair_rows.append(row)

    # Bayesian interval for uplift in the top group
    for q, top in enumerate(TOP_SHARES):
        e = est[:, :, :, 1 + q]
        inside_a = np.where(np.isnan(d["beta_low"][..., q]), np.nan,
                            ((d["beta_low"][..., q] <= truth_a[:, None, :, 1 + q])
                             & (truth_a[:, None, :, 1 + q] <= d["beta_high"][..., q])).astype(float))
        inside_b = np.where(np.isnan(d["beta_low"][..., q]), np.nan,
                            ((d["beta_low"][..., q] <= truth_b[:, 1 + q])
                             & (truth_b[:, 1 + q] <= d["beta_high"][..., q])).astype(float))
        cov_a, se_a = share(with_group(inside_a, 2))
        cov_b, se_b = share(with_group(inside_b, 2))
        width = with_group(np.nanmean(d["beta_high"][..., q] - d["beta_low"][..., q], axis=0), 1)
        for s, n_test in enumerate(cfg["test_sizes"]):
            for m, method in enumerate(names):
                beta_rows.append({**key, "n_test": n_test, "method": method, "metric": METRICS[1 + q],
                                  "coverage_a": cov_a[s, m], "mc_error_a": se_a[s, m],
                                  "coverage_b": cov_b[s, m], "mc_error_b": se_b[s, m],
                                  "mean_width": width[s, m]})

    if "deciles" in d and cfg["main"]:
        for m, method in enumerate(METHODS):
            for g in range(10):
                decile_rows.append({**key, "method": method, "group": g + 1,
                                    "mean_score": d["deciles"][m, g, 0], "mean_true_effect": d["deciles"][m, g, 1]})

# Nadeau-Bengio: the truth is the average true quality over all splits of all repetitions
for folder in sorted(p for p in SIM.iterdir() if p.is_dir() and p.name.startswith("nb_")):
    cfg, d = json.loads((folder / "config.json").read_text()), load(folder)
    if d is None:
        continue
    key = {k: cfg[k] for k in KEYS}
    observed, truth = d["observed"], d["truth"]            # repetitions x splits x methods x metrics
    R = len(observed)
    progress_rows.append({**key, "kind": "nadeau_bengio", "repetitions": R, "planned": cfg["n_reps"]})
    targets = [(name, observed[:, :, m], np.nanmean(truth[:, :, m], axis=(0, 1)))
               for m, name in enumerate(METHODS)]
    targets += [(f"{a} - {b}", observed[:, :, i] - observed[:, :, j],
                 np.nanmean(truth[:, :, i] - truth[:, :, j], axis=(0, 1)))
                for (a, b), (i, j) in zip(PAIRS, PAIR_INDEX)]
    for name, values, target in targets:
        row_base = {**key, "n_test": cfg["nb_test"], "splits": cfg["nb_splits"], "what": name}
        result = {}
        for label, corrected in [("corrected", True), ("naive", False)]:
            mean, width = zip(*[nadeau_bengio(values[r], cfg["n_train"], cfg["nb_test"], corrected)
                                for r in range(R)])
            mean, width = np.array(mean), np.array(width)
            result[label] = (share(covered(mean - target, width)), np.nanmean(2 * width, axis=0))
        for k, metric in enumerate(METRICS):
            nb_rows.append({**row_base, "metric": metric, "truth": target[k],
                            "coverage_corrected": result["corrected"][0][0][k],
                            "coverage_naive": result["naive"][0][0][k],
                            "mc_error": result["corrected"][0][1][k],
                            "width_corrected": result["corrected"][1][k],
                            "width_naive": result["naive"][1][k], "repetitions": R})

tables = {"bank_truth": truth_rows, "bank_coverage": coverage_rows, "bank_accuracy": accuracy_rows,
          "bank_pairs": pair_rows, "bank_beta": beta_rows, "bank_nb": nb_rows,
          "bank_deciles": decile_rows, "bank_progress": progress_rows}
for name, rows in tables.items():
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    print(f"{name}.csv: {len(rows)} rows")
print(f"Tables are in {OUT}")
