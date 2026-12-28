# Last stage: collect the summary tables of a run into one text file, ALL_REPORTS.txt.
# Run:  python scripts/collect_reports.py           (add --quick or --smoke to read a short run)
#
# The file is written to results_private/reports/ because it contains aggregates computed
# from the bank data. It holds summary numbers only: counts, shares, averages of metrics over
# simulated campaigns. There are no rows with customers in it.
# The complete tables stay next to it as CSV files; the text file shows their main slices.

import json
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import design                                    # noqa: E402
from src.runconfig import LOGS, MODE, N_JOBS, PRIVATE, PUBLIC   # noqa: E402

REPORTS, HILLSTROM, SIM = PRIVATE / "reports", PUBLIC / "hillstrom", PRIVATE / "sim"
REPORTS.mkdir(parents=True, exist_ok=True)
GROUP = "uplift methods"
CONFIG = ["date", "scenario", "strength", "share", "n_train"]
out = []


def section(title):
    out.extend(["", "=" * 100, title, "=" * 100])


def show(title, table, digits=4):
    """Add a table as text; an empty or missing table is reported, not skipped silently."""
    out.append("")
    out.append(f"--- {title}")
    if table is None or len(table) == 0:
        out.append("(no data)")
        return
    out.append(table.to_string(float_format=lambda v: f"{v:.{digits}f}", na_rep="-"))


def read(folder, name):
    path = folder / name
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 5 else None


def wide(table, rows, columns, value):
    """Rows x columns table of one value, keeping the order in which rows first appear."""
    return table.pivot_table(index=rows, columns=columns, values=value, sort=False)


# ---------------------------------------------------------------- run
section(f"RUN: mode = {MODE}, collected {time.strftime('%Y-%m-%d %H:%M')}")
out.append(f"python {platform.python_version()} | {platform.system()} {platform.release()} | cores used: {N_JOBS}")
libraries = []
for name in ["pandas", "numpy", "scipy", "scikit-learn", "scikit-uplift", "causalml", "joblib", "matplotlib"]:
    try:
        libraries.append(f"{name} {version(name)}")
    except PackageNotFoundError:
        libraries.append(f"{name} not installed")
out.append(" | ".join(libraries))
if (LOGS / "status.json").exists():
    show("Stages of the last run_all", pd.DataFrame(json.loads((LOGS / "status.json").read_text(encoding="utf-8"))))
timing = [json.loads(p.read_text()) for p in sorted(SIM.glob("timing_*.json"))] if SIM.exists() else []
show("Time of the simulation parts (last run of each part)", pd.DataFrame(timing))
plan = pd.DataFrame([{"part": p, "configurations": len(design.configs(p)),
                      "repetitions": sum(c["n_reps"] for c in design.configs(p))} for p in design.PARTS])
show("Plan of the simulation", plan)
out.append(f"n_train = {design.N_TRAIN}, test sizes = {design.TEST_SIZES}, retrainings = {design.N_RETRAIN}, "
           f"resamples = {design.N_BOOT}, Nadeau-Bengio: {design.NB_SPLITS} splits, test part {design.NB_TEST}")
if (LOGS / "errors.log").exists() and (LOGS / "errors.log").stat().st_size > 0:
    lines = (LOGS / "errors.log").read_text(encoding="utf-8", errors="replace").splitlines()
    out.append("")
    out.append(f"--- errors.log: {len(lines)} lines in total, the last 40:")
    out.extend(lines[-40:])
if (LOGS / "run_all.log").exists():
    log = (LOGS / "run_all.log").read_text(encoding="utf-8", errors="replace")
    out.append(f"\nLines '[method failed]' in run_all.log: {log.count('[method failed]')}")

# ---------------------------------------------------------------- part 1
section("PART 1 (Hillstrom, open data)")
info = HILLSTROM / "run_info.json"
if info.exists():
    out.append("run_info: " + json.dumps(json.loads(info.read_text(encoding="utf-8"))))
table = read(HILLSTROM, "cv_summary.csv")
show("Mean and spread over cross-validation splits (scikit-uplift metrics)",
     None if table is None else table.set_index("method"))
table = read(HILLSTROM, "intervals.csv")
show("Own metrics on the base split: estimate, three standard errors",
     None if table is None else table.set_index(["metric", "method"])[["estimate", "se_plain", "se_half", "sd_train"]], 5)
table = read(HILLSTROM, "intervals_pairs.csv")
show("Differences of two methods on the base split (Qini)",
     None if table is None else table[table["metric"] == "qini"].drop(columns="metric").set_index("pair"), 5)
show("causalml: its own Qini with a half-sample interval", read(HILLSTROM, "intervals_causalml.csv"))
table = read(HILLSTROM, "nadeau_bengio.csv")
show("Nadeau-Bengio on the cross-validation splits", None if table is None else table.drop(columns="metric").set_index("what"))

# ---------------------------------------------------------------- part 2
section("PART 2 (semi-synthetic experiment)")
table = read(REPORTS, "bank_datasets.csv")
show("Campaign dates", None if table is None else table.set_index("date").T)
table = read(REPORTS, "bank_scenarios.csv")
show("Scenarios: true effect and best possible quality", None if table is None else table.set_index(CONFIG[:4]))
show("Repetitions on disk", read(REPORTS, "bank_progress.csv"))

truth = read(REPORTS, "bank_truth.csv")
if truth is not None:
    for metric in ["qini", "uplift_at_30"]:
        part = truth[truth["metric"] == metric]
        show(f"Truth B, {metric}: average true quality of a method over trainings", wide(part, CONFIG, "method", "truth_b"), 5)
    part = truth[truth["metric"] == "qini"]
    show("Spread of the true Qini over trainings (standard deviation)", wide(part, CONFIG, "method", "sd_over_trainings"), 5)
    out.append(f"\nTrainings that failed (all configurations, methods): {int(truth['failed_trainings'].sum() / truth['metric'].nunique())}")

coverage = read(REPORTS, "bank_coverage.csv")
if coverage is not None:
    main = coverage[coverage["main"]]
    qini = main[main["metric"] == "qini"]
    rows = ["scenario", "n_test", "interval"]
    show("MAIN configurations, Qini: coverage of truth A (the trained model)", wide(qini, rows, "method", "coverage_a"), 3)
    show("MAIN configurations, Qini: coverage of truth B (the method on average)", wide(qini, rows, "method", "coverage_b"), 3)
    show("MAIN configurations, Qini: mean width of the interval", wide(qini, rows, "method", "mean_width"), 5)
    group = main[(main["method"] == GROUP) & main["metric"].isin(["qini", "uplift_at_10", "uplift_at_30"])]
    show("MAIN configurations, average over uplift methods: coverage of truth A / truth B and width, by interval",
         group.pivot_table(index=["metric", "scenario", "n_test"], columns="interval", sort=False,
                           values=["coverage_a", "coverage_b", "mean_width"]), 3)
    show("MAIN configurations, average over uplift methods, Qini: simulation error of the coverage",
         wide(group[group["metric"] == "qini"], ["scenario", "n_test"], "interval", "mc_error_a"), 3)
    sizes = sorted(coverage["n_test"].unique())
    middle = sizes[len(sizes) // 2]
    other = coverage[(coverage["method"] == GROUP) & (coverage["metric"] == "qini") & (coverage["n_test"] == middle)]
    show(f"ALL configurations, average over uplift methods, Qini, n_test = {middle}",
         other.pivot_table(index=CONFIG, columns="interval", sort=False,
                           values=["coverage_a", "coverage_b", "mean_width"]), 3)
    show("ALL configurations: largest simulation error of a coverage value",
         coverage.groupby("main")[["mc_error_a", "mc_error_b"]].max(), 3)

accuracy = read(REPORTS, "bank_accuracy.csv")
if accuracy is not None:
    part = accuracy[accuracy["main"] & (accuracy["metric"] == "qini")]
    show("MAIN configurations, Qini: estimates against the truth and real against estimated spread",
         part.set_index(["scenario", "n_test", "method"])[
             ["truth_b", "bias", "sd_test_real", "se_plain_mean", "se_half_mean",
              "sd_train_real", "sd_train_estimated_mean"]], 5)

pairs = read(REPORTS, "bank_pairs.csv")
if pairs is not None:
    part = pairs[pairs["main"] & (pairs["metric"] == "qini")].set_index(["scenario", "pair", "n_test"])
    show("MAIN configurations, differences of two methods (Qini): truth and decisions",
         part[["true_difference", "mc_error_truth", "mean_estimate", "picks_truly_better", "mc_error_picks",
               "significant_plain", "significant_wrong_plain", "significant_train", "significant_wrong_train"]], 4)
    show("MAIN configurations, differences of two methods (Qini): coverage and width",
         part[["coverage_a_plain", "coverage_a_half", "coverage_a_train", "coverage_b_plain", "coverage_b_train",
               "width_plain", "width_train"]], 4)
    sizes = sorted(pairs["n_test"].unique())
    part = pairs[(pairs["metric"] == "qini") & (pairs["n_test"] == sizes[len(sizes) // 2])
                 & pairs["pair"].isin(["T-LR - Response-LR", "T-LR - T-GB"])]
    show(f"ALL configurations, differences of two methods (Qini), n_test = {sizes[len(sizes) // 2]}",
         part.set_index(CONFIG + ["pair"])[["true_difference", "picks_truly_better", "significant_plain",
                                            "significant_wrong_plain", "coverage_b_plain", "coverage_b_train"]], 4)

beta = read(REPORTS, "bank_beta.csv")
if beta is not None and coverage is not None:
    plain = coverage[coverage["interval"] == "plain"][CONFIG + ["n_test", "method", "metric", "coverage_a", "mean_width"]]
    both = beta.merge(plain, on=CONFIG + ["n_test", "method", "metric"], suffixes=("_beta", "_plain"))
    both = both[both["main"] & (both["method"] == GROUP) & both["metric"].isin(["uplift_at_10", "uplift_at_30"])]
    show("MAIN configurations, average over uplift methods, uplift in the top group: "
         "Bayesian (Beta) interval against the plain bootstrap",
         both.set_index(["scenario", "metric", "n_test"])[
             ["coverage_a_beta", "coverage_a_plain", "coverage_b", "mean_width_beta", "mean_width_plain"]], 3)

nb = read(REPORTS, "bank_nb.csv")
if nb is not None:
    part = nb[nb["metric"] == "qini"].set_index(["scenario", "what"])
    show("Nadeau-Bengio interval over random splits of one dataset (Qini)",
         part[["truth", "coverage_corrected", "coverage_naive", "mc_error", "width_corrected", "width_naive", "repetitions"]], 4)

deciles = read(REPORTS, "bank_deciles.csv")
if deciles is not None:
    show("MAIN configurations: mean TRUE effect in ten groups by score (group 1 = highest score)",
         wide(deciles, ["scenario", "method"], "group", "mean_true_effect"), 4)

text = "\n".join(out) + "\n"
(REPORTS / "ALL_REPORTS.txt").write_text(text, encoding="utf-8")
print(f"ALL_REPORTS.txt: {len(text) / 1024:.0f} KB -> {REPORTS / 'ALL_REPORTS.txt'}")
