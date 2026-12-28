# Part 2, step 1: describe the customers and the scenarios before the long simulation.
# Run:  python scripts/run_bank_prepare.py          (add --quick or --smoke for a short run)
#
# Saves summary tables only (no rows with customers) to results_private/reports/:
#   bank_datasets.csv   - one row per campaign date: number of customers, base rate of the
#                         outcome, quality of the baseline model, links between the baseline
#                         probability, customer activity and the segment
#   bank_scenarios.csv  - one row per date and scenario: average true effect, share of
#                         customers with a negative effect, best possible Qini, Qini of an
#                         ideal response model, check that the treatment is assigned at random

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import design                                                     # noqa: E402
from src.bank import BASELINE_LAG, find_client_month, load_client_month, make_fake_client_month, prepare  # noqa: E402
from src.checks import balance_table                                       # noqa: E402
from src.metrics import true_metrics                                       # noqa: E402
from src.runconfig import MODE, PRIVATE                                    # noqa: E402
from src.semisynth import draw_outcomes, effect_functions, true_effect     # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
OUT = PRIVATE / "reports"
OUT.mkdir(parents=True, exist_ok=True)

cm = make_fake_client_month() if MODE == "smoke" else load_client_month(find_client_month())
all_configs = [cfg for part in ["A", "B", "C"] for cfg in design.configs(part)]

dataset_rows, scenario_rows, seen = [], [], set()
for date in dict.fromkeys(cfg["date"] for cfg in all_configs):
    data = prepare(cm, date)
    y0, rank = data["y0"], data["base_rank"]
    activity = data["X"][:, data["features"].index("n_tx")]
    thirds = np.minimum((rank * 3).astype(int), 2)                # 0 = lowest baseline probability
    dataset_rows.append({
        "date": date, "customers": len(y0), "features": len(data["features"]),
        "train_pool": len(data["train"]), "test_pool": len(data["test"]),
        "base_rate": y0.mean(),
        "baseline_trained_on": str((pd.Timestamp(date) - pd.DateOffset(months=BASELINE_LAG)).date()),
        "baseline_auc": roc_auc_score(y0, data["baseline"]),
        "base_rate_low_third": y0[thirds == 0].mean(), "base_rate_mid_third": y0[thirds == 1].mean(),
        "base_rate_high_third": y0[thirds == 2].mean(),
        "corr_baseline_activity": spearmanr(rank, activity)[0],
        "corr_baseline_segment": spearmanr(rank, data["seg_rank"])[0],
    })

    features = pd.DataFrame(data["X"], columns=data["features"])
    for cfg in all_configs:
        key = (cfg["date"], cfg["scenario"], cfg["strength"], cfg["share"])
        if cfg["date"] != date or key in seen:
            continue
        seen.add(key)
        e, d = effect_functions(cfg["scenario"], cfg["strength"], cfg["share"], rank, data["seg_rank"])
        tau = true_effect(y0, e, d)
        t, y = draw_outcomes(np.random.default_rng(cfg["seed"]), y0, e, d)
        scenario_rows.append({
            "date": date, "scenario": cfg["scenario"], "strength": cfg["strength"], "share": cfg["share"],
            "mean_e": e.mean(), "true_average_effect": tau.mean(),
            "share_positive_effect": (tau > 0).mean(), "share_negative_effect": (tau < 0).mean(),
            "corr_effect_baseline": spearmanr(tau, rank)[0],
            "qini_best_possible": true_metrics(tau, tau)[0],
            "qini_ideal_response_model": true_metrics(tau, rank)[0],
            "observed_effect_one_draw": y[t == 1].mean() - y[t == 0].mean(),
            "max_abs_smd_one_draw": balance_table(features, t)["smd"].abs().max(),
        })

datasets, scenarios = pd.DataFrame(dataset_rows), pd.DataFrame(scenario_rows)
datasets.to_csv(OUT / "bank_datasets.csv", index=False)
scenarios.to_csv(OUT / "bank_scenarios.csv", index=False)
pd.set_option("display.width", 250)
print("Campaign dates:\n" + datasets.round(4).T.to_string())
print("\nScenarios:\n" + scenarios.round(4).to_string(index=False))
print(f"\nTables are in {OUT}")
