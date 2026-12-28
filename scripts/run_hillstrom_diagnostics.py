# Diagnostics for part 1: why do the methods behave differently on the two e-mails?
# Run from the repository root:  python scripts/run_hillstrom_diagnostics.py   (about 1 minute)
#
# For both settings (women's e-mail, men's e-mail) the script checks three things:
#   1. the average effect of the e-mail on visits;
#   2. whether the scores of the methods are degenerate: their spread on the test set
#      and their rank correlation with the score of the response model;
#   3. whether the effect differs between customers: the effect in simple subgroups and
#      in five groups ordered by the baseline probability of a visit (training sample only);
#   4. whether the effect grows or falls with the baseline probability of a visit and with
#      two simple measures of customer activity (training sample only).
#
# Saved to results/hillstrom/:
#   diagnostics_effect.csv         - average effect, one row per setting
#   diagnostics_scores.csv         - spread of the scores and correlation with the response model
#   diagnostics_subgroups.csv      - effect in simple subgroups
#   diagnostics_baseline_bins.csv  - effect in groups by baseline probability of a visit
#   diagnostics_trend.csv          - change of the effect per one standard deviation of a characteristic

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklift.metrics import qini_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                       # makes "from src ..." work
from src.data import encode_fold, load_hillstrom, load_hillstrom_rows   # noqa: E402
from src.models import METHODS, fit_predict, logreg        # noqa: E402
from src.runconfig import PUBLIC, pick                     # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 0                    # same base split as in run_hillstrom.py
SUBGROUP_FEATURES = ["mens", "womens", "newbie", "channel", "zip_code", "recency_group"]
N_ROWS = pick(None, None, 5000)     # the smoke run uses a small random part of the data
OUT = PUBLIC / "hillstrom"
OUT.mkdir(parents=True, exist_ok=True)


def effect(y, t):
    """Effect of the e-mail in one group of customers: visit rate with e-mail minus without."""
    y1, y0 = y[t == 1], y[t == 0]
    p1, p0 = y1.mean(), y0.mean()
    se = np.sqrt(p1 * (1 - p1) / len(y1) + p0 * (1 - p0) / len(y0))     # standard error of the difference
    return {"n_treated": len(y1), "n_control": len(y0),
            "rate_control": p0, "rate_treated": p1, "effect": p1 - p0, "se": se}


def effect_trend(y, t, z):
    """How the effect changes with a customer characteristic z.

    A straight-line model y = a + b*t + c*z + d*t*z is fitted, with z scaled to mean 0 and
    standard deviation 1. The answer is d: by how much the effect of the e-mail changes when z
    grows by one standard deviation. Its standard error allows for unequal noise (robust formula).
    """
    z = (z - z.mean()) / z.std()
    A = np.column_stack([np.ones(len(y)), t, z, t * z])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - A @ coef
    inv = np.linalg.inv(A.T @ A)
    cov = inv @ (A.T * resid ** 2) @ A @ inv
    return {"slope": coef[3], "se": np.sqrt(cov[3, 3])}


effect_rows, score_rows, subgroup_rows, bin_rows, trend_rows = [], [], [], [], []
for setting in ["womens", "mens"]:
    X, y, t = load_hillstrom(treatment=setting, n_rows=N_ROWS)
    rows = load_hillstrom_rows(treatment=setting, n_rows=N_ROWS)
    rows["recency_group"] = pd.cut(rows["recency"], [0, 3, 6, 9, 12],
                                   labels=["01-03", "04-06", "07-09", "10-12"]).astype(str)

    # 1. average effect on all customers of the setting
    effect_rows.append({"setting": setting, **effect(y, t)})

    # the same base split as in the main experiment
    strata = t * 2 + y
    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.3,
                                           random_state=SEED, stratify=strata)
    X_tr, y_tr, t_tr = X.iloc[idx_train], y[idx_train], t[idx_train]
    X_te, y_te, t_te = X.iloc[idx_test], y[idx_test], t[idx_test]

    # 2. are the scores degenerate? spread and rank correlation with the response model
    scores = {m: fit_predict(m, X_tr, y_tr, t_tr, X_te, seed=SEED) for m in METHODS}
    for m in METHODS:
        s = scores[m]
        score_rows.append({
            "setting": setting, "method": m,
            "score_sd": s.std(), "score_min": s.min(), "score_max": s.max(),
            "n_unique": len(np.unique(np.round(s, 10))),
            "corr_with_response": spearmanr(s, scores["Response-LR"])[0],
            "qini": qini_auc_score(y_te, s, t_te),
        })

    # 3a. effect in simple subgroups, training sample only
    train_rows = rows.iloc[idx_train]
    for feature in SUBGROUP_FEATURES:
        for level, part in train_rows.groupby(feature):
            subgroup_rows.append({"setting": setting, "feature": feature, "level": str(level),
                                  **effect(part["y"].to_numpy(), part["t"].to_numpy())})

    # 3b. effect by baseline probability of a visit, training sample only.
    #     The baseline model is trained on control customers. To score a customer we use
    #     a model that has not seen this customer (5 parts, each scored by the other four).
    baseline = np.zeros(len(idx_train))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fit_idx, score_idx in folds.split(X_tr, strata[idx_train]):
        control = fit_idx[t_tr[fit_idx] == 0]
        fit_x, pred_x = encode_fold(X_tr.iloc[control], X_tr.iloc[score_idx])
        model = logreg().fit(fit_x, y_tr[control])
        baseline[score_idx] = model.predict_proba(pred_x)[:, 1]
    groups = pd.qcut(baseline, 5, labels=[1, 2, 3, 4, 5]).astype(int)       # 1 = lowest baseline
    for g in range(1, 6):
        inside = groups == g
        bin_rows.append({"setting": setting, "baseline_group": g,
                         "mean_baseline": baseline[inside].mean(),
                         **effect(y_tr[inside], t_tr[inside])})
    # 4. does the effect grow or fall with the baseline probability and with customer activity?
    characteristics = {
        "baseline probability of a visit": baseline,
        "spending in the last year (log)": np.log(train_rows["history"].to_numpy()),
        "months since the last purchase": train_rows["recency"].to_numpy().astype(float),
    }
    for name, z in characteristics.items():
        trend_rows.append({"setting": setting, "characteristic": name, **effect_trend(y_tr, t_tr, z)})
    print(f"{setting}: done")

effects = pd.DataFrame(effect_rows)
score_table = pd.DataFrame(score_rows)
subgroups = pd.DataFrame(subgroup_rows)
bins = pd.DataFrame(bin_rows)
trend = pd.DataFrame(trend_rows)
trend["z"] = trend["slope"] / trend["se"]            # slope in standard errors
effects.to_csv(OUT / "diagnostics_effect.csv", index=False)
score_table.to_csv(OUT / "diagnostics_scores.csv", index=False)
subgroups.to_csv(OUT / "diagnostics_subgroups.csv", index=False)
bins.to_csv(OUT / "diagnostics_baseline_bins.csv", index=False)
trend.to_csv(OUT / "diagnostics_trend.csv", index=False)

pd.set_option("display.width", 200)
print("\n1. Average effect:\n" + effects.round(4).to_string(index=False))
print("\n2. Scores on the test set:\n" + score_table.round(4).to_string(index=False))
print("\n3a. Effect in subgroups (training sample):\n" + subgroups.round(4).to_string(index=False))
print("\n3b. Effect by baseline probability of a visit (training sample):\n"
      + bins.round(4).to_string(index=False))
print("\n4. Change of the effect per one standard deviation of a characteristic (training sample):\n"
      + trend.round(4).to_string(index=False))
print(f"\nTables are in {OUT}")
