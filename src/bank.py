# Part 2, data side: from the "customer x month" table (made by scripts/prepare_data.py)
# to a table "one row per customer" for a campaign that starts on a given date.
#
#   features - what is known before the date: activity and spending in the 12 months before;
#   y0       - outcome without any campaign, taken from the real data of the month after
#              the date: 1 if the customer bought in a NEW GROUP, i.e. made a purchase in at
#              least one of the named spending groups in which they had no purchases in the
#              12 months before the date (the group "other" is not counted);
#   baseline - probability of y0 = 1 predicted by a model that was trained on an EARLIER
#              period (campaign date minus 3 months), so it never sees the outcomes it is
#              later compared with;
#   segment  - share of spending on clothes in the history; used by one of the scenarios.
#
# The bank data are not public. Nothing in this file prints or saves rows with customers.

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.models import logreg
from src.runconfig import option

HISTORY = 12                  # months of history used for features
WINDOW = 1                    # months in which the outcome is observed
RECENT = 3                    # "recent activity" = last 3 months of the history
BASELINE_LAG = 3              # the baseline model is trained on the date 3 months earlier
SEGMENT_GROUP = "grp_outfit"  # spending group that defines the segment
MAIN_DATE = "2019-10-01"
DATES = ["2019-10-01", "2019-04-01", "2019-07-01", "2021-10-01"]   # main date first


def find_client_month():
    """Only accept historical panels. A single globally clipped table is unsafe."""
    path = Path(option("--data") or Path(__file__).resolve().parents[1]/"results_private"/"panels")
    if not (path/"manifest.json").is_file():
        raise FileNotFoundError("Run prepare_data.py and pass its output directory via --data")
    return path


def load_client_month(path):
    path = Path(path)
    metadata = json.loads((path/"manifest.json").read_text())
    for key, spec in metadata.items():
        if spec["fit_before"] != key or spec["quantile"] != .999 or not np.isfinite(spec["cap"]):
            raise ValueError("Unsafe clipping metadata")
    return {key:path/f"{key}.csv" for key in metadata}


def panel(cm, date):
    # A DataFrame is used for synthetic tests and the explicit historical comparator.
    if isinstance(cm, dict):
        return pd.read_csv(cm[str(pd.Timestamp(date).date())], parse_dates=["month"])
    return cm


def make_fake_client_month(n_clients=1500, seed=0):
    """Invented table with the same columns as the real one. Only for the smoke run and tests."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2018-01-01", "2022-07-01", freq="MS")
    cm = pd.MultiIndex.from_product([np.arange(n_clients), months],
                                    names=["client", "month"]).to_frame(index=False)
    activity = rng.gamma(2.0, 6.0, n_clients)[cm["client"]]
    cm["n_tx"] = rng.poisson(activity) * (rng.random(len(cm)) > 0.1)
    cm["amt_sum"] = cm["n_tx"] * rng.gamma(2.0, 400.0, len(cm))
    cm["amt_median"] = np.where(cm["n_tx"] > 0, 500.0, np.nan)
    cm["n_days"] = np.minimum(cm["n_tx"], 28)
    cm["n_mcc"] = np.minimum(cm["n_tx"], 9)
    cm["n_cards"] = (cm["n_tx"] > 0).astype(int)
    for name in ["val_self_realization", "val_socialization", "val_survival", "val_other"]:
        cm[name] = cm["amt_sum"] / 4
    groups = {"beauty": .2, "charity": .02, "dwelling": .3, "food": .95, "fun": .3, "health": .4,
              "kids": .1, "misc": .5, "nonfood": .6, "outfit": .3, "remote": .2, "telecom": .5,
              "travel": .08, "other": .3}
    taste = rng.random((n_clients, len(groups)))               # customers differ in what they buy
    for j, (name, p) in enumerate(groups.items()):
        buys = rng.random(len(cm)) < p * 2 * taste[cm["client"], j]
        cm["grp_" + name] = cm["amt_sum"] * buys * 0.1
    return cm


def _totals(cm, start, months, columns):
    """Totals per customer over the months [start, start + months)."""
    end = start + pd.DateOffset(months=months)
    part = cm[(cm["month"] >= start) & (cm["month"] < end)]
    return part.groupby("client")[columns].sum()


def build_dataset(cm, date):
    """One row per customer for a campaign starting on `date`: features, y0, segment score."""
    date = pd.Timestamp(date)
    cm = panel(cm, date)
    cm = cm.assign(active_months=(cm["n_tx"] > 0).astype(int))
    groups = [c for c in cm.columns if c.startswith("grp_")]
    named = [g for g in groups if g != "grp_other"]
    values = [c for c in cm.columns if c.startswith("val_")]
    columns = ["n_tx", "amt_sum", "n_days", "n_mcc", "n_cards", "active_months"] + groups + values

    history = _totals(cm, date - pd.DateOffset(months=HISTORY), HISTORY, columns)
    history = history[history["n_tx"] > 0]                     # customers with purchases in the history
    recent = _totals(cm, date - pd.DateOffset(months=RECENT), RECENT, ["n_tx", "amt_sum"])
    after = _totals(cm, date, WINDOW, named).reindex(history.index).fillna(0)

    X = np.log1p(history.drop(columns="active_months").clip(lower=0))
    X["active_months"] = history["active_months"]
    X["groups_used"] = (history[named] > 0).sum(axis=1)        # in how many named groups the customer buys
    recent = recent.reindex(history.index).fillna(0).clip(lower=0)
    X["n_tx_recent"], X["amt_sum_recent"] = np.log1p(recent["n_tx"]), np.log1p(recent["amt_sum"])

    y0 = ((after[named] > 0) & (history[named] <= 0)).any(axis=1).astype(int)
    segment = history[SEGMENT_GROUP].clip(lower=0) / history["amt_sum"].clip(lower=1e-9)
    return X.astype(float), y0, segment


def rank01(values):
    """Position of every customer in the sorted list, from just above 0 (lowest) to 1 (highest)."""
    return pd.Series(np.asarray(values)).rank(method="first").to_numpy() / len(values)


def prepare(cm, date, seed=0):
    """Everything the experiment needs for one campaign date, as plain arrays."""
    X, y0, segment = build_dataset(cm, date)

    # baseline model: trained on an earlier date, applied to the features of this date
    earlier = pd.Timestamp(date) - pd.DateOffset(months=BASELINE_LAG)
    X_old, y_old, _ = build_dataset(cm, earlier)
    model = logreg().fit(X_old, y_old)
    baseline = model.predict_proba(X[X_old.columns])[:, 1]

    # two pools of customers that never mix: one for training samples, one for test samples
    train, test = train_test_split(np.arange(len(y0)), test_size=0.5, random_state=seed, stratify=y0)
    return {"date": str(pd.Timestamp(date).date()), "features": list(X.columns),
            "X": X.to_numpy(), "y0": y0.to_numpy(), "baseline": baseline,
            "base_rank": rank01(baseline), "seg_rank": rank01(segment),
            "train": train, "test": test}
