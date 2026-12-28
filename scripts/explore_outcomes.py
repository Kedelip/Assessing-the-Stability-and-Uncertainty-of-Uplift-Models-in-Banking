# Part 2, exploration: which outcome and which campaign date to use in the semi-synthetic experiment?
# Run locally:  python scripts/explore_outcomes.py                 (looks for client_month in Desktop/NIR_data)
#          or:  python scripts/explore_outcomes.py path/to/client_month.csv.gz
# Takes 1-3 minutes.
#
# The script prints and saves summary numbers only: counts, shares and AUC. No rows with customers.
# Shares for groups of fewer than 50 customers are not shown. The report is saved next to the data,
# outside the repository: NIR_data/outcome_report.txt
#
# Idea. We pretend that a campaign starts on a candidate date. Customer features come from
# the 12 months before the date, the outcome is observed in the window after it (1 or 3 months).
# For every date, window and candidate outcome the report shows:
#   share       - share of customers with outcome = 1 when there is no campaign (base rate);
#   low / high  - the same share among the least active and the most active third of customers;
#   auc         - how well the outcome is predicted from the history (0.5 = not at all, 1 = perfectly).
# A convenient outcome is neither rare nor almost universal, and is predictable, but not perfectly.

import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Candidate campaign dates. The spring 2020 lockdown falls into neither the outcome window
# nor the last months of the history for any of them.
DATES = ["2019-04-01", "2019-07-01", "2019-10-01", "2021-04-01", "2021-07-01", "2021-10-01"]
WINDOWS = [1, 3]      # length of the outcome window, months
HISTORY = 12          # length of the history used for features, months
MIN_GROUP = 50        # numbers for groups smaller than this are hidden
SEED = 0


def find_data():
    """Path to the customer x month table made by prepare_data.py."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    home = os.path.expanduser("~")
    for desktop in ["Desktop", "OneDrive/Desktop", "OneDrive/Рабочий стол", "Рабочий стол"]:
        for name in ["client_month.parquet", "client_month.csv.gz", "client_month.csv"]:
            path = os.path.join(home, desktop, "NIR_data", name)
            if os.path.isfile(path):
                return path
    sys.exit("client_month not found. Pass the path: python scripts/explore_outcomes.py <path>")


path = find_data()
cm = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, parse_dates=["month"])
cm["active_months"] = (cm["n_tx"] > 0).astype(int)                # 1 if the customer bought anything this month
GROUPS = [c for c in cm.columns if c.startswith("grp_") and c != "grp_other"]   # named spending groups
TOTALS = ["n_tx", "amt_sum", "n_days", "active_months"] + GROUPS

lines = []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    lines.append(text)


def totals(start, months):
    """Totals per customer over the months [start, start + months)."""
    end = start + pd.DateOffset(months=months)
    part = cm[(cm["month"] >= start) & (cm["month"] < end)]
    return part.groupby("client")[TOTALS].sum()


def share(flags):
    """Share of ones; hidden if the group is too small."""
    return flags.mean() if len(flags) >= MIN_GROUP else np.nan


def auc(X, y):
    """How well a simple model predicts the outcome for customers it has not seen (5 parts)."""
    if min(y.sum(), len(y) - y.sum()) < MIN_GROUP:
        return np.nan
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    parts = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    predicted = cross_val_predict(model, X, y, cv=parts, method="predict_proba")[:, 1]
    return roc_auc_score(y, predicted)


first_month, last_month = cm["month"].min(), cm["month"].max()
general_rows, first_rows, date_rows = [], [], []
for date_text in DATES:
    date = pd.Timestamp(date_text)
    label = date.strftime("%Y-%m")
    if date - pd.DateOffset(months=HISTORY) < first_month:
        log(f"{label}: skipped, not enough history")
        continue

    history = totals(date - pd.DateOffset(months=HISTORY), HISTORY)
    recent = totals(date - pd.DateOffset(months=3), 3)

    # customers who could be targeted: at least one purchase in the 12 months before the date
    eligible = history.index[history["n_tx"] > 0]
    history, recent = history.loc[eligible], recent.loc[eligible]
    date_rows.append({"date": label, "customers": cm["client"].nunique(), "eligible": len(eligible),
                      "bought_in_last_3_months": int((recent["n_tx"] > 0).sum()),
                      "median_purchases_per_month": round(history["n_tx"].median() / HISTORY, 1)})

    # features from the history: activity in 12 and in 3 months, spending by group
    X = pd.concat([history[TOTALS], recent[["n_tx", "amt_sum"]].add_suffix("_recent")], axis=1)
    X = np.log1p(X.clip(lower=0))
    # three equal groups by the number of purchases in the history
    activity = pd.qcut(history["n_tx"].rank(method="first"), 3, labels=["low", "mid", "high"])

    for window in WINDOWS:
        if date + pd.DateOffset(months=window) - pd.DateOffset(months=1) > last_month:
            continue
        after = totals(date, window).loc[eligible]
        spend_before = history["amt_sum"] / HISTORY          # own average monthly spending
        spend_after = after["amt_sum"] / window
        new_group = (after[GROUPS] > 0) & (history[GROUPS] <= 0)   # bought in a group not used before

        outcomes = {
            "any_purchase": after["n_tx"] > 0,
            "spend_above_own_average": spend_after > spend_before,
            "spend_1.5x_own_average": spend_after > 1.5 * spend_before,
            "new_group": new_group.any(axis=1),
            **{"buys_" + g[4:]: after[g] > 0 for g in GROUPS},
        }
        for name, flags in outcomes.items():
            y = flags.astype(int)
            general_rows.append({"window": window, "outcome": name, "date": label,
                                 "share": share(y), "low": share(y[activity == "low"]),
                                 "high": share(y[activity == "high"]), "auc": auc(X, y)})

        # cross-sell view: customers without purchases in the group in the history
        for g in GROUPS:
            without = history[g] <= 0
            enough = without.sum() >= MIN_GROUP
            first_rows.append({"window": window, "group": g[4:], "date": label,
                               "without": int(without.sum()) if enough else np.nan,
                               "first_purchase": share((after.loc[without, g] > 0).astype(int))})
    print(f"{label}: done")

general, first = pd.DataFrame(general_rows), pd.DataFrame(first_rows)
pd.set_option("display.width", 200)


def table(frame, rows, value, digits):
    """Rows = outcomes or groups, columns = candidate dates."""
    wide = frame.pivot(index=rows, columns="date", values=value)
    wide = wide.reindex(frame[rows].drop_duplicates())           # keep the order of the script
    return wide.to_string(na_rep="-", float_format=lambda v: f"{v:.{digits}f}")


log("Data period:", first_month.date(), "-", last_month.date())
log("Customers that could be targeted = at least one purchase in the 12 months before the date.")
log("\nCandidate dates:\n" + pd.DataFrame(date_rows).to_string(index=False))

TITLES = {"share": "share of customers with outcome = 1 (base rate)",
          "low": "the same share in the least active third of customers",
          "high": "the same share in the most active third of customers",
          "auc": "AUC of predicting the outcome from the history"}
for window in WINDOWS:
    part = general[general["window"] == window]
    for value, title in TITLES.items():
        log(f"\nOutcome window {window} month(s): {title}\n" + table(part, "outcome", value, 3))
    part = first[first["window"] == window]
    log(f"\nOutcome window {window} month(s): customers without purchases in the group in the history\n"
        + table(part, "group", "without", 0))
    log(f"\nOutcome window {window} month(s): share of them who bought in the group in the window\n"
        + table(part, "group", "first_purchase", 3))

report = os.path.join(os.path.dirname(path), "outcome_report.txt")
with open(report, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\nReport saved:", report)
