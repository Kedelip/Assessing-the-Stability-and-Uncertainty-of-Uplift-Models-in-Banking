# Loading the Hillstrom data and defining the task for part 1.

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent        # repository root
HILLSTROM_PATH = Path(os.environ.get("HILLSTROM_CSV", ROOT / "data" / "hillstrom.csv"))

# Which e-mail is treated as the treatment. The main setting is "womens";
# "mens" is used only as a robustness check.
TREATMENTS = {"womens": "Womens E-Mail", "mens": "Mens E-Mail"}
OUTCOME_COLUMNS = ["segment", "visit", "conversion", "spend"]   # known only after the mailing


def load_hillstrom_rows(path=HILLSTROM_PATH, treatment="womens", n_rows=None):
    """Raw rows of the chosen setting: customers with the chosen e-mail or with no e-mail.

    Two columns are added: t (1 = received the chosen e-mail, 0 = no e-mail)
    and y (1 = visited the site within two weeks after the mailing).
    n_rows: keep only a random part of the data (used by the smoke run to be fast).
    """
    df = pd.read_csv(path)
    if n_rows is not None:
        df = df.sample(n_rows, random_state=0)
    arms = list(TREATMENTS.values()) if treatment == "combined" else [TREATMENTS[treatment]]
    keep = [*arms, "No E-Mail"]              # the other e-mail is not used
    df = df[df["segment"].isin(keep)].reset_index(drop=True)
    df["t"] = df["segment"].isin(arms).astype(int)
    df["y"] = df["visit"].astype(int)
    return df


def load_hillstrom(path=HILLSTROM_PATH, treatment="womens", drop_features=(), n_rows=None):
    """Task: one e-mail versus no e-mail, outcome = visit.

    treatment     - "womens" (main setting) or "mens" or "combined" (either email);
    drop_features - names of raw feature columns to leave out, e.g. ("history_segment",).

    Returns:
      X - table of customer features (raw, encoded only after splitting),
      y - outcome: 1 if the customer visited the site within two weeks after the mailing,
      t - treatment: 1 = received the chosen e-mail, 0 = received no e-mail.
    """
    df = load_hillstrom_rows(path, treatment, n_rows)
    t = df["t"].to_numpy()
    y = df["y"].to_numpy()

    # drop the treatment and all outcomes: they are known only after the mailing
    predictors = ["recency", "history_segment", "history", "mens", "womens",
                  "zip_code", "newbie", "channel"]
    # Preserve the source column order for legacy tie handling. Ignore IDs and extra columns.
    features = df.loc[:, [col for col in df if col in predictors]].drop(columns=list(drop_features))
    if features.empty:
        raise ValueError("No Hillstrom predictors found")
    return features, y, t


def encode_fold(train, test):
    """Learn levels and reference categories on training rows. Unseen levels map to reference."""
    train, test = train.copy(), test.copy()
    for col in train.select_dtypes(exclude="number"):
        levels = sorted(train[col].dropna().unique())
        train[col] = pd.Categorical(train[col], categories=levels)
        test[col] = pd.Categorical(test[col], categories=levels)
    return tuple(pd.get_dummies(x, drop_first=True).astype(float) for x in (train, test))
