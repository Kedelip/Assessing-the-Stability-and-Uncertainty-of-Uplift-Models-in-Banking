# Evaluation of the methods: metrics and repeated cross-validation.
# Shared by the main experiment and the robustness checks, so the protocol is the same.

import warnings

import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold
from sklift.metrics import qini_auc_score, uplift_at_k, uplift_auc_score

from src.models import METHODS, fit_predict

METRICS = ["qini", "auuc", "uplift_at_10", "uplift_at_20", "uplift_at_30"]


def all_metrics(y, score, t):
    """All ranking-quality metrics for one set of scores."""
    return {
        "qini": qini_auc_score(y, score, t),
        "auuc": uplift_auc_score(y, score, t),
        "uplift_at_10": uplift_at_k(y, score, t, strategy="overall", k=0.1),
        "uplift_at_20": uplift_at_k(y, score, t, strategy="overall", k=0.2),
        "uplift_at_30": uplift_at_k(y, score, t, strategy="overall", k=0.3),
    }


def _one_split(X, y, t, tr, te, i, n_splits):
    """All methods on one split: train on the rows `tr`, compute the metrics on the rows `te`."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    rows = []
    for m in METHODS:
        score = fit_predict(m, X.iloc[tr], y[tr], t[tr], X.iloc[te], seed=i)
        rows.append({"method": m, "repeat": i // n_splits, "fold": i % n_splits,
                     **all_metrics(y[te], score, t[te])})
    return rows


def cross_validate(X, y, t, n_splits, n_repeats, seed, n_jobs=1):
    """Repeated stratified cross-validation of all methods.

    Returns a table with one row per (method, split) and all metrics on the test part.
    Splits overlap statistically. Separate model fits can be computed in parallel;
    the result does not depend on n_jobs.
    """
    strata = t * 2 + y        # 4 groups by (treatment, outcome): their shares are kept in every part
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    parts = Parallel(n_jobs=n_jobs)(delayed(_one_split)(X, y, t, tr, te, i, n_splits)
                                    for i, (tr, te) in enumerate(cv.split(X, strata)))
    return pd.DataFrame([row for part in parts for row in part])


def summarize(cv_metrics):
    """Mean and standard deviation of every metric over the splits, one row per method."""
    summary = cv_metrics.groupby("method")[METRICS].agg(["mean", "std"]).loc[METHODS]
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()
