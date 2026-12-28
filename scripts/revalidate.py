"""Reproduce the revised Hillstrom analysis. No row-level outputs."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold
from sklift.metrics import qini_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_hillstrom, encode_fold
from src.models import METHODS, fit_predict
from src.evaluation import all_metrics

TREES = ["S-GB", "T-GB", "URF"]
BASE = METHODS + ["Response-treated"]
GRID = BASE + [m + "-reg" for m in TREES]
PLAN = {"womens": 10, "grouped": 2, "unique": 2, "combined": 2, "mens": 10}


def dataset(setting):
    arm = setting if setting in ("combined", "mens") else "womens"
    x, y, t = load_hillstrom(treatment=arm)
    groups = x.groupby(list(x), sort=False, dropna=False).ngroup().to_numpy()
    if setting == "unique":
        keep = ~pd.Series(groups).duplicated(keep=False).to_numpy()
        return x.loc[keep].reset_index(drop=True), y[keep], t[keep], groups[keep]
    return x, y, t, groups


def splits(y, t, groups, repeats, grouped=False):
    if grouped:
        ids = np.unique(groups)
        cv = RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=0)
        for a, b in cv.split(ids):
            tr = np.flatnonzero(np.isin(groups, ids[a]))
            te = np.flatnonzero(np.isin(groups, ids[b]))
            assert not np.intersect1d(groups[tr], groups[te]).size
            yield tr, te
    else:
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=0)
        yield from cv.split(y, 2*t+y)


def score_models(x, y, t, tr, te, names, seed, propensity=.5, training=True):
    warnings.filterwarnings("ignore", category=FutureWarning)
    target = np.r_[te, tr] if training else te
    raw_a, raw_b = x.iloc[tr], x.iloc[target]
    a, b = encode_fold(raw_a, raw_b)
    for name in names:
        left, right = (raw_a, raw_b) if name == "Response-treated" else (a, b)
        s = fit_predict(name, left, y[tr], t[tr], right, seed=seed, propensity=propensity)
        if not np.isfinite(s).all() or len(s) != len(target):
            raise ValueError(f"Invalid scores for {name}")
        yield name, s[:len(te)], s[len(te):]


def evaluate(setting, i, tr, te, data):
    x, y, t, groups = data
    names = GRID if setting == "womens" else BASE
    rows = []
    overlap = np.isin(groups[te], groups[tr]).sum()
    for name, val, fitted in score_models(x, y, t, tr, te, names, i,
                                         2/3 if setting == "combined" else .5):
        rows.append(dict(setting=setting, repeat=i//5, fold=i%5, method=name,
                         n_train=len(tr), n_test=len(te), matching_rows=overlap,
                         train_qini=qini_auc_score(y[tr], fitted, t[tr]),
                         **all_metrics(y[te], val, t[te])))
    return rows


def nested(i, tr, te, data):
    x, y, t, _ = data
    inner = StratifiedKFold(3, shuffle=True, random_state=100+i)
    criteria = {name: [] for name in GRID if name != "Random"}
    for j, (a, b) in enumerate(inner.split(tr, 2*t[tr]+y[tr])):
        for name, val, _ in score_models(x, y, t, tr[a], tr[b], criteria, 1000+3*i+j, training=False):
            criteria[name].append(qini_auc_score(y[tr[b]], val, t[tr[b]]))
    return [dict(fold=i, method=k, inner_qini=np.mean(v)) for k,v in criteria.items()]


def placebo(i, data):
    x, y, t, _ = data
    if i:
        t = np.random.default_rng(7464+i).permutation(t)
    out = []
    for j, (tr,te) in enumerate(KF_FIXED.split(x)):
        for name, s, _ in score_models(x, y, t, tr, te, ["T-LR", "CT-LR"], j, training=False):
            out.append(dict(permutation=i, fold=j, method=name, qini=qini_auc_score(y[te],s,t[te])))
    return out


from sklearn.model_selection import KFold
KF_FIXED = KFold(5, shuffle=True, random_state=614)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", nargs="+", choices=[*PLAN, "nested", "placebo"],
                        default=["womens","unique","grouped","nested","combined","placebo","mens"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    out = ROOT / ("results_quick" if args.quick else "results") / "revision"
    out.mkdir(exist_ok=True, parents=True)
    with Parallel(n_jobs=args.jobs, return_as="generator", batch_size=1) as pool:
        for setting in args.only:
            data = dataset(setting)
            x,y,t,g = data
            print(setting, len(x), "rows", len(np.unique(g)), "profiles", flush=True)
            folds = list(splits(y,t,g,1 if args.quick else PLAN.get(setting,1),setting=="grouped"))
            if setting == "nested":
                tasks = [delayed(nested)(i,a,b,data) for i,(a,b) in enumerate(folds)]
            elif setting == "placebo":
                tasks = [delayed(placebo)(i,data) for i in range(4 if args.quick else 100)]
            else:
                tasks = [delayed(evaluate)(setting,i,a,b,data) for i,(a,b) in enumerate(folds)]
            rows = []
            for j, batch in enumerate(pool(tasks),1):
                rows.extend(batch)
                if j%5 == 0 or j == len(tasks):
                    print(setting, j, "/", len(tasks), flush=True)
            pd.DataFrame(rows).to_csv(out / f"{setting}.csv", index=False)


if __name__ == "__main__":
    main()
