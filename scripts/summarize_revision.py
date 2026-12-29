"""Calculate paired intervals, rank stability, nested results and permutation summaries."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.intervals import nadeau_bengio

METRICS = ["qini","uplift_at_10","uplift_at_20","uplift_at_30"]
TREES = ["S-GB","T-GB","URF"]
BASE = ["Random","Response-LR","Response-treated","CT-LR","T-LR"]+TREES
KEY = ["repeat","fold"]
PAIRS = [("CT-LR",m) for m in ["Random","Response-LR","Response-treated","T-LR"]]
PAIRS += [(m+"-reg",m) for m in TREES] + [("CT-LR","URF-reg")]


def paired(df):
    rows = []
    sizes = df.groupby(KEY)[["n_train","n_test"]].first()
    ratio = (sizes.n_test/sizes.n_train).mean()
    for metric in METRICS:
        wide = df.pivot(index=KEY,columns="method",values=metric)
        for a,b in PAIRS:
            if a not in wide or b not in wide:
                continue
            d = (wide[a]-wide[b]).to_numpy()
            if not np.isfinite(d).all():
                raise ValueError(f"Incomplete pair {a}/{b}")
            mean, half = nadeau_bengio(d,1,ratio)
            rows.append(dict(metric=metric,first=a,second=b,splits=len(d),ratio=ratio,
                             difference=mean,low=mean-half,high=mean+half))
    return pd.DataFrame(rows)


def select_nested(inner,outer):
    """Select by mean inner Qini. The first repeat's precomputed fits supply outer predictions."""
    rows=[]
    for fold, part in inner.groupby("fold"):
        for family in TREES+["all"]:
            eligible = part if family=="all" else part[part.method.isin([family,family+"-reg"])]
            winner = eligible.loc[eligible.inner_qini.idxmax()]
            obs = outer[(outer.repeat==0)&(outer.fold==fold)&(outer.method==winner.method)]
            assert len(obs)==1
            rows.append(dict(fold=fold,family=family,selected=winner.method,inner_qini=winner.inner_qini,
                             **obs.iloc[0][METRICS].to_dict()))
    return pd.DataFrame(rows)


def rank_stability(part, label):
    rows = []
    for metric in METRICS:
        values = part.pivot(index=KEY, columns="method", values=metric)
        if values.isna().any().any():
            raise ValueError(f"Incomplete ranking for {label}")
        ranks = values.rank(axis=1, ascending=False)
        wins = values.eq(values.max(axis=1), axis=0).sum()
        means = values.mean()
        mean_ranks = means.rank(ascending=False)
        for method in values.columns:
            rows.append(dict(setting=label, metric=metric, method=method, mean=means[method],
                             rank_by_mean=mean_ranks[method], mean_rank=ranks[method].mean(),
                             rank_sd=ranks[method].std(), methods=len(values.columns),
                             splits=len(values), first_count=int(wins[method]),
                             top_share=wins[method] / len(values)))
    return rows


def archived_changes(archive):
    keys = KEY + ["method"]
    original = pd.read_csv(archive / "hillstrom" / "cv_metrics.csv")
    comparison = pd.read_csv(archive / "revision" / "womens.csv")
    a, b = (frame.set_index(keys)[METRICS].sort_index()
            for frame in (original, comparison))
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Duplicate method and split in archived results")
    if len(a) != 350 or not a.index.isin(b.index).all():
        raise ValueError("Expected 350 matched scores in the archived results")
    change = (a - b.loc[a.index]).abs()
    if not np.isfinite(change.to_numpy()).all():
        raise ValueError("Missing or non-finite archived score")
    return change.groupby("method").max()


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--archive", type=Path, help="Results directory from commit cb946b4")
    args = parser.parse_args()
    quick = args.quick
    if args.archive is not None:
        if args.archive.resolve() == (ROOT / "results").resolve():
            parser.error("--archive must point to a separate historical results directory")
        historical = archived_changes(args.archive)
    out = ROOT/("results_quick" if quick else "results")/"revision"
    tables, intervals, ranks = [], [], []
    for setting, repeats in [("womens",10),("mens",10),("combined",2),("unique",2),("grouped",2)]:
        df = pd.read_csv(out/f"{setting}.csv")
        if setting=="womens":
            outer = df.copy()
        expected = set(BASE + ([m+"-reg" for m in TREES] if setting=="womens" else []))
        assert not df.duplicated(KEY+["method"]).any()
        assert len(df.groupby(KEY))==5*(1 if quick else repeats)
        assert all(set(g.method)==expected for _,g in df.groupby(KEY))
        assert np.isfinite(df[METRICS+["train_qini","auuc"]]).all().all()
        if setting in ("unique","grouped"):
            assert df.matching_rows.max()==0
        if setting=="womens":
            # Compare identical numbers of repeats when testing profile handling.
            subsets = [(setting,df),("reference10",df[df.repeat<2])]
        else:
            subsets = [(setting,df)]
        for label,part in subsets:
            part = part.assign(gap=part.train_qini-part.qini)
            summary = part.groupby("method")[["train_qini","gap","auuc",*METRICS]].agg(["mean","std"])
            summary.columns = ["_".join(c) for c in summary.columns]
            tables.append(summary.reset_index().assign(setting=label,splits=len(part.groupby(KEY)),
                rows=int(part.n_train.iloc[0]+part.n_test.iloc[0]),
                overlap_rate=(part.matching_rows/part.n_test).mean()))
            intervals.append(paired(part).assign(setting=label))
            ranks.extend(rank_stability(part, label))
    pd.concat(tables).to_csv(out/"summary.csv",index=False)
    pd.concat(intervals).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(ranks).to_csv(out/"ranks.csv",index=False)
    inner = pd.read_csv(out/"nested.csv")
    assert len(inner)==50 and not inner.duplicated(["fold","method"]).any()
    select_nested(inner,outer).to_csv(out/"nested_outer.csv",index=False)
    per = pd.read_csv(out/"placebo.csv")
    null = per.groupby(["permutation","method"]).qini.mean().unstack()
    assert len(null)==(4 if quick else 100) and (per.groupby(["permutation","method"]).size()==5).all()
    null.to_csv(out/"permutation_means.csv")
    real,shuffled = null.loc[0],null.drop(index=0)
    pd.DataFrame(dict(observed=real,permutations=len(shuffled),null_mean=shuffled.mean(),
            null_sd=shuffled.std(),q025=shuffled.quantile(.025),q975=shuffled.quantile(.975),
            p_upper=(1+(shuffled>=real).sum())/(1+len(shuffled)))).to_csv(out/"null_summary.csv")
    if args.archive is not None:
        historical.to_csv(out / "max_abs_original_change.csv")
    print("Validated",out)


if __name__=="__main__":
    main()
