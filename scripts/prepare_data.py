"""Build date-specific bank panels from raw transactions. Keep all outputs private."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.bank import DATES, HISTORY, BASELINE_LAG, WINDOW

GROUPS = sorted("food dwelling health outfit travel nonfood telecom misc remote fun beauty kids charity".split()) + ["other"]
VALUES = ["self_realization","socialization","survival","other"]
CUT_FROM = pd.Timestamp("2022-08-01")
CLIP_Q = .999


def clean(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df.date, format="%Y-%m-%d", errors="raise")
    df = df.loc[(df.value != "money") & (df.date < CUT_FROM)].copy()
    if not np.isfinite(df.amt).all():
        raise ValueError("Nonfinite amounts")
    other = ~df.group.isin(GROUPS[:-1])
    df.loc[other, ["group","value"]] = "other"
    for col,levels in [("group",GROUPS),("value",VALUES)]:
        df[col] = pd.Categorical(df[col], categories=levels)
        if df[col].isna().any():
            raise ValueError(f"Unknown category in {col}")
    return df


def historical_cap(amounts, date):
    """Use all eligible purchases strictly before the first day of this task."""
    parts = [a for month, a in amounts.items() if month < pd.Timestamp(date)]
    if not parts:
        raise ValueError("No past purchases for this date")
    return float(np.quantile(np.concatenate(parts), CLIP_Q, overwrite_input=True))


def aggregate(month, df, cap):
    df = df.assign(amt=df.amt.clip(upper=cap))
    base = df.groupby("client").agg(n_tx=("amt","size"), amt_sum=("amt","sum"),
            amt_median=("amt","median"), n_days=("date","nunique"),
            n_mcc=("mcc","nunique"), n_cards=("card","nunique"))
    for col, levels, prefix in [("value",VALUES,"val_"), ("group",GROUPS,"grp_")]:
        tab = df.groupby(["client",col], observed=True).amt.sum().unstack(fill_value=0)
        base = base.join(tab.reindex(columns=levels,fill_value=0).add_prefix(prefix))
    if not np.isclose(base.amt_sum.sum(), df.amt.sum(), atol=.01, rtol=1e-12):
        raise ValueError("Aggregation changed transaction totals")
    return base.assign(month=month).reset_index()


def build(path, output, dates=DATES, chunk=350000):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    dates = {pd.Timestamp(d) for d in dates}
    dates |= {d-pd.DateOffset(months=BASELINE_LAG) for d in dates}
    required = {d: pd.date_range(d-pd.DateOffset(months=HISTORY), periods=HISTORY+WINDOW, freq="MS")
                for d in sorted(dates)}
    if (output/"manifest.json").exists():
        raise FileExistsError("Use a fresh output folder to protect earlier runs")
    # Temporary partitions are written only under the private output directory.
    with tempfile.TemporaryDirectory(dir=output) as temp:
        files, amounts = {}, {}
        for i, block in enumerate(pd.read_csv(path, chunksize=chunk,
                dtype={"client":"int64","card":"int64","amt":"float64","mcc":"int32"})):
            df = clean(block)
            for month, part in df.groupby(df.date.dt.to_period("M")):
                m = month.to_timestamp()
                if m > max(dates):
                    continue
                f = Path(temp)/f"{month}-{i}.pkl"
                part.to_pickle(f)
                files.setdefault(m,[]).append(f)
                amounts.setdefault(m,[]).append(part.amt.to_numpy(copy=True))
        amounts = {m:np.concatenate(a) for m,a in amounts.items()}
        info = {}
        for d, months in required.items():
            if not set(months).issubset(files):
                raise ValueError(f"Incomplete history or outcome window for {d.date()}")
            key = str(d.date())
            cap = historical_cap(amounts, d)
            info[key] = dict(cap=cap, fit_before=key, quantile=CLIP_Q)
            panels = []
            for m in months:
                block = pd.concat([pd.read_pickle(p) for p in files[m]], ignore_index=True)
                panels.append(aggregate(m,block,cap))
            # Sparse panel. build_dataset fills absent customer-months with zero totals.
            pd.concat(panels,ignore_index=True).to_csv(output/f"{key}.csv",index=False)
            print("Built panel", key, flush=True)
        (output/"manifest.json").write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--transactions", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"results_private"/"panels")
    args = parser.parse_args()
    build(args.transactions,args.output)
