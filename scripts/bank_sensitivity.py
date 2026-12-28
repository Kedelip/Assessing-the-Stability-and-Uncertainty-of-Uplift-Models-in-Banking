"""Compare old and historical caps using aligned semi-synthetic draws. Local only."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.bank import DATES, build_dataset, load_client_month, prepare
from src.design import make
from src.models import METHODS, fit_predict
from src.metrics import METRICS, true_metrics
from src.semisynth import SCENARIOS, draw_outcomes
from src.simulation import pool_arrays


def trial(pair, date, scenario, rep):
    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = make(scenario, date=date)
    rows = []
    for version, data in zip(("legacy","historical"),pair):
        pools = pool_arrays(data,cfg)
        train,test = pools["train"],pools["test"]
        rng = np.random.default_rng([cfg["seed"],rep])
        idx = rng.integers(0,len(train["y0"]),cfg["n_train"])
        t,y = draw_outcomes(rng,train["y0"][idx],train["e"][idx],train["d"][idx])
        for method in METHODS+["Response-treated"]:
            s = fit_predict(method,train["X"][idx],y,t,test["X"],seed=rep)
            if not np.isfinite(s).all():
                raise ValueError(method)
            rows.append(dict(date=date,scenario=scenario,rep=rep,version=version,method=method,
                             **dict(zip(METRICS,true_metrics(test["tau"],s)))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy",required=True,type=Path)
    parser.add_argument("--data",type=Path,default=ROOT/"results_private"/"panels")
    parser.add_argument("--output",type=Path,default=ROOT/"results_private"/"sensitivity")
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--reps",type=int,default=10)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    old = (pd.read_parquet(args.legacy) if args.legacy.suffix == ".parquet"
           else pd.read_csv(args.legacy,parse_dates=["month"]))
    new = load_client_month(args.data)
    checks, results = [], []
    with Parallel(n_jobs=args.jobs, batch_size=1) as pool:
        for date in DATES:
            a,b = (build_dataset(panel,date)[0] for panel in [old,new])
            if not a.index.equals(b.index) or not a.columns.equals(b.columns):
                raise ValueError("Different cohorts or features")
            pair = [prepare(panel,date) for panel in [old,new]]
            for field in ("y0","train","test"):
                np.testing.assert_array_equal(pair[0][field],pair[1][field])
            checks.append(dict(date=date, n=len(a), changed_rows=(~np.isclose(a,b,rtol=0,atol=1e-10)).any(1).sum(),
                mean_abs_baseline_shift=np.abs(pair[0]["baseline"]-pair[1]["baseline"]).mean()))
            print("Matched",date,flush=True)
            batches=pool(delayed(trial)(pair,date,s,r) for s in SCENARIOS for r in range(args.reps))
            results.extend(row for batch in batches for row in batch)
            pd.DataFrame(checks).to_csv(args.output/"features.csv",index=False)
            raw = pd.DataFrame(results)
            raw.to_csv(args.output/"draws.csv",index=False)
            keys = ["date","scenario","method","rep"]
            wide = raw.set_index(keys+["version"])[METRICS].unstack("version")
            delta = wide.xs("historical",level=1,axis=1)-wide.xs("legacy",level=1,axis=1)
            delta.groupby(level=keys[:3]).agg(["mean","std","count"]).to_csv(args.output/"paired_changes.csv")
            print("Finished",date,flush=True)


if __name__ == "__main__":
    main()
