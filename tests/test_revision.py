"""Regression checks with invented records. No downloads or private inputs."""
import sys
import tempfile
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.bank import build_dataset, load_client_month
from src.data import encode_fold, load_hillstrom
from src.models import fit_predict
from src.intervals import nadeau_bengio
from scripts.prepare_data import build, historical_cap
from scripts.revalidate import splits


def test_unseen_reference():
    train = pd.DataFrame(dict(channel=["web","shop","web"], n=[1,2,3]))
    test = pd.DataFrame(dict(channel=["a_new","web"],n=[100,99]))
    a,b = encode_fold(train,test)
    assert list(a)==list(b)==["n","channel_web"]
    assert b.channel_web.tolist()==[0.,1.]


def test_treated_only():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(dict(a=rng.normal(size=200), b=["x","y"]*100))
    y = rng.integers(0,2,200)
    t = np.arange(200)%2
    s = fit_predict("Response-treated",x,y,t,x)
    y[t==0] = 1-y[t==0]
    np.testing.assert_array_equal(s,fit_predict("Response-treated",x,y,t,x))


def test_combined():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"example.csv"
        pd.DataFrame(dict(segment=["Mens E-Mail","No E-Mail","Womens E-Mail"],
            visit=[0,0,1],conversion=[0,0,0],spend=[0,0,0],client_id=[8,9,10],recency=[3,5,7])).to_csv(path,index=False)
        x,y,t = load_hillstrom(path,"combined")
        assert list(x)==["recency"] and t.tolist()==[1,0,1]


def test_group_splits():
    ids = np.repeat(np.arange(20),3)
    y = np.arange(60)%2
    out = list(splits(y,y,ids,2,True))
    for tr,te in out:
        assert not set(ids[tr]) & set(ids[te])
    for start in [0,5]:
        assert sorted(np.concatenate([b for a,b in out[start:start+5]]))==list(range(60))


def test_ci():
    d = np.linspace(-.01,.04,50)
    mu,hw = nadeau_bengio(d,4,1)
    assert np.isclose(mu,d.mean())
    assert np.isclose(hw,t_dist.ppf(.975,49)*np.sqrt(.27)*d.std(ddof=1))


def test_cutoff_boundary():
    hist = {pd.Timestamp("2018-12-01"):np.arange(1000.)}
    cap = historical_cap(hist,"2019-01-01")
    hist[pd.Timestamp("2019-01-01")]=np.array([1e10])
    assert historical_cap(hist,"2019-01-01")==cap
    assert historical_cap(hist,"2019-02-01")>cap


def test_end_to_end_time_order():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        date = "2019-04-01"
        raw = pd.DataFrame(dict(client=1, card=1, date=pd.date_range("2018-01-01",date,freq="MS"),
            amt=np.arange(1.,17.), mcc=1, group="food",value="survival"))
        outputs = []
        for i in [0,1]:
            raw.loc[15,"amt"]=16+1e10*i
            raw.loc[15,"group"]="outfit" if i else "food"
            raw.to_csv(root/"tx.csv",index=False)
            out = root/str(i)
            build(root/"tx.csv",out,[date],chunk=4)
            info = json.loads((out/"manifest.json").read_text())
            assert info["2019-01-01"]["cap"] < info[date]["cap"]
            outputs.append(build_dataset(load_client_month(out),date))
        pd.testing.assert_frame_equal(outputs[0][0],outputs[1][0])
        assert outputs[0][1].item()==0 and outputs[1][1].item()==1


def test_selection_uses_inner_scores():
    from scripts.summarize_revision import select_nested
    methods = ["S-GB","T-GB","URF","URF-reg"]
    inner = pd.DataFrame(dict(fold=0,method=methods,inner_qini=[.01,.02,.03,.04]))
    outer = pd.DataFrame(dict(fold=0,repeat=0,method=methods,qini=[.9,.8,.7,.1],
        uplift_at_10=.1,uplift_at_20=.2,uplift_at_30=.3))
    selected = select_nested(inner,outer).set_index("family")
    assert selected.loc["all","selected"]=="URF-reg" and selected.loc["all","qini"]==.1


def test_paired_alignment():
    from scripts.summarize_revision import paired, METRICS
    rows = [dict(method=m,fold=f,repeat=0,n_train=80,n_test=20,
            **{metric:f/10+value for metric in METRICS}) for f in range(5)
            for m,value in [("CT-LR",.2),("Random",.1),("Response-LR",.1),("Response-treated",.1),("T-LR",.1)]]
    result = paired(pd.DataFrame(rows).sample(frac=1,random_state=0))
    assert np.allclose(result.difference,.1) and np.allclose(result.high,result.low)


def test_rank_stability_all_rules():
    from scripts.summarize_revision import rank_stability, METRICS, BASE, TREES
    models = BASE + [name + "-reg" for name in TREES]
    rows = [dict(method=m, repeat=0, fold=i, **{key: float(m in winners) for key in METRICS})
            for i, winners in enumerate([{"URF-reg"}, {"T-LR"}, {"T-LR", "CT-LR"}]) for m in models]
    ranks = pd.DataFrame(rank_stability(pd.DataFrame(rows), "womens"))
    ranks = ranks[ranks.metric == "qini"].set_index("method")
    assert len(ranks) == 11 and ranks.methods.eq(11).all()
    assert ranks.loc["URF-reg", "first_count"] == 1
    assert ranks.loc["T-LR", "first_count"] == 2
    assert ranks.loc["CT-LR", "top_share"] == 1 / 3


def test_archive_uses_matching_splits():
    from scripts.summarize_revision import archived_changes, METRICS
    from src.models import METHODS
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        (path / "hillstrom").mkdir()
        (path / "revision").mkdir()
        data = pd.DataFrame([dict(repeat=i//5, fold=i%5, method=m, **{k: i/100. for k in METRICS})
                             for i in range(50) for m in METHODS])
        data.to_csv(path / "hillstrom" / "cv_metrics.csv", index=False)
        data.loc[0, "qini"] += .001
        data.sample(frac=1, random_state=4).to_csv(path / "revision" / "womens.csv", index=False)
        result = archived_changes(path)
        assert np.isclose(result.loc[METHODS[0], "qini"], .001)
        assert np.isclose(result.to_numpy().sum(), .001)


if __name__=="__main__":
    for key,func in list(globals().items()):
        if key.startswith("test_"):
            func()
            print("passed:",key)
