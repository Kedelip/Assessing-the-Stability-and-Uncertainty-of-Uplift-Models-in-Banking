# Part 2, the experiment itself: repeat "train the methods, draw a test sample, build the
# intervals" many times and store everything needed to compute coverage afterwards.
#
# One repetition:
#   1. draw a training sample from the training pool, run the campaign on it, train all methods;
#   2. score the WHOLE test pool with every trained model. Because the individual effects are
#      known, this gives the true quality of each trained model ("truth A");
#   3. train every method again on bootstrap copies of the training sample (for the interval
#      that accounts for the spread from training) and score the test pool with these models too;
#   4. for every test size: draw a test sample from the test pool, run the campaign on it,
#      compute the metrics and the standard errors behind the three intervals.
# "Truth B" (average quality of a method over trainings) is the mean of truth A over the
# repetitions; it is computed later, in scripts/summarize_bank.py.

import warnings

import numpy as np

from src.intervals import beta_interval, bootstrap_weights, half_sample_weights
from src.metrics import METRICS, TOP_SHARES, sample_metrics, top_counts, true_metrics
from src.models import METHODS, fit_predict
from src.semisynth import draw_outcomes, effect_functions, true_effect

# pairs of methods compared with each other (first minus second)
PAIRS = [("T-LR", "Response-LR"), ("T-LR", "T-GB"), ("S-GB", "T-GB"), ("URF", "T-LR")]
M, P = len(METHODS), len(PAIRS)
PAIR_INDEX = [(METHODS.index(a), METHODS.index(b)) for a, b in PAIRS]


def all_scores(X, y, t, X_score, seed):
    """Train all methods on (X, y, t) and score X_score. A method that fails gives NaN."""
    scores = np.full((M, len(X_score)), np.nan)
    for m, name in enumerate(METHODS):
        try:
            scores[m] = fit_predict(name, X, y, t, X_score, seed=seed)
        except Exception as error:                               # noqa: BLE001
            scores[m] = np.nan
            print(f"[method failed] {name}: {type(error).__name__}: {error}", flush=True)
    return scores


def metrics_or_nan(y, t, score, weights=None):
    if np.isnan(score).any():
        shape = (len(METRICS),) if weights is None else (len(weights), len(METRICS))
        return np.full(shape, np.nan)
    return sample_metrics(y, t, score, weights)


def pool_arrays(data, cfg):
    """Training pool and test pool for one configuration: features, y0, e(x), d(x), tau."""
    e, d = effect_functions(cfg["scenario"], cfg["strength"], cfg["share"],
                            data["base_rank"], data["seg_rank"])
    pools = {}
    for name in ["train", "test"]:
        i = data[name]
        pools[name] = {"X": data["X"][i], "y0": data["y0"][i], "e": e[i], "d": d[i],
                       "tau": true_effect(data["y0"][i], e[i], d[i])}
    return pools


def one_repetition(pools, cfg, rep):
    """Steps 1-4 from the header for one repetition. Returns a dict of arrays."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    rng = np.random.default_rng([cfg["seed"], rep])
    train, test = pools["train"], pools["test"]
    sizes, K = cfg["test_sizes"], cfg["n_retrain"]

    # 1. training sample and trained methods
    i = rng.integers(0, len(train["y0"]), cfg["n_train"])
    X = train["X"][i]
    t, y = draw_outcomes(rng, train["y0"][i], train["e"][i], train["d"][i])
    scores = all_scores(X, y, t, test["X"], seed=rep)

    # 2. truth A: true quality of every trained model on the whole test pool
    truth = np.stack([true_metrics(test["tau"], s) if not np.isnan(s).any()
                      else np.full(len(METRICS), np.nan) for s in scores])

    # 3. the same methods trained on bootstrap copies of the training sample
    retrained = []
    for k in range(K):
        b = rng.integers(0, cfg["n_train"], cfg["n_train"])
        retrained.append(all_scores(X[b], y[b], t[b], test["X"], seed=1000 * (k + 1) + rep))

    out = {"truth": truth,
           "est": np.full((len(sizes), M, len(METRICS)), np.nan)}
    for key in ["se_boot", "se_half", "sd_train"]:
        out[key] = np.full_like(out["est"], np.nan)
    for key in ["pair_est", "pair_se_boot", "pair_se_half", "pair_sd_train"]:
        out[key] = np.full((len(sizes), P, len(METRICS)), np.nan)
    out["beta_low"] = np.full((len(sizes), M, len(TOP_SHARES)), np.nan)
    out["beta_high"] = np.full_like(out["beta_low"], np.nan)

    # 4. test samples of every size
    for s, n_test in enumerate(sizes):
        j = rng.integers(0, len(test["y0"]), n_test)
        tt, yy = draw_outcomes(rng, test["y0"][j], test["e"][j], test["d"][j])
        w_boot = bootstrap_weights(rng, n_test, cfg["n_boot"])
        w_half = half_sample_weights(rng, n_test, cfg["n_boot"])

        est = np.stack([metrics_or_nan(yy, tt, scores[m][j]) for m in range(M)])
        boot = np.stack([metrics_or_nan(yy, tt, scores[m][j], w_boot) for m in range(M)])
        half = np.stack([metrics_or_nan(yy, tt, scores[m][j], w_half) for m in range(M)])
        again = np.stack([[metrics_or_nan(yy, tt, model[m][j]) for model in retrained]
                          for m in range(M)])                    # methods x retrainings x metrics

        out["est"][s] = est
        out["se_boot"][s] = boot.std(axis=1, ddof=1)
        out["se_half"][s] = half.std(axis=1, ddof=1)
        out["sd_train"][s] = again.std(axis=1, ddof=1) if K > 1 else 0.0
        for p, (a, b) in enumerate(PAIR_INDEX):                  # differences of two methods
            out["pair_est"][s, p] = est[a] - est[b]
            out["pair_se_boot"][s, p] = (boot[a] - boot[b]).std(axis=0, ddof=1)
            out["pair_se_half"][s, p] = (half[a] - half[b]).std(axis=0, ddof=1)
            out["pair_sd_train"][s, p] = (again[a] - again[b]).std(axis=0, ddof=1) if K > 1 else 0.0
        for m in range(M):                                       # Bayesian interval for uplift@k
            if np.isnan(scores[m]).any():
                continue
            for q, share in enumerate(TOP_SHARES):
                low, high = beta_interval(rng, *top_counts(yy, tt, scores[m][j], share))
                out["beta_low"][s, m, q], out["beta_high"][s, m, q] = low, high

    # for figure 8 (first repetition only): mean score and mean true effect in ten groups by score
    if rep == 0:
        deciles = np.full((M, 10, 2), np.nan)
        for m in range(M):
            if not np.isnan(scores[m]).any():
                parts = np.array_split(np.argsort(-scores[m], kind="stable"), 10)
                deciles[m] = [[scores[m][part].mean(), test["tau"][part].mean()] for part in parts]
        out["deciles"] = deciles
    return out


def run_chunk(data, cfg, reps, path):
    """Run several repetitions and save them to one file (so that a stopped run can resume)."""
    pools = pool_arrays(data, cfg)
    results = [one_repetition(pools, cfg, rep) for rep in reps]
    saved = {key: np.stack([r[key] for r in results]) for key in results[0] if key != "deciles"}
    saved["reps"] = np.array(list(reps))
    if "deciles" in results[0]:
        saved["deciles"] = results[0]["deciles"]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **saved)
    tmp.replace(path)                                 # the file appears only when it is complete
    return path.name


def nadeau_bengio_repetition(data, cfg, rep):
    """One repetition for the Nadeau-Bengio interval: metrics on J random splits of one dataset.

    A dataset of n_train + n_test different customers is drawn from all customers and the
    campaign is run on it once. Then it is split J times at random into a training part and a
    test part. For every split the methods are trained on the training part; the metric on the
    test part is what an analyst would see, and the true metric of the same model on all
    customers outside its training part is what it really achieves.
    Returns (observed metrics, true metrics), both splits x methods x metrics.
    """
    warnings.filterwarnings("ignore", category=FutureWarning)
    rng = np.random.default_rng([cfg["seed"], 10_000 + rep])
    n_train, n_test, J = cfg["n_train"], cfg["nb_test"], cfg["nb_splits"]
    e, d = effect_functions(cfg["scenario"], cfg["strength"], cfg["share"],
                            data["base_rank"], data["seg_rank"])
    tau = true_effect(data["y0"], e, d)

    chosen = rng.choice(len(data["y0"]), n_train + n_test, replace=False)
    t, y = draw_outcomes(rng, data["y0"][chosen], e[chosen], d[chosen])

    observed = np.full((J, M, len(METRICS)), np.nan)
    truth = np.full((J, M, len(METRICS)), np.nan)
    for split in range(J):
        order = rng.permutation(n_train + n_test)
        a, b = order[:n_train], order[n_train:]
        scores = all_scores(data["X"][chosen[a]], y[a], t[a], data["X"], seed=rep * 100 + split)
        outside = np.ones(len(data["y0"]), dtype=bool)
        outside[chosen[a]] = False                               # customers the model has not seen
        for m in range(M):
            if not np.isnan(scores[m]).any():
                observed[split, m] = sample_metrics(y[b], t[b], scores[m][chosen[b]])
                truth[split, m] = true_metrics(tau[outside], scores[m][outside])
    return observed, truth


def run_nb_chunk(data, cfg, reps, path):
    results = [nadeau_bengio_repetition(data, cfg, rep) for rep in reps]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, observed=np.stack([r[0] for r in results]),
                        truth=np.stack([r[1] for r in results]), reps=np.array(list(reps)))
    tmp.replace(path)
    return path.name
