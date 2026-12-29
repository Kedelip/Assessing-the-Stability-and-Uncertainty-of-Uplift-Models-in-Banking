# Tests of the own metrics (src/metrics.py). Run:  python tests/test_metrics.py

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import GRID, METRICS, sample_metrics, top_counts, true_metrics   # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)


def make_sample(n=4000, seed=0):
    """Random sample in which a higher score means a larger effect of the treatment."""
    rng = np.random.default_rng(seed)
    score = rng.random(n)
    t = (rng.random(n) < 0.5).astype(int)
    y = (rng.random(n) < 0.1 + 0.2 * score * t).astype(int)
    return y, t, score


def test_hand_example():
    # 20 customers, already sorted by score. Top 10%: one treated with y=1, one control with y=0.
    y = np.array([1, 0] + [0] * 18)
    t = np.array([1, 0] * 10)
    score = -np.arange(20.0)
    values = dict(zip(METRICS, sample_metrics(y, t, score)))
    assert abs(values["uplift_at_10"] - 1.0) < 1e-12          # 1/1 - 0/1
    assert abs(values["uplift_at_20"] - 0.5) < 1e-12          # 1/2 - 0/2
    # uplift at share k/20 for k >= 2 is 1/(k/2) on even k; check qini against the definition
    n_t = np.ceil(np.arange(1, 21) / 2)
    n_c = np.floor(np.arange(1, 21) / 2)
    uplift = np.where(n_c > 0, 1 / n_t, 0.0)
    gain = GRID * uplift
    assert abs(values["qini"] - (gain - GRID * gain[-1]).mean()) < 1e-12


def test_matches_scikit_uplift():
    from sklift.metrics import uplift_at_k
    y, t, score = make_sample()
    ours = dict(zip(METRICS, sample_metrics(y, t, score)))
    for name, k in [("uplift_at_10", 0.1), ("uplift_at_20", 0.2), ("uplift_at_30", 0.3)]:
        theirs = uplift_at_k(y, score, t, strategy="overall", k=k)
        assert abs(ours[name] - theirs) < 1e-12, (name, ours[name], theirs)


def test_weights_equal_repeated_rows():
    # a resample given by weights must give the same answer as the sample with repeated rows
    y, t, score = make_sample(600, seed=1)
    rng = np.random.default_rng(2)
    counts = rng.multinomial(600, np.full(600, 1 / 600), size=3)
    weighted = sample_metrics(y, t, score, counts)
    for b in range(3):
        rows = np.repeat(np.arange(600), counts[b])
        assert np.allclose(weighted[b], sample_metrics(y[rows], t[rows], score[rows]))
    assert np.allclose(sample_metrics(y, t, score, np.ones((1, 600)))[0], sample_metrics(y, t, score))


def test_random_score_has_zero_qini_on_average():
    rng = np.random.default_rng(3)
    y, t, _ = make_sample(2000, seed=4)
    values = [sample_metrics(y, t, rng.random(2000))[0] for _ in range(300)]
    assert abs(np.mean(values)) < 3 * np.std(values) / np.sqrt(300)


def test_sample_metrics_approach_truth():
    # with a known effect and a very large sample the estimate must be close to the truth
    rng = np.random.default_rng(5)
    n = 400_000
    score = rng.random(n)
    tau = 0.2 * score                                   # true effect grows with the score
    t = (rng.random(n) < 0.5).astype(int)
    y = (rng.random(n) < 0.1 + tau * t).astype(int)
    assert np.abs(sample_metrics(y, t, score) - true_metrics(tau, score)).max() < 0.01


def test_truth_of_perfect_and_reversed_order():
    tau = np.linspace(0.0, 0.2, 1000)
    assert true_metrics(tau, tau)[0] > 0 > true_metrics(tau, -tau)[0]
    assert abs(true_metrics(np.full(1000, 0.1), tau)[0]) < 1e-12     # equal effects: nothing to rank


def test_top_counts():
    y = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0])
    t = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    assert top_counts(y, t, -np.arange(10.0), 0.4) == (2, 1, 2, 2)


def test_fractional_contact_budget():
    from src.evaluation import all_metrics
    y, t, score = make_sample(12808, seed=10)
    observed = all_metrics(y, score, t)
    for pct, count in [(10, 1280), (20, 2561), (30, 3842)]:
        k = pct / 100
        idx = np.argsort(-score)[:count]
        treated = idx[t[idx] == 1]
        control = idx[t[idx] == 0]
        expected = y[treated].mean() - y[control].mean()
        assert top_counts(y, t, score, k) == (len(treated), y[treated].sum(),
                                              len(control), y[control].sum())
        assert np.isclose(observed[f"uplift_at_{pct}"], expected)
        assert np.isclose(true_metrics(y, score)[pct // 10], y[idx].mean())


def test_ties_keep_input_order():
    from src.evaluation import all_metrics
    score = np.array([3, 5, 3, 4] + [1] * 7)
    t = np.array([1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0])
    y = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0])
    assert top_counts(y, t, score, 0.3) == (2, 1, 1, 0)
    assert all_metrics(y, score, t)["uplift_at_30"] == 0.5
    assert sample_metrics(y, t, score)[3] == 0.5
    assert np.isclose(true_metrics(y, score)[3], 1 / 3)
    y[[0, 2]] = y[[2, 0]]
    assert all_metrics(y, score, t)["uplift_at_30"] == 0


def test_weighted_fractional_cutoffs():
    y, t, score = make_sample(37, seed=8)
    score = np.round(score, 1)
    rng = np.random.default_rng(42)
    counts = np.array([rng.multinomial(n, np.full(37, 1 / 37)) for n in (31, 37, 56)])
    order = np.argsort(-score, kind="stable")
    for weights, result in zip(counts, sample_metrics(y, t, score, counts)):
        rows = np.repeat(order, weights[order])
        expected = []
        for i in range(1, 21):
            idx = rows[:len(rows) * i // 20]
            a, b = y[idx][t[idx] == 1], y[idx][t[idx] == 0]
            expected.append(a.mean() - b.mean() if len(a) and len(b) else 0.)
        qini = np.mean(GRID * (np.array(expected) - expected[-1]))
        np.testing.assert_allclose(result, [qini, expected[1], expected[3], expected[5]], atol=1e-14)


def test_empty_top_group():
    y, t, score = make_sample(3)
    assert top_counts(y, t, score, .3) == (0, 0, 0, 0)
    assert np.all(true_metrics(y, score)[1:] == 0)
    assert np.all(sample_metrics(y, t, score)[1:] == 0)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
    print("All tests passed.")
