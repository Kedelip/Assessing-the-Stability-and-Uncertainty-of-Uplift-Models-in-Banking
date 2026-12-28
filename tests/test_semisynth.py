# Tests of the generator and of the interval building blocks.
# Run:  python tests/test_semisynth.py

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.bank import build_dataset, make_fake_client_month, prepare                    # noqa: E402
from src.checks import balance_table                                                  # noqa: E402
from src.intervals import bootstrap_weights, half_sample_weights, nadeau_bengio       # noqa: E402
from src.semisynth import SCENARIOS, draw_outcomes, effect_functions, true_effect     # noqa: E402

RNG = np.random.default_rng(0)
N = 200_000
BASE_RANK, SEG_RANK = RNG.random(N), RNG.random(N)
Y0 = (RNG.random(N) < 0.05 + 0.2 * BASE_RANK).astype(int)      # outcome is more frequent at a high baseline


def test_average_strength_is_the_same_in_all_scenarios():
    for scenario in SCENARIOS:
        e, d = effect_functions(scenario, 0.05, 0.25, BASE_RANK, SEG_RANK)
        assert abs(e.mean() - 0.05) < 0.001, scenario
        assert (d > 0).any() == (scenario == "negative")


def test_segment_share():
    e, _ = effect_functions("segment", 0.05, 0.10, BASE_RANK, SEG_RANK)
    assert abs((e > 0).mean() - 0.10) < 0.005 and abs(e.max() - 0.5) < 1e-12


def test_generated_effect_equals_known_effect():
    # difference of outcome rates between treated and control must match the mean of tau
    for scenario in SCENARIOS:
        e, d = effect_functions(scenario, 0.10, 0.25, BASE_RANK, SEG_RANK)
        t, y = draw_outcomes(np.random.default_rng(1), Y0, e, d)
        observed = y[t == 1].mean() - y[t == 0].mean()
        assert abs(observed - true_effect(Y0, e, d).mean()) < 0.006, scenario
        assert (y[t == 0] == Y0[t == 0]).all()                 # control customers keep their real outcome
        assert abs(t.mean() - 0.5) < 0.005


def test_negative_scenario_has_customers_with_negative_effect():
    e, d = effect_functions("negative", 0.05, 0.25, BASE_RANK, SEG_RANK)
    tau = true_effect(Y0, e, d)
    assert (tau < 0).any() and (tau > 0).any()
    assert (tau[BASE_RANK <= 0.8] >= 0).all()


def test_dataset_and_new_group_definition():
    cm = make_fake_client_month(300, seed=1)
    X, y0, segment = build_dataset(cm, "2019-10-01")
    assert len(X) == len(y0) == len(segment) and not X.isna().any().any()
    # recompute the outcome for one customer directly from the definition
    named = [c for c in cm.columns if c.startswith("grp_") and c != "grp_other"]
    for client in X.index[:20]:
        rows = cm[cm["client"] == client].set_index("month")
        before = rows.loc["2018-10-01":"2019-09-01", named].sum()
        after = rows.loc["2019-10-01", named]
        assert y0[client] == int(((after > 0) & (before <= 0)).any())


def test_baseline_model_does_not_use_the_outcome_month():
    # changing the outcome month must not change the baseline probabilities
    cm = make_fake_client_month(300, seed=2)
    changed = cm.copy()
    month = changed["month"] == pd.Timestamp("2019-10-01")
    changed.loc[month, [c for c in cm.columns if c.startswith("grp_")]] = 0.0
    a, b = prepare(cm, "2019-10-01"), prepare(changed, "2019-10-01")
    assert np.allclose(a["baseline"], b["baseline"]) and not np.array_equal(a["y0"], b["y0"])
    assert len(set(a["train"]) & set(a["test"])) == 0          # the two pools never mix


def test_random_assignment_is_balanced():
    data = prepare(make_fake_client_month(1500, seed=3), "2019-10-01")
    e, d = effect_functions("segment", 0.05, 0.25, data["base_rank"], data["seg_rank"])
    t, _ = draw_outcomes(np.random.default_rng(4), data["y0"], e, d)
    table = balance_table(pd.DataFrame(data["X"], columns=data["features"]), t)
    assert table["smd"].abs().max() < 0.15


def test_both_bootstraps_recover_a_known_standard_error():
    # uplift over the whole sample is a difference of two rates, its standard error is known
    rng = np.random.default_rng(5)
    n = 2000
    t = (rng.random(n) < 0.5).astype(int)
    y = (rng.random(n) < 0.2 + 0.1 * t).astype(int)
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    known = np.sqrt(p1 * (1 - p1) / t.sum() + p0 * (1 - p0) / (n - t.sum()))

    for weights in [bootstrap_weights(rng, n, 1000), half_sample_weights(rng, n, 1000)]:
        assert abs(_uplift_all(y, t, weights).std(ddof=1) / known - 1) < 0.1


def _uplift_all(y, t, weights):
    treated, control = weights * t, weights * (1 - t)
    return (treated * y).sum(1) / treated.sum(1) - (control * y).sum(1) / control.sum(1)


def test_weights_shapes():
    rng = np.random.default_rng(6)
    assert (bootstrap_weights(rng, 101, 7).sum(axis=1) == 101).all()
    assert (half_sample_weights(rng, 101, 7).sum(axis=1) == 50).all()


def test_nadeau_bengio_factor():
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    mean, naive = nadeau_bengio(values, 800, 200, corrected=False)
    _, corrected = nadeau_bengio(values, 800, 200, corrected=True)
    assert abs(mean - 0.3) < 1e-12
    assert abs(corrected / naive - np.sqrt((1 / 5 + 0.25) / (1 / 5))) < 1e-12


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
    print("All tests passed.")
