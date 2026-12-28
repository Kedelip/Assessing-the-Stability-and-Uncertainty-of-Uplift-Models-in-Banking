# Part 2, the plan of the experiment: which configurations are run in which part.
#
# A configuration = campaign date + scenario + effect strength + share of responsive
# customers + training sample size. The grid is not a full table of all combinations:
# there is a MAIN configuration for every scenario, and each factor is varied around it
# while the others stay at their main values.
#
#   part A - main date: effect strength (3 values) and, for the "segment" scenario,
#            the share of responsive customers (3 values);
#   part B - main date: training sample size;
#   part C - the other campaign dates;
#   part N - Nadeau-Bengio intervals on the main configurations.
# Test sample size is varied inside every configuration (it costs almost nothing).

import zlib

from src.bank import DATES, MAIN_DATE
from src.runconfig import MODE, pick
from src.semisynth import SCENARIOS

STRENGTHS = [0.02, 0.05, 0.10]          # average probability that the campaign works
MAIN_STRENGTH = 0.05
SHARES = [0.10, 0.25, 0.50]             # share of responsive customers ("segment" scenario)
MAIN_SHARE = 0.25
N_TRAIN = pick(2500, 2500, 300)         # main training sample size
OTHER_N_TRAIN = pick([1000, 5000], [1000], [150])
TEST_SIZES = pick([500, 1000, 2000, 5000], [500, 2000], [200, 400])

REPS_MAIN = pick(400, 12, 4)            # repetitions for the four main configurations
REPS_OTHER = pick(200, 12, 4)           # repetitions for all other configurations
N_RETRAIN = pick(8, 3, 2)               # retrainings on bootstrap copies of the training sample
N_BOOT = pick(200, 100, 20)             # resamples of the test sample (plain and half-sample)
CHUNK = pick(10, 4, 2)                  # repetitions saved in one file

NB_REPS = pick(200, 8, 3)               # Nadeau-Bengio: repetitions
NB_SPLITS = pick(10, 4, 3)              # Nadeau-Bengio: random splits of one dataset
NB_TEST = pick(2000, 2000, 300)         # Nadeau-Bengio: test part of a split
PARTS = ["A", "B", "C", "N"]


def make(scenario, strength=MAIN_STRENGTH, share=MAIN_SHARE, n_train=N_TRAIN, date=MAIN_DATE):
    cfg = {"date": date, "scenario": scenario, "strength": strength, "share": share,
           "n_train": n_train, "test_sizes": TEST_SIZES, "n_retrain": N_RETRAIN, "n_boot": N_BOOT,
           "nb_test": NB_TEST, "nb_splits": NB_SPLITS}
    cfg["id"] = f"{date}_{scenario}_s{strength:.2f}_q{share:.2f}_n{n_train}"
    cfg["seed"] = zlib.crc32(cfg["id"].encode())          # every configuration has its own random numbers
    main = (strength, share, n_train, date) == (MAIN_STRENGTH, MAIN_SHARE, N_TRAIN, MAIN_DATE)
    cfg["main"] = main
    cfg["n_reps"] = REPS_MAIN if main else REPS_OTHER
    return cfg


def configs(part):
    """List of configurations of one part. Quick and smoke runs use a small subset."""
    small = MODE != "full"
    if part == "A":
        result = [make(s) for s in SCENARIOS]
        if small:
            return result + [make("segment", strength=0.10), make("segment", share=0.50)]
        result += [make(s, strength=x) for s in SCENARIOS for x in STRENGTHS if x != MAIN_STRENGTH]
        return result + [make("segment", share=q) for q in SHARES if q != MAIN_SHARE]
    if part == "B":
        scenarios = ["segment"] if small else SCENARIOS
        return [make(s, n_train=n) for s in scenarios for n in OTHER_N_TRAIN]
    if part == "C":
        dates = DATES[1:2] if small else DATES[1:]
        scenarios = ["segment"] if small else SCENARIOS
        return [make(s, date=d) for d in dates for s in scenarios]
    if part == "N":
        result = [make(s) for s in (["segment"] if small else SCENARIOS)]
        for cfg in result:
            cfg["n_reps"] = NB_REPS
        return result
    raise ValueError(f"Unknown part: {part}")


def cost(part):
    """Rough amount of work in a part: training rounds, weighted by the training sample size.

    One "round" = all methods trained once on a sample of the main size N_TRAIN.
    """
    total = 0.0
    for cfg in configs(part):
        rounds = cfg["nb_splits"] if part == "N" else 1 + cfg["n_retrain"]
        total += cfg["n_reps"] * rounds * cfg["n_train"] / N_TRAIN
    return total
