# Tests for src/checks.py.
# Run from the repository root:  python tests/test_checks.py   (or: pytest tests)

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.checks import balance_table  # noqa: E402


def test_smd_known_value():
    # two groups with the same spread (variance 1) and means 0 and 2
    X = pd.DataFrame({"a": [-1.0, 0.0, 1.0, 1.0, 2.0, 3.0]})
    t = np.array([0, 0, 0, 1, 1, 1])
    smd = balance_table(X, t).set_index("feature")["smd"]
    assert abs(smd["a"] - 2.0) < 1e-12        # difference 2, spread 1 -> SMD = 2


def test_smd_zero_for_identical_groups():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]})
    t = np.array([0, 0, 0, 1, 1, 1])
    assert balance_table(X, t)["smd"].abs().max() == 0


def test_constant_feature_gives_zero_not_nan():
    X = pd.DataFrame({"a": [5.0] * 6})
    t = np.array([0, 0, 0, 1, 1, 1])
    assert balance_table(X, t)["smd"].tolist() == [0.0]


def test_random_assignment_is_balanced():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(20000, 3)), columns=["a", "b", "c"])
    t = rng.integers(0, 2, 20000)
    assert balance_table(X, t)["smd"].abs().max() < 0.05


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
    print("All tests passed.")
