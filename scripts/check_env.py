# Environment check: are the libraries installed and do the functions we need work?
# Run from the repository root:  python scripts/check_env.py
# No data is needed: the script generates a small random sample itself.

import sys
import platform
import warnings

import numpy as np
import pandas as pd
import sklearn
import scipy
import matplotlib

warnings.filterwarnings("ignore")   # deprecation warnings do not matter here

print("Python", sys.version.split()[0], "|", platform.platform())
for name, mod in [("pandas", pd), ("numpy", np), ("scikit-learn", sklearn),
                  ("scipy", scipy), ("matplotlib", matplotlib)]:
    print(f"{name:13s} {mod.__version__}")

# --- toy data: 4000 customers, 5 features, treatment assigned at random
rng = np.random.default_rng(0)
n = 4000
X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
treat = rng.integers(0, 2, n)                        # 1 = received the e-mail, 0 = control
p = 0.10 + 0.05 * (X["x0"] > 0) + 0.08 * treat * (X["x1"] > 0)   # the effect exists only when x1 > 0
y = (rng.random(n) < p).astype(int)                  # 1 = responded

ok = True


def step(title, fn):
    """Run one check and print whether it passed."""
    global ok
    try:
        print(f"[OK]   {title}: {fn()}")
    except Exception as e:
        ok = False
        print(f"[FAIL] {title}: {type(e).__name__}: {e}")


def check_sklift():
    from importlib.metadata import version
    from sklearn.linear_model import LogisticRegression
    from sklift.models import SoloModel, TwoModels, ClassTransformation
    from sklift.metrics import qini_auc_score, uplift_auc_score, uplift_at_k
    out = []
    models = {
        "S": SoloModel(LogisticRegression()),
        "T": TwoModels(LogisticRegression(), LogisticRegression()),
        "CT": ClassTransformation(LogisticRegression()),
    }
    for name, model in models.items():
        model.fit(X, y, treat)
        uplift = model.predict(X)
        out.append(f"{name} qini={qini_auc_score(y, uplift, treat):.3f}")
    uplift_at_k(y, uplift, treat, strategy="overall", k=0.3)
    uplift_auc_score(y, uplift, treat)
    return f"version {version('scikit-uplift')}; " + ", ".join(out)


def check_causalml():
    from importlib.metadata import version
    from causalml.inference.tree import UpliftRandomForestClassifier
    from causalml.metrics import qini_score
    groups = np.where(treat == 1, "treatment", "control")    # causalml expects string group labels
    forest = UpliftRandomForestClassifier(control_name="control", n_estimators=10,
                                          max_depth=3, random_state=0)
    forest.fit(X.values, treatment=groups, y=y)
    uplift = np.asarray(forest.predict(X.values)).ravel()
    table = pd.DataFrame({"y": y, "w": treat, "forest": uplift})
    q = qini_score(table, outcome_col="y", treatment_col="w")["forest"]
    return f"version {version('causalml')}; uplift forest trained, qini={q:.3f}"


step("scikit-uplift (models and metrics)", check_sklift)
step("causalml (uplift forest and metrics)", check_causalml)

# The plotting module of scikit-uplift cannot be imported with recent scikit-learn.
# This is expected: we draw the curves ourselves with matplotlib.
try:
    from sklift.viz import plot_qini_curve  # noqa: F401
    print("[OK]   sklift.viz can be imported")
except ImportError:
    print("[INFO] sklift.viz cannot be imported (expected), we draw the figures ourselves")

print("\nRESULT:", "everything works" if ok else "there are errors, see the lines marked [FAIL]")
