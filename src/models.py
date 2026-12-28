# Methods compared in the project. Each method gets a training sample and returns
# one number per test customer: the higher the number, the earlier this customer
# would be picked for the campaign.
#
# Naming: <family>-<base learner>. LR = logistic regression, GB = gradient boosting.
# S and T use the same base learner (GB), so the difference between them is the
# family only. T-LR and T-GB differ in the base learner only.

import numpy as np
import pandas as pd
from src.data import encode_fold
from causalml.inference.tree import UpliftRandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklift.models import ClassTransformation, SoloModel, TwoModels

# Fixed order: methods appear in this order in all tables and figures.
METHODS = ["Random", "Response-LR", "T-LR", "CT-LR", "S-GB", "T-GB", "URF"]
BASELINES = ["Random", "Response-LR"]


def logreg():
    """Logistic regression; features are first brought to the same scale."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def boosting(seed, regularized=False):
    if regularized:
        return HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=.06,
                min_samples_leaf=150, l2_regularization=10, random_state=seed)
    return HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.1,
                                          random_state=seed)


def fit_predict(name, X_train, y_train, t_train, X_test, seed=0, propensity=.5):
    """Train method `name` and return its scores for the customers in X_test."""
    if name == "Random":
        # baseline 1: customers in random order
        return np.random.default_rng(seed).random(len(X_test))

    if name == "Response-treated":
        treated = t_train == 1
        X_train = X_train.iloc[treated] if isinstance(X_train, pd.DataFrame) else X_train[treated]
        y_train = y_train[treated]
        name = "Response-LR"
    if isinstance(X_train, pd.DataFrame) and len(X_train.select_dtypes(exclude="number").columns):
        X_train, X_test = encode_fold(X_train, X_test)
    regularized = name.endswith("-reg")
    name = name.removesuffix("-reg")
    if name == "CT-LR" and propensity != .5:
        # Equalise assignment probabilities for the pooled two-email policy.
        w = np.where(t_train == 1, .5 / propensity, .5 / (1 - propensity))
        z = (t_train == y_train).astype(int)
        model = logreg().fit(X_train, z, logisticregression__sample_weight=w)
        return 2 * model.predict_proba(X_test)[:, 1] - 1
    if name == "Response-LR":
        # baseline 2: ordinary response model, it knows nothing about the treatment
        model = logreg().fit(X_train, y_train)
        return model.predict_proba(X_test)[:, 1]

    if name == "T-LR":
        # two models: one for treated customers, one for control; uplift = difference
        model = TwoModels(logreg(), logreg(), method="vanilla")
    elif name == "T-GB":
        # the same two-model idea with gradient boosting instead of logistic regression
        model = TwoModels(boosting(seed, regularized), boosting(seed, regularized), method="vanilla")
    elif name == "S-GB":
        # single model: the treatment flag is one more feature; uplift = prediction
        # with the flag set to 1 minus prediction with the flag set to 0
        model = SoloModel(boosting(seed, regularized))
    elif name == "CT-LR":
        # class transformation: one model predicts z = 1 when y equals t
        model = ClassTransformation(logreg())
    elif name == "URF":
        # uplift random forest: trees look for splits where the treatment effect differs
        model = UpliftRandomForestClassifier(
            control_name="control", n_estimators=50, max_depth=3 if regularized else 5,
            min_samples_leaf=400 if regularized else 200,
            min_samples_treatment=100 if regularized else 50, n_reg=200 if regularized else 100,
            n_jobs=1,
            evaluationFunction="KL", random_state=seed)
        groups = np.where(t_train == 1, "treatment", "control")
        model.fit(np.asarray(X_train), treatment=groups, y=y_train)
        return np.asarray(model.predict(np.asarray(X_test))).ravel()
    else:
        raise ValueError(f"Unknown method: {name}")

    model.fit(X_train, y_train, t_train)
    return np.asarray(model.predict(X_test))
