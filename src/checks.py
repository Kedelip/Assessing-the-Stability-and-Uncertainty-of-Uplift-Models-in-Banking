# Checks of the experimental design. Used for Hillstrom and, later, for the
# semi-synthetic experiment on the bank data.

import numpy as np
import pandas as pd


def balance_table(X, t):
    """Was the treatment assigned at random? Compare the features of the two groups.

    For every feature the function returns its mean among treated and control
    customers and the standardized mean difference (SMD): the difference of the
    two means divided by the typical spread of the feature. SMD does not depend
    on the units of the feature. A common rule of thumb: |SMD| below 0.1 means
    that the groups are balanced.
    """
    X = pd.get_dummies(X, drop_first=True).astype(float)  # descriptive statistics only
    treated, control = X[t == 1], X[t == 0]
    diff = treated.mean() - control.mean()
    pooled_sd = np.sqrt((treated.var() + control.var()) / 2)
    smd = (diff / pooled_sd.where(pooled_sd > 0)).fillna(0.0)   # constant feature: no difference
    table = pd.DataFrame({"mean_treated": treated.mean(), "mean_control": control.mean(), "smd": smd})
    return table.rename_axis("feature").reset_index()
