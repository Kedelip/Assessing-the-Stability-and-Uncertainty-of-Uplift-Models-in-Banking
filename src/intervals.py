# Building blocks of the intervals compared in part 2.
#
# All three main intervals have the form  estimate +/- 1.96 * standard error  and differ
# only in how the standard error is obtained:
#   plain      - bootstrap of the test sample: customers are redrawn with replacement;
#   half       - half-sample bootstrap (Yadlowsky et al.; the scheme of causalml): random
#                halves of the test sample are drawn without replacement;
#   train      - plain bootstrap plus the spread from training: the method is trained again
#                on bootstrap copies of the training sample, and the spread of the metric
#                over these models is added to the test spread.

import numpy as np
from scipy import stats

Z = 1.959964          # 97.5% point of the normal distribution: gives a 95% interval
INTERVALS = ["plain", "half", "train"]


def bootstrap_weights(rng, n, n_resamples):
    """Resamples with replacement: how many times each of n customers is drawn."""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_resamples)


def half_sample_weights(rng, n, n_resamples):
    """Random halves without replacement: weight 1 for the chosen customers, 0 for the rest."""
    chosen = rng.random((n_resamples, n)).argsort(axis=1)[:, : n // 2]
    weights = np.zeros((n_resamples, n))
    np.put_along_axis(weights, chosen, 1.0, axis=1)
    return weights


def half_widths(se_boot, se_half, sd_train):
    """Half-widths of the three intervals, in the order of INTERVALS (new first axis)."""
    return np.stack([Z * se_boot, Z * se_half, Z * np.sqrt(se_boot ** 2 + sd_train ** 2)])


def nadeau_bengio(values, n_train, n_test, corrected=True):
    """Interval for the mean of a metric over repeated random train/test splits.

    values - the metric (or a difference of two methods) on each of J splits.
    The splits reuse the same customers, so the J values are dependent. Nadeau and Bengio
    (2003) correct the variance of the mean: instead of S^2 / J they use
    S^2 * (1 / J + n_test / n_train). With corrected=False the naive formula is used.
    Returns (mean, half-width of the 95% interval).
    """
    values = np.asarray(values, dtype=float)
    J = values.shape[0]
    factor = 1.0 / J + (n_test / n_train if corrected else 0.0)
    se = np.sqrt(factor * values.var(axis=0, ddof=1))
    return values.mean(axis=0), stats.t.ppf(0.975, J - 1) * se


def beta_interval(rng, n_t, y_t, n_c, y_c, n_draws=2000):
    """Bayesian 95% interval for uplift in a group of customers.

    The outcome rate of treated and of control customers each get a Beta posterior
    (uniform prior); uplift is their difference. This is the way uncertainty is expressed
    in a leaf of an honest tree in Nyberg and Klami (2024), applied here to the top group.
    """
    treated = rng.beta(1 + y_t, 1 + n_t - y_t, n_draws)
    control = rng.beta(1 + y_c, 1 + n_c - y_c, n_draws)
    return np.quantile(treated - control, [0.025, 0.975])
