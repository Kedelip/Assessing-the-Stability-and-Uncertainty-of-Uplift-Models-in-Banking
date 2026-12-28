# Own uplift metrics for part 2: uplift in the top share of customers and an unnormalized
# Qini coefficient. They are written by hand (not taken from a library) for two reasons:
#   1. the same formula must work for a sample (observed outcomes) and for the truth
#      (known individual effects), otherwise coverage cannot be checked;
#   2. the bootstrap needs the metric on thousands of resamples, so it must be fast.
#
# Definitions. Customers are sorted by the score of a method, highest first. GRID holds
# 20 shares of the list: top 5%, 10%, ..., 100%.
#   uplift(share) = outcome rate of treated minus outcome rate of control customers
#                   inside the top share;
#   gain(share)   = share * uplift(share): extra outcomes per customer of the whole list
#                   if only the top share is treated (one point of the Qini curve);
#   qini          = average over GRID of gain(share) - share * gain(100%): the area between
#                   the Qini curve and the straight line of random targeting. It is not
#                   divided by the area of a perfect model, hence "unnormalized".

import numpy as np

GRID = np.arange(1, 21) / 20                 # 0.05, 0.10, ..., 1.00
METRICS = ["qini", "uplift_at_10", "uplift_at_20", "uplift_at_30"]
TOP_SHARES = [0.10, 0.20, 0.30]              # shares behind the three uplift@k metrics
_TOP_POSITIONS = [1, 3, 5]                   # where these shares stand in GRID


def _summarize(uplift):
    """From uplift at the 20 shares (last axis) to the four metrics (last axis)."""
    gain = GRID * uplift
    qini = (gain - GRID * gain[..., -1:]).mean(axis=-1)
    return np.concatenate([qini[..., None], uplift[..., _TOP_POSITIONS]], axis=-1)


def _prefix_lengths(n):
    """How many customers form the top 5%, 10%, ..., 100% of a list of n customers."""
    return np.ceil(GRID * n - 1e-9).astype(int)


def sample_metrics(y, t, score, weights=None):
    """The four metrics on one sample with observed outcomes.

    y, t, score - outcome (0/1), treatment (0/1) and score of every customer;
    weights     - optional table (resamples x customers): how many times each customer
                  enters each resample. Then the result has one row per resample.
    If a top group has no treated or no control customers, its uplift is taken as 0.
    """
    order = np.argsort(-np.asarray(score), kind="stable")       # highest score first
    y, t = np.asarray(y, dtype=float)[order], np.asarray(t, dtype=float)[order]
    single = weights is None
    W = np.ones((1, len(y))) if single else np.asarray(weights, dtype=float)[:, order]

    # running totals along the sorted list, with a zero in front ("nobody taken yet")
    def running(values):
        return np.concatenate([np.zeros((len(W), 1)), (W * values).cumsum(axis=1)], axis=1)
    cum_all, cum_t, cum_yt, cum_y = running(1.0), running(t), running(t * y), running(y)

    # how many customers make up each top share, and where this count is reached in the list;
    # a customer that enters a resample several times may be taken only partly (`part`)
    need = np.ceil(GRID * cum_all[:, -1:] - 1e-9)
    last = np.stack([np.searchsorted(cum_all[b, 1:], need[b]) for b in range(len(W))])
    last = np.minimum(last, W.shape[1] - 1)
    part = need - np.take_along_axis(cum_all, last, axis=1)

    def top(cum, values):
        return np.take_along_axis(cum, last, axis=1) + part * values[last]
    n_t, y_t = top(cum_t, t), top(cum_yt, t * y)
    n_c, y_c = top(cum_all, np.ones_like(t)) - n_t, top(cum_y, y) - y_t
    ok = (n_t > 0) & (n_c > 0)
    uplift = np.where(ok, y_t / np.maximum(n_t, 1e-12) - y_c / np.maximum(n_c, 1e-12), 0.0)

    result = _summarize(uplift)
    return result[0] if single else result


def true_metrics(tau, score):
    """The same four metrics when the individual effect tau of every customer is known."""
    order = np.argsort(-np.asarray(score), kind="stable")
    tau = np.asarray(tau, dtype=float)[order]
    lengths = _prefix_lengths(len(tau))
    uplift = tau.cumsum()[lengths - 1] / lengths          # mean true effect in every top share
    return _summarize(uplift)


def top_counts(y, t, score, share):
    """Counts inside the top share: treated, treated with outcome 1, control, control with outcome 1."""
    order = np.argsort(-np.asarray(score), kind="stable")
    k = int(np.ceil(share * len(order) - 1e-9))
    y, t = np.asarray(y)[order][:k], np.asarray(t)[order][:k]
    return int(t.sum()), int((y * t).sum()), int((1 - t).sum()), int((y * (1 - t)).sum())
