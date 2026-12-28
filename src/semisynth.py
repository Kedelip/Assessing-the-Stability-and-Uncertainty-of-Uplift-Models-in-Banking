# Part 2, generator: a campaign with a known effect on top of real customers.
#
# The outcome without a campaign, y0, is real and is never redrawn. For a treated customer:
#   if y0 = 0, the outcome becomes 1 with probability e(x)   (the campaign works);
#   if y0 = 1, the outcome becomes 0 with probability d(x)   ("sleeping dogs").
# So the individual effect is known exactly:  tau = (1 - y0) * e(x) - y0 * d(x).
#
# Four scenarios set e(x) and d(x). `strength` is the average of e(x) over customers,
# the same in all scenarios, so that scenarios differ in WHO responds, not in how much.
#   even      - e(x) is the same for everybody;
#   grows     - e(x) grows with the baseline probability of the outcome (from 0 to 2 * strength);
#   segment   - only a share of customers responds: those with the largest share of spending
#               on clothes; inside the segment e(x) = strength / share;
#   negative  - as "even", but for the 20% of customers with the highest baseline probability
#               the campaign also removes the outcome with probability 5 * strength.

import numpy as np

SCENARIOS = ["even", "grows", "segment", "negative"]
NEGATIVE_SHARE = 0.2      # share of customers that can be put off by the campaign
NEGATIVE_FACTOR = 5       # d(x) = NEGATIVE_FACTOR * strength for them
MAX_PROBABILITY = 0.9     # e(x) and d(x) never exceed this


def effect_functions(scenario, strength, share, base_rank, seg_rank):
    """e(x) and d(x) for every customer. base_rank and seg_rank are positions from 0 to 1."""
    e = np.full(len(base_rank), float(strength))
    d = np.zeros(len(base_rank))
    if scenario == "grows":
        e = 2 * strength * base_rank
    elif scenario == "segment":
        e = np.where(seg_rank > 1 - share, strength / share, 0.0)
    elif scenario == "negative":
        d = np.where(base_rank > 1 - NEGATIVE_SHARE, NEGATIVE_FACTOR * strength, 0.0)
    elif scenario != "even":
        raise ValueError(f"Unknown scenario: {scenario}")
    return np.minimum(e, MAX_PROBABILITY), np.minimum(d, MAX_PROBABILITY)


def true_effect(y0, e, d):
    """Individual effect of the campaign, known because we set it ourselves."""
    return (1 - y0) * e - y0 * d


def draw_outcomes(rng, y0, e, d):
    """Assign the treatment at random (50/50) and draw the outcomes. Returns t, y."""
    n = len(y0)
    t = (rng.random(n) < 0.5).astype(int)
    gained = rng.random(n) < e
    lost = rng.random(n) < d
    treated_outcome = np.where(y0 == 1, 1 - lost, gained)
    return t, np.where(t == 1, treated_outcome, y0).astype(int)
