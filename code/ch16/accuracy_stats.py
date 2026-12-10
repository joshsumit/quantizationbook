"""Chapter 16, Listing 16.2: paired accuracy uncertainty and flip rate.

The demo compares two classifiers on the same items. It reports binomial and
paired standard errors, exact McNemar tests, a paired bootstrap interval, and
approximate sample-size requirements at a pilot discordance rate.

Run: python3 code/ch16/accuracy_stats.py
"""

import numpy as np
from scipy import stats


def _paired(first, second):
    a, b = np.asarray(first), np.asarray(second)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(
            "paired inputs must be nonempty vectors of equal shape")
    return a, b


def accuracy_se(correct):
    correct = np.asarray(correct, dtype=bool)
    if correct.ndim != 1 or correct.size == 0:
        raise ValueError("correct must be a nonempty vector")
    p = correct.mean()
    return float(np.sqrt(p * (1 - p) / correct.size))


def flip_rate(pred_a, pred_b):
    pred_a, pred_b = _paired(pred_a, pred_b)
    return float(np.mean(pred_a != pred_b))


def paired_se(correct_a, correct_b):
    correct_a, correct_b = _paired(correct_a, correct_b)
    delta = (correct_a.astype(np.int8) -
             correct_b.astype(np.int8)).mean()
    discordance = np.mean(correct_a != correct_b)
    return float(np.sqrt((discordance - delta**2) / correct_a.size))


def mcnemar(correct_a, correct_b):
    """Return discordant counts and exact two-sided McNemar p-value."""
    correct_a, correct_b = _paired(correct_a, correct_b)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


def paired_bootstrap_ci(correct_a, correct_b, reps=2000, seed=0):
    """Percentile interval for accuracy(a) - accuracy(b), in proportions."""
    correct_a, correct_b = _paired(correct_a, correct_b)
    if reps < 1:
        raise ValueError("reps must be positive")
    difference = correct_a.astype(np.int8) - correct_b.astype(np.int8)
    rng = np.random.default_rng(seed)
    means = [
        difference[rng.integers(0, difference.size, difference.size)].mean()
        for _ in range(reps)
    ]
    return np.percentile(means, [2.5, 97.5])


def paired_sample_size(delta, discordance, alpha=0.05, power=0.8):
    """Normal-approximation n for a paired test, using pilot discordance."""
    if not 0 < delta <= discordance <= 1:
        raise ValueError("require 0 < delta <= discordance <= 1")
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must lie strictly between 0 and 1")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    variance = discordance - delta**2
    return int(np.ceil(z**2 * variance / delta**2))


def paired_outcomes(n, both, a_only, b_only, seed=1):
    """Make paired boolean outcomes with exact counts for a test fixture."""
    correct_a = np.zeros(n, dtype=bool)
    correct_b = np.zeros(n, dtype=bool)
    correct_a[:both + a_only] = True
    correct_b[:both] = True
    correct_b[both + a_only:both + a_only + b_only] = True
    order = np.random.default_rng(seed).permutation(n)
    return correct_a[order], correct_b[order]


if __name__ == "__main__":
    n = 50_000
    correct_float, correct_quant = paired_outcomes(
        n, both=37_400, a_only=600, b_only=400)

    se_one = accuracy_se(correct_float)
    ci_half = 1.96 * se_one
    print(f"one accuracy: SE {100 * se_one:.2f} points, "
          f"95% normal CI +/- {100 * ci_half:.2f} points")
    assert abs(100 * se_one - 0.19) < 0.005
    assert abs(100 * ci_half - 0.37) < 0.005

    delta = correct_float.mean() - correct_quant.mean()
    se_pair = paired_se(correct_float, correct_quant)
    se_unpaired = np.sqrt(2) * se_one
    # Treat class 0 as truth so correctness maps to a binary prediction.
    pred_float = np.where(correct_float, 0, 1)
    pred_quant = np.where(correct_quant, 0, 1)
    flips = flip_rate(pred_float, pred_quant)
    print(f"accuracies {100 * correct_float.mean():.1f}% and "
          f"{100 * correct_quant.mean():.1f}%, "
          f"drop {100 * delta:.2f} points, flip rate {100 * flips:.1f}%")
    print(f"paired SE {100 * se_pair:.3f} points, unpaired "
          f"SE {100 * se_unpaired:.2f} points")
    assert abs(100 * delta - 0.4) < 1e-9 and abs(flips - 0.02) < 1e-12
    assert abs(100 * se_pair - 0.063) < 0.001

    b, c, p_value = mcnemar(correct_float, correct_quant)
    print(f"McNemar full set: b={b}, c={c}, p={p_value:.1e}")
    assert (b, c) == (600, 400) and 2e-10 < p_value < 4e-10

    small_a, small_b = paired_outcomes(1000, both=748, a_only=12, b_only=8)
    b, c, p_value = mcnemar(small_a, small_b)
    print(f"McNemar 1,000 items: b={b}, c={c}, p={p_value:.2f}")
    assert (b, c) == (12, 8) and abs(p_value - 0.50) < 0.01
    assert mcnemar(correct_float, correct_float) == (0, 0, 1.0)

    lower, upper = 100 * paired_bootstrap_ci(correct_float, correct_quant)
    print(f"paired bootstrap 95% CI for drop: "
          f"[{lower:.3f}, {upper:.3f}] points")
    assert abs(lower - 0.27) < 0.02 and abs(upper - 0.53) < 0.02

    for difference, expected in (
        (0.001, 156_970), (0.002, 39_237), (0.005, 6_272)
    ):
        need = paired_sample_size(difference, 0.02)
        print(f"to detect {100 * difference:.1f} points at 2% "
              f"discordance: {need:,} pairs")
        assert abs(need - expected) <= 5

    print("Chapter 16 accuracy-statistics checks passed.")
