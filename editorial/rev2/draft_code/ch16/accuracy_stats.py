"""Chapter 16, Listing 16.1: is an accuracy difference real?

- flip_rate: fraction of items whose prediction changes between two models.
- mcnemar: exact paired test on per-item correctness (McNemar, 1947).
- paired_bootstrap_ci: percentile confidence interval for the accuracy
  difference, resampling items so both models keep their pairing.
- paired_sample_size: items needed to detect a given accuracy difference.

The demo reproduces the chapter's numbers for an ImageNet-sized evaluation
(50,000 images, 76.0% float top-1): the binomial standard error of one
accuracy, the paired standard error of a 0.4-point drop with a 2% flip rate,
McNemar on the full set and on a 1,000-image subset, the bootstrap interval,
and the sample sizes needed to resolve 0.1, 0.2 and 0.5 points.

Run: python3 code/ch16/accuracy_stats.py
"""

import numpy as np
from scipy import stats


# --- Listing 16.1 -----------------------------------------------------------

def flip_rate(pred_a, pred_b):
    return float(np.mean(pred_a != pred_b))

def mcnemar(correct_a, correct_b):
    """Exact two-sided McNemar test on paired per-item correctness."""
    b = int(np.sum(correct_a & ~correct_b))      # a right, b wrong
    c = int(np.sum(~correct_a & correct_b))      # a wrong, b right
    return b, c, stats.binomtest(b, b + c, 0.5).pvalue

def paired_bootstrap_ci(correct_a, correct_b, reps=2000, seed=0):
    """95% percentile interval for accuracy(a) - accuracy(b)."""
    rng = np.random.default_rng(seed)
    d = correct_a.astype(np.int8) - correct_b.astype(np.int8)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return np.percentile(means, [2.5, 97.5])

def paired_sample_size(delta, flips, alpha=0.05, power=0.8):
    """n with (z_a + z_b) * sqrt((flips - delta^2) / n) = delta."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(z ** 2 * (flips - delta ** 2) / delta ** 2))


# --- Demo -------------------------------------------------------------------

def paired_outcomes(n, both, a_only, b_only, seed=1):
    """Shuffled per-item correctness with exact counts of each outcome."""
    correct_a = np.zeros(n, bool)
    correct_b = np.zeros(n, bool)
    correct_a[:both + a_only] = True
    correct_b[:both] = True
    correct_b[both + a_only:both + a_only + b_only] = True
    perm = np.random.default_rng(seed).permutation(n)
    return correct_a[perm], correct_b[perm]


if __name__ == "__main__":
    n, p = 50_000, 0.76
    se = np.sqrt(p * (1 - p) / n)
    print(f"one accuracy: SE {100 * se:.2f} points, "
          f"95% CI +/- {196 * se:.2f} points")
    assert abs(100 * se - 0.19) < 0.005 and abs(196 * se - 0.37) < 0.005

    # Float right on 38,000 images; 600 flip to wrong, 400 flip to right.
    fl, qu = paired_outcomes(n, both=37_400, a_only=600, b_only=400)
    delta = fl.mean() - qu.mean()
    flips = flip_rate(fl, qu)
    se_paired = np.sqrt((flips - delta ** 2) / n)
    print(f"accuracies {100 * fl.mean():.1f}% and {100 * qu.mean():.1f}%, "
          f"drop {100 * delta:.2f}, flip rate {100 * flips:.1f}%")
    print(f"paired SE {100 * se_paired:.3f} points, unpaired "
          f"{100 * np.sqrt(2) * se:.2f} points")
    assert abs(100 * delta - 0.4) < 1e-9 and abs(flips - 0.02) < 1e-12
    assert abs(100 * se_paired - 0.063) < 0.001

    b, c, pval = mcnemar(fl, qu)
    print(f"McNemar full set: b={b}, c={c}, p={pval:.1e}")
    assert (b, c) == (600, 400) and 2e-10 < pval < 4e-10

    sub_fl, sub_qu = paired_outcomes(1000, both=748, a_only=12, b_only=8)
    b, c, pval = mcnemar(sub_fl, sub_qu)
    print(f"McNemar 1,000 images: b={b}, c={c}, p={pval:.2f}")
    assert (b, c) == (12, 8) and abs(pval - 0.50) < 0.01

    lo, hi = 100 * paired_bootstrap_ci(fl, qu)
    print(f"bootstrap 95% CI for the drop: [{lo:.3f}, {hi:.3f}] points")
    assert abs(lo - 0.27) < 0.02 and abs(hi - 0.53) < 0.02

    for d, expect in ((0.001, 156_970), (0.002, 39_237), (0.005, 6_272)):
        need = paired_sample_size(d, 0.02)
        print(f"to detect {100 * d:.1f} points at a 2% flip rate: {need:,}")
        assert abs(need - expect) <= 5
    print("Chapter 16 accuracy-statistics checks passed.")
