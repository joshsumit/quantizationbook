"""Chapter 12, Listings 12.1-12.4: calibration observers.

- Listing 12.1  MinMaxObserver: plain and moving-average (EMA) MinMax, with
                asymmetric UINT8 qparams() that always include real 0.0.
- Listing 12.2  percentile_qparams: asymmetric UINT8 percentile parameters.
- Listing 12.3  fake_quant_sym, mse_threshold: MSE search over signed grids.
- Listing 12.4  kl_threshold: histogram entropy (KL) calibration, 2048
                histogram bins merged into 128 levels.

The demo reproduces the chapter's worked numbers: the MinMax example with an
outlier at 41.0, percentile parameters (S = 0.0290196, Z = 79), a seeded
INT4 weight-range search, and two observer tables on Laplace samples.

Run: python3 code/ch12/observers.py (about 15 s on CPU)
"""

import numpy as np
import torch


# --- Listing 12.1 -----------------------------------------------------------

class MinMaxObserver(torch.nn.Module):
    def __init__(self, averaging_constant=None, qmin=0, qmax=255):
        super().__init__()
        self.c = averaging_constant
        self.qmin, self.qmax = qmin, qmax
        self.register_buffer("lo", torch.tensor(float("inf")))
        self.register_buffer("hi", torch.tensor(float("-inf")))

    def forward(self, x):
        lo, hi = x.detach().min(), x.detach().max()
        if self.c is None or torch.isinf(self.lo):
            self.lo = torch.minimum(self.lo, lo)
            self.hi = torch.maximum(self.hi, hi)
        else:
            self.lo = (1 - self.c) * self.lo + self.c * lo
            self.hi = (1 - self.c) * self.hi + self.c * hi
        return x

    def qparams(self):
        lo, hi = min(self.lo.item(), 0.0), max(self.hi.item(), 0.0)
        scale = (hi - lo) / (self.qmax - self.qmin)
        zero_point = int(round(self.qmin - lo / scale))
        return scale, max(self.qmin, min(self.qmax, zero_point))


# --- Listing 12.2 -----------------------------------------------------------

def percentile_qparams(x, lower_pct=0.01, upper_pct=99.99,
                       qmin=0, qmax=255):
    """Return asymmetric qparams and the percentile range including zero."""
    lo, hi = np.percentile(np.asarray(x), [lower_pct, upper_pct])
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi == lo:
        return 1.0, qmin, lo, hi
    scale = (hi - lo) / (qmax - qmin)
    zero_point = int(np.rint(qmin - lo / scale))
    zero_point = int(np.clip(zero_point, qmin, qmax))
    return scale, zero_point, lo, hi

# --- Listing 12.3 -----------------------------------------------------------

def fake_quant_sym(x, alpha, qmax=127):
    S = alpha / qmax
    return np.clip(np.round(x / S), -qmax, qmax) * S


def mse_threshold(x, num_candidates=400, bits=8):
    """Return the symmetric threshold minimizing fake-quantization MSE."""
    qmax = 2 ** (bits - 1) - 1
    amax = np.abs(x).max()
    candidates = np.linspace(amax / num_candidates, amax, num_candidates)
    errors = [
        np.mean((fake_quant_sym(x, a, qmax=qmax) - x) ** 2)
        for a in candidates
    ]
    best = int(np.argmin(errors))
    return candidates[best], errors[best]


# --- Listing 12.4 -----------------------------------------------------------

def kl_threshold(x, bins=2048, levels=128):
    hist, edges = np.histogram(np.abs(x), bins=bins, range=(0, np.abs(x).max()))
    best_kl, best_i = np.inf, levels
    for i in range(levels, bins + 1):
        p = hist[:i].astype(np.float64)
        p[-1] += hist[i:].sum()                        # clipped mass
        nonzero = hist[:i] > 0
        q = np.zeros(i)
        for idx in np.array_split(np.arange(i), levels):  # 128 merged levels
            n = nonzero[idx].sum()
            if n:
                q[idx[nonzero[idx]]] = hist[idx].sum() / n
        p, q = p / p.sum(), q / q.sum()
        m = p > 0
        if np.any(q[m] == 0):
            continue
        kl = np.sum(p[m] * np.log(p[m] / q[m]))
        if kl < best_kl:
            best_kl, best_i = kl, i
    return edges[best_i]                                # threshold alpha


# --- Helpers for the comparison table ---------------------------------------

def percentile_threshold(x, pct):
    """Percentile observer for a symmetric grid: percentile of |x|."""
    return np.percentile(np.abs(x), pct)


def sqnr_db(x, x_hat):
    return 10 * np.log10(np.mean(x ** 2) / np.mean((x - x_hat) ** 2))


# The table's MSE threshold uses a 1000-point grid (step 0.015 here). The
# listing's default of 400 points (step 0.038) lands on the same flat bottom
# of the MSE curve (alpha = 9.74, also 35.3 dB) but cannot resolve 9.69.
MSE_CANDIDATES = 1000


def compare_observers(x):
    """Threshold, scale, clipped fraction and SQNR for each observer."""
    thresholds = {
        "MinMax": np.abs(x).max(),
        "Percentile 99.9": percentile_threshold(x, 99.9),
        "Percentile 99.99": percentile_threshold(x, 99.99),
        "MSE search": mse_threshold(x, num_candidates=MSE_CANDIDATES)[0],
        "Entropy (KL)": kl_threshold(x),
    }
    rows = {}
    for name, alpha in thresholds.items():
        clipped = np.mean(np.abs(x) > alpha) * 100
        rows[name] = (
            alpha,
            alpha / 127,
            clipped,
            sqnr_db(x, fake_quant_sym(x, alpha)),
        )
    return rows


def print_table(rows):
    print(
        f"  {'Observer':18s} {'alpha':>7s} {'S':>8s}"
        f" {'clipped %':>10s} {'SQNR dB':>8s}"
    )
    for name, (alpha, S, clipped, sqnr) in rows.items():
        print(f"  {name:18s} {alpha:7.2f} {S:8.4f} {clipped:10.4f} {sqnr:8.1f}")


# --- Demo -------------------------------------------------------------------

def demo_minmax():
    print("MinMax vs percentile on the Part I tensor with one outlier at 41.0")
    bulk = torch.linspace(-2.3, 5.1, 10_000)
    with_outlier = torch.cat([bulk, torch.tensor([41.0])])

    obs = MinMaxObserver()
    obs(with_outlier)
    S, Z = obs.qparams()
    print(f"  MinMax:     S = {S:.5f}, Z = {Z}, bulk spans {7.4 / S:.1f} steps")
    assert abs(S - 0.16980) < 1e-5 and Z == 14

    # Duplicate endpoints ensure the selected percentiles preserve the range.
    pct_sample = torch.cat(
        [bulk, bulk[:1], bulk[-1:], torch.tensor([41.0])])
    Sp, Zp, lo, hi = percentile_qparams(pct_sample)
    x_hat = Sp * (255 - Zp)                  # 41.0 clamps to code 255
    print(f"  Percentile: S = {Sp:.7f}, Z = {Zp}; 41.0 -> {x_hat:.4f}, "
          f"error {41.0 - x_hat:.2f}")
    print(f"  step ratio {S / Sp:.2f}, noise-power ratio {(S / Sp) ** 2:.0f}")
    assert abs(lo + 2.3) < 1e-6 and abs(hi - 5.1) < 1e-6
    assert abs(Sp - 0.0290196) < 1e-6 and Zp == 79
    assert abs(x_hat - 5.1075) < 1e-3 and abs(41.0 - x_hat - 35.89) < 0.01
    assert abs(S / Sp - 5.85) < 0.01 and round((S / Sp) ** 2) == 34

    # Moving average: one extreme batch moves the estimate by c x its excess.
    gen = torch.Generator().manual_seed(0)
    ema, plain = MinMaxObserver(averaging_constant=0.01), MinMaxObserver()
    for step in range(200):
        batch = torch.empty(256).uniform_(-2.3, 5.1, generator=gen)
        if step == 100:
            batch[0] = 41.0
        ema(batch)
        plain(batch)
    print(f"  after 200 batches (one with 41.0): "
          f"MinMax hi = {plain.hi.item():.2f}, "
          f"EMA hi = {ema.hi.item():.2f}")
    # The outlier batch adds at most c * (41.0 - 5.1) = 0.36 to the EMA.
    assert plain.hi.item() == 41.0 and ema.hi.item() < 5.1 + 0.01 * (41.0 - 5.1)


def demo_comparison():
    rng = np.random.default_rng(0)
    x = rng.laplace(0.0, 1.0, 1_000_000)

    print("\nObserver comparison, 1e6 Laplace(0, 1) samples, symmetric INT8")
    rows = compare_observers(x)
    print_table(rows)
    expected = {  # alpha, clipped %, SQNR dB (book table)
        "MinMax": (15.28, 0.0, 32.2),
        "Percentile 99.9": (6.93, 0.1000, 29.5),
        "Percentile 99.99": (9.32, 0.0100, 35.2),
        "MSE search": (9.69, 0.0062, 35.3),
        "Entropy (KL)": (10.56, 0.0022, 35.1),
    }
    for name, (alpha, clipped, sqnr) in expected.items():
        a, _, c, s = rows[name]
        assert abs(a - alpha) < 0.03, (name, a)
        assert abs(c - clipped) < 0.0003, (name, c)
        assert abs(s - sqnr) < 0.06, (name, s)

    # Add 100 values of magnitude 30-50 (random sign) to the same samples.
    n = 100
    big = rng.uniform(30.0, 50.0, n) * rng.choice([-1, 1], n)
    x2 = np.concatenate([x, big])
    print("\nSame samples plus 100 values of magnitude 30-50")
    rows2 = compare_observers(x2)
    print_table(rows2)
    a_mse, _, _, s_mse = rows2["MSE search"]
    a_kl, _, _, s_kl = rows2["Entropy (KL)"]
    print(f"  KL loses {s_mse - s_kl:.1f} dB against the MSE choice")
    assert abs(a_mse - 41.1) < 0.15
    assert abs(a_kl - 10.7) < 0.05
    assert abs((s_mse - s_kl) - 9.6) < 0.1
    assert abs(rows2["MinMax"][3] - 22.3) < 0.1
    assert abs(rows2["Percentile 99.99"][3] - 15.1) < 0.1


def demo_int4_weight_search():
    rng = np.random.default_rng(42)
    x = rng.normal(size=4096)
    absmax = np.abs(x).max()
    absmax_hat = fake_quant_sym(x, absmax, qmax=7)
    threshold, _ = mse_threshold(x, num_candidates=1000, bits=4)
    mse_hat = fake_quant_sym(x, threshold, qmax=7)
    absmax_sqnr = sqnr_db(x, absmax_hat)
    mse_sqnr = sqnr_db(x, mse_hat)
    print(f"\nINT4 Gaussian row: absmax {absmax_sqnr:.1f} dB, "
          f"MSE search {mse_sqnr:.1f} dB")
    assert abs(absmax_sqnr - 16.4) < 0.1
    assert abs(mse_sqnr - 19.3) < 0.1


if __name__ == "__main__":
    demo_minmax()
    demo_comparison()
    demo_int4_weight_search()
    print("\nAll Chapter 12 observer checks passed.")
