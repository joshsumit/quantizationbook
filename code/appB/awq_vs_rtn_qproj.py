"""Appendix B, Listing B.3: RTN and AWQ on one W4A16 projection with group size
128.

Walkthrough 2, steps 1 and 2. A synthetic q_proj of the running example, W
[4096, 4096]
(Student-t, 10 degrees of freedom, std 0.02), and 512 calibration plus 512
evaluation tokens
whose per-channel spread is log-normal, with 16 salient input channels of stable
sign
(NumPy default_rng(2026)). `quant_g128` is symmetric INT4 round-to-nearest with
S = absmax/7 per
128 input columns (Chapter 20); `awq_vs_rtn` searches the AWQ scaling exponent
alpha over
{0, 0.05, ..., 0.95} on the calibration tokens, with s = xbar^alpha normalised
by
sqrt(max(s) min(s)), and reports the held-out output MSE of RTN and of the
chosen scaling.

The demo reproduces the appendix: alpha = 0.30, output MSE 0.1458 -> 0.0567
(-61%), output SQNR
17.2 -> 21.3 dB, weight SQNR 17.2 -> 16.3 dB, the alpha curve, effective steps,
per-channel
error shares and the storage figures.
"""

import numpy as np

D, G = 4096, 128


def quant_g128(W, g=128):
    """Symmetric INT4 round-to-nearest, one scale per 128 input columns
    (Chapter 20)."""
    Wg = W.reshape(W.shape[0], -1, g)
    S = np.abs(Wg).max(axis=-1, keepdims=True) / 7.0
    return (np.clip(np.round(Wg / S), -7, 7) * S).reshape(W.shape)


def awq_vs_rtn(W, X_cal, X_eval):
    """Return the chosen alpha and the held-out output MSE of RTN and AWQ."""
    xbar = np.abs(X_cal).mean(axis=0)  # per-channel saliency
    out_mse = lambda Wq, X: np.mean((X @ Wq.T - X @ W.T) ** 2)
    best = (
        out_mse(quant_g128(W), X_cal),
        0.0,
        np.ones_like(xbar),
    )  # alpha = 0 is RTN
    for alpha in np.arange(1, 20) / 20:
        s = xbar**alpha
        s = s / np.sqrt(s.max() * s.min())  # normalisation only
        mse = out_mse(quant_g128(W * s) / s, X_cal)
        if mse < best[0]:
            best = (mse, alpha, s)
    _, alpha, s = best
    return (
        alpha,
        out_mse(quant_g128(W), X_eval),
        out_mse(quant_g128(W * s) / s, X_eval),
    )


# ---------------------------------------------------------------------------
# Synthetic layer (the draw order fixes the numbers of the appendix).
# ---------------------------------------------------------------------------
def make_layer(seed=2026, n_salient=16):
    rng = np.random.default_rng(seed)
    W = (rng.standard_t(df=10, size=(D, D)) * 0.02 / np.sqrt(10 / 8)).astype(
        np.float32
    )  # std 0.02
    chan_scale = np.exp(rng.normal(0.0, 0.4, size=D)).astype(
        np.float32
    )  # log-normal spread
    salient = rng.choice(D, n_salient, replace=False)
    chan_scale[salient] *= rng.uniform(15, 40, n_salient).astype(np.float32)

    def tokens(n):
        x = rng.normal(0, 1, size=(n, D)).astype(np.float32) * chan_scale
        sign = np.sign(rng.normal(size=n_salient)).astype(np.float32)
        x[:, salient] = (
            np.abs(x[:, salient]) * sign
        )  # stable sign per salient channel
        return x

    return W, tokens(512), tokens(512), salient


def sqnr(r, rh):
    r, rh = r.astype(np.float64), rh.astype(np.float64)
    return 10 * np.log10(np.sum(r**2) / np.sum((rh - r) ** 2))


def channel_error_power(Wq, W, X):
    """Output error power by input channel, weighted by the diagonal of X^T X
    (Chapter 21)."""
    return ((Wq - W) ** 2).sum(axis=0) * (X**2).mean(axis=0)


def effective_steps(W, s):
    """Per-weight effective step S_group / s_k of the scaled, quantized
    matrix."""
    S = np.abs((W * s).reshape(D, -1, G)).max(axis=-1) / 7.0
    return np.repeat(S, G, axis=1) / s


def close(value, expected, tol):
    assert abs(value - expected) <= tol, (value, expected)


if __name__ == "__main__":
    W, X_cal, X_eval, salient = make_layer()
    others = np.setdiff1d(np.arange(D), salient)
    xbar = np.abs(X_cal).mean(axis=0)
    print(
        f"weights std {W.std():.4f}; "
        f"median channel mean|x| {np.median(xbar):.2f}; "
        f"salient {xbar[salient].min():.1f}..{xbar[salient].max():.1f}"
    )
    close(W.std(), 0.02, 5e-5)
    close(np.median(xbar), 0.79, 0.005)
    close(xbar[salient].min(), 8.8, 0.05)
    close(xbar[salient].max(), 38.0, 0.05)
    assert round(100 * len(salient) / D, 2) == 0.39

    # Step 1: RTN.
    W_rtn = quant_g128(W)
    c_rtn = channel_error_power(W_rtn, W, X_eval)
    share = c_rtn[salient].sum() / c_rtn.sum()
    print(
        f"RTN: weight SQNR {sqnr(W, W_rtn):.1f} dB, "
        f"output SQNR {sqnr(X_eval @ W.T, X_eval @ W_rtn.T):.1f} dB, "
        f"salient share of output error power {share:.0%}"
    )
    assert (
        round(sqnr(W, W_rtn), 1) == 17.2
        and round(sqnr(X_eval @ W.T, X_eval @ W_rtn.T), 1) == 17.2
    )
    assert round(share, 2) == 0.72
    assert (
        D * D * 2 / 2**20,
        D * D / 2 / 2**20,
        D * D // G,
        D * D // G * 2 / 2**10,
        4 + 16 / G,
    ) == (32, 8, 131_072, 256, 4.125)

    # Step 2: the alpha curve on the calibration tokens (MSE relative to RTN).
    Y_cal = X_cal @ W.T
    mse_cal = lambda Wq: np.mean((X_cal @ Wq.T - Y_cal) ** 2)
    rtn_cal = mse_cal(W_rtn)
    book = {
        0.1: 0.638,
        0.2: 0.466,
        0.3: 0.393,
        0.4: 0.410,
        0.5: 0.507,
        0.6: 0.706,
        0.7: 1.030,
        0.8: 1.487,
        0.9: 2.046,
    }
    for alpha, ref in book.items():
        s = (xbar**alpha).astype(np.float32)  # float32 here only for speed
        s = s / np.sqrt(s.max() * s.min())
        ratio = mse_cal(quant_g128(W * s) / s) / rtn_cal
        print(f"  alpha {alpha:.1f}: output MSE / RTN {ratio:.3f}")
        close(ratio, ref, 0.0005)

    # Listing B.3.
    alpha, mse_rtn, mse_awq = awq_vs_rtn(W, X_cal, X_eval)
    s = xbar**alpha
    s = s / np.sqrt(s.max() * s.min())
    W_awq = quant_g128(W * s) / s
    out_sqnr = sqnr(X_eval @ W.T, X_eval @ W_awq.T)
    print(
        f"alpha = {alpha:.2f}: held-out output MSE "
        f"{mse_rtn:.4f} -> {mse_awq:.4f} "
        f"({1 - mse_awq / mse_rtn:.0%} lower), "
        f"output SQNR {out_sqnr:.1f} dB, "
        f"weight SQNR {sqnr(W, W_awq):.1f} dB"
    )
    assert (
        alpha == 0.30
        and round(mse_rtn, 4) == 0.1458
        and round(mse_awq, 4) == 0.0567
    )
    assert (
        round(1 - mse_awq / mse_rtn, 2) == 0.61 and round(out_sqnr, 1) == 21.3
    )
    assert (
        round(10 * np.log10(mse_rtn / mse_awq), 1) == 4.1
        and round(sqnr(W, W_awq), 1) == 16.3
    )

    # Why it works: effective steps, scale factors, the group-max side effect,
    # error shares.
    eff_rtn, eff_awq = effective_steps(W, np.ones(D)), effective_steps(W, s)
    steps = [
        eff_rtn[:, salient].mean(),
        eff_awq[:, salient].mean(),
        eff_rtn[:, others].mean(),
        eff_awq[:, others].mean(),
    ]
    print(
        "mean effective step, salient RTN/AWQ {:.5f}/{:.5f}, "
        "other {:.5f}/{:.5f}".format(*steps)
    )
    assert np.allclose(np.round(steps, 5), [0.00944, 0.00418, 0.00943, 0.01026])
    assert (
        round(steps[0] / steps[1], 2) == 2.26
        and round(steps[3] / steps[2] - 1, 2) == 0.09
    )
    assert (
        round(s[salient].min(), 2) == 1.42
        and round(s[salient].max(), 2) == 2.20
    )
    group_max = np.abs((W * s).reshape(D, -1, G)).argmax(axis=-1)
    frac = np.mean([(group_max[:, c // G] == c % G).mean() for c in salient])
    c_awq = channel_error_power(W_awq, W, X_eval)
    sal_ratio = c_awq[salient].sum() / c_rtn[salient].sum()
    oth_ratio = c_awq[others].sum() / c_rtn[others].sum()
    print(
        f"salient weight sets its group step in "
        f"{frac:.0%} of (row, salient column) pairs; "
        f"salient error power x{sal_ratio:.2f}, other channels x{oth_ratio:.2f}"
    )
    assert (
        round(frac, 2) == 0.19
        and round(sal_ratio, 2) == 0.13
        and round(oth_ratio - 1, 2) == 0.02
    )
    print("all checks passed")
