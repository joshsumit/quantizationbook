"""Chapter 21, Listing 21.2: AWQ grid search over the scaling exponent alpha.

`awq_search` scales input channel k of W by s_k = mean|x_k|^alpha, quantizes with any group-wise
quantize-dequantize function, divides back by s, and keeps the alpha with the smallest output
MSE on the calibration inputs (alpha in {0, 0.05, ..., 0.95}). The returned s is folded into the
operator that produces X (RMSNorm gamma or the previous linear layer).

The demo reproduces the chapter's 2 x 4 worked example (the alpha table, MSE 0.004158 at
alpha = 0 down to 0.000060 at the selected alpha = 0.40, 0.007400 at alpha = 0.05, the group-max
crossing near alpha = 0.39), checks the RMSNorm fold, and runs the search on a synthetic
group-size-128 layer with a few salient input channels.
"""
import numpy as np


def awq_search(W, X, quant_rows, n_grid=20):
    """Pick s = mean|x|^alpha per input channel minimising output MSE."""
    sx = np.abs(X).mean(axis=0)                            # activation saliency
    Y = X @ W.T
    best = (np.inf, 0.0, np.ones_like(sx))
    for alpha in np.arange(n_grid) / n_grid:
        s = sx ** alpha
        Wq = quant_rows(W * s) / s                         # quantize scaled columns
        mse = np.mean((X @ Wq.T - Y) ** 2)
        if mse < best[0]:
            best = (mse, alpha, s)
    return best        # fold 1/s into the previous op (RMSNorm gamma or Linear)


def int4_group_qdq(g):
    """Symmetric group-wise INT4 quantize-dequantize, S = absmax/7 (Listing 20.1's rule)."""
    def quant_rows(W):
        Wg = W.reshape(W.shape[0], -1, g)
        S = np.abs(Wg).max(axis=-1, keepdims=True) / 7.0
        S = np.where(S == 0, 1.0, S)
        return (np.clip(np.round(Wg / S), -7, 7) * S).reshape(W.shape)
    return quant_rows


def rms_norm(x, gamma, eps=1e-6):
    return gamma * x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps)


def demo_worked_example():
    W = np.array([[0.23, -0.31, 0.50, 0.12], [-0.17, 0.44, -0.26, 0.35]])
    X = np.array([[4.1, 0.6, -0.5, 0.9], [-3.8, 0.4, 0.7, -1.1],
                  [4.4, -0.5, 0.6, 0.8], [-3.7, 0.7, -0.4, 1.0]])
    quant_rows = int4_group_qdq(4)                       # each row is one group
    sx = np.abs(X).mean(axis=0)
    assert np.allclose(sx, [4.00, 0.55, 0.55, 0.95])

    def row0(alpha):
        s = sx ** alpha
        Ws = W[0] * s
        S = np.abs(Ws).max() / 7
        mse = np.mean((X @ (quant_rows(W * s) / s).T - X @ W.T) ** 2)
        return s[0], Ws, S, S / s[0], S / s[1], mse
    book = {0.0: (1.000, [0.230, -0.310, 0.500, 0.120], 0.0714, 0.0714, 0.0714, 0.004158),
            0.2: (1.320, [0.303, -0.275, 0.444, 0.119], 0.0634, 0.0480, 0.0714, 0.000982),
            0.4: (1.741, [0.400, -0.244, 0.394, 0.118], 0.0572, 0.0329, 0.0727, 0.000060),
            0.6: (2.297, [0.528, -0.217, 0.349, 0.116], 0.0755, 0.0329, 0.1081, 0.000702),
            0.8: (3.031, [0.697, -0.192, 0.310, 0.115], 0.0996, 0.0329, 0.1607, 0.000669)}
    for a, ref in book.items():
        s0, Ws, S, eff0, eff12, mse = row0(a)
        print(f"alpha {a:.1f}: s0 {s0:.3f} row0 {np.round(Ws, 3)} S {S:.4f} "
              f"eff {eff0:.4f}/{eff12:.4f} MSE {mse:.6f}")
        assert round(s0, 3) == ref[0] and np.allclose(np.round(Ws, 3), ref[1])
        assert np.allclose(np.round([S, eff0, eff12], 4), ref[2:5]) and round(mse, 6) == ref[5]
    assert round(row0(0.05)[5], 6) == 0.007400
    mse, alpha, s = awq_search(W, X, quant_rows)
    print(f"20-point grid selects alpha = {alpha:.2f} (MSE {mse:.6f})")
    assert alpha == 0.40 and round(mse, 6) == 0.000060
    # Channel 0's scaled weight becomes row 0's absmax at alpha ~ 0.39 (0.23 s0 = 0.50 s2).
    crossing = np.log(0.50 / 0.23) / np.log(sx[0] / sx[2])
    assert round(crossing, 2) == 0.39 and round(0.23 / 7, 4) == 0.0329


def demo_fold_and_g128():
    rng = np.random.default_rng(0)
    d_in, d_out, T = 512, 256, 1024
    W = rng.standard_t(10, (d_out, d_in)) * 0.02
    gamma = rng.uniform(0.8, 1.2, d_in)
    h = rng.normal(size=(T, d_in)) * np.exp(rng.normal(0, 0.4, d_in))
    salient = rng.choice(d_in, 6, replace=False)
    h[:, salient] = np.abs(h[:, salient]) * 20.0           # loud channels with a stable sign
    X = rms_norm(h, gamma)

    quant_rows = int4_group_qdq(128)
    mse_rtn = np.mean((X @ quant_rows(W).T - X @ W.T) ** 2)
    mse, alpha, s = awq_search(W, X, quant_rows)
    print(f"g128 layer: RTN output MSE {mse_rtn:.3e}, AWQ alpha {alpha:.2f} MSE {mse:.3e} "
          f"({100 * (1 - mse / mse_rtn):.0f}% lower)")
    assert 0 < alpha < 0.95 and mse < 0.7 * mse_rtn

    # Fold: RMSNorm with gamma / s feeding W * s gives the same output in exact arithmetic,
    # and the quantized folded layer reproduces the error the search measured.
    X_fold = rms_norm(h, gamma / s)
    assert np.allclose(X_fold @ (W * s).T, X @ W.T)
    Wq_fold = quant_rows(W * s)                            # what the checkpoint stores
    assert np.isclose(np.mean((X_fold @ Wq_fold.T - X @ W.T) ** 2), mse)


if __name__ == "__main__":
    demo_worked_example()
    demo_fold_and_g128()
    print("all checks passed")
