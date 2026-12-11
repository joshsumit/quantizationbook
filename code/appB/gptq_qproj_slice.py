"""Appendix B, Listing B.4: GPTQ on a 512-column q_proj slice.

Walkthrough 2, Step 2. This takes the first 512 input columns of the seeded
synthetic q_proj, keeping 512 calibration and 512 held-out tokens. It compares
group-128 RTN with the blocked GPTQ sweep from Chapter 21. The slice is an
illustrative subproblem, not a whole-layer accuracy result.
"""

import numpy as np


def quant_g128(W, group=128):
    Wg = W.reshape(W.shape[0], -1, group)
    scale = np.abs(Wg).max(axis=-1, keepdims=True) / 7.0
    return (np.clip(np.round(Wg / scale), -7, 7) * scale).reshape(W.shape)


def int4_scale(Wg):
    scale = np.abs(Wg).max(axis=1) / 7.0
    return np.where(scale == 0, 1.0, scale)


def gptq_g128(W, X, group=128, block=128, damp=0.01):
    """Return GPTQ-dequantized weights using blocked, group-128 updates."""
    W = W.astype(np.float64).copy()
    n_out, n_in = W.shape
    H = 2.0 * X.T @ X
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += damp * np.mean(np.diag(H)) * np.eye(n_in)
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    Q = np.zeros_like(W)

    for start in range(0, n_in, block):
        end = min(start + block, n_in)
        Wb = W[:, start:end].copy()
        errors = np.zeros_like(Wb)
        for i in range(end - start):
            col = start + i
            if col % group == 0:
                scales = int4_scale(Wb[:, i : i + group])
            Q[:, col] = np.clip(np.round(Wb[:, i] / scales), -7, 7) * scales
            err = (Wb[:, i] - Q[:, col]) / U[col, col]
            Wb[:, i + 1 :] -= np.outer(err, U[col, col + 1 : end])
            errors[:, i] = err
        W[:, end:] -= errors @ U[start:end, end:]
    return Q


def make_slice(seed=2026):
    rng = np.random.default_rng(seed)
    d = 4096
    W = (rng.standard_t(df=10, size=(d, d)) * 0.02 / np.sqrt(10 / 8)).astype(
        np.float32
    )
    channel_scale = np.exp(rng.normal(0.0, 0.4, size=d)).astype(np.float32)
    salient = rng.choice(d, 16, replace=False)
    channel_scale[salient] *= rng.uniform(15, 40, 16).astype(np.float32)

    def tokens(n):
        x = rng.normal(0, 1, size=(n, d)).astype(np.float32)
        x *= channel_scale
        signs = np.sign(rng.normal(size=16)).astype(np.float32)
        x[:, salient] = np.abs(x[:, salient]) * signs
        return x

    X_cal = tokens(512)
    X_eval = tokens(512)
    return W[:, :512], X_cal[:, :512], X_eval[:, :512]


def mse(reference, candidate):
    return float(np.mean((candidate - reference) ** 2))


def main():
    W, X_cal, X_eval = make_slice()
    reference = X_eval @ W.T
    rtn = quant_g128(W)
    gptq = gptq_g128(W, X_cal)
    rtn_mse = mse(reference, X_eval @ rtn.T)
    gptq_mse = mse(reference, X_eval @ gptq.T)
    rtn_sqnr = 10 * np.log10(np.sum(W**2) / np.sum((W - rtn) ** 2))
    gptq_sqnr = 10 * np.log10(np.sum(W**2) / np.sum((W - gptq) ** 2))

    print(f"RTN g128:  output MSE {rtn_mse:.8f}, weight SQNR {rtn_sqnr:.2f} dB")
    print(
        f"GPTQ g128: output MSE {gptq_mse:.8f}, "
        f"weight SQNR {gptq_sqnr:.2f} dB"
    )
    assert np.isclose(rtn_mse, 0.00548279, atol=1e-8)
    assert np.isclose(gptq_mse, 0.01275713, atol=1e-8)
    assert np.isclose(rtn_sqnr, 17.16, atol=0.01)
    assert np.isclose(gptq_sqnr, 12.06, atol=0.01)
    assert round(gptq_mse / rtn_mse, 2) == 2.33
    print("all checks passed")


if __name__ == "__main__":
    main()
