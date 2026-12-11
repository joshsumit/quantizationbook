"""Chapter 21, Listing 21.1: GPTQ core loop with damping and the Cholesky form of the update.

`gptq_quantize_rows` is the listing: damping, the upper Cholesky factor U of H^-1 = U^T U, and
the column sweep W[:, j+1:] -= (e / U_jj) U[j, j+1:]. The full `gptq_quantize` adds lazy batch
updates (blocks of B = 128 columns, one GEMM per block for the trailing columns), group-wise
symmetric INT4 scales computed when the sweep reaches a group's first column, act-order
(columns sorted by decreasing H_kk) with the per-column group index `g_idx`, and the
static-groups variant.

The demo reproduces the chapter's worked example (H, H^-1, the OBS steps, [0.4, 0.5, -0.2]
with damp = 0, output SSE 0.014174 for RTN against 0.002874, 4.9x smaller), checks that the
blocked sweep equals the listing exactly, and compares RTN, GPTQ and GPTQ with act-order on a
synthetic layer with correlated inputs.
"""
import numpy as np


def gptq_quantize_rows(W, X, quant, damp=0.01):
    """W: [out, in]; X: [tokens, in]; quant: rounds a column to the grid."""
    W = W.astype(np.float64).copy()
    H = 2.0 * X.T @ X
    H += damp * np.mean(np.diag(H)) * np.eye(H.shape[0])   # damping
    Hinv = np.linalg.inv(H)
    U = np.linalg.cholesky(Hinv).T                         # upper factor: H^-1 = U^T U
    Q = np.zeros_like(W)
    for j in range(W.shape[1]):
        Q[:, j] = quant(W[:, j])
        err = (W[:, j] - Q[:, j]) / U[j, j]
        W[:, j + 1:] -= np.outer(err, U[j, j + 1:])        # spread error forward
    return Q


# ---------------------------------------------------------------------------
# Full GPTQ: lazy blocks, group scales, act-order with g_idx, static groups.
# ---------------------------------------------------------------------------
QMAX = 7                                                  # symmetric INT4, codes -7..7


def int4_scale(Wg):
    """Per-row symmetric scale S = absmax / 7 of a [rows, columns] slice."""
    S = np.abs(Wg).max(axis=1) / QMAX
    return np.where(S == 0, 1.0, S)


def quant_col(w, S):
    return np.clip(np.round(w / S), -QMAX, QMAX) * S


def gptq_quantize(W, X, group=128, block=128, damp=0.01, act_order=False, static_groups=False):
    """Return (Q, scales, g_idx): Q is the dequantized [out, in] matrix, scales[:, k] is the
    scale of group k for every row, and input column c uses group g_idx[c]."""
    W = W.astype(np.float64).copy()
    n_out, n_in = W.shape
    assert n_in % group == 0 and (block % group == 0 or group % block == 0)
    H = 2.0 * X.T @ X
    dead = np.diag(H) == 0                                # inputs that are always zero
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    perm = np.argsort(-np.diag(H), kind="stable") if act_order else np.arange(n_in)
    if static_groups:                                     # scales from the original weights,
        fixed = [int4_scale(W[:, k:k + group]) for k in range(0, n_in, group)]   # contiguous groups
    W, H = W[:, perm], H[np.ix_(perm, perm)]
    H += damp * np.mean(np.diag(H)) * np.eye(n_in)
    U = np.linalg.cholesky(np.linalg.inv(H)).T

    Q = np.zeros_like(W)
    scales = np.zeros((n_out, n_in // group))
    col_scale = np.zeros((n_out, n_in))                   # scale used for each (permuted) column
    for b0 in range(0, n_in, block):
        b1 = min(b0 + block, n_in)
        Wb, Eb = W[:, b0:b1].copy(), np.zeros((n_out, b1 - b0))
        for i in range(b1 - b0):
            j = b0 + i
            if static_groups:
                S = fixed[perm[j] // group]
            elif j % group == 0:                          # first column of a group in sweep order:
                cols = Wb[:, i:i + group] if group <= block else W[:, j:j + group]
                S = int4_scale(cols)                      # scale from the weights updated so far
                scales[:, j // group] = S
            col_scale[:, j] = S
            Q[:, j] = quant_col(Wb[:, i], S)
            err = (Wb[:, i] - Q[:, j]) / U[j, j]
            Wb[:, i + 1:] -= np.outer(err, U[j, j + 1:b1])        # updates stay inside the block
            Eb[:, i] = err
        W[:, b1:] -= Eb @ U[b0:b1, b1:]                   # one GEMM for all trailing columns

    inv = np.argsort(perm)
    Q = Q[:, inv]
    if static_groups:
        return Q, np.stack(fixed, axis=1), np.arange(n_in) // group
    g_idx = (np.arange(n_in) // group)[inv]               # sweep position of column c, in groups
    return Q, scales, g_idx


def rtn_groupwise(W, group=128):
    Wg = W.reshape(W.shape[0], -1, group)
    S = np.abs(Wg).max(axis=-1, keepdims=True) / QMAX
    return (np.clip(np.round(Wg / S), -QMAX, QMAX) * S).reshape(W.shape)


# ---------------------------------------------------------------------------
# Demos.
# ---------------------------------------------------------------------------
def demo_worked_example():
    X = np.array([[1.0, 0.8, 0.1], [0.9, 1.0, -0.2], [1.1, 0.9, 0.3], [0.2, -0.1, 1.0]])
    w = np.array([0.37, 0.56, -0.22])
    q = lambda v: np.clip(np.round(v / 0.1), -7, 7) * 0.1
    H = 2 * X.T @ X
    Hinv = np.linalg.inv(H)
    assert np.allclose(H, [[6.12, 5.34, 0.90], [5.34, 4.92, 0.10], [0.90, 0.10, 2.28]])
    assert np.allclose(Hinv, [[20.3425, -21.9354, -7.0679], [-21.9354, 23.8565, 7.6124],
                              [-7.0679, 7.6124, 2.8947]], atol=5e-5)
    assert np.allclose(X @ w, [0.796, 0.937, 0.845, -0.202])

    # RTN.
    e_rtn = X @ (q(w) - w)
    assert np.allclose(q(w), [0.4, 0.6, -0.2]) and np.allclose(e_rtn, [0.064, 0.063, 0.075, 0.022])

    # The OBS steps of the text, with explicit downdates of H^-1.
    delta = -(w[0] - 0.4) / Hinv[0, 0] * Hinv[:, 0]
    assert round(0.03 / Hinv[0, 0], 7) == 0.0014747     # the book prints 0.0014748
    assert np.allclose(delta, [0.0300, -0.0323, -0.0104], atol=5e-5)
    w1 = w + delta
    assert round(w1[1], 4) == 0.5277 and round(w1[2], 4) == -0.2304
    Hd = Hinv - np.outer(Hinv[:, 0], Hinv[0, :]) / Hinv[0, 0]
    assert np.allclose(Hd[1:, 1:], [[0.2034, -0.0089], [-0.0089, 0.4390]], atol=5e-5)
    assert np.allclose(Hd[1:, 1:], np.linalg.inv(H[1:, 1:]))        # = inverse of restricted H
    e1 = w1[1] - 0.5
    assert round(e1, 4) == 0.0277
    w2 = w1[2] - e1 / Hd[1, 1] * Hd[2, 1]
    assert round(-e1 / Hd[1, 1] * Hd[2, 1], 4) == 0.0012 and round(w2, 4) == -0.2292

    # The listing, damping off.
    Q = gptq_quantize_rows(w[None, :], X, q, damp=0.0)[0]
    e_gptq = X @ (Q - w)
    sse_rtn, sse_gptq = e_rtn @ e_rtn, e_gptq @ e_gptq
    print(f"worked example: RTN {q(w).round(1)} SSE {sse_rtn:.6f}; GPTQ {Q.round(1)} SSE {sse_gptq:.6f}; "
          f"{sse_rtn / sse_gptq:.1f}x smaller")
    assert np.allclose(Q, [0.4, 0.5, -0.2])
    assert np.allclose(X @ Q, [0.78, 0.90, 0.83, -0.17]) and np.allclose(e_gptq, [-0.016, -0.037, -0.015, 0.032])
    assert round(sse_rtn, 6) == 0.014174 and round(sse_gptq, 6) == 0.002874
    assert round(sse_rtn / sse_gptq, 1) == 4.9
    assert round(np.abs(q(w) - w).sum(), 2) == 0.09 and round(np.abs(Q - w).sum(), 2) == 0.11
    # Hessian memory for the running example.
    assert 4096**2 * 4 == 64 * 2**20 and 14336**2 * 4 == 784 * 2**20


def synthetic_layer(n_out=64, n_in=512, tokens=2048, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.standard_t(10, (n_out, n_in)) * 0.02
    mix = np.eye(n_in) + 0.3 * rng.normal(size=(n_in, n_in)) / np.sqrt(n_in)   # correlated inputs
    X = rng.normal(size=(tokens, n_in)) @ mix * np.exp(rng.normal(0, 0.5, n_in))
    X[:, :4] *= 8.0                                                            # loud channels
    return W, X


def demo_full_gptq():
    W, X = synthetic_layer()
    out_err = lambda Q: np.mean((X @ (Q - W).T) ** 2)

    # Lazy blocks change only the order of the arithmetic: identical to the listing.
    S_row = int4_scale(W)
    Q_list = gptq_quantize_rows(W, X, lambda col: quant_col(col, S_row))
    Q_full, _, _ = gptq_quantize(W, X, group=512, block=128)          # one group = per row
    assert np.allclose(Q_list, Q_full, atol=1e-12)

    Q_rtn = rtn_groupwise(W)
    Q_g, S_g, g_idx = gptq_quantize(W, X)
    Q_ao, S_ao, g_ao = gptq_quantize(W, X, act_order=True)
    Q_st, S_st, g_st = gptq_quantize(W, X, act_order=True, static_groups=True)
    errs = {"RTN g128": out_err(Q_rtn), "GPTQ g128": out_err(Q_g),
            "GPTQ act-order": out_err(Q_ao), "GPTQ act-order static": out_err(Q_st)}
    for name, e in errs.items():
        print(f"{name:22s} output MSE {e:.3e}  ({e / errs['RTN g128']:.2f} x RTN)")
    assert errs["GPTQ g128"] < 0.8 * errs["RTN g128"]
    assert errs["GPTQ act-order"] < errs["RTN g128"]

    # Every weight lies on its group grid; act-order needs the per-column group index.
    for Q, S, gi in ((Q_g, S_g, g_idx), (Q_ao, S_ao, g_ao), (Q_st, S_st, g_st)):
        codes = Q / S[:, gi]
        assert np.allclose(codes, np.round(codes), atol=1e-9) and np.abs(codes).max() <= 7 + 1e-9
    assert np.array_equal(g_idx, np.arange(512) // 128)              # contiguous without act-order
    assert not np.array_equal(g_ao, np.arange(512) // 128)           # permuted groups
    assert set(np.flatnonzero(g_ao == 0)) >= {0, 1, 2, 3}            # loud channels go first
    assert np.array_equal(g_st, np.arange(512) // 128)               # static groups stay contiguous


if __name__ == "__main__":
    demo_worked_example()
    demo_full_gptq()
    print("all checks passed")
