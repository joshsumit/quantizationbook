"""Chapter 5, Listing 5.2 -- matrix-vector product with group-wise weight scales.

Per-group scales vary along the reduction dimension, so they cannot leave the
dot product. The kernel forms one partial dot product per group, scales it by
that group's scale and adds the scaled partial sums. The demo checks the
kernel against dequantize-then-multiply, runs the integer-activation variant
(integer partial sums, one per-token scale), and reproduces the chapter's
outlier example: one weight of 0.9 in a 4096-wide row of weights <= 0.05.
"""
import numpy as np


def groupwise_matvec(x, qW, s_group, g):
    """y = W x with W stored as codes qW [out, in] and scales s_group [out, in/g]."""
    out, n = qW.shape
    partial = (qW.reshape(out, n // g, g) * x.reshape(1, n // g, g)).sum(axis=-1)
    return (partial * s_group).sum(axis=-1)    # scale each group, then add groups


def quantize_groupwise(W, g, q_max=7):
    """Symmetric absmax INT4 codes with one scale per g consecutive inputs."""
    out, n = W.shape
    Wg = W.reshape(out, n // g, g)
    s_group = np.maximum(np.abs(Wg).max(axis=-1), 1e-12) / q_max      # [out, in/g]
    qW = np.clip(np.rint(Wg / s_group[..., None]), -q_max, q_max)
    return qW.reshape(out, n).astype(np.int8), s_group


def dequantize_groupwise(qW, s_group, g):
    out, n = qW.shape
    return (qW.reshape(out, n // g, g) * s_group[..., None]).reshape(out, n)


def outlier_row_example(n=4096, g=128):
    """One weight of 0.9, all others within +-0.05: per-channel vs per-group."""
    rng = np.random.default_rng(1)
    row = rng.uniform(-0.05, 0.05, n)
    row[0] = 0.05                               # a typical weight at the bound
    row[1000] = 0.9                             # the single outlier

    s_int4 = 0.9 / 7
    s_int8 = 0.9 / 127
    q_int4 = np.clip(np.rint(row / s_int4), -7, 7)
    q_int8 = np.clip(np.rint(row / s_int8), -127, 127)
    print(f"per-channel INT4: S = {s_int4:.3f}, 0.05 is {0.05 / s_int4:.2f} steps;"
          f" nonzero codes {np.count_nonzero(q_int4)} of {n}")
    assert round(s_int4, 3) == 0.129 and round(0.05 / s_int4, 2) == 0.39
    assert np.count_nonzero(q_int4) == 1        # everything but the outlier -> 0
    typical = np.delete(q_int8, 1000)
    assert round(s_int8, 4) == 0.0071 and np.abs(typical).max() == 7

    _, s_group = quantize_groupwise(row[None, :], g)
    s_group = s_group.ravel()
    print(f"INT4 g={g}: outlier group S = {s_group[1000 // g]:.3f}, "
          f"other groups S <= {np.delete(s_group, 1000 // g).max():.4f}")
    assert np.isclose(s_group[0], 0.05 / 7) and round(0.05 / 7, 4) == 0.0071
    assert np.all(np.delete(s_group, 1000 // g) <= 0.05 / 7 + 1e-15)


def main():
    rng = np.random.default_rng(0)
    out, n, g = 256, 1024, 128
    W = rng.normal(0, 0.02, (out, n))
    x = rng.normal(0, 1.0, n)

    qW, s_group = quantize_groupwise(W, g)
    y = groupwise_matvec(x, qW, s_group, g)

    # Same result as dequantizing the weights first (the weight-only route).
    y_deq = dequantize_groupwise(qW, s_group, g) @ x
    assert np.allclose(y, y_deq, rtol=1e-12, atol=1e-12)

    # With INT8 activations the partial sums are pure integers; the per-token
    # activation scale factors out of every group because it is constant along in.
    s_x = np.abs(x).max() / 127
    qx = np.clip(np.rint(x / s_x), -127, 127).astype(np.int8)
    partial = (qW.reshape(out, n // g, g).astype(np.int32)
               * qx.reshape(1, n // g, g).astype(np.int32)).sum(axis=-1)   # INT32
    y_int = s_x * (partial * s_group).sum(axis=-1)
    assert np.allclose(y_int, groupwise_matvec(qx.astype(np.float64), qW, s_group, g) * s_x)

    y_ref = W @ x
    rel = np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref)
    rel_int = np.linalg.norm(y_int - y_ref) / np.linalg.norm(y_ref)
    print(f"W4 g={g} matvec relative error {rel:.4f}; W4A8 {rel_int:.4f}")
    assert rel < 0.15 and rel_int < 0.15

    outlier_row_example()
    print("All checks passed.")


if __name__ == "__main__":
    main()
