"""Chapter 7, Listing 7.2 -- integer GEMM with zero-point correction terms.

Computes sum_k (q_x - Z_x)(q_w - Z_w) for a full GEMM with the four-term
expansion: the raw integer GEMM (Term 1), the weight-sum term (offline),
the activation-sum term (once per row) and the constant K*Z_x*Z_w. The demo
asserts equality with the centred product for symmetric (Z_w = 0) and
asymmetric (Z_w != 0) weights, and replays the K = 3 example (-25 -> -36).
"""
import numpy as np


def int_gemm_zp(qx, zx, qw, zw):
    """qx: [T, K] codes, qw: [N, K] codes. Returns INT32 acc = sum (qx-zx)(qw-zw)."""
    qx = qx.astype(np.int32); qw = qw.astype(np.int32)
    K = qx.shape[1]
    term1 = qx @ qw.T                          # integer GEMM, [T, N]
    w_sum = qw.sum(axis=1)                     # [N], offline (depends on weights only)
    x_sum = qx.sum(axis=1, keepdims=True)      # [T, 1], once per row, shared by all N
    return term1 - zx * w_sum - zw * x_sum + K * zx * zw


def centred_reference(qx, zx, qw, zw):
    """The definition, in INT64: (q_x - Z_x) @ (q_w - Z_w)^T."""
    return (qx.astype(np.int64) - zx) @ (qw.astype(np.int64) - zw).T


def k3_example():
    """Chapter 7's illustrative K = 3 example, term by term."""
    qw = np.array([[8, -6, 3]], dtype=np.int8)
    qx = np.array([[4, 7, -5]], dtype=np.int8)
    zw, zx, K = 2, 1, 3
    term1 = int((qx.astype(np.int32) @ qw.T.astype(np.int32))[0, 0])
    term2 = -zx * int(qw.sum())
    term3 = -zw * int(qx.sum())
    term4 = K * zx * zw
    total = int(int_gemm_zp(qx, zx, qw, zw)[0, 0])
    print(f"K=3: terms {term1}, {term2}, {term3}, +{term4} -> {total} "
          f"(Term 1 alone: {term1})")
    assert (term1, term2, term3, term4) == (-25, -5, -12, 6)
    assert total == term1 + term2 + term3 + term4 == -36
    assert total == int(centred_reference(qx, zx, qw, zw)[0, 0])
    assert round(abs(term1 - total) / abs(total) * 100) == 31   # 31% error without corrections


def main():
    # Listing 7.2: UINT8 activations (Z_x = 79), symmetric INT8 weights.
    rng = np.random.default_rng(0)
    qx = rng.integers(0, 256, size=(4, 512), dtype=np.uint8)     # UINT8 activations
    qw = rng.integers(-127, 128, size=(256, 512), dtype=np.int8)  # INT8 weights
    ref = (qx.astype(np.int64) - 79) @ (qw.astype(np.int64)).T
    assert np.array_equal(int_gemm_zp(qx, 79, qw, 0), ref)
    print("Z_w = 0: four-term expansion equals the centred product")

    # Asymmetric weights: full-range INT8 codes with a nonzero weight zero-point,
    # so Term 3 (activation sums) and Term 4 are both active.
    qw_asym = rng.integers(-128, 128, size=(256, 512), dtype=np.int8)
    for zw in (-3, 5):
        acc = int_gemm_zp(qx, 79, qw_asym, zw)
        # NumPy widens the int32 row/column sums to int64, so the result dtype is
        # int64; what matters is that every value fits an INT32 accumulator.
        assert np.abs(acc).max() < 2**31
        assert np.array_equal(acc, centred_reference(qx, 79, qw_asym, zw))
    print("Z_w != 0: four-term expansion equals the centred product")

    # Dropping the correction terms is a correctness bug, not a rounding error.
    raw = qx.astype(np.int64) @ qw.astype(np.int64).T
    print(f"Term 1 alone differs from the true accumulator by up to "
          f"{np.abs(raw - ref).max()} units")
    assert not np.array_equal(raw, ref)

    k3_example()

    # Cost of Term 3 for a 4096 x 4096 layer: K additions + N multiply-adds per row.
    K = N = 4096
    overhead = (K + N) / (K * N)
    print(f"Term 3 overhead for 4096x4096: {100 * overhead:.3f}% of the MACs")
    assert round(100 * overhead, 2) == 0.05
    print("All checks passed.")


if __name__ == "__main__":
    main()
