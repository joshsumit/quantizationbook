"""Chapter 7, Listing 7.3 -- INT32 bias quantization and zero-point folding.

Quantizes the bias at the accumulator scale S_x * S_w[n] and folds the
input-independent correction terms (Z_x * sum q_w and K * Z_x * Z_w) into it,
so the runtime kernel is a raw integer dot product starting from b_fold.
The demo traces the Chapter 7 running example (b_fold = -3816,
acc = 12106, real 2.869 vs float 2.8509) and checks the folded path against
the dequantized dot product on a full Linear1-sized layer.
"""
import numpy as np


def quantize_bias(b, s_x, s_w):
    """b: [N] float bias; s_w: [N] per-channel weight scales. INT32 at S_x*S_w."""
    return np.round(b / (s_x * s_w)).astype(np.int64)


def fold_zero_point(b_q, qw, zx, zw=0):
    """Move every input-independent correction term into the bias."""
    K = qw.shape[1]
    b_fold = b_q - zx * qw.astype(np.int64).sum(axis=1) + K * zx * zw
    assert np.all(np.abs(b_fold) < 2**31), "folded bias overflows INT32"
    return b_fold.astype(np.int32)


def quantize(r, S, Z, q_min, q_max):
    return np.clip(np.rint(r / S) + Z, q_min, q_max).astype(np.int32)


def running_example():
    # Steps 1-2: quantize inputs and weights (Chapter 4 mapping).
    s_x, z_x = 7.4 / 255, 79
    x = np.array([1.20, -0.75, 3.10, 0.40])
    w = np.array([0.52, -1.0372, 0.25, 0.81])
    s_w = np.array([np.abs(w).max() / 127])                 # 1.0372 / 127
    assert quantize(x, s_x, z_x, 0, 255).tolist() == [120, 53, 186, 93]
    assert quantize(w, s_w[0], 0, -127, 127).tolist() == [64, -127, 31, 99]
    assert round(s_w[0], 7) == 0.0081669
    assert round(s_x * s_w[0], 8) == 0.00023700

    # Listing 7.3 as printed.
    qw = np.array([[64, -127, 31, 99]], dtype=np.int8)
    b_fold = fold_zero_point(quantize_bias(np.array([0.35]), s_x, s_w), qw, z_x)
    qx = np.array([120, 53, 186, 93], dtype=np.uint8)
    acc = qw.astype(np.int32) @ qx.astype(np.int32) + b_fold   # one dot + one add
    print(b_fold, acc, acc * s_x * s_w)                         # [-3816] [12106] [2.869]

    b_q = quantize_bias(np.array([0.35]), s_x, s_w)
    assert b_q[0] == 1477 and qw.sum() == 67
    assert b_fold[0] == -3816 and acc[0] == 12106
    assert round(float(acc[0] * s_x * s_w[0]), 3) == 2.869
    # The rounded accumulator scale 0.000237 changes no code.
    assert np.round(0.35 / 0.000237) == b_q[0]
    assert round(acc[0] * 0.000237, 4) == 2.8691

    float_out = float(w @ x + 0.35)
    print(f"float w.x + b = {float_out:.4f}; difference {acc[0] * 0.000237 - float_out:.3f}")
    assert round(float_out, 4) == 2.8509
    assert round(acc[0] * 0.000237 - float_out, 3) == 0.018

    # The integer path equals the dequantized dot product plus the quantized bias.
    deq = s_w[0] * qw[0].astype(np.float64) @ (s_x * (qx.astype(np.float64) - z_x))
    assert np.isclose(acc[0] * s_x * s_w[0], deq + b_q[0] * s_x * s_w[0], rtol=0, atol=1e-12)

    # Why INT32: an INT8 bias at this scale reaches only 0.030; rounding error <= 0.000118.
    assert round(127 * 0.000237, 3) == 0.030
    assert abs(s_x * s_w[0] / 2 - 0.000118) < 1e-6        # 0.0001185, printed as 0.000118


def full_layer_check():
    """Linear1-sized layer: folded integer path == centred integer path, exactly."""
    rng = np.random.default_rng(0)
    T, N, K = 8, 256, 512
    s_x, z_x = 7.4 / 255, 79
    W = rng.normal(0, 0.05, (N, K))
    b = rng.normal(0, 0.5, N)
    x = rng.uniform(-2.3, 5.1, (T, K))

    s_w = np.abs(W).max(axis=1) / 127                          # per output channel
    qw = quantize(W, s_w[:, None], 0, -127, 127).astype(np.int8)
    qx = quantize(x, s_x, z_x, 0, 255).astype(np.uint8)
    b_q = quantize_bias(b, s_x, s_w)
    b_fold = fold_zero_point(b_q, qw, z_x)

    acc = qx.astype(np.int64) @ qw.astype(np.int64).T + b_fold        # kernel path
    centred = (qx.astype(np.int64) - z_x) @ qw.astype(np.int64).T + b_q
    assert np.array_equal(acc, centred)
    assert np.abs(acc).max() < 2**31

    y = acc * (s_x * s_w)                                     # real values
    y_ref = x @ W.T + b
    rel = np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref)
    print(f"Linear1 [{T}x{K}] x [{N}x{K}]: folded INT32 path relative error {rel:.4f}")
    assert rel < 0.02


def main():
    running_example()
    full_layer_check()
    print("All checks passed.")


if __name__ == "__main__":
    main()
