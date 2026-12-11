"""Chapter 8, Listing 8.1 -- NumPy reference of ONNX QuantizeLinear / DequantizeLinear.

QuantizeLinear computes saturate(round_half_even(x / scale) + zero_point);
DequantizeLinear computes (q - zero_point) * scale in FP32. Both accept an
`axis` for per-channel parameters. The demo reproduces the running example
([-2.3, 0, 3.7, 5.1] -> [0, 79, 207, 255]), checks round-half-to-even and
saturation, runs per-axis weights (axis 0 of W [out, in]), cross-checks the
per-tensor path against PyTorch, and shows that ReLU and Pad are exact in
the quantized domain.
"""
import numpy as np


def quantize_linear(x, scale, zero_point, axis=None, dtype=np.uint8):
    """ONNX QuantizeLinear: saturate(round_half_even(x / scale) + zero_point)."""
    scale, zero_point = np.asarray(scale), np.asarray(zero_point)
    if axis is not None:                       # per-axis: broadcast along `axis`
        shape = [1] * x.ndim; shape[axis] = -1
        scale, zero_point = scale.reshape(shape), zero_point.reshape(shape)
    info = np.iinfo(dtype)
    q = np.rint(x / scale) + zero_point        # np.rint rounds half to even
    return np.clip(q, info.min, info.max).astype(dtype)


def dequantize_linear(q, scale, zero_point, axis=None):
    """ONNX DequantizeLinear: (q - zero_point) * scale, computed in FP32."""
    scale, zero_point = np.asarray(scale), np.asarray(zero_point)
    if axis is not None:
        shape = [1] * q.ndim; shape[axis] = -1
        scale, zero_point = scale.reshape(shape), zero_point.reshape(shape)
    return ((q.astype(np.int32) - zero_point) * scale).astype(np.float32)


def per_tensor_demo():
    x = np.array([-2.3, 0.0, 3.7, 5.1], dtype=np.float32)
    q = quantize_linear(x, 7.4 / 255, 79)
    x_hat = dequantize_linear(q, 7.4 / 255, 79)
    print(q, x_hat)    # [0 79 207 255]
    assert q.dtype == np.uint8 and q.tolist() == [0, 79, 207, 255]
    assert x_hat.dtype == np.float32 and x_hat[1] == 0.0     # exact zero
    assert np.allclose(x_hat, [-2.29255, 0.0, 3.71451, 5.10745], atol=5e-6)

    # Saturation instead of wraparound, for UINT8 and INT8 outputs.
    assert quantize_linear(np.array([-10.0, 10.0]), 0.1, 0).tolist() == [0, 100]
    assert quantize_linear(np.array([-50.0, 50.0]), 0.1, 0, dtype=np.int8).tolist() == [-128, 127]
    # Ties round half to even: 0.5, 1.5, 2.5, -0.5, -1.5 steps.
    ties = np.array([0.5, 1.5, 2.5, -0.5, -1.5])
    assert quantize_linear(ties, 1.0, 0, dtype=np.int8).tolist() == [0, 2, 2, 0, -2]
    # The same code means different things in different domains.
    assert np.isclose(dequantize_linear(np.array([100], np.int8), 0.020, 0)[0], 2.0)
    assert np.isclose(dequantize_linear(np.array([100], np.int8), 0.035, 0)[0], 3.5)


def per_axis_demo():
    """Per-channel weights: one scale per output channel, axis 0 of W [out, in]."""
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.05, (8, 16)).astype(np.float32)
    W[3] *= 20                                    # one channel with a much larger range
    s_w = np.abs(W).max(axis=1) / 127
    zp = np.zeros(8, np.int8)
    qW = quantize_linear(W, s_w, zp, axis=0, dtype=np.int8)
    W_hat = dequantize_linear(qW, s_w, zp, axis=0)
    assert np.abs(qW).max(axis=1).tolist() == [127] * 8      # every row uses its full grid
    assert np.all(np.abs(W_hat - W) <= s_w[:, None] / 2 + 1e-7)
    # The wrong axis attaches scales to the wrong slices (16 columns != 8 scales).
    try:
        quantize_linear(W, s_w, zp, axis=1, dtype=np.int8)
        raise AssertionError("axis=1 must not broadcast 8 scales over 16 columns")
    except ValueError:
        pass
    # Per-tensor scale for comparison: the small rows lose most of their codes.
    q_tensor = quantize_linear(W, np.abs(W).max() / 127, 0, dtype=np.int8)
    print(f"per-axis max codes per row: {np.abs(qW).max(axis=1).tolist()}")
    print(f"per-tensor max codes per row: {np.abs(q_tensor).max(axis=1).tolist()}")


def torch_cross_check():
    """PyTorch's per-tensor quantizer agrees code for code with the reference."""
    import torch
    x = np.random.default_rng(1).uniform(-3, 6, 10_000).astype(np.float32)
    s, z = 7.4 / 255, 79
    q_ref = quantize_linear(x, np.float32(s), z)
    q_torch = torch.quantize_per_tensor(torch.from_numpy(x), s, z, torch.quint8).int_repr()
    mismatches = int(np.sum(q_ref != q_torch.numpy()))
    print(f"torch.quantize_per_tensor mismatches: {mismatches} of {x.size}")
    assert mismatches == 0


def relu_and_pad_in_domain():
    """ReLU is max(q, Z) and Pad inserts Z: both exact in the input domain."""
    s, z = 7.4 / 255, 79
    x = np.random.default_rng(2).uniform(-2.3, 5.1, 1000).astype(np.float32)
    q = quantize_linear(x, s, z)
    relu_int = np.maximum(q, z).astype(np.uint8)
    relu_float = quantize_linear(np.maximum(dequantize_linear(q, s, z), 0), s, z)
    assert np.array_equal(relu_int, relu_float)
    assert dequantize_linear(np.array([z], np.uint8), s, z)[0] == 0.0


def main():
    per_tensor_demo()
    per_axis_demo()
    torch_cross_check()
    relu_and_pad_in_domain()
    print("All checks passed.")


if __name__ == "__main__":
    main()
