"""Chapter 7, Listing 7.4 -- quantized convolution through explicit im2col.

The demo checks dequantized convolution against integer accumulators, exposes
the wrong-zero padding error, and exercises grouped and depthwise filters.
"""
import numpy as np


def im2col_q(x_q, kernel, stride, pad_code):
    """Build NHWC patches, inserting the activation zero-point at the border."""
    batch, height, width, channels = x_q.shape
    kh, kw = kernel
    pad_h, pad_w = kh // 2, kw // 2
    out_h = (height + 2 * pad_h - kh) // stride + 1
    out_w = (width + 2 * pad_w - kw) // stride + 1
    columns = np.empty((batch * out_h * out_w, kh, kw, channels),
                       dtype=x_q.dtype)
    row = 0
    for b in range(batch):
        for oh in range(out_h):
            for ow in range(out_w):
                patch = np.full((kh, kw, channels), pad_code, dtype=x_q.dtype)
                for iy in range(kh):
                    for ix in range(kw):
                        y = oh * stride + iy - pad_h
                        x = ow * stride + ix - pad_w
                        if 0 <= y < height and 0 <= x < width:
                            patch[iy, ix] = x_q[b, y, x]
                columns[row] = patch
                row += 1
    return columns, (batch, out_h, out_w)


def qconv2d_im2col(x_q, w_q, s_x, s_w, z_x, groups=1, pad_code=None):
    """Run a symmetric-weight NHWC convolution and return codes and real values."""
    if pad_code is None:
        pad_code = z_x
    batch, _, _, channels = x_q.shape
    out_channels, kh, kw, channels_per_group = w_q.shape
    if channels != channels_per_group * groups or out_channels % groups:
        raise ValueError("input and output channels must divide into groups")
    stride = 1
    columns, shape = im2col_q(x_q, (kh, kw), stride, pad_code)
    locations = columns.shape[0]
    outputs_per_group = out_channels // groups
    acc = np.empty((locations, out_channels), dtype=np.int64)
    for group in range(groups):
        c0 = group * channels_per_group
        c1 = c0 + channels_per_group
        n0 = group * outputs_per_group
        n1 = n0 + outputs_per_group
        x_group = columns[:, :, :, c0:c1].reshape(locations, -1).astype(
            np.int64)
        w_group = w_q[n0:n1].reshape(outputs_per_group, -1).astype(np.int64)
        acc[:, n0:n1] = (x_group - z_x) @ w_group.T
    if np.abs(acc).max(initial=0) >= 2**31:
        raise OverflowError("INT32 accumulator bound exceeded")
    acc = acc.astype(np.int32)
    output = acc.reshape(batch, shape[1], shape[2], out_channels)
    real = output.astype(np.float64) * (s_x * np.asarray(s_w))
    return output, real


def float_conv2d(x_q, w_q, s_x, s_w, z_x, groups=1):
    """Direct FP64 convolution of the dequantized input and weights."""
    x = (x_q.astype(np.float64) - z_x) * s_x
    batch, height, width, channels = x.shape
    out_channels, kh, kw, channels_per_group = w_q.shape
    weights = w_q.astype(np.float64) * np.asarray(s_w)[:, None, None, None]
    pad_h, pad_w = kh // 2, kw // 2
    out = np.zeros((batch, height, width, out_channels), dtype=np.float64)
    outputs_per_group = out_channels // groups
    for b in range(batch):
        for oy in range(height):
            for ox in range(width):
                for oc in range(out_channels):
                    group = oc // outputs_per_group
                    c0 = group * channels_per_group
                    for ky in range(kh):
                        for kx in range(kw):
                            iy, ix = oy + ky - pad_h, ox + kx - pad_w
                            if 0 <= iy < height and 0 <= ix < width:
                                x_part = x[b, iy, ix, c0:c0 + channels_per_group]
                                w_part = weights[oc, ky, kx]
                                out[b, oy, ox, oc] += x_part @ w_part
    return out


def check_grouped_and_depthwise():
    rng = np.random.default_rng(7)
    x_q = rng.integers(0, 256, size=(1, 3, 3, 4), dtype=np.uint8)
    z_x, s_x = 127, 0.02
    for groups, out_channels, channels_per_group in ((2, 6, 2), (4, 4, 1)):
        w_q = rng.integers(-7, 8, size=(out_channels, 3, 3,
                                        channels_per_group), dtype=np.int8)
        s_w = np.linspace(0.01, 0.02, out_channels)
        _, real = qconv2d_im2col(x_q, w_q, s_x, s_w, z_x, groups)
        reference = float_conv2d(x_q, w_q, s_x, s_w, z_x, groups)
        assert np.allclose(real, reference, rtol=0, atol=1e-12)
    print("grouped and depthwise convolutions match FP64 references")


def main():
    # At a 3x3 filter corner, 5*64 taps are padding, each with code Z_x.
    z_x = 10
    x_q = np.full((1, 3, 3, 64), z_x, dtype=np.uint8)
    w_q = np.ones((1, 3, 3, 64), dtype=np.int8)
    s_x, s_w = 0.1, np.array([0.01])
    correct, real = qconv2d_im2col(x_q, w_q, s_x, s_w, z_x)
    wrong, _ = qconv2d_im2col(
        x_q, w_q, s_x, s_w, z_x, pad_code=0)
    reference = float_conv2d(x_q, w_q, s_x, s_w, z_x)
    assert correct[0, 0, 0, 0] == 0
    assert wrong[0, 0, 0, 0] == -3200
    assert np.array_equal(real, reference)
    assert not np.array_equal(correct, wrong)
    print("corner accumulator: correct=0, pad-code-0=-3200")
    check_grouped_and_depthwise()
    print("All checks passed.")


if __name__ == "__main__":
    main()
