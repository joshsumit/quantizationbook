"""Chapter 5, Listing 5.1 -- absmax scales at each granularity, rank-one rescale.

One function computes symmetric absmax scales at per-tensor, per-channel
(axis 0 of W [out, in], i.e. reduce over `in`), per-token and per-group
granularity by choosing the reduction axis. The integer GEMM of per-token
codes times per-channel codes is then rescaled by the outer product of the
two scale vectors (the axis rule). The demo also reproduces the chapter's
four-channel example and the metadata-overhead table.
"""
import numpy as np


def absmax_scale(t, axis=None, q_max=127):
    """Symmetric absmax scale; reduce over `axis` (None = whole tensor)."""
    amax = np.max(np.abs(t), axis=axis, keepdims=axis is not None)
    return np.maximum(amax, 1e-12) / q_max


def listing_5_1():
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.02, (4096, 4096))          # [out, in]
    X = rng.normal(0, 1.0, (16, 4096))             # [tokens, in]

    s_tensor  = absmax_scale(W)                    # scalar
    s_channel = absmax_scale(W, axis=1)            # [out, 1]: reduce over in
    s_token   = absmax_scale(X, axis=1)            # [tokens, 1]
    g = 128                                        # group size along in
    s_group   = absmax_scale(W.reshape(4096, -1, g), axis=2, q_max=7)  # [out, in/g, 1]

    qW = np.clip(np.rint(W / s_channel), -127, 127)        # per-channel codes
    qX = np.clip(np.rint(X / s_token), -127, 127)          # per-token codes
    Y = (qX @ qW.T) * s_token * s_channel.T        # integer GEMM, then rank-1 rescale

    assert np.ndim(s_tensor) == 0
    assert s_channel.shape == (4096, 1) and s_token.shape == (16, 1)
    assert s_group.shape == (4096, 32, 1)

    # The float GEMM on integer-valued codes is exact; redo it in INT64 to show
    # the rescale really is applied to a pure integer result.
    acc = qX.astype(np.int64) @ qW.astype(np.int64).T
    assert np.abs(acc).max() < 2**31                       # fits an INT32 accumulator
    assert np.array_equal(acc * s_token * s_channel.T, Y)

    Y_ref = X @ W.T
    rel = np.linalg.norm(Y - Y_ref) / np.linalg.norm(Y_ref)
    print(f"Listing 5.1: W8A8 per-token x per-channel GEMM, relative error {rel:.4f}")
    assert rel < 0.02
    return W, X


def four_channel_example():
    """Per-tensor vs per-channel INT8 scales for row maxima 0.12, 0.45, 0.08, 2.1."""
    row_max = np.array([0.12, 0.45, 0.08, 2.1])
    W = np.diag(row_max) @ np.ones((4, 8))         # each row reaches its maximum
    s_tensor = absmax_scale(W)
    s_channel = absmax_scale(W, axis=1).ravel()
    gain = s_tensor / s_channel
    top_code = np.rint(row_max / s_tensor)
    print(f"\nper-tensor S = {s_tensor:.6f}; per-channel S = {np.round(s_channel, 6)}")
    print(f"step shrinks by {np.round(gain, 1)}; per-tensor top codes {top_code}")
    assert round(s_tensor, 6) == 0.016535
    assert np.array_equal(np.round(s_channel, 6), [0.000945, 0.003543, 0.000630, 0.016535])
    # Row 2's factor is exactly 2.1/0.08 = 26.25, which the book prints as 26.3.
    assert np.allclose(gain, [17.5, 4.7, 26.3, 1.0], atol=0.05)
    assert top_code[0] == 7 and top_code[2] == 5


def metadata_bits(granule, scale_bits, zero_point_bits=0):
    """Extra bits per element for one scale (and zero-point) per granule."""
    return (scale_bits + zero_point_bits) / granule


def metadata_table():
    rows = [
        ("per-channel 4096x4096, FP32", metadata_bits(4096, 32), 0.008),
        ("per-block 128x128, FP32", metadata_bits(128 * 128, 32), 0.002),
        ("per-group g=128, FP16", metadata_bits(128, 16), 0.125),
        ("per-group g=128, FP16 + 4-bit Z", metadata_bits(128, 16, 4), 0.156),
        ("per-group g=32, FP16", metadata_bits(32, 16), 0.5),
        ("MXFP4, E8M0 per 32", metadata_bits(32, 8), 0.25),
        ("NVFP4, E4M3 per 16", metadata_bits(16, 8), 0.5),
    ]
    print("\nscheme                            extra bits/element")
    for name, bits, book in rows:
        print(f"{name:34s}{bits:.4f}")
        assert round(bits, 3) == book
    # 16 KiB of FP32 scales for 16 MiB of INT8 weights.
    assert 4096 * 4 == 16 * 2**10 and 4096 * 4096 == 16 * 2**20
    # 7B model at 4.125 bits per weight: about 3.61 GB.
    gb = 7e9 * (4 + metadata_bits(128, 16)) / 8 / 1e9
    print(f"7B INT4-g128 footprint: {gb:.2f} GB")
    assert round(gb, 2) == 3.61


def main():
    listing_5_1()
    four_channel_example()
    metadata_table()
    print("All checks passed.")


if __name__ == "__main__":
    main()
