"""Chapter 11, Listing 11.4: pre-packing INT8 weights for VNNI and computing per-channel sums.

`pack_vnni` reorders W [N, K] (row = output channel) into [N/16, K/4, 16, 4], padding with zero
weights, so that one 64-byte load feeds vpdpbusd with 4 consecutive k values for each of
16 channels. The demo reproduces the listing's (1, 2, 16, 4) shape, runs an emulated vpdpbusd
loop over the packed buffer (the loop of Listing 11.2) against W @ x, and uses the weight sums
for the zero-point fold and for oneDNN's +128 signed-input compensation.
"""
import numpy as np


def pack_vnni(W, n_block=16, k_block=4):
    """W: int8 [N, K] (row = output channel). Returns [N/16, K/4, 16, 4] so that one
    64-byte load feeds vpdpbusd: 16 output channels x 4 consecutive k values."""
    N, K = W.shape
    Np = -(-N // n_block) * n_block                    # pad N and K up to the block size
    Kp = -(-K // k_block) * k_block
    Wp = np.zeros((Np, Kp), dtype=np.int8)             # padded weights are zero
    Wp[:N, :K] = W
    packed = Wp.reshape(Np // n_block, n_block, Kp // k_block, k_block)
    packed = np.ascontiguousarray(packed.transpose(0, 2, 1, 3))
    w_sum = Wp.astype(np.int32).sum(axis=1)            # per-channel sum: Z_x and +128 terms
    return packed, w_sum


def dot_packed(x_u8, packed):
    """Emulate Listing 11.2 for every block of 16 channels: for each group of 4 k values,
    broadcast 4 activation bytes and vpdpbusd them against 16 x 4 packed weights."""
    n_blocks, k_groups = packed.shape[:2]
    Kp = 4 * k_groups
    x = np.zeros(Kp, dtype=np.int32)
    x[:len(x_u8)] = x_u8                               # padded activations meet zero weights
    y = np.zeros(16 * n_blocks, dtype=np.int32)
    for nb in range(n_blocks):
        acc = np.zeros(16, dtype=np.int32)
        for g in range(k_groups):
            acc += packed[nb, g].astype(np.int32) @ x[4 * g:4 * g + 4]   # 16 lanes
        y[16 * nb:16 * nb + 16] = acc
    return y


if __name__ == "__main__":
    W = np.arange(-64, 64, dtype=np.int8).reshape(16, 8)
    packed, w_sum = pack_vnni(W)
    print(packed.shape, packed[0, 0, :2])                 # (1, 2, 16, 4) first two channels
    assert packed.shape == (1, 2, 16, 4)
    assert packed[0, 0, :2].tolist() == [[-64, -63, -62, -61], [-56, -55, -54, -53]]
    assert packed[0, 1, 0].tolist() == [-60, -59, -58, -57]        # next 4 k of channel 0
    assert np.array_equal(w_sum, W.astype(np.int32).sum(axis=1))

    # A layer that needs padding: N = 20 -> 32 channels, K = 10 -> 12.
    rng = np.random.default_rng(0)
    N, K = 20, 10
    W = rng.integers(-128, 128, (N, K)).astype(np.int8)
    packed, w_sum = pack_vnni(W)
    print("padded layer:", (N, K), "->", packed.shape)
    assert packed.shape == (2, 3, 16, 4)
    assert np.all(w_sum[N:] == 0)                       # padded channels are all zero

    # The packed dot product equals the [N, K] one.
    x = rng.integers(0, 256, K).astype(np.uint8)
    y_ref = W.astype(np.int32) @ x.astype(np.int32)
    assert np.array_equal(dot_packed(x, packed)[:N], y_ref)

    # UINT8 activations with zero-point Z_x: y = sum (x - Z_x) w = x . w - Z_x * w_sum.
    Z_x = 79
    y_real = W.astype(np.int32) @ (x.astype(np.int32) - Z_x)
    assert np.array_equal(dot_packed(x, packed)[:N] - Z_x * w_sum[:N], y_real)

    # INT8 activations: add 128 to feed vpdpbusd's unsigned operand, subtract 128 * w_sum.
    x_s8 = rng.integers(-128, 128, K).astype(np.int8)
    x_shifted = (x_s8.astype(np.int16) + 128).astype(np.uint8)
    y_s8 = dot_packed(x_shifted, packed)[:N] - 128 * w_sum[:N]
    assert np.array_equal(y_s8, W.astype(np.int32) @ x_s8.astype(np.int32))
    print("packed dot products, zero-point fold and signed-input compensation: ok")
    print("all checks passed")
