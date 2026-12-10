"""Chapter 20, Listing 20.1: group-wise symmetric INT4 quantization with nibble packing and unpacking.

`quantize_pack_int4` gives each group of g input columns the scale S = absmax/7, rounds to codes
in [-7, 7], and packs two's-complement nibbles two per byte (even column in the low nibble).
`unpack_dequant_int4` sign-extends each nibble and multiplies by the FP16 group scale. The full
file adds the asymmetric UINT4 variant (S = (max - min)/15, integer zero-point per group), a
round-trip test of both, and the chapter's numbers: the local-versus-global worked example, the
metadata table, double quantization, per-channel INT4 versus INT8, and the FP16 0x6400 trick.
"""
import numpy as np


def quantize_pack_int4(W, g=128):
    """Symmetric group-wise INT4: S = absmax/7 per group of g input columns."""
    out_f, in_f = W.shape
    Wg = W.reshape(out_f, in_f // g, g)                # [out, groups, g]
    S = np.abs(Wg).max(axis=-1, keepdims=True) / 7.0   # one scale per group
    S = np.where(S == 0, 1.0, S)
    q = np.clip(np.round(Wg / S), -7, 7).astype(np.int8).reshape(out_f, in_f)
    nib = (q & 0x0F).astype(np.uint8)                  # two's-complement nibble
    packed = nib[:, 0::2] | (nib[:, 1::2] << 4)        # even col -> low nibble
    return packed, S.squeeze(-1).astype(np.float16)

def unpack_dequant_int4(packed, S, g=128):
    lo = (packed & 0x0F).astype(np.int8)
    hi = (packed >> 4).astype(np.int8)
    q = np.empty((packed.shape[0], packed.shape[1] * 2), np.int8)
    q[:, 0::2], q[:, 1::2] = lo, hi
    q = np.where(q > 7, q - 16, q)                     # sign-extend 4 -> 8 bits
    return q.reshape(q.shape[0], -1, g) * S[..., None].astype(np.float32)


def quantize_pack_uint4(W, g=128):
    """Asymmetric group-wise UINT4: S = (max - min)/15, Z = round(-min/S), codes 0..15."""
    out_f, in_f = W.shape
    Wg = W.reshape(out_f, in_f // g, g)
    lo = np.minimum(Wg.min(axis=-1, keepdims=True), 0.0)   # the grid must contain 0
    hi = np.maximum(Wg.max(axis=-1, keepdims=True), 0.0)
    S = (hi - lo) / 15.0
    S = np.where(S == 0, 1.0, S)
    Z = np.round(-lo / S)
    q = np.clip(np.round(Wg / S) + Z, 0, 15).astype(np.uint8).reshape(out_f, in_f)
    packed = q[:, 0::2] | (q[:, 1::2] << 4)            # unsigned nibbles, no sign extension
    return packed, S.squeeze(-1).astype(np.float16), Z.squeeze(-1).astype(np.uint8)


def unpack_dequant_uint4(packed, S, Z, g=128):
    q = np.empty((packed.shape[0], packed.shape[1] * 2), np.int16)
    q[:, 0::2], q[:, 1::2] = packed & 0x0F, packed >> 4
    q = q.reshape(q.shape[0], -1, g) - Z[..., None].astype(np.int16)
    return q * S[..., None].astype(np.float32)


# ---------------------------------------------------------------------------
# Demos.
# ---------------------------------------------------------------------------
def demo_round_trip():
    rng = np.random.default_rng(0)
    W = (rng.standard_t(10, size=(64, 512)) * 0.02).astype(np.float32)
    W[3, 130] = 0.0
    W[5, :128] = 0.0                                   # an all-zero group (S falls back to 1)

    packed, S = quantize_pack_int4(W)
    assert packed.shape == (64, 256) and packed.dtype == np.uint8 and S.shape == (64, 4)
    Wh = unpack_dequant_int4(packed, S).reshape(W.shape)
    S_ref = np.abs(W.reshape(64, 4, 128)).max(-1, keepdims=True) / 7
    S_ref[S_ref == 0] = 1.0
    q_ref = np.clip(np.round(W.reshape(64, 4, 128) / S_ref), -7, 7).reshape(W.shape)
    q_back = np.round(Wh.reshape(64, 4, 128) / S[..., None].astype(np.float32)).reshape(W.shape)
    assert np.array_equal(q_back, q_ref)              # unpack restores every code and sign
    err_sym = np.abs(Wh - W).reshape(64, 4, 128).max(-1)
    assert np.all(err_sym <= S.astype(np.float32) / 2 * 1.002 + 1e-6)   # FP16 scale rounding
    # Nibble layout: element 2i in the low nibble, 2i + 1 in the high nibble.
    q01 = q_ref[0, :2].astype(int)
    assert packed[0, 0] == ((q01[1] & 0xF) << 4) | (q01[0] & 0xF)

    packed_u, S_u, Z_u = quantize_pack_uint4(W)
    Wh_u = unpack_dequant_uint4(packed_u, S_u, Z_u).reshape(W.shape)
    rms = lambda E: float(np.sqrt(np.mean(E**2)))
    print(f"round trip: symmetric INT4 rms error {rms(Wh - W):.2e}, asymmetric UINT4 {rms(Wh_u - W):.2e}")
    assert np.all(np.abs(Wh_u - W) <= S_u.astype(np.float32).repeat(128, axis=1) * 0.5 * 1.002 + 1e-6)
    assert rms(Wh_u - W) < rms(Wh - W)                 # 16 levels in the range beat 15


def demo_worked_example():
    w = 0.05
    def sym(alpha):
        S = alpha / 7
        q = np.clip(np.round(w / S), -7, 7)
        return S, q, S * q
    def asym(lo, hi):
        S = (hi - lo) / 15
        Z = np.round(-lo / S)
        q = np.clip(np.round(w / S) + Z, 0, 15)
        return S, q, S * (q - Z), Z
    rows = [("group 0 sym",) + sym(0.15), ("group 0 asym",) + asym(-0.12, 0.15)[:3],
            ("group 17 sym",) + sym(0.48), ("group 17 asym",) + asym(-0.48, 0.47)[:3],
            ("tensor sym",) + sym(0.52)]
    book = [(0.021429, 2, 0.042857, 0.007143), (0.018, 10, 0.054, 0.004),
            (0.068571, 1, 0.068571, 0.018571), (0.063333, 9, 0.063333, 0.013333),
            (0.074286, 1, 0.074286, 0.024286)]
    for (name, S, q, wh), ref in zip(rows, book):
        print(f"{name:14s} S = {S:.6f}  code {int(q):2d}  w^ = {wh:.6f}  error {abs(wh - w):.6f}")
        assert np.allclose((S, q, wh, abs(wh - w)), ref, atol=5e-7)
    assert asym(-0.12, 0.15)[3] == 7 and asym(-0.48, 0.47)[3] == 8
    assert round(0.024286 / 0.007143, 1) == 3.4
    # Group 0's interval under the tensor step uses codes -2..2; under its own step -6..7.
    for alpha, codes in ((0.52, (-2, 2)), (0.15, (-6, 7))):
        assert (np.round(-0.12 / (alpha / 7)), np.round(0.15 / (alpha / 7))) == codes
    assert (17 * 128, 18 * 128 - 1) == (2176, 2303)


def demo_metadata():
    n = 4096 * 4096
    book = {32: (524_288, 1024, 12.5, 4.500, 4.625), 64: (262_144, 512, 6.25, 4.250, 4.313),
            128: (131_072, 256, 3.125, 4.125, 4.156), 256: (65_536, 128, 1.56, 4.063, 4.078),
            4096: (4_096, 8, 0.1, 4.004, 4.005)}
    for g, ref in book.items():
        scales = n // g
        row = (scales, scales * 2 / 1024, 100 * scales * 2 / (n / 2), 4 + 16 / g, 4 + 20 / g)
        print(f"g = {g:4d}: {row[0]:7,d} scales, {row[1]:6.0f} KiB, {row[2]:6.3f}% of INT4, "
              f"{row[3]:.3f} / {row[4]:.3f} bits per weight")
        assert row[:2] == ref[:2]
        assert np.allclose(np.round(row[2:], 3), ref[2:], atol=0.0051)
    assert n // 2 == 8_388_608 and 2 * n == 32 * 2**20                 # 8 MiB INT4, 32 MiB FP16
    # Double quantization (QLoRA): 0.5 bits per weight -> about 0.127; about 3 GB on 65B.
    dq = 8 / 64 + 32 / (64 * 256)
    saving = 32 / 64 - dq
    print(f"double quantization: {dq:.3f} bits/weight, saving {saving:.3f} bits/weight, "
          f"{saving * 65e9 / 8 / 1e9:.1f} GB on 65B")
    assert round(dq, 3) == 0.127 and round(saving, 3) == 0.373 and round(saving * 65e9 / 8 / 1e9) == 3


def demo_int4_vs_int8_and_bit_trick():
    ratio = 127 / 7
    print(f"per-channel INT4 step / INT8 step = {ratio:.1f}, noise x{ratio**2:.0f}, "
          f"SQNR -{20 * np.log10(ratio):.1f} dB")
    assert round(ratio, 1) == 18.1 and round(ratio**2) == 329 and round(20 * np.log10(ratio), 1) == 25.2
    # GPTQ-style UINT4 with zero-point 8 and scale 2*alpha/15 clips the top weight to 0.93*alpha.
    assert round(7 * 2 / 15, 2) == 0.93
    # FP16 0x6400 is 1024.0; OR-ing a nibble u gives 1024 + u; subtracting 1032 gives u - 8.
    u = np.arange(16, dtype=np.uint16)
    f = (np.uint16(0x6400) | u).view(np.float16)
    assert np.array_equal(f.astype(np.float32), 1024 + u) and np.array_equal(f - np.float16(1032), u.astype(np.int16) - 8)
    print("FP16 bit trick: (0x6400 | u) - 1032 == u - 8 for all 16 nibbles")


if __name__ == "__main__":
    demo_round_trip()
    demo_worked_example()
    demo_metadata()
    demo_int4_vs_int8_and_bit_trick()
    print("all checks passed")
