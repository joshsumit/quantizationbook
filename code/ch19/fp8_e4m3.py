"""Chapter 19, Listing 19.1: bit-level E4M3FN decode and round-to-nearest-even encode.

`e4m3_decode` and `e4m3_encode` are the listing (the encoder saturates at +-448, or follows the
OCP non-saturating rule under which anything that rounds past 448 becomes NaN). The full file
adds a generic encoder/decoder for the four FP8 formats of the chapter (E4M3FN, E5M2, E4M3FNUZ,
E5M2FNUZ), enumerates their finite codes (254 / 248 / 255 / 255) and tests every encoder bit for
bit against PyTorch's `torch.float8_*` casts over a sweep of float32 inputs: all BF16-pattern
floats, a strided sweep over all 2**32 float32 bit patterns, every grid point and midpoint and
their float32 neighbours, overflow thresholds, infinities and NaN. The demo also checks the
chapter's worked numbers (binade steps, 0.91 -> 0.9375, 0.352 -> 0.34375, Figure 19.1's 95
codes, FN -> FNUZ reinterpretation, PyTorch's non-saturating casts).
"""
from dataclasses import dataclass

import numpy as np
import torch


def e4m3_decode(b):
    b = np.asarray(b, dtype=np.uint8).astype(np.int32)
    s, e, m = b >> 7, (b >> 3) & 0xF, b & 0x7
    v = np.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * 2.0**(e - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)        # S.1111.111 = NaN
    return np.where(s == 1, -v, v)

_VALS = e4m3_decode(np.arange(127, dtype=np.uint8))       # codes 0..126, ascending

def e4m3_encode(x, saturate=True):
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 448.0) if saturate else np.abs(x)
    i = np.clip(np.searchsorted(_VALS, a), 1, 126)
    lo, hi = _VALS[i - 1], _VALS[i]
    up = (a - lo > hi - a) | ((a - lo == hi - a) & (i % 2 == 0))   # ties to even
    code = np.where(up, i, i - 1).astype(np.uint8)
    code = np.where(a > 464.0, 0x7F, code)                 # rounds past 448 -> NaN
    code = np.where(np.isnan(a), 0x7F, code)               # NaN stays NaN
    return code | (np.signbit(x).astype(np.uint8) << 7)


# ---------------------------------------------------------------------------
# The four FP8 formats of the chapter, encoded and decoded from their bit definitions.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fp8Format:
    name: str
    exp_bits: int
    man_bits: int
    bias: int
    special: str            # "fn": S.1..1.1..1 is NaN; "ieee": top exponent is Inf/NaN; "fnuz": 0x80 is NaN
    torch_dtype: torch.dtype


E4M3FN = Fp8Format("E4M3FN", 4, 3, 7, "fn", torch.float8_e4m3fn)
E5M2 = Fp8Format("E5M2", 5, 2, 15, "ieee", torch.float8_e5m2)
E4M3FNUZ = Fp8Format("E4M3FNUZ", 4, 3, 8, "fnuz", torch.float8_e4m3fnuz)
E5M2FNUZ = Fp8Format("E5M2FNUZ", 5, 2, 16, "fnuz", torch.float8_e5m2fnuz)
FORMATS = (E4M3FN, E5M2, E4M3FNUZ, E5M2FNUZ)


def fp8_decode(b, fmt):
    b = np.asarray(b, dtype=np.uint8).astype(np.int32)
    M, e_top, m_top = fmt.man_bits, (1 << fmt.exp_bits) - 1, (1 << fmt.man_bits) - 1
    s, e, m = b >> 7, (b >> M) & e_top, b & m_top
    v = np.where(e == 0, m / 2**M * 2.0 ** (1 - fmt.bias), (1 + m / 2**M) * 2.0 ** (e - fmt.bias))
    v = np.where(s == 1, -v, v)
    if fmt.special == "fn":
        v = np.where((e == e_top) & (m == m_top), np.nan, v)
    elif fmt.special == "ieee":
        v = np.where(e == e_top, np.where(m == 0, np.copysign(np.inf, v), np.nan), v)
    else:
        v = np.where(b == 0x80, np.nan, v)
    return v


def positive_grid(fmt):
    """Finite non-negative values in code order (codes 0..max_code are ascending)."""
    vals = fp8_decode(np.arange(128, dtype=np.uint8), fmt)
    max_code = int(np.flatnonzero(np.isfinite(vals))[-1])
    return vals[: max_code + 1]


def fp8_encode(x, fmt, saturate=True):
    """Round to nearest, ties to even. Overflow saturates, or becomes Inf (E5M2) / NaN."""
    vals = positive_grid(fmt)
    top = len(vals) - 1                                  # code of the largest finite value
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), vals[top]) if saturate else np.abs(x)
    i = np.clip(np.searchsorted(vals, a), 1, top)
    lo, hi = vals[i - 1], vals[i]
    up = (a - lo > hi - a) | ((a - lo == hi - a) & (i % 2 == 0))   # code parity = mantissa parity
    code = np.where(up, i, i - 1).astype(np.uint8)
    # Past the largest value the next (virtual) grid point is max + one top-binade step; a tie
    # with it rounds up when max has an odd mantissa (E5M2, FNUZ) and down otherwise (E4M3FN).
    mid = vals[top] + (vals[top] - vals[top - 1]) / 2
    overflow = (a > mid) | ((a == mid) & (top % 2 == 1))
    if fmt.special == "fnuz":
        code = np.where(overflow | np.isnan(a), 0x80, code)
        neg = np.signbit(x) & (code != 0) & (code != 0x80)       # no negative zero
        return code | (neg.astype(np.uint8) << 7)
    over_code = 0x7C if fmt.special == "ieee" else 0x7F          # Inf or NaN
    code = np.where(overflow, over_code, code)
    code = np.where(np.isnan(a), 0x7F, code)
    return code | (np.signbit(x).astype(np.uint8) << 7)


# ---------------------------------------------------------------------------
# Bit-for-bit comparison with PyTorch.
# ---------------------------------------------------------------------------
def torch_codes(x32, fmt, saturate):
    t = torch.from_numpy(x32)
    if saturate:                       # PyTorch's cast does not saturate: clamp first
        vmax = float(positive_grid(fmt)[-1])
        t = t.clamp(-vmax, vmax)
    return t.to(fmt.torch_dtype).view(torch.uint8).numpy()


def test_inputs(fmt, stride):
    """float32 test set: all BF16 patterns, a strided sweep of all 2**32 patterns, every grid
    point, every midpoint and their float32 neighbours (both signs), and the specials."""
    bf16_patterns = (np.arange(1 << 16, dtype=np.uint32) << 16).view(np.float32)
    sweep = np.arange(0, 1 << 32, stride, dtype=np.uint64).astype(np.uint32).view(np.float32)
    g = positive_grid(fmt)
    g = np.append(g, 2 * g[-1] - g[-2])                 # virtual point past the max
    pts = np.concatenate([g, (g[1:] + g[:-1]) / 2]).astype(np.float32)
    near = np.concatenate([pts, np.nextafter(pts, np.float32(np.inf)),
                           np.nextafter(pts, np.float32(0))])
    special = np.array([np.inf, np.nan, 1e30, 1e-30, 0.0], np.float32)
    x = np.concatenate([bf16_patterns, sweep, near, special])
    return np.concatenate([x, -x])


def check_against_torch(fmt, encode, stride):
    x = test_inputs(fmt, stride)
    for saturate in (True, False):
        with np.errstate(invalid="ignore"):              # the sweep contains signalling NaNs
            ours = encode(x, saturate)
        ref = torch_codes(x, fmt, saturate)
        bad = np.flatnonzero(ours != ref)
        assert bad.size == 0, (fmt.name, saturate, x[bad[:5]], ours[bad[:5]], ref[bad[:5]])
    return x.size


def demo_torch_agreement():
    n = check_against_torch(E4M3FN, lambda x, sat: e4m3_encode(x, sat), stride=257)
    print(f"Listing 19.1 e4m3_encode == torch.float8_e4m3fn on {n:,} float32 inputs "
          f"(saturating and non-saturating, incl. +-Inf, NaN, -0)")
    for fmt in FORMATS:
        n = check_against_torch(fmt, lambda x, sat, f=fmt: fp8_encode(x, f, sat), stride=1021)
        codes = np.arange(256, dtype=np.uint8)
        ref = torch.from_numpy(codes).view(fmt.torch_dtype).float().numpy()
        ours = fp8_decode(codes, fmt)
        with np.errstate(invalid="ignore"):
            assert np.array_equal(ours, ref.astype(np.float64), equal_nan=True), fmt.name
        print(f"  {fmt.name:9s} encode/decode == {str(fmt.torch_dtype):21s} on {n:,} inputs, all 256 codes")
    assert np.array_equal(e4m3_decode(np.arange(256)), fp8_decode(np.arange(256), E4M3FN), equal_nan=True)


# ---------------------------------------------------------------------------
# The chapter's numbers.
# ---------------------------------------------------------------------------
def demo_format_table():
    book = {"E4M3FN": (254, 448, 2**-6, 2**-9), "E5M2": (248, 57344, 2**-14, 2**-16),
            "E4M3FNUZ": (255, 240, 2**-7, 2**-10), "E5M2FNUZ": (255, 57344, 2**-15, 2**-17)}
    for fmt in FORMATS:
        v = fp8_decode(np.arange(256), fmt)
        finite = v[np.isfinite(v)]
        pos = np.unique(finite[finite > 0])
        min_normal = 2.0 ** (1 - fmt.bias)
        row = (finite.size, finite.max(), min_normal, pos[0])
        print(f"{fmt.name:9s} bias {fmt.bias:2d}: finite codes {row[0]}, max {row[1]:g}, "
              f"smallest normal 2^{int(np.log2(row[2]))}, smallest subnormal 2^{int(np.log2(row[3]))}")
        assert row == book[fmt.name]
    v = fp8_decode(np.arange(256), E4M3FN)
    assert np.unique(v[np.isfinite(v)]).size == 253                 # +0 and -0 coincide
    assert 448 == 2**8 * 1.75 and 57344 == 2**15 * 1.75
    # E5M2 is the top byte of an FP16 number.
    f16 = (np.arange(256, dtype=np.uint16) << 8).view(np.float16).astype(np.float64)
    assert np.array_equal(fp8_decode(np.arange(256), E5M2), f16, equal_nan=True)


def demo_grid():
    # Binade table: exponent field -> step.
    for e, step in [(0, 0.00195), (1, 0.00195), (4, 0.0156), (5, 0.0313), (7, 0.125),
                    (10, 1), (12, 4), (15, 32)]:
        codes = np.arange(e * 8, e * 8 + 8 - (e == 15))           # e = 15 loses its NaN code
        vals = e4m3_decode(codes)
        assert np.allclose(np.diff(vals), np.diff(vals)[0])        # uniform inside a binade
        assert np.isclose(np.diff(vals)[0], step, rtol=0.005)   # book rounds to 3 digits
    # Relative rounding error of normals is at most 2^-4 (E4M3) and 2^-3 (E5M2).
    for fmt, bound in ((E4M3FN, 2**-4), (E5M2, 2**-3)):
        lo, hi = 2.0 ** (1 - fmt.bias), positive_grid(fmt)[-1]
        x = np.exp(np.random.default_rng(0).uniform(np.log(lo), np.log(hi), 200_000))
        rel = np.abs(fp8_decode(fp8_encode(x, fmt), fmt) - x) / x
        assert rel.max() <= bound
    # Worked points.
    dec = lambda x: float(e4m3_decode(e4m3_encode(x)))
    assert 1.0625 not in _VALS and dec(0.9999) == 1.0
    assert e4m3_decode(e4m3_encode(1.0) - 1) == 0.9375 and e4m3_decode(e4m3_encode(1.0) + 1) == 1.125
    assert dec(0.91) == 0.9375 and dec(0.352) == 0.34375 and round(0.352 - 0.34375, 5) == 0.00825
    # Figure 19.1: at scale 1/128 (max 3.5), 95 positive codes lie below 0.25.
    assert np.sum((_VALS > 0) & (_VALS / 128 < 0.25)) == 95 and _VALS[-1] / 128 == 3.5
    print("grid: binade steps, 2^-4 / 2^-3 relative bounds, worked points and Figure 19.1 check")


def demo_cast_behaviour():
    # PyTorch's .to(float8) is non-saturating.
    t = torch.tensor([500.0, -600.0]).to(torch.float8_e4m3fn).float()
    assert torch.isnan(t).all()
    assert torch.isinf(torch.tensor([70000.0]).to(torch.float8_e5m2).float()).all()
    assert np.isnan(e4m3_decode(e4m3_encode([500.0, -600.0], saturate=False))).all()
    assert list(e4m3_decode(e4m3_encode([500.0, -600.0]))) == [448.0, -448.0]
    # FN bytes reinterpreted as FNUZ decode to half their value (except 0x80 and the FN NaNs).
    codes = np.array([c for c in range(256) if c not in (0x00, 0x80, 0x7F, 0xFF)], np.uint8)
    assert np.array_equal(fp8_decode(codes, E4M3FNUZ), fp8_decode(codes, E4M3FN) / 2)
    assert fp8_decode(e4m3_encode(448.0), E4M3FNUZ) == 224.0
    # FNUZ codes with e = 15, m = 7 (magnitude 240) are NaN patterns in FN.
    assert fp8_decode(0x7F, E4M3FNUZ) == 240.0 and np.isnan(fp8_decode(0x7F, E4M3FN))
    print("casts: 500 and -600 -> NaN, 70000 -> Inf in E5M2; FN as FNUZ = half value, 448 -> 224")


if __name__ == "__main__":
    demo_format_table()
    demo_grid()
    demo_cast_behaviour()
    demo_torch_agreement()
    print("all checks passed")
