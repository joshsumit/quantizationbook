"""Chapter 9, Listing 9.1: the Q31 fixed-point multiplier and shift for a real rescale factor.

`quantize_multiplier` turns a real factor m > 0 into an integer M in [2**30, 2**31) and a
shift e with m ~= M * 2**(e - 31), using frexp. The demo reproduces the boundary-B1 numbers
of Chapter 9 (m = 0.000237 / 0.0891), the m = 1.7 left-shift case, the renormalisation and
flush-to-zero edge cases, and the 2**-31 relative-error bound.
"""
import math
import random


def quantize_multiplier(real):
    """Represent real > 0 as M * 2**(shift - 31), with M a Q31 integer in [2**30, 2**31)."""
    if real == 0.0:
        return 0, 0
    m0, shift = math.frexp(real)          # real = m0 * 2**shift, m0 in [0.5, 1)
    M = round(m0 * (1 << 31))             # Q31 mantissa
    if M == (1 << 31):                    # m0 rounded up to 1.0: renormalise
        M //= 2
        shift += 1
    if shift < -31:                       # too small to represent: flush to zero
        return 0, 0
    return M, shift                       # shift > 0 means left shift (real >= 1)


def requantize_real(acc, m, z_out=0, q_min=0, q_max=255):
    """Reference requantization in real arithmetic: clamp(round(m * acc) + Z, q_min, q_max)."""
    return min(max(round(m * acc) + z_out, q_min), q_max)


def relative_error(real):
    M, shift = quantize_multiplier(real)
    return abs(M * 2.0 ** (shift - 31) - real) / real


def demo_boundary_b1():
    S_acc, S_h = 0.000237, 0.0891
    m = S_acc / S_h
    assert abs(m - 0.00265993) < 5e-9

    # The three outcomes of requantization, plus the Chapter 7 channel (A = 12,106).
    cases = {47_382: 126, 47_490: 126, 98_000: 255, 12_106: 32}
    for acc, expected in cases.items():
        q = requantize_real(acc, m)
        err = abs(q * S_h - acc * S_acc)
        print(f"A = {acc:6d}: m*A = {m * acc:9.4f} -> code {q:3d}, error {err:.4f}")
        assert q == expected
    assert abs(126 * S_h - 47_382 * S_acc - (-0.0029)) < 1e-4     # in range: error 0.0029
    assert abs(47_490 * S_acc - 47_382 * S_acc - 0.0256) < 1e-4   # collision: 0.0256 apart
    assert abs(98_000 * S_acc - 255 * S_h - 0.5055) < 1e-4        # clipping: error 0.5055

    # Naive n = 31 multiplier versus the normalised one.
    M_naive = round(m * 2**31)
    rel_naive = abs(M_naive / 2**31 - m) / m
    M, shift = quantize_multiplier(m)
    rel_norm = relative_error(m)
    print(f"naive n=31: M = {M_naive}, rel. error {rel_naive:.2e}")
    print(f"normalised: M = {M}, shift = {shift}, total right shift {31 - shift}, "
          f"rel. error {rel_norm:.2e}")
    assert M_naive == 5_712_162 and M_naive < 2**23
    assert abs(rel_naive - 1.9e-8) < 0.1e-8
    assert (M, shift) == (1_462_313_444, -8)
    assert abs(rel_norm - 2.4e-10) < 0.1e-10
    assert 70 < rel_naive / rel_norm < 90                         # "about eighty times"


def demo_edge_cases():
    assert quantize_multiplier(1.7) == (1_825_361_101, 1)          # m >= 1: left shift by 1

    # m0 * 2**31 = 2**31 - 0.25 rounds up to 2**31, which does not fit in INT32.
    M, shift = quantize_multiplier(1.0 - 2.0**-33)
    print("renormalised:", (M, shift))
    assert (M, shift) == (1 << 30, 1)

    assert quantize_multiplier(2.0**-40) == (0, 0)                 # flushed to zero
    assert quantize_multiplier(0.0) == (0, 0)

    # Because M >= 2**30, the relative error is at most 2**-31 for any factor.
    rng = random.Random(0)
    worst = max(relative_error(10.0 ** rng.uniform(-8, 3)) for _ in range(100_000))
    print(f"worst relative error over 100k factors: {worst:.2e} (bound {2.0**-31:.2e})")
    assert worst <= 2.0**-31


if __name__ == "__main__":
    S_acc, S_out = 0.000237, 0.0891
    M, shift = quantize_multiplier(S_acc / S_out)
    print(M, shift, M * 2.0 ** (shift - 31))  # 1462313444 -8 0.0026599326...
    print(quantize_multiplier(1.7))          # (1825361101, 1)
    demo_boundary_b1()
    demo_edge_cases()
    print("all checks passed")
