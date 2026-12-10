"""Chapter 2, Listing 2.3 -- enumerate the value set of a small float format.

`minifloat_values` builds every finite non-negative value of a format from its
exponent width, mantissa width, bias and policy for the all-ones exponent:
"ieee" reserves the whole top binade for inf/NaN (E5M2), "fn" reserves only
the all-ones mantissa there for NaN (E4M3FN), and "none" uses every code for a
finite value (E4M3FNUZ, whose NaN takes the -0 pattern, and the FP4/FP6
element formats). The demo reproduces Table 2.6 of Chapter 2 and checks
E4M3's largest value of 448 against the 240 that IEEE rules would give.
"""
import math

import torch


def minifloat_values(e_bits, m_bits, bias, top="ieee"):
    vals = set()
    for E in range(2 ** e_bits):
        for m in range(2 ** m_bits):
            top_binade = E == 2 ** e_bits - 1
            if top_binade and (top == "ieee"
                               or (top == "fn" and m == 2 ** m_bits - 1)):
                continue                       # inf or NaN code
            if E == 0:                         # subnormal: no implicit 1
                v = m / 2 ** m_bits * 2.0 ** (1 - bias)
            else:                              # normal: implicit leading 1
                v = (1 + m / 2 ** m_bits) * 2.0 ** (E - bias)
            vals.add(v)
    return sorted(vals)


print(minifloat_values(2, 1, 1, "none"))         # E2M1 (FP4)
# [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
print(max(minifloat_values(4, 3, 7, "ieee")))    # E4M3 under IEEE rules: 240
print(max(minifloat_values(4, 3, 7, "fn")))      # E4M3FN as shipped: 448

# (name, e_bits, m_bits, bias, top policy, largest, smallest positive)
TABLE = [
    ("E4M3FN", 4, 3, 7, "fn", 448.0, 2.0 ** -9),
    ("E4M3FNUZ", 4, 3, 8, "none", 240.0, 2.0 ** -10),
    ("E5M2", 5, 2, 15, "ieee", 57344.0, 2.0 ** -16),
    ("E3M2 (FP6)", 3, 2, 3, "none", 28.0, 2.0 ** -4),
    ("E2M3 (FP6)", 2, 3, 1, "none", 7.5, 2.0 ** -3),
    ("E2M1 (FP4)", 2, 1, 1, "none", 6.0, 0.5),
]


def main():
    assert minifloat_values(2, 1, 1, "none") == [0, .5, 1, 1.5, 2, 3, 4, 6]
    assert max(minifloat_values(4, 3, 7, "ieee")) == 240.0
    print("\nformat       largest     smallest>0  finite values >= 0")
    for name, e, m, bias, top, big, small in TABLE:
        v = minifloat_values(e, m, bias, top)
        print(f"{name:11s} {max(v):9g}   {v[1]:.3g}       {len(v)}")
        assert max(v) == big and v[1] == small

    # The PyTorch dtypes agree on the FP8 maxima.
    assert torch.finfo(torch.float8_e4m3fn).max == 448.0
    assert torch.finfo(torch.float8_e4m3fnuz).max == 240.0
    assert torch.finfo(torch.float8_e5m2).max == 57344.0

    # E8M0 (MX shared scale): 8 exponent bits, no sign, no mantissa, bias
    # 127; codes 0..254 are 2**-127 .. 2**127, and 0xFF is NaN. No zero.
    e8m0 = [2.0 ** (E - 127) for E in range(255)]
    assert e8m0[0] == 2.0 ** -127 and e8m0[-1] == 2.0 ** 127
    assert all(b / a == 2.0 for a, b in zip(e8m0, e8m0[1:]))
    print(f"E8M0: 2^-127 ({e8m0[0]:.2e}) .. 2^127 ({e8m0[-1]:.2e}), "
          f"{len(e8m0)} powers of two")
    assert math.isclose(e8m0[-1], 1.70e38, rel_tol=1e-3)
    print("All checks passed.")


if __name__ == "__main__":
    main()
