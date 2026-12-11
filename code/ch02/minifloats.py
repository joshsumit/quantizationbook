"""Chapter 2, Listing 2.3 -- enumerate narrow floating-point value sets.

Checks the FP4/FP6 element formats, E4M3FN and E4M3FNUZ maxima, and E8M0
scale range described in Chapter 2.
"""
import math

import torch


def minifloat_values(e_bits, m_bits, bias, top="ieee"):
    """Return finite non-negative values for a small float encoding."""
    values = []
    exp_max = 2 ** e_bits - 1
    mant_max = 2 ** m_bits - 1
    for exponent in range(exp_max + 1):
        for mantissa in range(mant_max + 1):
            if exponent == exp_max and top == "ieee":
                continue
            if exponent == exp_max and top == "fn" and mantissa == mant_max:
                continue
            if exponent == 0:
                value = mantissa / 2 ** m_bits * 2.0 ** (1 - bias)
            else:
                value = (1 + mantissa / 2 ** m_bits) * 2.0 ** (exponent - bias)
            values.append(value)
    return sorted(set(values))


def main():
    formats = [
        ("E2M1", 2, 1, 1, "none", 6.0),
        ("E2M3", 2, 3, 1, "none", 7.5),
        ("E3M2", 3, 2, 3, "none", 28.0),
        ("E4M3FN", 4, 3, 7, "fn", 448.0),
        ("E4M3FNUZ", 4, 3, 8, "none", 240.0),
        ("E5M2", 5, 2, 15, "ieee", 57344.0),
    ]
    for name, e, m, bias, policy, maximum in formats:
        largest = max(minifloat_values(e, m, bias, policy))
        print(f"{name:8s} max={largest:g}")
        assert largest == maximum

    e8m0 = [2.0 ** (exponent - 127) for exponent in range(255)]
    assert e8m0[0] == 2.0 ** -127
    assert e8m0[-1] == 2.0 ** 127
    assert all(b == 2 * a for a, b in zip(e8m0, e8m0[1:]))
    print(f"E8M0: {len(e8m0)} powers from 2^-127 to 2^127; 0xFF is NaN")

    assert minifloat_values(2, 1, 1, "none") == [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    ]
    assert torch.finfo(torch.float8_e4m3fn).max == 448.0
    assert torch.finfo(torch.float8_e4m3fnuz).max == 240.0
    assert torch.finfo(torch.float8_e5m2).max == 57344.0
    assert math.isclose(e8m0[-1], 1.7014118e38, rel_tol=1e-6)
    print("All checks passed.")


if __name__ == "__main__":
    main()
