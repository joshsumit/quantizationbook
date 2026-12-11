"""Chapter 2, Listing 2.1 -- decode the fields of a binary floating-point value.

`decode_fp32` is the listing: it splits an FP32 value into sign, biased
exponent and mantissa and classifies it as zero, subnormal, normal, inf or NaN.
`decode_bits` generalizes the same table to any (exponent, mantissa) width, and
`format_limits` derives the rows of the Chapter 2 format table (FP32, TF32,
FP16, BF16) from the field widths alone.
"""
import math
import struct

import numpy as np


def decode_fp32(x: float):
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    sign = bits >> 31
    exp_field = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    if exp_field == 0xFF:                       # infinity or NaN
        kind = "nan" if mantissa else "inf"
        value = float("nan") if mantissa else (-1) ** sign * float("inf")
    elif exp_field == 0:
        # Zero or subnormal: no implicit 1.
        kind = "subnormal" if mantissa else "zero"
        value = (-1) ** sign * (mantissa / 2**23) * 2.0 ** -126
    else:                                       # normal: implicit leading 1
        kind = "normal"
        value = (-1) ** sign * (1 + mantissa / 2**23) * 2.0 ** (exp_field - 127)
    return f"0x{bits:08X}", sign, exp_field, mantissa, kind, value


def decode_bits(bits: int, exp_bits: int, mant_bits: int):
    """Decode an IEEE-style bit pattern with arbitrary field widths.

    The layout is [sign | exponent | mantissa] with bias 2**(exp_bits-1) - 1,
    and the all-ones exponent reserved for inf/NaN, as in IEEE 754.
    Returns (sign, exp_field, mantissa, kind, value).
    """
    bias = 2 ** (exp_bits - 1) - 1
    exp_max = 2 ** exp_bits - 1
    sign = (bits >> (exp_bits + mant_bits)) & 1
    exp_field = (bits >> mant_bits) & exp_max
    mantissa = bits & (2 ** mant_bits - 1)
    s = (-1) ** sign
    if exp_field == exp_max:
        kind = "nan" if mantissa else "inf"
        value = float("nan") if mantissa else s * float("inf")
    elif exp_field == 0:
        kind = "subnormal" if mantissa else "zero"
        value = s * (mantissa / 2 ** mant_bits) * 2.0 ** (1 - bias)
    else:
        kind = "normal"
        value = s * (1 + mantissa / 2 ** mant_bits) * 2.0 ** (exp_field - bias)
    return sign, exp_field, mantissa, kind, value


# Field widths (exponent, mantissa) of the formats in the Chapter 2 table.
FORMATS = {
    "FP32": (8, 23),
    "TF32": (8, 10),
    "FP16": (5, 10),
    "BF16": (8, 7),
}


def format_limits(exp_bits: int, mant_bits: int):
    """Return max finite, minimum values, ULP at 1.0 and decimal digits."""
    bias = 2 ** (exp_bits - 1) - 1
    largest = (2 - 2.0 ** -mant_bits) * 2.0 ** bias
    smallest_normal = 2.0 ** (1 - bias)
    smallest_subnormal = 2.0 ** (1 - bias - mant_bits)
    ulp_at_one = 2.0 ** -mant_bits
    digits = (mant_bits + 1) * math.log10(2)
    return largest, smallest_normal, smallest_subnormal, ulp_at_one, digits


def fp16_bits(x: float) -> int:
    # Overflow to inf is the behaviour under test, so silence NumPy's warning.
    with np.errstate(over="ignore"):
        return int(np.array(x, dtype=np.float16).view(np.uint16))


def bf16_bits(x: float) -> int:
    """FP32 -> BF16 by dropping the low 16 bits with round-half-to-even."""
    b = struct.unpack(">I", struct.pack(">f", x))[0]
    lsb = (b >> 16) & 1
    return ((b + 0x7FFF + lsb) >> 16) & 0xFFFF


def main():
    # Listing 2.1 outputs as printed in the book.
    r = decode_fp32(2.5)
    print(r)
    assert r == ("0x40200000", 0, 128, 2097152, "normal", 2.5)
    r = decode_fp32(0.1)
    print(r)
    assert r == ("0x3DCCCCCD", 0, 123, 5033165, "normal",
                 0.10000000149011612)
    r = decode_fp32(1e-40)
    print(r)
    assert r[:5] == ("0x000116C2", 0, 0, 71362, "subnormal")
    assert r[5] == 9.99994610111476e-41

    # Special values from the five-row table.
    for pattern, kind in [(0x00000000, "zero"), (0x80000000, "zero"),
                          (0x00000001, "subnormal"), (0x7F800000, "inf"),
                          (0x7FC00000, "nan")]:
        assert decode_bits(pattern, 8, 23)[3] == kind
    assert decode_bits(0x00000001, 8, 23)[4] == 2.0 ** -149

    # The generalized decoder agrees with the FP32 listing.
    for x in [2.5, 0.1, -3.75, 1e-40, 6.5e4]:
        bits = int(decode_fp32(x)[0], 16)
        assert decode_bits(bits, 8, 23)[4] == decode_fp32(x)[5]

    # Format table rows derived from field widths.
    print("\nformat  max finite  min normal  min subnormal  ULP@1  digits")
    for name, (e, m) in FORMATS.items():
        big, nmin, smin, ulp, dig = format_limits(e, m)
        smin_text = "—" if name == "TF32" else f"{smin:.3e}"
        print(f"{name:6s}  {big:.3e}  {nmin:.3e}    "
              f"{smin_text:>9s}      {ulp:.2e}   {dig:.1f}")
    assert format_limits(5, 10)[0] == 65504.0
    assert f"{format_limits(5, 10)[1]:.2e}" == "6.10e-05"
    assert f"{format_limits(5, 10)[2]:.2e}" == "5.96e-08"
    assert f"{format_limits(8, 7)[0]:.2e}" == "3.39e+38"
    assert f"{format_limits(8, 7)[2]:.1e}" == "9.2e-41"
    assert f"{format_limits(8, 23)[0]:.2e}" == "3.40e+38"
    digits = [round(format_limits(*FORMATS[name])[4], 1) for name in FORMATS]
    assert digits == [7.2, 3.3, 3.3, 2.4]

    # FP16 decode of real bit patterns, and the overflow boundary at 65,520.
    assert decode_bits(fp16_bits(65504.0), 5, 10)[4] == 65504.0
    assert decode_bits(fp16_bits(65519.0), 5, 10)[4] == 65504.0
    assert decode_bits(fp16_bits(65520.0), 5, 10)[3] == "inf"
    print("\nFP16: 65519 -> 65504, 65520 -> inf")

    # BF16: 257 is a tie between 256 and 258 and rounds to even (256).
    assert decode_bits(bf16_bits(257.0), 8, 7)[4] == 256.0
    assert decode_bits(bf16_bits(259.0), 8, 7)[4] == 260.0
    print("BF16: 257 -> 256, 259 -> 260")
    print("All checks passed.")


if __name__ == "__main__":
    main()
