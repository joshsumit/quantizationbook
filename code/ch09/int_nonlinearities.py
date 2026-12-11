"""Chapter 9, Listing 9.8: integer GELU and LayerNorm reference arithmetic.

The demo evaluates I-BERT's integer-only GELU polynomial and computes
LayerNorm statistics with integer sums, integer square root, and integer
division. Floating point appears only in the comparison references.
"""
import math
import numpy as np

Q = 30
ONE = 1 << Q
INV_SQRT2_Q30 = 759_250_125
GELU_A_Q30 = -310_096_639
GELU_B_Q30 = -1_899_449_287
GELU_LIMIT_Q30 = 1_899_449_287


def round_div_even(numerator, denominator):
    """Round an integer ratio to nearest, with ties to even."""
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    if 2 * remainder > denominator:
        quotient += 1
    elif 2 * remainder == denominator and quotient % 2:
        quotient += 1
    return sign * quotient


def multiply_q30(left, right):
    return round_div_even(left * right, ONE)


def integer_gelu(x_q30):
    """I-BERT-style GELU approximation for an input represented in Q30."""
    scaled = multiply_q30(x_q30, INV_SQRT2_Q30)
    magnitude = min(abs(scaled), GELU_LIMIT_Q30)
    offset = magnitude + GELU_B_Q30
    square = multiply_q30(offset, offset)
    erf_magnitude = ONE + multiply_q30(GELU_A_Q30, square)
    if scaled == 0:
        erf_q30 = 0
    else:
        erf_q30 = erf_magnitude if scaled > 0 else -erf_magnitude
    return round_div_even(multiply_q30(x_q30, ONE + erf_q30), 2)


def integer_sqrt_round_even(value):
    if value < 2:
        return value
    root = 1 << ((value.bit_length() + 1) // 2)
    while True:
        candidate = (root + value // root) // 2
        if candidate >= root:
            break
        root = candidate
    lower_error = value - root * root
    upper_error = (root + 1) ** 2 - value
    if upper_error < lower_error or (
        upper_error == lower_error and root % 2
    ):
        root += 1
    return root


def integer_layer_norm(row_q30):
    """Normalize one fixed-point row; the example omits learned affine terms."""
    count = len(row_q30)
    mean = round_div_even(sum(row_q30), count)
    centered = [value - mean for value in row_q30]
    variance = round_div_even(sum(value * value for value in centered), count)
    stddev = integer_sqrt_round_even(variance)
    return [round_div_even(value * ONE, stddev) for value in centered]


def gelu_reference(value):
    return value * 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def test_gelu():
    values = np.linspace(-4, 4, 80_001)
    codes = np.rint(values * ONE).astype(np.int64)
    result = np.array([integer_gelu(int(code)) for code in codes]) / ONE
    errors = np.abs(result - np.array([gelu_reference(x) for x in values]))
    maximum = float(errors.max())
    mean = float(errors.mean())
    at_one = integer_gelu(ONE) / ONE
    print(f"GELU x=1: {at_one:.6f}; reference {gelu_reference(1):.6f}")
    print(f"GELU max error {maximum:.5f}; mean error {mean:.5f}")
    assert maximum < 0.0185
    assert abs(at_one - 0.83715) < 0.0001


def test_layer_norm():
    row = [ONE, 2 * ONE, 4 * ONE, 5 * ONE]
    normalized = np.array(integer_layer_norm(row)) / ONE
    reference = (np.array([1.0, 2.0, 4.0, 5.0]) - 3.0) / math.sqrt(2.5)
    print("LayerNorm integer:", np.round(normalized, 4).tolist())
    print("LayerNorm reference:", np.round(reference, 4).tolist())
    assert np.max(np.abs(normalized - reference)) < 1e-8


if __name__ == "__main__":
    test_gelu()
    test_layer_norm()
    print("all checks passed")
