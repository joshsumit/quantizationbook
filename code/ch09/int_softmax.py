"""Chapter 9, Listing 9.7: fixed-point integer softmax with Q30 intermediates.

The demo evaluates the I-BERT second-order exponential approximation, then
normalizes one row to UINT8 probabilities at scale 1/256. It checks the
worked row and error against FP32 softmax for 20 seeded rows of width 4096.
"""
import numpy as np

Q = 30
ONE = 1 << Q
LN2_Q30 = 744_261_118
A_Q30 = 384_936_444
B_Q30 = 1_452_772_688
C_Q30 = 369_367_187
INPUT_SCALE_Q30 = 1 << 24  # S = 1/64, encoded offline in Q30


def round_div_even(numerator, denominator):
    """Round an integer ratio to nearest, with ties to even."""
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    if 2 * remainder > denominator:
        quotient += 1
    elif 2 * remainder == denominator and quotient % 2:
        quotient += 1
    return sign * quotient


def exp_q30(x_q30):
    """Approximate exp(x) for x <= 0, returning a Q30 integer."""
    z = (-x_q30) // LN2_Q30
    p = x_q30 + z * LN2_Q30
    t = p + B_Q30
    t_squared = round_div_even(t * t, ONE)
    value = round_div_even(A_Q30 * t_squared, ONE) + C_Q30
    return 0 if z >= 31 else round_div_even(value, 1 << z)


def integer_softmax(q, scale_q30=INPUT_SCALE_Q30):
    """Return UINT8 softmax codes at scale 1/256 and zero-point 0."""
    q = np.asarray(q, dtype=np.int64)
    shifted = q - q.max()
    x_q30 = shifted * scale_q30
    exp_values = [exp_q30(int(x)) for x in x_q30]
    total = sum(exp_values)
    codes = [round_div_even(value * 256, total) for value in exp_values]
    return np.clip(codes, 0, 255)


def float_softmax(x):
    exponentials = np.exp(x - np.max(x))
    return exponentials / exponentials.sum()


def polynomial_error():
    p_q30 = np.arange(-744_261_118, 1, 1000, dtype=np.int64)
    actual = np.exp(p_q30 / ONE)
    approx = np.array([exp_q30(int(p)) / ONE for p in p_q30])
    error = float(np.max(np.abs(actual - approx)))
    print(f"Q30 exponential max error: {error:.6f}")
    assert error < 0.0022


def worked_row():
    q = np.array([128, 64, 6, -96], dtype=np.int64)
    codes = integer_softmax(q)
    reference = float_softmax(q / 64)
    exact_codes = np.rint(reference * 256).astype(int)
    print("integer codes:", codes.tolist())
    print("exactly rounded:", exact_codes.tolist())
    assert codes.tolist() == [166, 61, 25, 5]
    assert exact_codes.tolist() == [166, 61, 25, 5]


def random_rows():
    rng = np.random.default_rng(0)
    worst_steps = 0.0
    differing_codes = 0
    for _ in range(20):
        q = np.rint(rng.normal(0, 2, 4096) * 64).astype(np.int64)
        codes = integer_softmax(q)
        reference = float_softmax(q / 64)
        worst_steps = max(
            worst_steps,
            float(np.max(np.abs(codes / 256 - reference)) * 256),
        )
        differing_codes += int(
            np.sum(codes != np.rint(reference * 256))
        )
    print(f"worst error: {worst_steps:.3f} output steps")
    print(f"codes differing from exact rounding: {differing_codes}")
    assert worst_steps < 1.5
    assert differing_codes < 50


if __name__ == "__main__":
    polynomial_error()
    worked_row()
    random_rows()
    print("all checks passed")
