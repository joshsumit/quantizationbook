"""Chapter 7, Listing 7.5 -- INT16 capacity and an A2Q row-norm bound.

The demo checks worst-case INT4 product capacities and verifies that the
activation bound times the INT4 weight L1 norm fits the signed accumulator.
"""
import numpy as np


def max_terms(acc_bits, product_abs_max):
    """Conservative count for same-sign terms, with no bias."""
    return (2 ** (acc_bits - 1) - 1) // product_abs_max


def a2q_l1_limit(acc_bits, activation_abs_max, bias_code=0):
    """Largest safe weight-code L1 norm after reserving room for bias."""
    headroom = 2 ** (acc_bits - 1) - 1 - abs(bias_code)
    if headroom < 0:
        raise ValueError("bias does not fit the positive accumulator range")
    return headroom // activation_abs_max


def main():
    int4_int4_terms = max_terms(16, 8 * 8)
    int4_int8_terms = max_terms(16, 8 * 128)
    assert int4_int4_terms == 511
    assert int4_int8_terms == 31

    activation_max = 127
    limit = a2q_l1_limit(16, activation_max)
    weights = np.array([7] * 36 + [1] * 6, dtype=np.int8)
    l1_norm = int(np.abs(weights).sum())
    worst_dot = activation_max * l1_norm
    assert limit == l1_norm == 258
    assert worst_dot == 32766 <= 32767
    assert activation_max * (l1_norm + 1) == 32893 > 32767
    assert a2q_l1_limit(16, activation_max, bias_code=100) == 257

    print(f"INT16 term limits: INT4xINT4={int4_int4_terms}, "
          f"INT4xINT8={int4_int8_terms}")
    print(f"A2Q bound: L1 <= {limit}; example L1={l1_norm}, "
          f"worst dot={worst_dot}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
