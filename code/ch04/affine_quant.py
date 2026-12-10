"""Chapter 4, Listing 4.1 -- affine and symmetric quantization parameters.

Computes scale S and zero-point Z for asymmetric (affine) and symmetric
quantization, and implements quantize / dequantize. Beyond the listing this
file adds input validation, the degenerate all-zero range, and the full-range
symmetric variant (S = 2*alpha/255 on [-128, 127]). The demo reproduces the
[-2.3, 5.1] UINT8 running example (S = 0.0290196, Z = 79) and the other
worked numbers of Chapter 4.
"""
import numpy as np


def affine_qparams(r_min, r_max, q_min=0, q_max=255):
    _validate(r_min, r_max, q_min, q_max)
    r_min, r_max = min(r_min, 0.0), max(r_max, 0.0)    # range must contain 0
    if r_max == r_min:                                 # all-zero tensor
        # Any S reproduces 0 exactly; S = 1 avoids dividing by zero later.
        return 1.0, int(np.clip(0, q_min, q_max))
    S = (r_max - r_min) / (q_max - q_min)
    Z = int(np.clip(np.rint(q_min - r_min / S), q_min, q_max))
    return S, Z


def symmetric_qparams(r_min, r_max, q_max=127):
    _validate(r_min, r_max, -q_max, q_max)
    alpha = max(abs(r_min), abs(r_max))                # largest magnitude
    if alpha == 0.0:
        return 1.0, 0
    return alpha / q_max, 0                            # codes in [-q_max, q_max]


def symmetric_full_range_qparams(r_min, r_max, bits=8):
    """Symmetric grid on the full signed range [-2^(b-1), 2^(b-1)-1].

    Spreads [-alpha, alpha] over all 2^b - 1 steps: S = 2*alpha/(2^b - 1).
    Gains a fraction of a percent of resolution over S = alpha/127 and gives
    up exact symmetry (the most negative code has no positive partner).
    """
    _validate(r_min, r_max, -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    alpha = max(abs(r_min), abs(r_max))
    if alpha == 0.0:
        return 1.0, 0
    return 2 * alpha / (2 ** bits - 1), 0


def quantize(r, S, Z, q_min, q_max):
    return np.clip(np.rint(r / S) + Z, q_min, q_max).astype(np.int32)


def dequantize(q, S, Z):
    return S * (q.astype(np.float64) - Z)


def _validate(r_min, r_max, q_min, q_max):
    if not (np.isfinite(r_min) and np.isfinite(r_max)):
        raise ValueError(f"range must be finite, got [{r_min}, {r_max}]")
    if r_min > r_max:
        raise ValueError(f"r_min {r_min} > r_max {r_max}")
    if q_min >= q_max:
        raise ValueError(f"q_min {q_min} must be below q_max {q_max}")


def main():
    # Listing 4.1: the running example on UINT8.
    S, Z = affine_qparams(-2.3, 5.1)                       # 0.0290196, 79
    r = np.array([0.0, 3.7, -2.3, 5.1, 6.0, 1.50, 1.51])
    q = quantize(r, S, Z, 0, 255)                          # [79 207 0 255 255 131 131]
    r_hat = dequantize(q, S, Z)
    print(f"S = {S:.7f}, Z = {Z}")
    print(q, np.round(r_hat, 5))
    assert round(S, 7) == 0.0290196 and Z == 79
    assert q.tolist() == [79, 207, 0, 255, 255, 131, 131]
    assert np.allclose(r_hat, [0.0, 3.71451, -2.29255, 5.10745, 5.10745,
                               1.50902, 1.50902], atol=5e-6)
    assert r_hat[0] == 0.0                                 # exact-zero invariant
    # Endpoint shift: both endpoint errors equal 0.00745 (0.257 steps).
    assert np.allclose(np.abs(r_hat[2:4] - r[2:4]), 0.00745, atol=5e-6)

    # The 3.7 tie depends on the last bit of S. With S = 7.4/255 the FP64
    # quotient is exactly 127.5 (RNE -> 128). Listing 4.1 computes the width as
    # 5.1 - (-2.3) = 7.3999999999999995, and the quotient lands just above the
    # tie, as it does in FP32; every rounding mode then gives 128.
    print(f"3.7/S FP64 = {3.7 / S!r}, with S = 7.4/255: {3.7 / (7.4 / 255)!r}, "
          f"FP32 = {np.float32(3.7) / np.float32(S)!r}")
    assert 3.7 / (7.4 / 255) == 127.5 and np.rint(127.5) == 128
    assert 3.7 / S > 127.5
    assert np.float32(3.7) / np.float32(S) > np.float32(127.5)

    # Asymmetric on signed codes: [-3, 2] on INT8 gives Z = 25.
    S8, Z8 = affine_qparams(-3.0, 2.0, -128, 127)
    assert round(S8, 4) == 0.0196 and Z8 == 25
    # ReLU6 on UINT8: Z = 0, S = 6/255.
    assert affine_qparams(0.0, 6.0) == (6 / 255, 0)
    # The range is extended to contain zero: [0.5, 3] -> [0, 3].
    assert affine_qparams(0.5, 3.0) == (3 / 255, 0)
    # Symmetric on unsigned codes: [-5.1, 5.1] on UINT8 gives Z = 128.
    Su, Zu = affine_qparams(-5.1, 5.1)
    assert round(Su, 12) == 0.04 and Zu == 128
    # Degenerate all-zero range: still finite, still exact zero.
    Sz, Zz = affine_qparams(0.0, 0.0)
    assert dequantize(quantize(np.zeros(3), Sz, Zz, 0, 255), Sz, Zz).tolist() == [0, 0, 0]

    # Symmetric vs asymmetric on the running example.
    Ss, _ = symmetric_qparams(-2.3, 5.1)
    print(f"symmetric S = {Ss:.7f}, ratio to asymmetric {Ss / S:.2f}")
    assert round(Ss, 7) == 0.0401575 and round(Ss / S, 2) == 1.38
    x = np.array([0.5, 1.5, 3.0])
    qa, qs = quantize(x, S, Z, 0, 255), quantize(x, Ss, 0, -127, 127)
    print("asym", qa, np.round(dequantize(qa, S, Z), 5),
          "| sym", qs, np.round(dequantize(qs, Ss, 0), 5))
    assert qa.tolist() == [96, 131, 182] and qs.tolist() == [12, 37, 75]
    assert np.allclose(dequantize(qa, S, Z), [0.49333, 1.50902, 2.98902], atol=5e-6)
    assert np.allclose(dequantize(qs, Ss, 0), [0.48189, 1.48583, 3.01181], atol=5e-6)
    # Codes -127..-58 cover [-5.1, -2.3) and never occur: 70 codes, about 27%.
    lowest_used = int(quantize(np.array([-2.3]), Ss, 0, -127, 127)[0])
    unused = lowest_used - (-127)
    assert lowest_used == -57 and unused == 70 and int(100 * unused / 255) == 27

    # Full-range symmetric variant: S = 2*alpha/255.
    Sf, _ = symmetric_full_range_qparams(-2.3, 5.1)
    assert np.isclose(Sf, 2 * 5.1 / 255) and Sf < Ss
    print(f"full-range symmetric S = {Sf:.7f} ({100 * (1 - Sf / Ss):.2f}% finer)")

    # Endpoint-aligned grid (no zero-point) puts its nearest point at -0.00745.
    assert round(-2.3 + 79 * S, 5) == -0.00745
    # Old r_min + q*S form on UINT8 [-1, 1]: nearest points to zero are +-0.0039.
    old = -1.0 + np.arange(256) * 2 / 255
    assert np.allclose(sorted(np.abs(old))[:2], 1 / 255) and not np.any(old == 0)

    # Validation rejects inverted ranges.
    try:
        affine_qparams(1.0, -1.0)
        raise AssertionError("inverted range must raise")
    except ValueError:
        pass
    print("All checks passed.")


if __name__ == "__main__":
    main()
