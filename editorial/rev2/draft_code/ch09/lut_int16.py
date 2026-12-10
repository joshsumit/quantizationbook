"""Chapter 9, Listing 9.6: a 513-entry interpolated table for a 16-bit operator.

A full table for INT16 input would need 65,536 entries (128 KiB of INT16).
TFLite's 16x8 kernels and the TOSA TABLE operator instead store 513 knots, one
every 128 input codes, index them with the high 9 bits of the input and
interpolate linearly with the low 7 bits. The demo applies sigmoid with an input
grid S_in = 8/32768 (range [-8, 8)) and the output grid S_out = 1/32768, and
checks the Chapter 9 numbers: the knot spacing h = 1/32 in real units, the
interpolation bound h^2/8 * max|f''| = 1.17e-5 (0.38 of an output step), and
the measured error over all 65,536 inputs: at most one code from the exactly
rounded result, off by one at 21.6% of inputs, worst real error 1.26 steps and
RMS 0.39 steps against 0.29 for exact rounding.
"""
import numpy as np


def build_lut16(fn, S_in, S_out):
    """513 knots at input codes -32768, -32640, ..., +32768 (every 128)."""
    q = np.arange(-32768, 32769, 128)
    y = np.rint(fn(S_in * q) / S_out)
    return np.clip(y, -32768, 32767).astype(np.int32)


def lookup16(lut, q):
    """Interpolate between knots with the low 7 bits of q, as TFLite does."""
    q = np.asarray(q, dtype=np.int32)
    idx = 256 + (q >> 7)                        # high 9 bits: which knot
    frac = q & 0x7F                             # low 7 bits: where in step
    base, nxt = lut[idx], lut[idx + 1]
    return base + (((nxt - base) * frac + 64) >> 7)


def sigmoid(r):
    return 1.0 / (1.0 + np.exp(-r))


def main():
    S_in, S_out = 8 / 32768, 1 / 32768
    lut = build_lut16(sigmoid, S_in, S_out)
    assert lut.size == 513
    print(f"table: {lut.size} entries, {2 * lut.size} bytes "
          f"(full table: {2 * 65536 // 1024} KiB)")

    # Interpolation error bound: h^2/8 * max|f''|, f'' of sigmoid peaks at 0.0962.
    h = 128 * S_in
    r = np.linspace(-8, 8, 200001)
    s = sigmoid(r)
    f2 = np.max(np.abs(s * (1 - s) * (1 - 2 * s)))
    bound = h * h / 8 * f2
    print(f"h = {h}, max|f''| = {f2:.4f}, bound = {bound:.3g} "
          f"= {bound / S_out:.2f} output steps")
    assert h == 1 / 32 and abs(f2 - 0.0962) < 1e-4
    assert abs(bound - 1.17e-5) < 0.01e-5 and abs(bound / S_out - 0.38) < 0.01

    # Every INT16 input against the exactly rounded output code.
    q = np.arange(-32768, 32768)
    exact = np.rint(sigmoid(S_in * q) / S_out)
    diff = lookup16(lut, q) - exact
    real_err = np.abs(lookup16(lut, q) * S_out - sigmoid(S_in * q)) / S_out
    print(f"codes off by one: {np.mean(diff != 0):.1%}, max |diff| "
          f"{np.abs(diff).max():.0f}, max real error {real_err.max():.2f} steps")
    rms = np.sqrt(np.mean(real_err ** 2))
    rms_round = np.sqrt(np.mean((exact * S_out - sigmoid(S_in * q)) ** 2)) / S_out
    print(f"rms error {rms:.2f} steps (exact rounding alone: {rms_round:.2f})")
    assert np.abs(diff).max() <= 1 and abs(np.mean(diff != 0) - 0.216) < 0.001
    assert abs(real_err.max() - 1.26) < 0.01
    assert abs(rms - 0.39) < 0.005 and abs(rms_round - 0.29) < 0.005
    print("worked lookup: q = 1000 ->", int(lookup16(lut, 1000)),
          "exact", int(exact[1000 + 32768]))
    print("all checks passed")


if __name__ == "__main__":
    main()
