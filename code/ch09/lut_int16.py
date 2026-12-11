"""Chapter 9, Listing 9.6: a 513-knot interpolated INT16 sigmoid table.

The demo checks the interpolation bound and compares every INT16 input with
the exactly rounded sigmoid output for the Chapter 9 input and output grids.
"""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def build_lut16(fn, s_in, s_out):
    q = np.arange(-32768, 32769, 128)
    values = np.rint(fn(s_in * q) / s_out)
    return np.clip(values, -32768, 32767).astype(np.int32)


def lookup16(table, q):
    q = np.asarray(q, dtype=np.int32)
    index = 256 + (q >> 7)
    fraction = q & 0x7F
    base, next_value = table[index], table[index + 1]
    return base + (((next_value - base) * fraction + 64) >> 7)


def main():
    s_in, s_out = 8 / 32768, 1 / 32768
    table = build_lut16(sigmoid, s_in, s_out)
    assert table.size == 513
    print(f"table bytes: {2 * table.size} (full table: 128 KiB)")

    step = 128 * s_in
    grid = np.linspace(-8, 8, 200001)
    sig = sigmoid(grid)
    second_derivative = np.max(
        np.abs(sig * (1 - sig) * (1 - 2 * sig))
    )
    bound = step * step / 8 * second_derivative
    print(
        f"interpolation bound: {bound / s_out:.2f} output steps"
    )
    assert abs(bound - 1.17e-5) < 0.01e-5
    assert abs(bound / s_out - 0.38) < 0.01

    q = np.arange(-32768, 32768)
    exact = np.rint(sigmoid(s_in * q) / s_out)
    output = lookup16(table, q)
    difference = output - exact
    real_error = np.abs(output * s_out - sigmoid(s_in * q)) / s_out
    rms = np.sqrt(np.mean(real_error**2))
    round_rms = np.sqrt(
        np.mean((exact * s_out - sigmoid(s_in * q)) ** 2)
    ) / s_out
    print(
        f"off by one: {np.mean(difference != 0):.1%}; "
        f"max error: {real_error.max():.2f} steps"
    )
    print(f"RMS: {rms:.2f} steps; exact-rounding RMS: {round_rms:.2f}")
    assert np.abs(difference).max() <= 1
    assert abs(np.mean(difference != 0) - 0.216) < 0.001
    assert abs(real_error.max() - 1.26) < 0.01
    assert abs(rms - 0.39) < 0.005
    assert abs(round_rms - 0.29) < 0.005
    print("worked lookup q=1000:", int(lookup16(table, [1000])[0]))
    print("all checks passed")


if __name__ == "__main__":
    main()
