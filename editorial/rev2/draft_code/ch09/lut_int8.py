"""Chapter 9, Listing 9.5: a 256-entry lookup table for an 8-bit unary operator.

Any elementwise function of an 8-bit input has only 256 possible inputs, so it is
exactly a table: T[q] = quantize(fn(dequantize(q))). The demo builds the sigmoid
table on the Part I activation domain (S = 7.4/255, Z = 79, UINT8) with the output
grid S_out = 1/256, Z_out = 0, and checks the numbers quoted in Chapter 9: the
sample entries, the 172 distinct output codes, and the error bound of half an
output step (the table adds no error beyond the final rounding).
"""
import numpy as np


def build_lut(fn, S_in, Z_in, S_out, Z_out, q_min=0, q_max=255):
    """Tabulate fn for every input code: T[q] = quantize(fn(dequantize(q)))."""
    q = np.arange(q_min, q_max + 1)
    y = fn(S_in * (q - Z_in))                  # exact real output per code
    t = np.rint(y / S_out) + Z_out             # requantize once, offline
    return np.clip(t, q_min, q_max).astype(np.int32)


def apply_lut(table, q, q_min=0):
    """One gather per element; the table replaces rescale, fn and requantize."""
    return table[np.asarray(q) - q_min]


def sigmoid(r):
    return 1.0 / (1.0 + np.exp(-r))


def main():
    S_x, Z_x = 7.4 / 255, 79                   # Part I activation domain
    T = build_lut(sigmoid, S_x, Z_x, 1 / 256, 0)   # output grid 1/256, Z = 0
    sample = [0, 40, 79, 100, 255]
    print("T at", sample, "=", T[sample])
    assert list(T[sample]) == [23, 62, 128, 166, 254]

    # The table equals the float reference on every code, by construction.
    q = np.arange(256)
    y = sigmoid(S_x * (q - Z_x))
    err = np.abs(apply_lut(T, q) / 256 - y)
    print(f"max error {err.max():.5f} (half a step = {0.5 / 256:.5f})")
    assert err.max() <= 0.5 / 256 + 1e-12

    # Sigmoid saturates, so input codes collide on the same output code.
    n_distinct = len(np.unique(T))
    print("distinct output codes:", n_distinct)
    assert n_distinct == 172

    # A signed INT8 table: TFLite fixes the sigmoid output at (1/256, -128).
    T8 = build_lut(sigmoid, 0.05, 0, 1 / 256, -128, q_min=-128, q_max=127)
    assert T8[0 + 128] == 0                    # sigmoid(0) = 0.5 -> code 0
    print("table size:", T.nbytes // 4, "entries of one byte each in a kernel")
    print("all checks passed")


if __name__ == "__main__":
    main()
