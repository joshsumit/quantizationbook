"""Chapter 9, Listing 9.5: an exact 256-entry INT8 unary-function table.

The demo builds sigmoid for the Part I UINT8 input domain, checks selected
entries and all 256 outputs, then verifies a signed INT8 table entry.
"""
import numpy as np


def build_lut(fn, s_in, z_in, s_out, z_out, q_min=0, q_max=255):
    q = np.arange(q_min, q_max + 1)
    real = fn(s_in * (q - z_in))
    codes = np.rint(real / s_out) + z_out
    return np.clip(codes, q_min, q_max).astype(np.int32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    s_x, z_x = 7.4 / 255, 79
    table = build_lut(sigmoid, s_x, z_x, 1 / 256, 0)
    sample = [0, 40, 79, 100, 255]
    print("table entries:", table[sample].tolist())
    assert table[sample].tolist() == [23, 62, 128, 166, 254]

    q = np.arange(256)
    reference = sigmoid(s_x * (q - z_x))
    error = np.abs(table / 256 - reference)
    print(f"maximum error: {error.max():.5f}")
    assert error.max() <= 0.5 / 256 + 1e-12
    assert len(np.unique(table)) == 172

    signed = build_lut(
        sigmoid, 0.05, 0, 1 / 256, -128, q_min=-128, q_max=127
    )
    assert signed[128] == 0
    print("all checks passed")


if __name__ == "__main__":
    main()
