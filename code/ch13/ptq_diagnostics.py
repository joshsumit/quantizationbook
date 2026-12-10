"""Chapter 13, Listing 13.2: shared-range weight collapse and outlier ratio.

The demo reproduces the per-tensor codes [1, 1], per-channel codes [76, 89],
and the outlier ratio 104 from the chapter's weight example.

Run: python3 code/ch13/ptq_diagnostics.py
"""

import numpy as np


def demo():
    weights = np.full((4096, 1), 0.05)
    weights[-1, 0] = 5.2
    values = np.array([0.030, 0.035])
    scale_tensor = np.max(np.abs(weights)) / 127
    scale_rows = np.max(np.abs(weights), axis=1) / 127
    codes_tensor = np.rint(values / scale_tensor).astype(int)
    codes_row = np.rint(values / scale_rows[0]).astype(int)
    rho = np.max(np.abs(weights)) / np.percentile(
        np.abs(weights), 99.9)
    print(f"per-tensor codes: {codes_tensor}")
    print(f"per-channel codes: {codes_row}")
    print(f"per-tensor outlier ratio: {rho:.0f}")
    assert np.array_equal(codes_tensor, [1, 1])
    assert np.array_equal(codes_row, [76, 89])
    assert rho == 104


if __name__ == "__main__":
    demo()
