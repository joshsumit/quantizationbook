"""Chapter 3, Listing 3.1 -- uniform/log grids and nearest-level snapping.

Builds endpoint-aligned uniform grids and a power-of-two grid, and quantizes
values onto any sorted grid by brute-force nearest-level search with
saturation at the ends. The demo reproduces the chapter's step-size table,
shows that the 4-bit grid on [-1, 1] has no level at 0, and checks the
[-2.3, 5.1] running example (zero falls between codes 79 and 80).
"""
import numpy as np


def uniform_grid(r_min, r_max, bits):
    L = 2 ** bits                        # number of codes
    return np.linspace(r_min, r_max, L)  # L levels, L - 1 equal steps


def log2_grid(bits):                     # zero plus powers of two up to 1
    return np.concatenate(([0.0], 2.0 ** -np.arange(2 ** bits - 2, -1, -1)))


def snap(x, grid):
    """Nearest-level quantization onto an arbitrary sorted grid.
    Values beyond the ends saturate at grid[0] or grid[-1] (clipping)."""
    x = np.clip(x, grid[0], grid[-1])
    code = np.abs(x[..., None] - grid).argmin(axis=-1)
    return code, grid[code]


def step_size(r_min, r_max, bits):
    """Fence-post rule: L codes span L - 1 steps."""
    return (r_max - r_min) / (2 ** bits - 1)


def main():
    # Listing 3.1 demo.
    g = uniform_grid(-1.0, 1.0, 4)
    codes, levels = snap(np.array([0.0, 0.31, 1.5]), g)
    # 0.0 ties between levels; argmin keeps the lower code.
    print("4-bit grid on [-1, 1]:", np.round(g, 4))
    print("codes", codes, "-> levels", np.round(levels, 4))
    assert codes.tolist() == [7, 10, 15]
    assert np.allclose(levels, [-1 / 15, 1 / 3, 1.0])
    assert not np.any(g == 0.0), "0.0 must not be on the 4-bit grid"
    assert np.isclose(g[7], -g[8])       # zero sits exactly halfway

    # Step-size table: 8 bits divide by 255, 4 bits by 15.
    print("\ninterval      8-bit step  4-bit step")
    for lo, hi, s8, s4 in [(-0.5, 0.5, 0.003922, 0.06667),
                           (-1, 1, 0.007843, 0.13333),
                           (-10, 10, 0.078431, 1.33333)]:
        d8, d4 = step_size(lo, hi, 8), step_size(lo, hi, 4)
        print(f"[{lo}, {hi}]".ljust(13), f"{d8:.6f}    {d4:.5f}")
        assert round(d8, 6) == s8 and round(d4, 5) == s4
        assert np.isclose(d4 / d8, 17.0)

    # One outlier at 20 makes the 8-bit step ten times coarser.
    assert round(step_size(-20, 20, 8), 3) == 0.157
    assert round(step_size(-2, 2, 8), 4) == 0.0157

    # Saturation: anything beyond the end reads back as the end.
    assert snap(np.array([10.0]), g)[1][0] == 1.0

    # The 3-bit logarithmic grid of Figure 3.3.
    lg = log2_grid(3)
    print("\n3-bit log grid:", lg)
    expected = [0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]
    assert np.array_equal(lg, expected)
    assert snap(np.array([0.2, 0.7]), lg)[1].tolist() == [0.25, 0.5]

    # Running example [-2.3, 5.1]: -r_min / step = 79.26.
    s = step_size(-2.3, 5.1, 8)
    print(f"\n[-2.3, 5.1] 8-bit step {s:.7f}, -r_min/step = {2.3 / s:.2f}")
    assert round(s, 7) == 0.0290196
    assert round(2.3 / s, 2) == 79.26
    assert not np.any(uniform_grid(-2.3, 5.1, 8) == 0.0)
    print("All checks passed.")


if __name__ == "__main__":
    main()
