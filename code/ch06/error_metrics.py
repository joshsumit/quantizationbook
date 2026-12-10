"""Chapter 6, Listing 6.1 and 6.3 -- error metrics and error-model checks.

Implements the three error metrics used throughout the book and checks the
additive-noise model on a million Gaussian samples (sigma = 0.2) quantized on
8-bit and 4-bit grids over [-1, 1]: expected about 38.9 dB and 14.3 dB.
It also measures the grid-distribution example and reproduces the clipping
table, dot-product SQNR table and biased-rounding example.
"""
import numpy as np
from scipy.stats import norm


def mse(r, r_hat):
    return np.mean((r_hat - r) ** 2)


def sqnr_db(r, r_hat):
    return 10 * np.log10(np.sum(r ** 2) / np.sum((r_hat - r) ** 2))


def cosine(r, r_hat):
    dot = np.dot(r.ravel(), r_hat.ravel())
    return dot / (np.linalg.norm(r) * np.linalg.norm(r_hat))


def quantize_dequantize(r, bits, round_fn=np.rint):
    """UINT grid over [-1, 1] with the zero-point form of Chapter 4."""
    L = 2 ** bits
    S = 2.0 / (L - 1)                           # grid over [-1, 1]
    Z = L // 2                                  # zero-point: zero on the grid
    q = np.clip(round_fn(r / S) + Z, 0, L - 1)
    return S * (q - Z), S


def noise_model_check():
    """Listing 6.1: measured error vs the S^2/12 prediction."""
    rng = np.random.default_rng(0)
    r = rng.normal(0.0, 0.2, 1_000_000)             # signal, sigma = 0.2
    expected = {8: (5.12e-6, 38.9, 0.99994), 4: (1.483e-3, 14.3, 0.982)}
    for bits in (8, 4):
        r_hat, S = quantize_dequantize(r, bits)
        m, s, c = mse(r, r_hat), sqnr_db(r, r_hat), cosine(r, r_hat)
        print(bits, f"mse={m:.3e}  model={S**2 / 12:.3e}  "
              f"sqnr={s:.1f} dB  cos={c:.6f}")
        m_book, s_book, c_book = expected[bits]
        assert abs(m / (S ** 2 / 12) - 1) < 0.002
        assert abs(m - m_book) / m_book < 0.002
        assert round(s, 1) == s_book
        assert abs(c - c_book) < 5e-6 if bits == 8 else round(c, 3) == c_book
    # Predicted SQNRs from sigma_eps = S / sqrt(12).
    for bits, book in [(8, 38.9), (4, 14.3)]:
        S = 2.0 / (2 ** bits - 1)
        assert round(20 * np.log10(0.2 / (S / np.sqrt(12))), 1) == book
    low_bit = rng.normal(0.0, 1.0, 1_000_000)
    low_bit_scale = 1.5
    low_bit_codes = np.clip(
        np.rint(low_bit / low_bit_scale), -1, 1)
    low_bit_hat = low_bit_scale * low_bit_codes
    measured = mse(low_bit, low_bit_hat)
    prediction = 1.5**2 / 12
    print(f"2-bit alpha=1.5 sigma: MSE={measured:.3f}, "
          f"rounding model={prediction:.4f}")
    assert abs(measured / prediction - 1) > 0.1


def rounding_examples():
    # Running example: [-2.3, 5.1] on UINT8, S = 7.4/255, Z = 79.
    S, Z = 7.4 / 255, 79
    q = np.rint(1.0 / S) + Z
    err = S * (q - Z) - 1.0
    assert q == 113 and round(err, 5) == -0.01333 and round(S / 2, 5) == 0.01451
    # UINT8 over [-1, 1]: S = 2/255, Z = round(127.5) = 128 under RNE.
    S, Z = 2 / 255, int(np.rint(127.5))
    q = np.rint(0.5023 / S) + Z
    err = S * (q - Z) - 0.5023
    assert Z == 128 and q == 192 and round(err, 5) == -0.00034
    # cos ~= 1/sqrt(1 + 10^(-SQNR/10)) at 20, 30, 40 dB.
    cos = [1 / np.sqrt(1 + 10 ** (-d / 10)) for d in (20, 30, 40)]
    assert np.allclose(cos, [0.995, 0.9995, 0.99995], atol=5e-5)


def clip_round_mse(alpha, q_max):
    """Rounding and clipping MSE of a standard normal on [-alpha, alpha]."""
    S = alpha / q_max
    rounding = S ** 2 / 12 * (1 - 2 * norm.sf(alpha))
    # 2 * E[(x - alpha)^2; x > alpha] for x ~ N(0, 1)
    clipping = 2 * ((1 + alpha ** 2) * norm.sf(alpha) - alpha * norm.pdf(alpha))
    return rounding, clipping, 10 * np.log10(1 / (rounding + clipping))


def clipping_table():
    book_sqnr = {1.5: (13.1, 13.4), 2.0: (17.4, 19.4), 2.5: (18.9, 26.1),
                 3.0: (18.0, 33.4), 4.0: (15.7, 40.5), 6.0: (12.1, 37.3)}
    print("\nalpha   INT4 round   clip       SQNR    INT8 round   SQNR")
    for alpha, (s4_book, s8_book) in book_sqnr.items():
        r4, c4, s4 = clip_round_mse(alpha, 7)
        r8, _, s8 = clip_round_mse(alpha, 127)
        print(f"{alpha:3.1f}s   {r4:.2e}   {c4:.2e}   {s4:5.1f}   "
              f"{r8:.2e}   {s8:5.1f}")
        assert round(s4, 1) == s4_book and round(s8, 1) == s8_book
    grid = np.linspace(1.0, 6.0, 5001)
    best4 = grid[np.argmax([clip_round_mse(a, 7)[2] for a in grid])]
    best8 = grid[np.argmax([clip_round_mse(a, 127)[2] for a in grid])]
    print(f"optimum: INT4 {best4:.2f} sigma, INT8 {best8:.2f} sigma")
    assert round(best4, 2) == 2.47 and round(best8, 1) == 3.9
    # Range at the max of a million samples (~4.9 sigma).
    assert round(clip_round_mse(4.9, 127)[2], 1) == 39.1
    assert round(clip_round_mse(4.9, 7)[2], 1) == 13.9


def grid_distribution_example():
    """Illustrative tensor: 95% central values and 5% endpoint tails."""
    center = np.linspace(-0.1, 0.1, 950_000, endpoint=False)
    tails = np.repeat([-1.0, 1.0], 25_000)
    x = np.concatenate((center, tails))
    wide, narrow = quantize_symmetric(x, 1.0), quantize_symmetric(x, 0.1)
    center_wide = wide[:center.size]
    center_narrow = quantize_symmetric(center, 0.1)
    values = (
        sqnr_db(x, wide),
        sqnr_db(center, center_wide),
        sqnr_db(center, center_narrow),
        sqnr_db(x, narrow),
    )
    print("\ngrid mismatch: full", f"{values[0]:.1f} dB;",
          f"center-wide {values[1]:.1f} dB;",
          f"center-narrow {values[2]:.1f} dB;",
          f"clipped-full {values[3]:.1f} dB")
    assert np.allclose(np.round(values, 1), [40.3, 28.0, 48.1, 1.2])


def quantize_symmetric(r, alpha):
    S = alpha / 127
    q = np.clip(np.rint(r / S), -127, 127)
    return S * q


def dot_product_table():
    """Weight rounding on the 8-bit [-1, 1] grid, sigma_w = 0.2, E[x^2] = 1."""
    S, sigma_w = 2 / 255, 0.2
    book = {
        1: (0.0023, 0.2),
        64: (0.018, 1.6),
        512: (0.051, 4.5),
        4096: (0.145, 12.8),
    }
    rng = np.random.default_rng(0)
    n_out = 1000
    print("\n    K   err std  signal std  SQNR(sim)  SQNR(floor, ReLU x)")
    for K, (e_book, s_book) in book.items():
        e_std, s_std = np.sqrt(K * S ** 2 / 12), np.sqrt(K) * sigma_w
        assert np.isclose(e_std, e_book, rtol=0.03)
        assert np.isclose(s_std, s_book, rtol=0.03)

        w = rng.normal(0, sigma_w, (n_out, K))
        x = rng.normal(0, 1, (n_out, K))
        y = np.sum(w * x, axis=1)
        w_hat, _ = quantize_dequantize(w, 8)
        sim = sqnr_db(y, np.sum(w_hat * x, axis=1))
        # Correlated error: floor rounding with non-negative (ReLU) activations.
        x_relu = np.abs(x)
        y_relu = np.sum(w * x_relu, axis=1)
        w_floor, _ = quantize_dequantize(w, 8, np.floor)
        floor_sqnr = sqnr_db(y_relu, np.sum(w_floor * x_relu, axis=1))
        print(f"{K:5d}   {e_std:.4f}   {s_std:6.1f}     "
              f"{sim:5.1f}      {floor_sqnr:5.1f}")
        assert 38.6 < sim < 39.5
        bias = K * (S / 2) * np.sqrt(2 / np.pi)
        if K > 1:
            expected_bias = {64: 0.20, 512: 1.6, 4096: 12.8}[K]
            assert np.isclose(bias, expected_bias, rtol=0.03)
        if K == 4096:
            assert abs(floor_sqnr) < 1.0


def main():
    noise_model_check()
    rounding_examples()
    clipping_table()
    grid_distribution_example()
    dot_product_table()
    print("All checks passed.")


if __name__ == "__main__":
    main()
