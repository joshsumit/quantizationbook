"""Chapter 3, Listing 3.2 -- scalar versus vector quantization at 4 bits/weight.

Quantizes i.i.d. standard normal "weights" three ways at the same rate of 4
bits per value: a uniform 16-level grid with the best clipping range, the best
non-uniform 16-level scalar grid (Lloyd-Max, i.e. 1-D k-means), and a 2-D
codebook of 256 entries (2-D k-means) that codes pairs of values with one
8-bit index. Results are compared with the rate-distortion bound for a
Gaussian source, D(R) = sigma^2 * 2^(-2R), i.e. 6.02 dB per bit. The demo
asserts the SQNR figures quoted in Chapter 3 (about 19.2, 20.2, 21.0 and
24.1 dB).
"""
import numpy as np


def sqnr_db(x, x_hat):
    return 10 * np.log10(np.mean(x ** 2) / np.mean((x - x_hat) ** 2))


def nearest(points, centres):            # |p-c|^2 without the |p|^2 term
    d2 = (centres ** 2).sum(1) - 2 * points @ centres.T
    return d2.argmin(1)


def kmeans(points, k, iters, rng):       # Lloyd's algorithm
    d = points.shape[1]
    per_axis = round(k ** (1 / d))       # start from a quantile lattice
    q = np.quantile(points, (np.arange(per_axis) + 0.5) / per_axis)
    centres = np.stack(np.meshgrid(*[q] * d), -1).reshape(-1, d)
    centres += 1e-3 * rng.standard_normal(centres.shape)
    for _ in range(iters):
        idx = nearest(points, centres)   # assign each vector to a centre
        n = np.bincount(idx, minlength=k)
        for j in range(d):               # move each centre to its mean
            s = np.bincount(idx, weights=points[:, j], minlength=k)
            centres[:, j] = np.where(n > 0, s / np.maximum(n, 1),
                                     centres[:, j])
    return centres, nearest(points, centres)


def lloyd_max_1d(x, k, iters):
    """1-D k-means: in one dimension the nearest-level cells are intervals
    between midpoints, so assignment is a sorted search."""
    levels = np.quantile(x, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        idx = np.searchsorted((levels[1:] + levels[:-1]) / 2, x)
        levels = np.bincount(idx, weights=x, minlength=k) / np.bincount(
            idx, minlength=k)
    return levels, np.searchsorted((levels[1:] + levels[:-1]) / 2, x)


def best_uniform_int4(x):
    """Symmetric INT4 grid (codes -8..7, S = alpha/7) at its best clip."""
    best = (-np.inf, None)
    for alpha in np.arange(1.5, 4.0, 0.01):
        s = alpha / 7
        x_hat = np.clip(np.rint(x / s), -8, 7) * s
        best = max(best, (sqnr_db(x, x_hat), alpha))
    return best


def main():
    rng = np.random.default_rng(0)
    w = rng.standard_normal(2 ** 17)        # 131,072 weights

    uni, alpha = best_uniform_int4(w)

    # Listing 3.2 as printed in the book.
    pairs = w.reshape(-1, 2)                 # vectors of d = 2 weights
    book, idx = kmeans(pairs, 256, 60, rng)  # 2**(4 bits * 2) entries
    vq = sqnr_db(pairs, book[idx])           # one 8-bit index per pair
    lm, lm_idx = lloyd_max_1d(w, 16, 300)    # best scalar 16 levels
    sq = sqnr_db(w, lm[lm_idx])
    print(f"scalar non-uniform {sq:.2f} dB, 2-D codebook {vq:.2f} dB, "
          f"bound {6.02 * 4:.1f} dB")

    print(f"uniform INT4 at best clip {alpha:.2f} sigma: {uni:.1f} dB")
    print(f"codebook size: {book.size} values = {book.size * 2} bytes FP16")
    assert abs(uni - 19.2) < 0.15 and 2.3 < alpha < 2.5
    assert abs(sq - 20.2) < 0.1
    assert abs(vq - 21.0) < 0.15
    assert uni < sq < vq < 6.02 * 4

    # Codebook storage grows as 2**(b*d) * d: d = 8 at 2 bits/weight.
    entries = 2 ** (2 * 8)
    print(f"d=8, b=2: {entries} entries, {entries * 8 * 2 / 2**20:.0f} MiB FP16")
    assert entries * 8 * 2 == 2 ** 20
    print("All checks passed.")


if __name__ == "__main__":
    main()
