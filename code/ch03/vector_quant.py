"""Chapter 3, Listing 3.2 -- scalar and vector quantization at four bits.

Compares uniform INT4, a learned non-uniform scalar codebook, and a 2-D
256-entry vector codebook on seeded Gaussian weights. It checks the SQNR
values and Gaussian rate-distortion bound discussed in Chapter 3.
"""
import numpy as np


def sqnr_db(x, x_hat):
    signal = np.mean(x ** 2)
    error = np.mean((x - x_hat) ** 2)
    return 10 * np.log10(signal / error)


def nearest(points, centres):
    distances = (centres ** 2).sum(1) - 2 * points @ centres.T
    return distances.argmin(1)


def kmeans(points, k, iterations, rng):
    dimensions = points.shape[1]
    per_axis = round(k ** (1 / dimensions))
    quantiles = np.quantile(
        points, (np.arange(per_axis) + 0.5) / per_axis, axis=0
    )
    centres = np.stack(np.meshgrid(*quantiles.T), -1).reshape(-1, dimensions)
    centres += 1e-3 * rng.standard_normal(centres.shape)
    for _ in range(iterations):
        indices = nearest(points, centres)
        counts = np.bincount(indices, minlength=k)
        for axis in range(dimensions):
            sums = np.bincount(
                indices, weights=points[:, axis], minlength=k
            )
            centres[:, axis] = np.where(
                counts > 0, sums / np.maximum(counts, 1), centres[:, axis]
            )
    return centres, nearest(points, centres)


def lloyd_max_1d(values, levels_count, iterations):
    levels = np.quantile(
        values, (np.arange(levels_count) + 0.5) / levels_count
    )
    for _ in range(iterations):
        boundaries = (levels[1:] + levels[:-1]) / 2
        indices = np.searchsorted(boundaries, values)
        counts = np.bincount(indices, minlength=levels_count)
        sums = np.bincount(indices, weights=values, minlength=levels_count)
        levels = np.where(counts > 0, sums / np.maximum(counts, 1), levels)
    indices = np.searchsorted((levels[1:] + levels[:-1]) / 2, values)
    return levels, indices


def best_uniform_int4(values):
    best_sqnr, best_clip = -np.inf, None
    for clip in np.arange(1.5, 4.0, 0.01):
        scale = clip / 7
        codes = np.clip(np.rint(values / scale), -8, 7)
        sqnr = sqnr_db(values, codes * scale)
        if sqnr > best_sqnr:
            best_sqnr, best_clip = sqnr, clip
    return best_sqnr, best_clip


def main():
    rng = np.random.default_rng(0)
    weights = rng.standard_normal(2 ** 17)
    uniform_sqnr, clip = best_uniform_int4(weights)

    pairs = weights.reshape(-1, 2)
    codebook, indices = kmeans(pairs, 256, 60, rng)
    vector_sqnr = sqnr_db(pairs, codebook[indices])
    levels, scalar_indices = lloyd_max_1d(weights, 16, 300)
    scalar_sqnr = sqnr_db(weights, levels[scalar_indices])
    bound = 6.02 * 4
    print(f"uniform INT4: {uniform_sqnr:.1f} dB at {clip:.2f} sigma")
    print(f"scalar {scalar_sqnr:.2f} dB, vector {vector_sqnr:.2f} dB")
    print(f"Gaussian rate-distortion bound: {bound:.2f} dB")
    assert abs(uniform_sqnr - 19.2) < 0.15
    assert abs(scalar_sqnr - 20.2) < 0.1
    assert abs(vector_sqnr - 21.0) < 0.15
    assert abs(bound - 24.08) < 0.02
    assert uniform_sqnr < scalar_sqnr < vector_sqnr < bound
    print("All checks passed.")


if __name__ == "__main__":
    main()
