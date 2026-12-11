"""Chapter 21, Listing 21.3: Compare equal-rate scalar and vector quantization."""

import numpy as np


def compare_scalar_and_vq():
    t = np.linspace(-1.5, 1.5, 32)
    offset = np.where(np.arange(32) % 2 == 0, -0.05, 0.05)
    x = np.column_stack((t, t + offset))
    levels = np.linspace(x.min(), x.max(), 4)
    scalar = levels[np.abs(x[:, :, None] - levels).argmin(axis=2)]
    groups = np.array_split(np.argsort(x[:, 0]), 16)
    codebook = np.array([x[group].mean(axis=0) for group in groups])
    index = np.square(x[:, None] - codebook).sum(axis=2).argmin(axis=1)
    vector = codebook[index]
    return np.mean((x - scalar) ** 2), np.mean((x - vector) ** 2)


if __name__ == "__main__":
    scalar_mse, vector_mse = compare_scalar_and_vq()
    print(f"2-bit/weight scalar MSE: {scalar_mse:.8f}")
    print(f"2-bit/weight vector MSE: {vector_mse:.8f}")
    assert np.isclose(scalar_mse, 0.08927867383512546)
    assert np.isclose(vector_mse, 0.0060106659729448515)
