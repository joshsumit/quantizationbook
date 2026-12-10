"""Chapter 21, Listing 21.3: vector quantization against scalar quantization.

`train_codebook` is Lloyd's algorithm (k-means) on d-dimensional vectors of
weights; `vq_mse` encodes each vector by its nearest codeword. With 2^(b*d)
codewords, a d-dimensional codebook costs b bits per weight, so d = 1 is the
best (Lloyd-Max) 2-bit scalar grid and d = 2, 4 are 2-bit vector codebooks.

The demo reproduces:
  * the worked example of Table 21.5 (eight correlated weight pairs, 1 bit
    per weight): scalar MSE 0.1546 against VQ MSE 0.0084, 18.3x (12.6 dB);
  * Table 21.6 on i.i.d. Gaussian weights at 2 bits per weight: SQNR of
    about 9.3 dB (d = 1), 9.7 dB (d = 2) and 10.0 dB (d = 4) against the
    rate-distortion bound of 12.04 dB, and the quoted E8P and QTIP points.
"""
import numpy as np


def nearest(V, C):
    """Index of the nearest codeword (rows of C) for every row of V."""
    d2 = (V**2).sum(1)[:, None] - 2 * V @ C.T + (C**2).sum(1)[None]
    return d2.argmin(1)


def train_codebook(V, n_codes, iters=25, seed=0):
    """Lloyd's algorithm: assign to nearest codeword, move codeword to mean."""
    rng = np.random.default_rng(seed)
    C = V[rng.choice(len(V), n_codes, replace=False)].copy()
    for _ in range(iters):
        idx = nearest(V, C)
        for j in range(n_codes):
            if np.any(idx == j):
                C[j] = V[idx == j].mean(0)
    return C


def vq_mse(W, dim, bits_per_weight, C=None):
    """Quantize weights W in vectors of `dim`; return (MSE, codebook)."""
    V = W.reshape(-1, dim)
    if C is None:
        C = train_codebook(V, 2 ** (bits_per_weight * dim))
    return np.mean((V - C[nearest(V, C)]) ** 2), C


def sqnr_db(mse, power=1.0):
    return 10 * np.log10(power / mse)


def demo_worked_pairs():
    """Table 21.5: eight correlated pairs, 1 bit per weight."""
    P = np.array([[1.2, 1.0], [0.9, 1.1], [-1.1, -0.9], [-1.0, -1.2],
                  [0.3, 0.2], [0.2, 0.4], [-0.3, -0.2], [-0.4, -0.3]])
    a = np.abs(P).mean()                        # best 1-bit level: mean |w|
    mse_scalar = np.mean((P - np.sign(P) * a) ** 2)
    C = np.array([[1.05, 1.05], [-1.05, -1.05], [0.25, 0.30], [-0.35, -0.25]])
    idx = nearest(P, C)
    mse_vq = np.mean((P - C[idx]) ** 2)
    # C is a fixed point of Lloyd's algorithm: each codeword is its cell mean.
    assert np.allclose([P[idx == j].mean(0) for j in range(4)], C)
    assert list(idx) == [0, 0, 1, 1, 2, 2, 3, 3]
    ratio = mse_scalar / mse_vq
    print(f"worked pairs: a = {a:.5f}, scalar MSE {mse_scalar:.4f}, "
          f"VQ MSE {mse_vq:.4f}, {ratio:.1f}x ({10 * np.log10(ratio):.1f} dB)")
    assert round(a, 5) == 0.66875
    assert round(mse_scalar, 4) == 0.1546 and round(mse_vq, 4) == 0.0084
    assert round(ratio, 1) == 18.3 and round(10 * np.log10(ratio), 1) == 12.6
    # The scalar grid uses only 2 of its 4 product codewords.
    used = {tuple(r) for r in np.sign(P)}
    assert used == {(1.0, 1.0), (-1.0, -1.0)}


def demo_gaussian():
    """Table 21.6: i.i.d. N(0, 1) weights at 2 bits per weight."""
    rng = np.random.default_rng(0)
    results = {}
    for dim in (1, 2, 4):
        train = rng.standard_normal(40000 * dim)
        test = rng.standard_normal(40000 * dim)
        _, C = vq_mse(train, dim, 2)
        mse, _ = vq_mse(test, dim, 2, C)        # held-out weights
        results[dim] = mse
        print(f"d = {dim}: {2 ** (2 * dim):4d} codewords, MSE {mse:.4f}, "
              f"SQNR {sqnr_db(mse):.2f} dB")
    print(f"E8P (d = 8, paper): MSE 0.089, SQNR {sqnr_db(0.089):.2f} dB; "
          f"QTIP (d = 256, paper): MSE 0.069, {sqnr_db(0.069):.2f} dB; "
          f"bound 2^-4 = 0.0625, {sqnr_db(1 / 16):.2f} dB")
    assert abs(sqnr_db(results[1]) - 9.3) < 0.1     # Lloyd-Max: 0.1175
    assert abs(sqnr_db(results[2]) - 9.7) < 0.1
    assert abs(sqnr_db(results[4]) - 10.0) < 0.15
    assert results[1] > results[2] > results[4] > 1 / 16
    assert round(sqnr_db(1 / 16), 2) == 12.04
    assert round(sqnr_db(0.089), 1) == 10.5 and round(sqnr_db(0.069), 1) == 11.6
    # Codebook storage for an unstructured 8-D, 2-bit codebook in FP16.
    assert 2 ** 16 * 8 * 2 == 1 * 2**20


if __name__ == "__main__":
    demo_worked_pairs()
    demo_gaussian()
    print("all checks passed")
