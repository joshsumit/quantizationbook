"""Chapter 20, Listing 20.3: NF4 block quantization and lookup-table dequantization.

`nf4_quantize` stores one absmax per block of 64 weights and the index of the nearest NF4 level
(normal quantiles normalized to [-1, 1]); `nf4_dequantize` looks the level up and multiplies by
the block absmax. The demo reproduces the chapter's worked value (alpha = 0.12, w = 0.05 -> code
12, 0.05288) and the simulation on 100,000 Gaussian blocks of 64 (seed 0): NF4 20.7 dB,
symmetric INT4 19.4 dB, asymmetric INT4 20.8 dB.
"""
import numpy as np

NF4 = np.array([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0],
               dtype=np.float32)

def nf4_quantize(w, block=64):
    wb = w.reshape(-1, block)
    absmax = np.abs(wb).max(axis=1, keepdims=True)         # one scale per block
    idx = np.abs(wb[..., None] / absmax[..., None] - NF4).argmin(-1)
    return idx.astype(np.uint8), absmax.astype(np.float32)

def nf4_dequantize(idx, absmax):
    return NF4[idx] * absmax                               # table lookup, then scale


def int4_sym_blocks(wb):
    """Symmetric INT4 per block, S = absmax/7 (Chapter 20 convention)."""
    S = np.abs(wb).max(axis=1, keepdims=True) / 7
    return np.clip(np.round(wb / S), -7, 7) * S


def int4_asym_blocks(wb):
    """Asymmetric UINT4 per block, S = (max - min)/15, Z = round(-min/S)."""
    lo, hi = wb.min(axis=1, keepdims=True), wb.max(axis=1, keepdims=True)
    S = (hi - lo) / 15
    Z = np.round(-lo / S)
    return (np.clip(np.round(wb / S) + Z, 0, 15) - Z) * S


def nf4_round_trip(w, block=64, chunk=10_000):
    """Quantize and dequantize in chunks of blocks: the listing's [blocks, 64, 16] distance
    tensor for 100,000 blocks would need about 0.8 GB at once."""
    wb = w.reshape(-1, block)
    out = np.empty(wb.shape, np.float64)
    for i in range(0, len(wb), chunk):
        idx, absmax = nf4_quantize(wb[i:i + chunk], block)
        out[i:i + chunk] = nf4_dequantize(idx, absmax)
    return out.reshape(w.shape)


def sqnr_db(w, wh):
    return 10 * np.log10(np.mean(w**2) / np.mean((wh - w) ** 2))


if __name__ == "__main__":
    # Grid shape: seven negative levels, an exact zero, eight positive levels.
    assert (NF4 < 0).sum() == 7 and (NF4 == 0).sum() == 1 and (NF4 > 0).sum() == 8

    # Worked value: block absmax 0.12, weight 0.05.
    w = np.zeros(64)
    w[0], w[1] = 0.12, 0.05
    idx, absmax = nf4_quantize(w)
    wh = nf4_dequantize(idx, absmax).ravel()
    print(f"0.05 / 0.12 = {0.05 / 0.12:.4f} -> code {idx[0, 1]} ({NF4[idx[0, 1]]:.4f}), "
          f"w^ = {wh[1]:.5f}, error {abs(wh[1] - 0.05):.4f}")
    assert idx[0, 1] == 12 and round(float(wh[1]), 5) == 0.05288 and round(abs(wh[1] - 0.05), 4) == 0.0029

    # Simulation: 100,000 blocks of 64 standard normal values.
    W = np.random.default_rng(0).standard_normal((100_000, 64))
    results = {"NF4": sqnr_db(W, nf4_round_trip(W)),
               "symmetric INT4": sqnr_db(W, int4_sym_blocks(W)),
               "asymmetric INT4": sqnr_db(W, int4_asym_blocks(W))}
    for name, s in results.items():
        print(f"{name:16s} SQNR {s:.2f} dB")
    assert round(results["NF4"], 1) == 20.7
    assert round(results["symmetric INT4"], 1) == 19.4
    assert round(results["asymmetric INT4"], 1) == 20.8
    assert round(results["NF4"] - results["symmetric INT4"], 1) == 1.4
    print("all checks passed")
