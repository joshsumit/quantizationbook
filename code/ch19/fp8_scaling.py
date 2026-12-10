"""Chapter 19, Listing 19.2: per-tensor and block-wise E4M3 quantization with a saturating cast.

`quantize_fp8` returns E4M3 codes and one scale per tile (block=None: per tensor; (1, 128) for
activations, (128, 128) for weights); `dequantize_fp8` broadcasts the scales back. The full file
adds delayed scaling with an amax history, and the MXFP4 (E8M0 scale, 32-element blocks) and
NVFP4 (E4M3 scale, 16-element blocks, FP32 tensor scale) block quantizers.

The demo reproduces the chapter's examples: the 16-value slice with one outlier (FP8 vs INT8),
the SQNR table on four synthetic distributions, the delayed-scaling overflow (history amax 40,
new value 55), and the MXFP4 / NVFP4 results on the 8-element excerpt.
"""
import math

import numpy as np
import torch
E4M3_MAX = 448.0

def quantize_fp8(x, block=None, eps=1e-12):
    """Return (xq, scale) with x ~= xq.float() * scale, broadcast per tile.
    block=None: one scale per tensor; block=(br, bc): one scale per tile,
    e.g. (1, 128) for activations and (128, 128) for weights."""
    R, C = x.shape
    br, bc = block or (R, C)
    # Requires R % br == C % bc == 0.
    t = x.float().reshape(R // br, br, C // bc, bc)
    amax = t.abs().amax(dim=(1, 3), keepdim=True)
    scale = (amax / E4M3_MAX).clamp(min=eps)
    # Saturate: a plain cast gives NaN.
    xq = (t / scale).clamp(-E4M3_MAX, E4M3_MAX)
    xq = xq.to(torch.float8_e4m3fn).reshape(R, C)
    scale = scale.reshape(R // br, C // bc)
    return xq, scale

def dequantize_fp8(xq, scale):
    R, C = xq.shape
    nr, nc = scale.shape
    t = xq.float().reshape(nr, R // nr, nc, C // nc) * scale[:, None, :, None]
    return t.reshape(R, C)


# ---------------------------------------------------------------------------
# Delayed scaling: the scale comes from an amax history; the cast records the current amax.
# ---------------------------------------------------------------------------
class DelayedScaler:
    def __init__(self, history_len=16, saturate=True):
        self.history, self.history_len, self.saturate = [], history_len, saturate

    def cast(self, x):
        """Quantize-dequantize x with the scale from the history, then record amax(x)."""
        if not self.history:                        # first step: no history, use current amax
            self.history.append(x.abs().max().item())
        scale = max(self.history) / E4M3_MAX
        t = x.float() / scale
        if self.saturate:
            t = t.clamp(-E4M3_MAX, E4M3_MAX)
        self.history = (self.history + [x.abs().max().item()])[-self.history_len:]
        return t.to(torch.float8_e4m3fn).float() * scale


# ---------------------------------------------------------------------------
# FP4 E2M1 elements with block scales: MXFP4 and NVFP4.
# ---------------------------------------------------------------------------
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])   # magnitudes, codes 0..7

def round_e2m1(x):
    """Round to the nearest E2M1 value, ties to even code (even mantissa); clips at 6."""
    a = np.minimum(np.abs(x), 6.0)
    i = np.clip(np.searchsorted(E2M1, a), 1, 7)
    lo, hi = E2M1[i - 1], E2M1[i]
    up = (a - lo > hi - a) | ((a - lo == hi - a) & (i % 2 == 0))
    return np.sign(x) * np.where(up, hi, lo)


def mxfp4_quantize(x, block=32, e_max=2):
    """OCP MX: one E8M0 power-of-two scale per block."""
    xb = x.reshape(-1, block)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    scale = 2.0 ** (np.floor(np.log2(np.maximum(amax, 2.0**-127))) - e_max)
    return (round_e2m1(xb / scale) * scale).reshape(x.shape), scale.ravel()


def nvfp4_quantize(x, block=16):
    """NVFP4: per-tensor FP32 scale A / (6 * 448), then one E4M3 scale per 16-element block
    equal to the block amax / 6 in units of the tensor scale."""
    g = np.abs(x).max() / (6 * E4M3_MAX)
    xb = x.reshape(-1, block)
    scale_units = np.abs(xb).max(axis=1, keepdims=True) / 6 / g
    scale_e4m3 = torch.from_numpy(scale_units).float().to(
        torch.float8_e4m3fn).double().numpy()
    effective_scale = scale_e4m3 * g
    values = (round_e2m1(xb / effective_scale) * effective_scale).reshape(x.shape)
    return values, effective_scale.ravel(), scale_e4m3.ravel(), g


# ---------------------------------------------------------------------------
# Demos.
# ---------------------------------------------------------------------------
def qdq_fp8(x, block=None):
    t = torch.as_tensor(x, dtype=torch.float32)
    t = t.reshape(1, -1) if t.ndim == 1 else t
    return dequantize_fp8(*quantize_fp8(t, block)).double().numpy().reshape(np.shape(x))


def qdq_int8(x):
    S = np.abs(x).max() / 127
    return np.clip(np.round(x / S), -127, 127) * S


def sqnr_db(x, xh):
    return 10 * np.log10(np.mean(x**2) / np.mean((x - xh) ** 2))


def demo_slice():
    X = np.array([0.12, -0.34, 0.08, 0.91, -0.22, 0.45, -0.67, 1.03, 0.15, -0.28, 0.53,
                  -0.11, 0.77, -0.39, 0.62, 60.0])
    xi, xf = qdq_int8(X), qdq_fp8(X)
    book = {0.12: (0.000, 0.117), -0.34: (-0.472, -0.335), 0.08: (0.000, 0.084), 0.91: (0.945, 0.938),
            -0.67: (-0.472, -0.670), 1.03: (0.945, 1.004), 60.0: (60.0, 60.0)}
    for v, (ri, rf) in book.items():
        k = int(np.flatnonzero(X == v)[0])
        print(f"{v:6.2f}: INT8 {xi[k]:7.3f} ({abs(xi[k] - v):.4f})   E4M3 {xf[k]:7.3f} ({abs(xf[k] - v):.4f})")
        assert round(xi[k], 3) == ri and round(xf[k], 3) == rf
    mae_i, mae_f = np.abs(xi - X)[:15].mean(), np.abs(xf - X)[:15].mean()
    print(f"mean |error| of the 15 ordinary values: INT8 {mae_i:.3f}, E4M3 {mae_f:.3f}")
    assert round(mae_i, 3) == 0.120 and round(mae_f, 3) == 0.011
    # Codes inside [-1.1, 1.1]: INT8 -2..2; the scaled E4M3 grid holds 161 of its 253 values.
    assert np.sum(np.abs(np.arange(-127, 128) * 60 / 127) <= 1.1) == 5
    grid = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()
    vals = np.unique(grid[np.isfinite(grid)])
    assert vals.size == 253 and np.sum(np.abs(vals * 60 / 448) <= 1.1) == 161


def demo_sqnr_table():
    rng = np.random.default_rng(0)
    n = 1_000_000
    dists = {"uniform": rng.uniform(-1, 1, n), "gaussian": rng.normal(0, 1, n),
             "student-t 3": rng.standard_t(3, n),
             "gauss + 0.1% at 30x": np.where(rng.random(n) < 0.001, rng.normal(0, 30, n), rng.normal(0, 1, n))}
    book = {"uniform": (1.7, 48.1, 31.9), "gaussian": (5.4, 38.3, 31.5),
            "student-t 3": (92, 13.6, 31.6), "gauss + 0.1% at 30x": (70, 15.9, 31.6)}
    for name, x in dists.items():
        r, si, sf = np.abs(x).max() / x.std(), sqnr_db(x, qdq_int8(x)), sqnr_db(x, qdq_fp8(x))
        print(f"{name:20s} absmax/std {r:5.1f}  INT8 {si:4.1f} dB  E4M3 {sf:4.1f} dB")
        ref = book[name]
        assert abs(r - ref[0]) < (0.05 if ref[0] < 10 else 0.5)
        assert round(si, 1) == ref[1] and round(sf, 1) == ref[2]


def demo_block_granularity():
    torch.manual_seed(0)
    x = torch.randn(256, 512)
    x[:, 7] *= 50.0                                   # one outlier input channel
    x[:128] *= 1e-4                                   # rows whose range is far below the rest
    errs = {}
    for block in (None, (128, 128), (1, 128)):
        xq, s = quantize_fp8(x, block)
        small = (dequantize_fp8(xq, s) - x)[:128]
        errs[block] = (small.norm() / x[:128].norm()).item()
        assert xq.dtype == torch.float8_e4m3fn and not torch.isnan(xq.float()).any()
    print("relative error of the small rows, per tensor / 128x128 / 1x128:",
          ", ".join(f"{e:.4f}" for e in errs.values()))
    assert errs[(1, 128)] < errs[(128, 128)] < errs[None]
    # Without the clamp, a value beyond the scale's range becomes NaN.
    assert torch.isnan(torch.tensor([500.0]).to(torch.float8_e4m3fn).float()).all()


def demo_delayed_scaling():
    sat, nonsat = DelayedScaler(), DelayedScaler(saturate=False)
    for scaler in (sat, nonsat):
        scaler.cast(torch.tensor([40.0, -3.0]))      # history amax = 40
    assert round(40 / 448, 4) == 0.0893 and round(55 / (40 / 448)) == 616
    y_sat = sat.cast(torch.tensor([55.0]))
    y_non = nonsat.cast(torch.tensor([55.0]))
    print(f"delayed scaling, history amax 40, new value 55: saturating -> {y_sat.item():.1f}, "
          f"non-saturating -> {y_non.item()}")
    assert y_sat.item() == 40.0 and torch.isnan(y_non).all()
    assert max(sat.history) == 55.0                  # the next step uses the new amax


def demo_fp4_blocks():
    b = np.array([0.12, -0.5, 2.3, 7.5, -1.1, 0.03, 3.9, -6.2])
    mx, scale = mxfp4_quantize(b, block=8)
    print(f"MXFP4: scale = {scale[0]:g}, values {mx.tolist()}, "
          f"MSE {np.mean((mx - b) ** 2):.3f}")
    assert scale[0] == 1.0 and mx.tolist() == [0, -0.5, 2, 6, -1, 0, 4, -6]
    assert round(np.mean((mx - b) ** 2), 3) == 0.302 and abs(mx - b).max() == 1.5
    nv_input = np.concatenate((b, np.zeros(8), [30.0], np.zeros(15)))
    nv, effective, stored, global_scale = nvfp4_quantize(nv_input, block=16)
    print(f"NVFP4: global scale {global_scale:.5f}, stored block scale "
          f"{stored[0]:g}, effective block scale {effective[0]:g}")
    print(f"  excerpt values {nv[:8].tolist()}, MSE "
          f"{np.mean((nv[:8] - b) ** 2):.3f}")
    assert np.isclose(global_scale, 30 / (6 * 448))
    assert stored[0] == 112 and np.isclose(effective[0], 1.25)
    assert np.allclose(np.round(b / 1.25, 3), [0.096, -0.4, 1.84, 6.0, -0.88, 0.024, 3.12, -4.96])
    assert np.allclose(nv[:8], [0, -0.625, 2.5, 7.5, -1.25, 0, 3.75, -5.0])
    assert round(np.mean((nv[:8] - b) ** 2), 3) == 0.194
    assert round(abs(nv[:8] - b).max(), 2) == 1.2
    # Storage per element.
    assert (8 + 8 / 32, 6 + 8 / 32, 4 + 8 / 32, 4 + 8 / 16) == (8.25, 6.25, 4.25, 4.5)
    # A 32-element MXFP4 block on random data: the power-of-two scale clips values above 6X.
    x = np.random.default_rng(1).normal(size=4096)
    mxq, _ = mxfp4_quantize(x)
    nvq, _, _, _ = nvfp4_quantize(x)
    print(f"Gaussian 4096 values: MXFP4 SQNR {sqnr_db(x, mxq):.1f} dB, NVFP4 SQNR {sqnr_db(x, nvq):.1f} dB")
    assert sqnr_db(x, nvq) > sqnr_db(x, mxq)


if __name__ == "__main__":
    demo_slice()
    demo_sqnr_table()
    demo_block_granularity()
    demo_delayed_scaling()
    demo_fp4_blocks()
    assert math.isclose(448 / 2**-6, 28672) and round(57344 / 2**-14 / 1e8, 1) == 9.4
    print("all checks passed")
