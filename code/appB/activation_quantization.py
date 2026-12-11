"""Appendix B, Listing B.4: activation quantization for decoder projections.

Walkthrough 2, Step 2b. This CPU-only experiment compares per-token INT8,
SmoothQuant-scaled INT8, randomized Hadamard INT8, and per-token FP8 E4M3.
It evaluates a 4096-wide q_proj and a SwiGLU down_proj with 11008 inputs.
Both use 512 calibration tokens and 64 held-out tokens. Each synthetic input
has 16 salient channels; the output SQNR is measured against the float
projection. The fixed seeds make every reported value reproducible.
"""

import numpy as np


def quant_int8_per_token(x):
    scale = np.maximum(np.abs(x).max(axis=-1, keepdims=True) / 127, 1e-12)
    return np.clip(np.rint(x / scale), -127, 127) * scale


def quant_fp8_per_token(x):
    scale = np.maximum(np.abs(x).max(axis=-1, keepdims=True) / 448, 1e-12)
    value = x / scale
    mag = np.abs(value)
    exponent = np.maximum(np.floor(np.log2(np.maximum(mag, 2.0**-9))), -6)
    step = 2.0 ** (exponent - 3)
    fp8 = np.sign(value) * np.minimum(np.rint(mag / step) * step, 448)
    return scale * fp8


def hadamard_rows(x):
    y = x.copy()
    width = 1
    while width < y.shape[-1]:
        blocks = y.reshape(*y.shape[:-1], -1, width * 2)
        left = blocks[..., :width].copy()
        right = blocks[..., width:].copy()
        blocks[..., :width] = left + right
        blocks[..., width:] = left - right
        width *= 2
    return y / np.sqrt(y.shape[-1])


def make_tokens(rng, n, width, n_salient=16, positive=False):
    channel_scale = np.exp(rng.normal(0, 0.4, width))
    salient = rng.choice(width, n_salient, replace=False)
    channel_scale[salient] *= rng.uniform(15, 40, n_salient)
    x = rng.normal(size=(n, width)) * channel_scale
    signs = np.sign(rng.normal(size=n_salient))
    x[:, salient] = np.abs(x[:, salient]) * signs
    if positive:
        gate = 1 / (1 + np.exp(-x / np.maximum(channel_scale, 1e-6)))
        x *= gate
    return x.astype(np.float32)


def make_projection(seed, width, positive=False):
    rng = np.random.default_rng(seed)
    out_width = 4096
    x_cal = make_tokens(rng, 512, width, positive=positive)
    x_eval = make_tokens(rng, 64, width, positive=positive)
    w = rng.normal(0, 0.02, size=(out_width, width)).astype(np.float32)
    return x_cal, x_eval, w, rng


def pad_inputs(x, w):
    padded = 1 << (x.shape[1] - 1).bit_length()
    if padded == x.shape[1]:
        return x, w
    return (
        np.pad(x, ((0, 0), (0, padded - x.shape[1]))),
        np.pad(w, ((0, 0), (0, padded - w.shape[1]))),
    )


def output_sqnr(reference, estimate):
    error = reference.astype(np.float64) - estimate.astype(np.float64)
    return 10 * np.log10(
        np.sum(reference.astype(np.float64) ** 2) / np.sum(error**2)
    )


def measure(x_cal, x_eval, w, rng):
    x_eval_pad, w_pad = pad_inputs(x_eval, w)
    x_cal_pad, _ = pad_inputs(x_cal, w)
    reference = x_eval_pad @ w_pad.T
    scores = {}

    plain = quant_int8_per_token(x_eval_pad)
    scores["INT8"] = output_sqnr(reference, plain @ w_pad.T)

    saliency = np.mean(np.abs(x_cal_pad), axis=0)
    smooth = np.sqrt(np.maximum(saliency, 1e-8))
    smooth /= np.sqrt(smooth.max() * smooth.min())
    scaled_x = quant_int8_per_token(x_eval_pad / smooth)
    scores["SmoothQuant"] = output_sqnr(
        reference, scaled_x @ (w_pad * smooth).T
    )

    signs = rng.choice(np.array([-1.0, 1.0]), x_eval_pad.shape[1])
    rotated_x = hadamard_rows(x_eval_pad) * signs
    rotated_w = hadamard_rows(w_pad) * signs
    quantized_rotated = quant_int8_per_token(rotated_x)
    scores["Hadamard"] = output_sqnr(reference, quantized_rotated @ rotated_w.T)

    fp8 = quant_fp8_per_token(x_eval_pad)
    scores["FP8 E4M3"] = output_sqnr(reference, fp8 @ w_pad.T)
    return scores


if __name__ == "__main__":
    q_cal, q_eval, q_w, q_rng = make_projection(2026, 4096)
    d_cal, d_eval, d_w, d_rng = make_projection(2306, 11008, positive=True)
    q_scores = measure(q_cal, q_eval, q_w, q_rng)
    d_scores = measure(d_cal, d_eval, d_w, d_rng)
    for method in q_scores:
        print(
            f"{method:12s} q_proj {q_scores[method]:5.1f} dB  "
            f"down_proj {d_scores[method]:5.1f} dB"
        )
    assert set(q_scores) == {"INT8", "SmoothQuant", "Hadamard", "FP8 E4M3"}
    expected_q = [21.8, 21.9, 42.3, 33.4]
    expected_d = [17.9, 17.3, 26.9, 32.9]
    assert [round(q_scores[k], 1) for k in q_scores] == expected_q
    assert [round(d_scores[k], 1) for k in d_scores] == expected_d
