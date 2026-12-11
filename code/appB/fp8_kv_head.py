"""Appendix B, Listing B.4: a static-scale FP8 E4M3 KV cache for one attention
head.

Walkthrough 2, step 3. `e4m3` is a NumPy saturating cast to FP8 E4M3FN (round
half to even,
binade-dependent step), checked bit for bit against `torch.float8_e4m3fn` on
200,000 values in
range. One synthetic KV head of the running example (head_dim 128; 4 of the 128
key channels
carry large stable-sign values with means 9.0, -7.5, 6.0, -11.0) is calibrated
on 16 prompts of
512 tokens: k_scale = amax_K / 448, v_scale = amax_V / 448. Four query heads
(one GQA group)
with 64 decode-step queries each then attend over a 4096-token context with the
BF16 cache and
with the FP8 cache. Keys, values and queries are BF16 values (`bf16`), as in the
baseline
model, and the kernel reads the cache back as BF16: K_hat = bf16(k_scale * fp8).
NumPy
default_rng(22).

The demo reproduces the appendix: k_scale 0.040737, K and V SQNR 31.4 dB, logit
RMS error
0.054, attention-output SQNR 24.0 dB (K only 24.7, V only 31.6), the 1.25x
headroom check, the
two worked key entries and the cache sizes.
"""

import numpy as np
import torch

DH, GROUP = 128, 4  # head_dim; query heads per KV head
BIG = np.array([5, 37, 70, 101])  # large key channels
BIG_MEAN = np.array([9.0, -7.5, 6.0, -11.0])


def bf16(x):
    """Round float32 to BF16 (round to nearest, ties to even); returns
    float32."""
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32)


def e4m3(x):
    """Saturating cast to FP8 E4M3FN, round half to even; returns the FP8
    values."""
    a = np.abs(x)
    e = np.maximum(
        np.floor(np.log2(np.maximum(a, 2.0**-9))), -6
    )  # binade; subnormals use -6
    step = 2.0 ** (e - 3)  # 3 mantissa bits
    return np.sign(x) * np.minimum(np.round(a / step) * step, 448.0)


def attention(Q, K, V):
    """Logits, softmax probabilities and outputs for queries Q [group, nq,
    dh]."""
    L = Q @ K.T / np.sqrt(DH)
    P = np.exp(L - L.max(-1, keepdims=True))
    P /= P.sum(-1, keepdims=True)
    return L, P, P @ V


def sqnr(r, rh):
    r, rh = np.asarray(r, np.float64), np.asarray(rh, np.float64)
    return 10 * np.log10(np.sum(r**2) / np.sum((rh - r) ** 2))


def close(value, expected, tol):
    assert abs(value - expected) <= tol, (value, expected)


if __name__ == "__main__":
    rng = np.random.default_rng(22)

    # The cast matches PyTorch on every in-range test value.
    t = np.clip(rng.normal(0, 60, 200_000).astype(np.float32), -448, 448)
    ref = torch.from_numpy(t).to(torch.float8_e4m3fn).float().numpy()
    assert np.array_equal(ref, e4m3(t))
    print("e4m3 == torch.float8_e4m3fn on 200,000 values in range")

    # Synthetic keys and values: fixed per-channel key spread, four large
    # stable-sign channels.
    k_chan = np.exp(rng.normal(0, 0.3, DH))

    def kv(n):
        K = rng.normal(0, 1.0, size=(n, DH)) * k_chan
        K[:, BIG] += BIG_MEAN + rng.normal(0, 1.5, size=(n, len(BIG)))
        V = rng.normal(0, 0.6, size=(n, DH)) * np.exp(
            rng.normal(0, 0.2, size=(n, 1))
        )
        return bf16(K), bf16(V)

    K_cal, V_cal = kv(16 * 512)  # 16 calibration prompts of 512 tokens
    T = 4096
    K, V = kv(T)  # evaluation context
    Q = rng.normal(0, 1.0, size=(GROUP, 64, DH))
    Q[..., BIG] += 0.4 * np.sign(
        BIG_MEAN
    )  # queries partly probe the large channels
    Q = bf16(Q)

    # Listing B.4.
    k_scale = np.abs(K_cal).max() / 448.0  # static, from calibration prompts
    v_scale = np.abs(V_cal).max() / 448.0
    K_hat = bf16(
        k_scale * e4m3(K / k_scale)
    )  # what the attention kernel reads back
    V_hat = bf16(v_scale * e4m3(V / v_scale))
    logits = Q @ K.T / np.sqrt(128)  # BF16 cache
    logits_fp8 = Q @ K_hat.T / np.sqrt(128)  # FP8 cache

    print(
        f"amax_K {np.abs(K_cal).max():.2f}, k_scale {k_scale:.6f}; "
        f"amax_V {np.abs(V_cal).max():.2f}, "
        f"v_scale {v_scale:.7f}"
    )
    assert np.abs(K_cal).max() == 18.25 and np.abs(V_cal).max() == 4.25
    assert (
        round(float(k_scale), 6) == 0.040737
        and round(float(v_scale), 7) == 0.0094866
    )

    # The two worked key entries (read-back values before the BF16 rounding of
    # the kernel).
    for k, stored, back, err in (
        (0.6, 15.0, 0.6110, 0.011),
        (-11.0, -256.0, -10.429, 0.571),
    ):
        q = float(e4m3(np.float32(k) / k_scale))
        rb = float(k_scale) * q
        assert (
            q == stored
            and abs(rb - back) < 5e-4
            and round(abs(rb - k), 3) == err
        )
    assert (
        round(0.6 / float(k_scale), 2) == 14.73
        and round(-11.0 / float(k_scale), 1) == -270.0
    )
    assert round(0.571 / 0.011) == 52

    # Cache quality on the 4096-token context.
    n_sat_v = int((np.abs(V / v_scale) > 448).sum())
    rel = np.abs(K_hat - K)[K != 0] / np.abs(K)[K != 0]
    print(
        f"eval amax_K {np.abs(K).max():.3f}; "
        f"saturated V entries {n_sat_v} of {V.size:,}; "
        f"K SQNR {sqnr(K, K_hat):.1f} dB, "
        f"V SQNR {sqnr(V, V_hat):.1f} dB, "
        f"median |rel. error| {np.median(rel):.1%}"
    )
    assert np.abs(K).max() == 16.875 and (np.abs(K / k_scale) <= 448).all()
    assert n_sat_v == 1 and V.size == 524_288
    assert round(sqnr(K, K_hat), 1) == 31.4 and round(sqnr(V, V_hat), 1) == 31.4
    assert round(float(np.median(rel)), 3) == 0.022

    # Attention with the BF16 cache and with the FP8 cache.
    L, P, O = attention(Q, K, V)
    Lq, Pq, Oq = attention(Q, K_hat, V_hat)
    assert np.allclose(L, logits) and np.allclose(Lq, logits_fp8)
    dL = Lq - L
    kl = np.sum(P * (np.log(P) - np.log(Pq)), axis=-1)
    O_k = attention(Q, K_hat, V)[2]
    O_v = attention(Q, K, V_hat)[2]
    rows = {
        "logit std": L.std(),
        "logit RMS error": np.sqrt(np.mean(dL**2)),
        "largest": np.abs(dL).max(),
        "KL mean": kl.mean(),
        "KL max": kl.max(),
        "output SQNR": sqnr(O, Oq),
        "only K": sqnr(O, O_k),
        "only V": sqnr(O, O_v),
    }
    for name, v in rows.items():
        print(f"  {name:16s} {v:.4g}")
    close(rows["logit std"], 1.878, 5e-4)
    close(rows["logit RMS error"], 0.054, 5e-4)
    close(rows["largest"], 0.315, 5e-4)
    close(rows["KL mean"], 1.5e-3, 0.05e-3)
    close(rows["KL max"], 7.3e-3, 0.05e-3)
    assert [round(rows[k], 1) for k in ("output SQNR", "only K", "only V")] == [
        24.0,
        24.7,
        31.6,
    ]
    close(
        np.exp(rows["logit RMS error"]) - 1, 0.055, 5e-4
    )  # about 5.5% per weight
    close(np.mean(np.sum(P**2, -1)), 8.9e-4, 0.05e-4)

    # Share of the logit error power from the four large key channels.
    ordinary = np.setdiff1d(np.arange(DH), BIG)
    K_ord = K.copy()
    K_ord[:, ordinary] = K_hat[:, ordinary]
    dL_ord = attention(Q, K_ord, V)[0] - L
    big_share = 1 - np.mean(dL_ord**2) / np.mean(dL**2)
    print(
        f"large key channels produce {big_share:.0%} of the logit error power"
    )
    assert round(big_share, 2) == 0.72

    # 25% headroom on k_scale barely moves the output SQNR.
    k2 = 1.25 * k_scale
    O_2 = attention(Q, bf16(k2 * e4m3(K / k2)), V_hat)[2]
    print(
        f"k_scale x 1.25: output SQNR {sqnr(O, O_2):.2f} dB "
        f"(vs {rows['output SQNR']:.2f})"
    )
    assert round(abs(sqnr(O, O_2) - rows["output SQNR"]), 1) == 0.1

    # Cache sizes.
    per_tok_head = 2 * DH * 2  # K and V, BF16
    model_tok = 2 * 32 * 8 * DH * 2
    assert (per_tok_head, per_tok_head * T / 2**20, per_tok_head // 2) == (
        512,
        2.0,
        256,
    )
    assert (model_tok, model_tok // 2 // 1024) == (131_072, 64)
    assert (
        model_tok * 16 * 32768 / 2**30,
        model_tok * 16 * 32768 / 2**31,
    ) == (64, 32)
    assert 2 * 4 * 32 == 256  # two FP32 scales per layer
    print("all checks passed")
