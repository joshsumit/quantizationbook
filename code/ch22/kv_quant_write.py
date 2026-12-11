"""Chapter 22, Listing 22.2: quantize-on-write into a paged INT8 KV cache.

`write_kv_int8` quantizes one token's keys and values [kv_heads, head_dim] with one FP16 scale
per token and head and stores them in the token's slot of its page (block size 16), found
through the sequence's block table. The full file adds the matching paged read
(`read_kv_int8`, dequantize block by block) and a KIVI-style cache: keys quantized per channel
over groups of 32 tokens, values per token over groups of 32 channels, asymmetric codes in the
float-offset form m + S q, and a residual window of recent tokens kept in FP16.

The demo checks the paged round trip on two sequences with scattered pages, reproduces the
chapter's worked key example (per-token versus per-channel INT4: RMS error 0.090 versus 0.0089,
logit shifts 0.111 versus 0.0037), and compares per-token and per-channel 2-bit keys in the
KIVI cache on synthetic keys with outlier channels.
"""
import numpy as np


def write_kv_int8(k_cache, v_cache, k_scale, v_scale, block_table,
                  seq_id, pos, k_new, v_new, block_size=16):
    """Quantize one token's K/V [kv_heads, head_dim] and store into its page."""
    page = block_table[seq_id][pos // block_size]           # logical -> physical
    slot = pos % block_size
    for cache, scales, x in ((k_cache, k_scale, k_new), (v_cache, v_scale, v_new)):
        s = np.abs(x).max(axis=-1, keepdims=True) / 127.0    # per-token, per-head
        s = np.maximum(s, 1e-8)
        cache[page, slot] = np.clip(np.round(x / s), -127, 127).astype(np.int8)
        scales[page, slot] = s[..., 0].astype(np.float16)


def read_kv_int8(k_cache, v_cache, k_scale, v_scale, block_table, seq_id, length, block_size=16):
    """Walk the block table and dequantize the first `length` tokens: [length, kv_heads, head_dim]."""
    pages = block_table[seq_id][: -(-length // block_size)]
    deq = lambda c, s: c[pages].astype(np.float32) * s[pages][..., None].astype(np.float32)
    K = deq(k_cache, k_scale).reshape(-1, *k_cache.shape[2:])[:length]
    V = deq(v_cache, v_scale).reshape(-1, *v_cache.shape[2:])[:length]
    return K, V


# ---------------------------------------------------------------------------
# Asymmetric float-offset quantization (Chapter 20): x^ = m + S q, m = min, S = (max - min)/qmax.
# ---------------------------------------------------------------------------
def quant_minmax(x, axis, bits):
    qmax = 2**bits - 1
    m = x.min(axis=axis, keepdims=True)
    S = np.maximum((x.max(axis=axis, keepdims=True) - m) / qmax, 1e-8)
    q = np.clip(np.round((x - m) / S), 0, qmax)
    return m + S * q, q


class KiviCache:
    """One KV head. Keys: per channel over groups of `group` tokens. Values: per token over
    groups of `group` channels. The newest tokens stay in an FP16 window of up to `window`
    tokens; when it is full, it is quantized and appended to the quantized store."""

    def __init__(self, head_dim, bits=2, group=32, window=128, per_channel_keys=True):
        assert window % group == 0 and head_dim % group == 0
        self.bits, self.group, self.window, self.per_channel = bits, group, window, per_channel_keys
        self.kq, self.vq = np.zeros((0, head_dim)), np.zeros((0, head_dim))
        self.kw, self.vw = [], []                           # FP16 residual window

    def append(self, k, v):
        self.kw.append(k.astype(np.float16))
        self.vw.append(v.astype(np.float16))
        if len(self.kw) == self.window:
            self._flush()

    def _flush(self):
        K = np.array(self.kw, np.float32)                  # [window, head_dim]
        V = np.array(self.vw, np.float32)
        g, d = self.group, K.shape[1]
        if self.per_channel:                               # groups of g tokens per channel
            Kh, _ = quant_minmax(K.reshape(-1, g, d), axis=1, bits=self.bits)
        else:                                              # groups of g channels per token
            Kh, _ = quant_minmax(K.reshape(-1, d // g, g), axis=2, bits=self.bits)
        Vh, _ = quant_minmax(V.reshape(-1, d // g, g), axis=2, bits=self.bits)
        self.kq = np.concatenate([self.kq, Kh.reshape(-1, d)])
        self.vq = np.concatenate([self.vq, Vh.reshape(-1, d)])
        self.kw, self.vw = [], []

    def read(self):
        win = lambda w: np.array(w, np.float32).reshape(-1, self.kq.shape[1])
        return np.concatenate([self.kq, win(self.kw)]), np.concatenate([self.vq, win(self.vw)])

    def bits_per_element(self, meta_bits=32):
        return self.bits + meta_bits / self.group           # FP16 scale + FP16 offset per group


# ---------------------------------------------------------------------------
# Demos.
# ---------------------------------------------------------------------------
def demo_paged_round_trip():
    rng = np.random.default_rng(0)
    n_pages, bs, heads, dh = 12, 16, 8, 128
    k_cache = np.zeros((n_pages, bs, heads, dh), np.int8)
    v_cache = np.zeros_like(k_cache)
    k_scale = np.zeros((n_pages, bs, heads), np.float16)
    v_scale = np.zeros_like(k_scale)
    block_table = {0: [7, 2, 9], 1: [4, 0, 11, 5]}         # scattered physical pages
    lengths = {0: 40, 1: 50}
    ref = {}
    for seq, T in lengths.items():
        K = rng.normal(size=(T, heads, dh)).astype(np.float32)
        K[..., 5] += 8.0                                    # an outlier key channel
        V = rng.normal(size=(T, heads, dh)).astype(np.float32)
        for pos in range(T):
            write_kv_int8(k_cache, v_cache, k_scale, v_scale, block_table, seq, pos, K[pos], V[pos])
        ref[seq] = (K, V)
    for seq, T in lengths.items():
        K, V = ref[seq]
        Kh, Vh = read_kv_int8(k_cache, v_cache, k_scale, v_scale, block_table, seq, T)
        s = np.abs(K).max(-1, keepdims=True) / 127
        bound = s * (0.5 + 127 * 2.0**-11)                  # rounding + FP16 rounding of the scale
        assert Kh.shape == K.shape and np.all(np.abs(Kh - K) <= bound)
        sqnr = 10 * np.log10(np.sum(K**2) / np.sum((Kh - K) ** 2))
        print(f"sequence {seq}: {T} tokens over pages {block_table[seq][: -(-T // bs)]}, key SQNR {sqnr:.1f} dB")
    assert not k_cache[[1, 3, 6, 8, 10]].any()              # unused pages untouched


def demo_worked_keys():
    K = np.array([[0.31, -0.12, 6.20, 0.05], [-0.24, 0.40, 5.80, -0.18],
                  [0.08, -0.35, 6.60, 0.27], [0.45, 0.15, 5.90, -0.09]])
    q = np.array([0.9, -0.6, 0.25, 1.1])
    logits = K @ q / np.sqrt(4)
    assert np.allclose(logits, [0.978, 0.398, 1.115, 0.846], atol=5e-4)
    rms = lambda E: np.sqrt(np.mean(E**2))
    Kt, qt = quant_minmax(K, axis=1, bits=4)                # per token
    Kc, _ = quant_minmax(K, axis=0, bits=4)                 # per channel
    assert round((6.20 + 0.12) / 15, 4) == 0.4213 and qt[0, 2] == 15 and set(qt[:, [0, 1, 3]].ravel()) <= {0, 1, 2}
    assert round(Kt[0, 3], 2) == -0.12 and round(Kt[0, 0], 4) == 0.3013
    assert round(0.80 / 15, 4) == 0.0533 and round(0.69 / 15, 3) == 0.046
    e_tok, e_ord, e_ch = rms(Kt - K), rms(np.delete(Kt - K, 2, axis=1)), rms(Kc - K)
    d_tok = np.abs(Kt @ q / 2 - logits).max()
    d_ch = np.abs(Kc @ q / 2 - logits).max()
    print(f"worked keys: RMS error per token {e_tok:.3f} (ordinary {e_ord:.3f}), per channel {e_ch:.4f}; "
          f"max logit shift {d_tok:.3f} vs {d_ch:.4f}")
    assert round(e_tok, 3) == 0.090 and round(e_ord, 3) == 0.104 and round(e_ch, 4) == 0.0089
    assert round(d_tok, 3) == 0.111 and round(d_ch, 4) == 0.0037
    assert round(e_tok / e_ch) == 10 and round(d_tok / d_ch) == 30


def demo_kivi():
    rng = np.random.default_rng(1)
    T, dh = 1024 + 40, 128
    K = rng.normal(size=(T, dh))
    K[:, [3, 70]] += [6.0, -9.0]                            # stable-sign outlier key channels
    V = rng.normal(size=(T, dh))
    q = rng.normal(size=dh)
    caches = {"per-channel keys": KiviCache(dh), "per-token keys": KiviCache(dh, per_channel_keys=False)}
    for name, cache in caches.items():
        for t in range(T):
            cache.append(K[t], V[t])
        Kh, Vh = cache.read()
        n_q = cache.kq.shape[0]
        assert n_q == 1024 and len(cache.kw) == 40            # 40 newest tokens still in FP16
        assert np.allclose(Kh[n_q:], K[n_q:], atol=1e-2)
        dl = (Kh - K) @ q / np.sqrt(dh)
        print(f"KIVI 2-bit, {name:16s}: key RMS error {np.sqrt(np.mean((Kh - K)[:n_q] ** 2)):.3f}, "
              f"logit RMS error {np.sqrt(np.mean(dl[:n_q] ** 2)):.3f}, {cache.bits_per_element():.0f} bits/element")
    e = {n: np.sqrt(np.mean((c.read()[0] - K)[:1024] ** 2)) for n, c in caches.items()}
    assert e["per-channel keys"] < 0.6 * e["per-token keys"]
    assert caches["per-channel keys"].bits_per_element() == 3.0


if __name__ == "__main__":
    demo_paged_round_trip()
    demo_worked_keys()
    demo_kivi()
    print("all checks passed")
