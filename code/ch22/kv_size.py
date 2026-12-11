"""Chapter 22, Listing 22.1: KV-cache size calculator with group metadata.

`kv_cache_bytes` counts 2 x layers x kv_heads x head_dim x tokens x batch elements (keys and
values) at `bits` per element plus `meta_bits` per group of `group` elements (scale, and offset
if asymmetric). The demo reproduces Chapter 22's GQA and MLA cache sizes, the NVFP4
metadata estimate, the context table, the 84.8 GB capacity check, the decode-step
traffic bounds, and the format table down to INT2.
"""

def kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch=1,
                   bits=16, group=None, meta_bits=0):
    """Bytes for K and V. group/meta_bits add per-group scale (and zero) storage."""
    elems = 2 * layers * kv_heads * head_dim * tokens * batch
    bits_per_elem = bits + (meta_bits / group if group else 0)
    return elems * bits_per_elem / 8

# kv_cache_bytes(32, 8, 128, 32768, 16) / 2**30 -> 64.0
# kv_cache_bytes(32, 8, 128, 32768, 16, bits=2, group=32, meta_bits=32) / 2**30
# -> 12.0


GiB, MiB, KiB, GB = 2**30, 2**20, 2**10, 1e9
RUNNING = dict(layers=32, kv_heads=8, head_dim=128)       # Llama-3-8B-class running example


def running_example_params():
    """Parameter count of the running example: 32 decoder layers plus embedding and LM head."""
    d, inter, vocab, kv_dim = 4096, 14336, 128256, 8 * 128
    per_layer = 2 * d * d + 2 * d * kv_dim + 3 * d * inter   # q, o, k, v, gate, up, down
    return 32 * per_layer + 2 * vocab * d


def check(value, expected, tol):
    assert abs(value - expected) <= tol, (value, expected)


if __name__ == "__main__":
    assert kv_cache_bytes(32, 8, 128, 32768, 16) / GiB == 64.0
    assert kv_cache_bytes(32, 8, 128, 32768, 16, bits=2, group=32, meta_bits=32) / GiB == 12.0

    per_token = kv_cache_bytes(**RUNNING, tokens=1)
    print(f"per token: {per_token:,.0f} bytes = {per_token / KiB:.0f} KiB "
          f"(MHA with 32 KV heads: {kv_cache_bytes(32, 32, 128, 1) / KiB:.0f} KiB)")
    assert per_token == 131_072 and kv_cache_bytes(32, 32, 128, 1) == 512 * KiB

    gqa_values = 2 * 8 * 128
    mla_values = 512 + 64
    gqa_bf16 = 32 * gqa_values * 2
    mla_bf16 = 32 * mla_values * 2
    assert gqa_values == 2048 and mla_values == 576
    assert gqa_bf16 == 128 * KiB and mla_bf16 == 36 * KiB
    assert gqa_bf16 / 2 == 64 * KiB and mla_bf16 / 2 == 18 * KiB
    print(f"GQA: {gqa_values} values/layer/token, {gqa_bf16 / KiB:.0f} KiB BF16")
    print(f"MLA: {mla_values} values/layer/token, {mla_bf16 / KiB:.0f} KiB BF16")

    for T, one, b16 in ((4096, 0.5, 8), (8192, 1, 16), (32768, 4, 64), (131072, 16, 256)):
        a, b = kv_cache_bytes(**RUNNING, tokens=T) / GiB, kv_cache_bytes(**RUNNING, tokens=T, batch=16) / GiB
        print(f"{T:7,d} tokens: one sequence {a:5.1f} GiB, batch of 16 {b:6.1f} GiB")
        assert (a, b) == (one, b16)

    kv = kv_cache_bytes(**RUNNING, tokens=32768, batch=16)
    weights = running_example_params() * 2                 # BF16
    print(f"weights {weights / GB:.1f} GB ({weights / GiB:.0f} GiB), cache {kv / GB:.1f} GB, "
          f"total {(weights + kv) / GB:.1f} GB; MHA cache {kv * 4 / GiB:.0f} GiB")
    check(kv / 32 / GiB, 2, 0)                                  # 2 GiB per layer
    check(weights / GB, 16.1, 0.05); check(weights / GiB, 15, 0.5)
    check((weights + kv) / GB, 84.8, 0.05); check(kv * 4 / GiB, 256, 0)

    # Decode-step traffic on 3.35 TB/s: weights once, every sequence's cache.
    bw = 3.35e12
    for bits, ms in ((16, 25.3), (8, 15.1), (3, 8.6)):
        kv_b = kv_cache_bytes(**RUNNING, tokens=32768, batch=16, bits=bits)
        t = (weights + kv_b) / bw * 1e3
        print(f"KV at {bits:2d} bits: step >= {t:.1f} ms, KV share {kv_b / (weights + kv_b):.0%}")
        check(t, ms, 0.05)
    check(kv / GB, 68.7, 0.05); check(kv / (weights + kv), 0.81, 0.005)

    formats = [("BF16", 16, None, 0, 64, 1), ("FP8 E4M3", 8, None, 0, 32, 2),
               ("INT8, FP16 scale per token and head", 8, 128, 16, 32.5, 1.97),
               ("INT4 g32, FP16 scale + offset", 4, 32, 32, 20, 3.2),
               ("INT4 g128, FP16 scale + offset", 4, 128, 32, 17, 3.76),
               ("NVFP4, FP8 scale per 16", 4, 16, 8, 18, 3.56),
               ("INT2 (KIVI) g32", 2, 32, 32, 12, 5.33)]
    for name, bits, group, meta, gib, ratio in formats:
        size = kv_cache_bytes(**RUNNING, tokens=32768, batch=16, bits=bits, group=group, meta_bits=meta)
        print(f"{name:36s} {bits + (meta / group if group else 0):6.3f} bits  {size / GiB:5.1f} GiB  "
              f"{kv / size:.2f}x")
        check(size / GiB, gib, 1e-9); check(kv / size, ratio, 0.005 if ratio != 3.2 else 0)
    assert (5 - 3) / 5 == 0.4                                  # 4 -> 2 bits at g32 saves 40%
    window = kv_cache_bytes(**RUNNING, tokens=128)             # KIVI FP16 residual window
    print(f"KIVI residual window: {window / MiB:.0f} MiB per sequence, {16 * window / MiB:.0f} MiB for 16")
    assert window == 16 * MiB and 16 * window == 256 * MiB
    print("all checks passed")
