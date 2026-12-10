"""Chapter 1, Listing 1.1 -- bandwidth lower bound on decode time per token.

A dense model reads every weight once per decode step at batch 1, so the
time per step cannot fall below (weight bytes + KV-cache bytes) divided by the
sustained memory bandwidth. The demo reproduces the decode-bandwidth table of
Chapter 1 (7B parameters at 900 GB/s and 3.35 TB/s) and the KV-cache size of a
Llama-2-7B-style model.
"""


def decode_step_lower_bound(n_params, bits_per_weight, bandwidth_gbs,
                            kv_bytes_per_step=0.0, metadata_bits=0.0):
    """Lower bound for one batch decode step using its effective parameters.

    Every weight is read once per step; bits_per_weight excludes scale
    metadata, which is passed separately as extra bits per weight.
    MoE callers can pass shared plus expected active-expert parameters.
    """
    weight_bytes = n_params * (bits_per_weight + metadata_bits) / 8
    total_bytes = weight_bytes + kv_bytes_per_step
    return total_bytes / (bandwidth_gbs * 1e9)


def kv_cache_bytes_per_token(n_layers, n_kv_heads, head_dim, bytes_per_elem):
    """Bytes of K and V per context token (factor 2 = keys + values)."""
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem


def expected_experts(n_experts, top_k, batch):
    """Expected distinct experts reached by uniform independent requests."""
    return n_experts * (1 - (1 - top_k / n_experts) ** batch)


def main():
    n_params = 7e9

    # Listing 1.1 as printed in the book.
    formats = [
        ("fp16", 16, 0),
        ("int8", 8, 0),
        ("int4-g128", 4, 0.125),
    ]
    for name, bits, meta in formats:
        t = decode_step_lower_bound(n_params, bits, 900, metadata_bits=meta)
        print(f"{name:10s} {t * 1e3:6.2f} ms/token  <= {1 / t:6.1f} tokens/s")

    # Rows: format, bits, ms and tok/s at 900 GB/s, then at 3.35 TB/s.
    table = [
        ("FP32", 32, 31.1, 32, 8.4, 120),
        ("FP16", 16, 15.6, 64, 4.2, 239),
        ("INT8", 8, 7.8, 129, 2.1, 479),
        ("INT4", 4, 3.9, 257, 1.0, 957),
    ]
    print("\nformat  footprint  @900 GB/s           @3.35 TB/s")
    for name, bits, ms_v100, tps_v100, ms_h100, tps_h100 in table:
        t_v = decode_step_lower_bound(n_params, bits, 900)
        t_h = decode_step_lower_bound(n_params, bits, 3350)
        gb = n_params * bits / 8 / 1e9
        print(
            f"{name:6s} {gb:6.1f} GB  {t_v * 1e3:5.1f} ms "
            f"{1 / t_v:5.0f} tok/s"
            f"   {t_h * 1e3:4.1f} ms {1 / t_h:5.0f} tok/s"
        )
        assert round(t_v * 1e3, 1) == ms_v100
        assert round(1 / t_v) == tps_v100
        assert round(t_h * 1e3, 1) == ms_h100
        assert round(1 / t_h) == tps_h100

    # One FP16 scale per 128 weights adds 0.125 bits per weight, about 3%.
    t_g = decode_step_lower_bound(n_params, 4, 900, metadata_bits=16 / 128)
    t_4 = decode_step_lower_bound(n_params, 4, 900)
    print(f"\nINT4-g128 metadata overhead: {100 * (t_g / t_4 - 1):.1f}%")
    assert abs(t_g / t_4 - 1.03125) < 1e-12

    # Compute time of one decode step on the H100 FP16 peak (990 TFLOP/s).
    flops = 2 * n_params
    print(f"Compute time at 990 TFLOP/s: {flops / 990e12 * 1e6:.1f} us")
    assert round(flops / 990e12 * 1e6) == 14

    # KV cache: 32 layers, 32 KV heads of dim 128, FP16.
    per_token = kv_cache_bytes_per_token(32, 32, 128, 2)
    ctx = 4096
    print(f"KV cache: {per_token / 2**10:.0f} KiB/token, "
          f"{per_token * ctx / 2**30:.0f} GiB at {ctx} tokens")
    assert per_token == 512 * 2**10
    assert per_token * ctx == 2 * 2**30

    t_kv = decode_step_lower_bound(
        n_params, 16, 900, kv_bytes_per_step=per_token * ctx
    )
    print(
        "FP16 weights + 4K-context KV cache at 900 GB/s: "
        f"{t_kv * 1e3:.1f} ms/token"
    )
    assert round(t_kv * 1e3, 1) == 17.9

    for batch in (1, 16):
        touched = expected_experts(8, 2, batch)
        active_params = 4e9 + 1e9 * touched
        step = decode_step_lower_bound(active_params, 4, 900)
        print(
            f"MoE batch {batch}: {touched:.2f} experts, "
            f"{active_params / 1e9:.2f}B active params"
        )
        print(f"  aggregate 4-bit weight bound: {step * 1e3:.2f} ms")
    assert expected_experts(8, 2, 1) == 2
    assert abs(expected_experts(8, 2, 16) - 7.9198) < 1e-4
    assert abs(decode_step_lower_bound(6e9, 4, 900) * 1e3 - 10 / 3) < 1e-12
    print("All checks passed.")


if __name__ == "__main__":
    main()
