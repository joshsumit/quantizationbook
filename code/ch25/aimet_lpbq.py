"""Chapter 25, Listing 25.2: LPBQ INT4 weights with 16-bit activations for a
decoder model.

`quantize_decoder` is the listing: a QuantSim with the `htp_v81` configuration
and 16-bit
activations, `set_grouped_blockwise_quantization_for_weights` (INT4, block 64,
decompressed
bit width 8), Sequential MSE, activation calibration and a 1.0.0 encodings
export. The full
file adds:
- the LM head and the embedding left out of the INT4 call, so they keep the
QuantSim's 8-bit
  per-channel weights (Chapter 24's budget);
- printing the per-block integer scales of one layer from the exported
encodings;
- a NumPy reference of LPBQ (`lpbq_quantize`) that shows the INT4 -> INT8
expansion is exact
  and places LPBQ's error between per-channel INT4 and free group-wise INT4;
- the LLM numbers of Section 'Deploying LLMs' (KV bytes per token, decode bound,
VTCM tiles).

AIMET 2.x and a GPU are needed for the QuantSim part; everything else runs on
NumPy.
"""

import argparse
import json
import pathlib
import sys

import numpy as np

KIB, MIB = 1024, 1024**2


# ---------------------------------------------------------------- LPBQ
# reference (NumPy)


def lpbq_quantize(w, block=64, bw=4, decompressed_bw=8):
    """LPBQ of W [N, K]: S[n, j] = s[n, j] * sigma[n] with integer s in
    1..2^(bd-b).

    Returns INT4 codes [N, K], integer block scales s [N, K/block] and sigma
    [N].
    Symmetric INT4 uses codes in [-7, 7] (Appendix C)."""
    n, k = w.shape
    assert k % block == 0, "block size must divide the input dimension"
    qmax = 2 ** (bw - 1) - 1
    s_max = 2 ** (decompressed_bw - bw)  # 16 for 4 -> 8 bits
    blocks = w.reshape(n, k // block, block)
    free_scale = np.abs(blocks).max(-1) / qmax  # per-block float scale
    sigma = free_scale.max(-1) / s_max  # largest block gets s = 16
    sigma = np.where(sigma == 0, 1.0, sigma)
    s_int = np.clip(np.ceil(free_scale / sigma[:, None]), 1, s_max).astype(
        np.int64
    )
    step = (s_int * sigma[:, None])[..., None]  # effective block scale
    codes = np.clip(np.rint(blocks / step), -qmax, qmax).astype(np.int64)
    return codes.reshape(n, k), s_int, sigma


def lpbq_dequant_via_int8(codes, s_int, sigma, block=64):
    """The kernel's path: INT4 code x integer block scale = INT8 code on
    sigma's grid."""
    n, k = codes.shape
    int8 = codes.reshape(n, k // block, block) * s_int[..., None]
    assert (
        int8.min() >= -128 and int8.max() <= 127
    ), "expanded code left the INT8 grid"
    return (int8 * sigma[:, None, None]).reshape(n, k), int8


def blockwise_dequant(codes, s_int, sigma, block=64):
    n, k = codes.shape
    step = (s_int * sigma[:, None])[..., None]
    return (codes.reshape(n, k // block, block) * step).reshape(n, k)


def int4_mse(w, scale_shape_fn):
    """MSE of symmetric INT4 RTN with float scales over the granules
    scale_shape_fn defines."""
    g = scale_shape_fn(w)
    scale = np.abs(g).max(-1, keepdims=True) / 7
    scale = np.where(scale == 0, 1.0, scale)
    return float(((np.clip(np.rint(g / scale), -7, 7) * scale - g) ** 2).mean())


def lpbq_encoding_entry(name, s_int, sigma, block=64):
    """A 1.0.0 LPBQ param entry. Field semantics per the AIMET Encoding Format
    Specification:
    the effective block scale is per_block_int_scale x the per-channel float
    scale.
    (`bw` = decompressed width and `compressed_bw` = stored width: check the
    spec.)
    """
    return {
        "name": name,
        "dtype": "INT",
        "enc_type": "LPBQ",
        "bw": 8,
        "compressed_bw": 4,
        "is_sym": True,
        "block_size": block,
        "scale": sigma.tolist(),
        "offset": [-128] * len(sigma),
        "per_block_int_scale": s_int.ravel().tolist(),
    }


def effective_block_scales(entry):
    sigma = np.asarray(entry["scale"], np.float64)
    s_int = np.asarray(entry["per_block_int_scale"], np.int64).reshape(
        len(sigma), -1
    )
    return s_int * sigma[:, None]


# ---------------------------------------------------------------- LLM budget
# numbers


def llm_budget():
    layers, kv_heads, head_dim = 32, 8, 128  # Llama-style 8B
    kv_bytes_per_token = 2 * layers * kv_heads * head_dim * 1  # K and V, INT8
    kv_4k_mib = kv_bytes_per_token * 4096 / MIB
    decode_ms = 4.12e9 / 60e9 * 1e3  # Chapter 24 weight bytes / bandwidth
    # Prefill projection: X [128, 4096] x 16 bit, W [4096, 4096] x 4 bit, 256
    # columns per tile.
    x_bytes = 128 * 4096 * 2
    w_bytes = 4096 * 4096 // 2
    w_tile = 4096 * 256 // 2
    acc_tile = 128 * 256 * 4
    tiles = 4096 // 256
    double_buffered = x_bytes + 2 * w_tile + 2 * acc_tile
    return dict(
        kv_bytes_per_token=kv_bytes_per_token,
        kv_4k_mib=kv_4k_mib,
        decode_ms=decode_ms,
        x_mib=x_bytes / MIB,
        w_mib=w_bytes / MIB,
        w_tile_kib=w_tile / KIB,
        acc_tile_kib=acc_tile / KIB,
        tiles=tiles,
        double_buffered_mib=double_buffered / MIB,
    )


def self_test():
    rng = np.random.default_rng(0)
    n, k, block = 256, 1024, 64
    w = rng.standard_normal((n, k)) * 0.02
    w[:, 5] *= 12  # one outlier input channel
    codes, s_int, sigma = lpbq_quantize(w, block)
    assert s_int.min() >= 1 and s_int.max() == 16  # the widest block sets sigma
    via_int8, int8 = lpbq_dequant_via_int8(codes, s_int, sigma, block)
    assert np.allclose(
        via_int8,
        blockwise_dequant(codes, s_int, sigma, block),
        rtol=1e-12,
        atol=0,
    )
    mse_lpbq = float(((via_int8 - w) ** 2).mean())
    mse_channel = int4_mse(w, lambda a: a)  # one scale per row
    mse_group = int4_mse(
        w, lambda a: a.reshape(n, k // block, block)
    )  # free float block scales
    assert mse_group <= mse_lpbq < mse_channel, (
        mse_group,
        mse_lpbq,
        mse_channel,
    )
    entry = lpbq_encoding_entry("layers.0.q_proj.weight", s_int, sigma, block)
    assert np.allclose(effective_block_scales(entry), s_int * sigma[:, None])
    print(
        f"LPBQ self-test: INT8 codes in [{int8.min()}, {int8.max()}]; MSE x1e6 "
        f"group-wise {mse_group * 1e6:.3f} <= LPBQ {mse_lpbq * 1e6:.3f} "
        f"< per-channel {mse_channel * 1e6:.3f}"
    )
    print("  row 0 per-block integer scales:", s_int[0].tolist())

    b = llm_budget()
    assert b["kv_bytes_per_token"] == 65_536 and b["kv_4k_mib"] == 256
    assert abs(b["decode_ms"] - 68.7) < 0.05
    assert (
        b["x_mib"],
        b["w_mib"],
        b["w_tile_kib"],
        b["acc_tile_kib"],
        b["tiles"],
    ) == (1, 8, 512, 128, 16)
    assert b["double_buffered_mib"] < 2.5
    print(
        f"LLM budget: KV {b['kv_bytes_per_token']:,} B/token, "
        f"{b['kv_4k_mib']:.0f} MiB at 4,096; "
        f"decode >= {b['decode_ms']:.1f} ms/token; "
        f"tiles: W {b['w_tile_kib']:.0f} KiB, "
        f"acc {b['acc_tile_kib']:.0f} KiB, x{b['tiles']}, double-buffered "
        f"{b['double_buffered_mib']:.2f} MiB"
    )


# ---------------------------------------------------------------- AIMET path


def quantize_decoder(
    llm,
    dummy_inputs,
    calib_loader,
    run_calibration,
    out_dir="export",
    keep_int8=("lm_head", "embed"),
):
    """Listing 25.2, with the LM head and embedding excluded from the INT4
    call."""
    import torch
    from aimet_torch import QuantizationSimModel
    from aimet_torch.common.defs import QuantScheme
    from aimet_torch.quantsim.config_utils import (
        set_grouped_blockwise_quantization_for_weights,
    )
    from aimet_torch.seq_mse import apply_seq_mse

    sim = QuantizationSimModel(
        llm,
        dummy_input=dummy_inputs,
        quant_scheme=QuantScheme.post_training_tf,
        default_param_bw=8,
        default_output_bw=16,
        config_file="htp_v81",
    )  # Snapdragon 8 Elite Gen 5
    # `arg` takes module types or a list of modules; the excluded modules keep
    # the
    # QuantSim's default 8-bit per-channel weights. The function can be called
    # again with
    # other modules and settings (AIMET 2.45 API reference, "LPBQ").
    int4_linears = [
        m
        for name, m in sim.model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and not any(t in name for t in keep_int8)
    ]
    set_grouped_blockwise_quantization_for_weights(
        sim=sim,
        arg=int4_linears,
        bitwidth=4,
        symmetric=True,
        decompressed_bw=8,
        block_size=64,
        block_grouping=-1,
    )

    apply_seq_mse(sim=sim, data_loader=calib_loader, num_candidates=20)
    sim.compute_encodings(run_calibration)  # activation ranges
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    sim.onnx.export(
        args=dummy_inputs, f=f"{out_dir}/decoder.onnx", encoding_version="1.0.0"
    )  # LPBQ needs >= 1.0.0
    return sim


def print_block_scales(encodings_path, max_rows=2):
    enc = json.loads(pathlib.Path(encodings_path).read_text())
    for e in enc["param_encodings"]:
        if e.get("enc_type") == "LPBQ":
            s = np.asarray(e["per_block_int_scale"]).reshape(
                len(e["scale"]), -1
            )
            print(
                f"{e['name']}: block {e['block_size']}, "
                f"per-channel scale[0] {e['scale'][0]:.3g}"
            )
            for row in s[:max_rows]:
                print("  per_block_int_scale:", row.tolist())
            return


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", help="Hugging Face causal LM id or path")
    p.add_argument(
        "--prompts", help="text file of calibration prompts, one per line"
    )
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--out", default="export")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    self_test()
    try:
        import aimet_torch  # noqa: F401
    except ImportError:
        print(
            "skipped: aimet_torch not installed (needs AIMET 2.x, "
            "`pip install aimet-torch`, "
            "and a CUDA workstation)"
        )
        return 0
    if args.dry_run:
        print("dry run: AIMET imports and arguments OK")
        return 0
    if not (args.model and args.prompts):
        sys.exit("--model and --prompts are required")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = (
        tok.pad_token or tok.eos_token
    )  # fixed-length padding needs one
    llm = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32
    ).eval()
    prompts = [
        p
        for p in pathlib.Path(args.prompts).read_text().splitlines()
        if p.strip()
    ]
    # Fixed shapes: the HTP graph is static (one prefill chunk of seq-len
    # tokens).
    batches = [
        tok(
            p,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=args.seq_len,
        ).input_ids
        for p in prompts
    ]
    dummy_inputs = (batches[0],)

    def run_calibration(m):
        with torch.no_grad():
            for ids in batches:
                m(ids)

    quantize_decoder(llm, dummy_inputs, batches, run_calibration, args.out)
    print_block_scales(pathlib.Path(args.out) / "decoder.encodings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
