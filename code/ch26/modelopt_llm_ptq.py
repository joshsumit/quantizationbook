"""Chapter 26, Listing 26.6: ModelOpt PTQ of a Hugging Face causal LM and
unified-checkpoint export.

`quantize_llm` is the listing: FP8 W8A8 weights and activations with an FP8 KV
cache
(`FP8_DEFAULT_CFG` merged with `FP8_KV_CFG` through
`mtq.update_quant_cfg_with_kv_cache_quant`),
the LM head left in BF16 by an appended list-form `quant_cfg` entry (ModelOpt
0.49), domain
calibration prompts, and `export_hf_checkpoint` (safetensors +
hf_quant_config.json). The full
file adds:
- a CLI for the recipe: fp8 (Hopper), nvfp4 with an NVFP4 KV cache (Blackwell),
int4_awq
  (W4A16 with an FP8 KV cache);
- a prompt loader (one prompt per blank-line-separated paragraph of a text
file);
- a reload of the checkpoint with `tensorrt_llm.LLM` and a short generation;
- the capacity numbers of Sections 'Serving and the KV Cache' and 'Multi-GPU
Serving',
  recomputed without any NVIDIA package.

Needs nvidia-modelopt >= 0.49 (list-form quant_cfg), transformers and a CUDA
GPU; the reload
needs TensorRT-LLM >= 1.2.
"""

import argparse
import pathlib
import sys

GB, KIB = 1e9, 1024


def capacity_numbers():
    """Running example on an 80 GB H100 (Chapter 24) and the 70B multi-GPU
    example."""
    layers, kv_heads, head_dim = 32, 8, 128
    kv_per_token = (
        2 * layers * kv_heads * head_dim * 1
    )  # FP8: 1 byte per element
    pool_bytes = 60 * GB  # after 8.0 GB of FP8 weights
    tokens = pool_bytes / kv_per_token
    walkthrough = 16 * 32_768
    bf16_70b, fp8_70b = 70e9 * 2 / GB, 70e9 * 1 / GB
    nvlink_vs_pcie = 900 / 128
    return dict(
        kv_per_token_kib=kv_per_token / KIB,
        pool_tokens=tokens,
        walkthrough=walkthrough,
        bf16_70b_gb=bf16_70b,
        fp8_70b_gb=fp8_70b,
        per_gpu_fp8_on_2=fp8_70b / 2,
        nvlink_vs_pcie=nvlink_vs_pcie,
    )


def self_test():
    c = capacity_numbers()
    assert c["kv_per_token_kib"] == 64
    assert (
        880_000 < c["pool_tokens"] < 920_000
    )  # "roughly 900,000 cached tokens"
    assert (
        c["walkthrough"] == 524_288 < c["pool_tokens"]
    )  # 16 x 32,768 fits with room
    assert (c["bf16_70b_gb"], c["fp8_70b_gb"]) == (140, 70) and c[
        "per_gpu_fp8_on_2"
    ] < 80
    assert round(c["nvlink_vs_pcie"]) == 7
    print(
        f"capacity: {c['kv_per_token_kib']:.0f} KiB/token FP8 KV, "
        f"{c['pool_tokens']:,.0f} tokens in a 60 GB pool "
        f"vs {c['walkthrough']:,} needed; "
        f"70B: {c['bf16_70b_gb']:.0f} GB BF16, "
        f"{c['fp8_70b_gb']:.0f} GB FP8 "
        f"({c['per_gpu_fp8_on_2']:.0f} GB per GPU on two); "
        f"NVLink/PCIe {c['nvlink_vs_pcie']:.1f}x"
    )


def quantize_llm(model_id, prompts, export_dir, w_cfg=None, kv_cfg=None):
    """Listing 26.6 (w_cfg and kv_cfg default to mtq.FP8_DEFAULT_CFG and
    mtq.FP8_KV_CFG)."""
    import torch
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    w_cfg = mtq.FP8_DEFAULT_CFG if w_cfg is None else w_cfg
    kv_cfg = mtq.FP8_KV_CFG if kv_cfg is None else kv_cfg

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    cfg = mtq.update_quant_cfg_with_kv_cache_quant(
        w_cfg, kv_cfg["quant_cfg"]
    )  # copy + k/v
    cfg["quant_cfg"].append(
        {"quantizer_name": "*lm_head*", "enable": False}
    )  # LM head in BF16

    @torch.no_grad()
    def forward_loop(m):  # a few hundred domain prompts,
        for p in prompts:  # including long ones (Chapter 22)
            ids = tok(
                p, return_tensors="pt", truncation=True, max_length=4096
            ).input_ids
            m(ids.cuda())

    model = mtq.quantize(model, cfg, forward_loop)
    with torch.inference_mode():
        export_hf_checkpoint(
            model, export_dir=export_dir
        )  # safetensors + hf_quant_config.json


def recipe(name):
    import modelopt.torch.quantization as mtq

    return {
        "fp8": (mtq.FP8_DEFAULT_CFG, mtq.FP8_KV_CFG),
        "nvfp4": (mtq.NVFP4_DEFAULT_CFG, mtq.NVFP4_KV_CFG),
        "int4_awq": (mtq.INT4_AWQ_CFG, mtq.FP8_KV_CFG),
    }[name]


def load_prompts(path):
    text = pathlib.Path(path).read_text()
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def reload_and_generate(export_dir, kv_dtype="fp8"):
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig

    llm = LLM(
        model=export_dir,
        kv_cache_config=KvCacheConfig(
            dtype=kv_dtype, free_gpu_memory_fraction=0.85
        ),
    )
    out = llm.generate(
        ["Explain per-channel scales."], SamplingParams(max_tokens=64)
    )
    print(out[0].outputs[0].text)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", help="Hugging Face model id or path")
    p.add_argument(
        "--prompts", help="text file, prompts separated by blank lines"
    )
    p.add_argument(
        "--recipe", choices=["fp8", "nvfp4", "int4_awq"], default="fp8"
    )
    p.add_argument("--export-dir", default="llm-fp8")
    p.add_argument(
        "--reload",
        action="store_true",
        help="load with TensorRT-LLM and generate",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    self_test()
    try:
        import modelopt
    except ImportError:
        print(
            "skipped: modelopt not installed "
            "(needs `pip install nvidia-modelopt` >= 0.49 "
            "and a CUDA GPU)"
        )
        return 0
    import torch

    if not torch.cuda.is_available():
        print("skipped: no CUDA GPU")
        return 0
    major, minor = (int(v) for v in modelopt.__version__.split(".")[:2])
    if (major, minor) < (0, 49):
        sys.exit(
            "ModelOpt >= 0.49 needed: the listing edits the list-form quant_cfg"
        )
    if args.dry_run:
        print("dry run: ModelOpt import, version and GPU OK")
        return 0
    if not (args.model and args.prompts):
        sys.exit("--model and --prompts are required")
    w_cfg, kv_cfg = recipe(args.recipe)
    quantize_llm(
        args.model, load_prompts(args.prompts), args.export_dir, w_cfg, kv_cfg
    )
    print("exported", args.export_dir)
    if args.reload:
        reload_and_generate(
            args.export_dir, "nvfp4" if args.recipe == "nvfp4" else "fp8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
