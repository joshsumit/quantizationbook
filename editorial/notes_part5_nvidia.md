# Notes — Part V rewrite, Chapter 25 (NVIDIA)

File: `src/ch25_nvidia_deployment.md`. Old length 23,484 words (wc -w); new length about 11,100 words including code, tables and figures (prose alone is under 10,000).

## Facts verified online (December 2026)

| Fact | Source |
|---|---|
| Latest TensorRT is 11.5.0; supports compute capability 7.5 (Turing) and newer; Volta absent; CUDA 12.9 and 13.x builds | TensorRT Support Matrix (docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html) |
| TensorRT 11.0 removed weak typing: `IInt8Calibrator` and subclasses, `setInt8Calibrator`, `setDynamicRange`, `ILayer::setPrecision`/`setOutputType`, BuilderFlag `kFP16`, `kBF16`, `kFP8`, `kINT8`, `kINT4`, `kFP4`, precision-constraint flags; strongly typed networks are the default; static libraries removed; IPluginV2 family deprecated; DLA unsupported in 11.0/11.1; Engine Inspector JSON "Bindings" became "I/O Tensors" | TensorRT 11.0.0 and 11.1.0 release notes |
| Implicit quantization and calibrator APIs deprecated in the 10.x series (listed in 10.6.0 notes) | TensorRT 10.6.0 release notes (via search) |
| trtexec in 11.x: `--fp16`, `--bf16`, `--int8`, `--fp8`, `--int4`, `--best`, `--calib`, `--calibProfile`, `--precisionConstraints`, `--layerPrecisions`, `--layerOutputTypes`, `--restricted` removed; `--stronglyTyped` accepted with no effect; `--useCudaGraph`, `--useSpinWait`, `--separateProfileRun` default-on and deprecated; `--noCudaGraph`, `--noSpinWait`, `--includeDataTransfers` added; replacements are ModelOpt AutoCast and ModelOpt quantization | "Migrating trtexec Usage from TensorRT 10.x to 11.x" |
| trtexec flags `--timingCacheFile`, `--exportLayerInfo`/`--dumpLayerInfo`, `--exportProfile`/`--dumpProfile`, `--profilingVerbosity=[layer_names_only|detailed|none]`, `--stripWeights`, `--versionCompatible`, `--memPoolSize`, `--min/opt/maxShapes`, `--dynamicPlugins`, `--skipInference`, `--builderOptimizationLevel`, `--shapes`; `--sparsity` deprecated in favour of `polygraphy surgeon prune` | TensorRT 10.x command-line programs page |
| Hardware compatibility levels `ampere+` (CC ≥ 8.0) and `sameComputeCapability` (added 10.9); version-compatible engines, lean runtime, trusted-engine requirement; TensorRT 10 version-compatible engines run on the TensorRT 11 runtime | TensorRT "Engine Compatibility" pages (11.x) and 10.9.0 release notes |
| Explicit quantization types INT8, FP8, INT4 (weight-only, block), FP4; NVFP4 dynamic double quantization (block 16, E4M3 scales, global scale); MXFP8 dynamic (block 32, E8M0); round-to-nearest-even | TensorRT "Quantization Workflows" / "Working with Quantized Types" (11.x) |
| Python migration: `config.set_flag(BuilderFlag.FP16/INT8)` and `int8_calibrator` removed; `STRONGLY_TYPED` creation flag needed only on 10.x | TensorRT 10.x→11.x Python API patterns page |
| ModelOpt: product name NVIDIA Model Optimizer, package `nvidia-modelopt`; latest release 0.49.0 (2026-12-09); config names `INT8_DEFAULT_CFG`, `INT8_SMOOTHQUANT_CFG`, `FP8_DEFAULT_CFG`, `INT4_AWQ_CFG`, `W4A8_AWQ_BETA_CFG`, `NVFP4_DEFAULT_CFG`, `NVFP4_KV_CFG`; format guidance by batch size and GPU generation; `export_hf_checkpoint` writes safetensors + `hf_quant_config.json`; NVFP4 checkpoint producible on Hopper, served only on Blackwell; min loaders TRT-LLM 1.2.0, vLLM 0.10.1, SGLang 0.4.10; `mts.sparsify` | ModelOpt docs: config reference, "Choosing quant methods", "Unified HF checkpoint", changelog |
| ModelOpt ONNX PTQ CLI `python -m modelopt.onnx.quantization` with `--onnx_path`, `--quantize_mode {int8,fp8,int4}`, `--calibration_method {entropy,max | awq_clip,rtn_dq}`, `--calibration_data_path`, `--high_precision_dtype` (default fp16), `--op_types_to_exclude`, `--nodes_to_exclude`, `--output_path`; random calibration when no data; AutoCast CLI `python -m modelopt.onnx.autocast --onnx_path --output_path` | ModelOpt ONNX quantization guide; TensorRT 11 trtexec migration page |
| TensorRT-LLM 1.0: PyTorch backend default and LLM API stable; 1.2/1.3: TensorRT backend, `trtllm-build`, `trtllm-refit`, `trtllm-prune`, `convert_checkpoint.py`, `TrtLlmArgs`, `BuildConfig` removed; 1.3: TensorRT-engine Triton models removed (only `llmapi` remains), MXFP8 added, W4A16 NVFP4 via Marlin on Hopper/Ada, NVFP4 KV cache, `--kv_cache_dtype` on `trtllm-serve`; 1.4: KV-cache manager V2 default | TensorRT-LLM release notes; "Migration Guide: TensorRT Backend Removed" |
| TRT-LLM quantization support matrix by GPU (Table 25.4); `LLM(model=...)`, `KvCacheConfig(dtype='fp8')`; NVFP4 KV needs ModelOpt calibration; `scripts/huggingface_example.sh --model --quant [--kv_cache_quant]` | TensorRT-LLM "Quantization" feature page (built 2026-12-08) |
| `trtllm-serve` options (`--tp_size`, `--max_batch_size`, `--max_num_tokens`, `--max_seq_len`, `--kv_cache_free_gpu_memory_fraction`, `--kv_cache_dtype {auto,fp8,nvfp4}`, `--config`/`--extra_llm_api_options`, deprecated `--backend`), `/metrics` with `enable_iter_perf_stats` | trtllm-serve reference page |
| Triton + TRT-LLM `llmapi` model: `model.yaml` keys mapped to `LLM()`, `triton_config` block (`max_batch_size`, `decoupled`), `launch_triton_server.py --model_repo`, container `tritonserver:<YY.MM>-trtllm-python-py3` (26.10 in the docs) | Triton "Deploying an LLM with Triton and TRT-LLM" (2.74 archive) |
| Triton auto-complete default; `--disable-auto-complete-config` supersedes `--strict-model-config` | Triton model configuration docs (via search) |
| Torch-TensorRT PTQ: `mtq.quantize` with INT8/FP8 configs, `export_torch_mode()`, `torch.export.export(..., strict=False)`, `torch_tensorrt.dynamo.compile(ep, inputs=..., min_block_size=1)` | Torch-TensorRT `vgg16_ptq` example |

## Facts left unverified or softened

- `mtq.FP8_KV_CFG` (name) and the merge of a KV config into a weight config in Listing 25.6: taken from memory of ModelOpt's `hf_ptq.py`; `NVFP4_KV_CFG` was verified. Flagged in the code manifest.
- Exporting a ModelOpt-quantized PyTorch CNN with plain `torch.onnx.export` (Listing 25.2): standard in older ModelOpt examples; recent releases add a Dynamo ONNX export option. Flagged in the manifest.
- `mtq.print_quant_summary`: believed current; not checked.
- Polygraphy subcommands (`run --onnxrt --trt --data-loader-script`, `--onnx-outputs/--trt-outputs mark all`, `debug reduce --mode=bisect --check`, `inspect capability`, `surgeon prune`): long-standing interfaces, not re-checked against a TensorRT 11 Polygraphy release. The chapter avoids Polygraphy's precision flags because TensorRT 11 removed the builder flags they map to.
- `nsys stats --report cuda_gpu_kern_sum` and `ncu` options: standard; report name changed in 2023 releases, current name used.
- Triton `optimization { cuda { graphs: true } }` for the TensorRT backend: from Triton's model-configuration docs as known; not re-fetched.
- Compute capability 11.0 for Jetson Thor and 12.1 for DGX Spark: consistent with the TensorRT support matrix's list (12.1, 12.0, 11.0, 10.7, 10.3, 10.0, …), mapping to products from memory.
- Rubin = compute capability 10.7, "preview": from TRT-LLM release notes and the TRT support matrix list; product status not checked.
- H100 L2 = 50 MB was in a removed note, not in the final text.
- `nvcr.io/nvidia/cuda:13.0.0-base-ubuntu24.04` image tag assumed to exist.

## Dropped or merged, and why

- **Quickstart, smoke tests, expected-artifacts trees, "validation criteria" tiers (Intermediate/Advanced/Expert), three checklists, two decision tables, the toolbox table, the glossary, the "Tensor Lifecycle"/success-criteria close**: duplicates of one another. Merged into one stack overview, one environment-check block, one failure table (25.5), one environment-error table (25.6), and one production checklist.
- **INT8 calibrator class (`IInt8EntropyCalibrator2`), calibration-cache workflow, `--calib`, synthetic-calibration loader, builder flags FP16/INT8/FP8, `layer.precision`, `REJECT_EMPTY_ALGORITHMS` advice**: removed in TensorRT 11. Replaced by ModelOpt ONNX PTQ (Listing 25.1 keeps the calibration-data preparation and the preprocessing discipline).
- **Calibration algorithm subsections (entropy, MinMax, percentile)**: concept homed in Ch12; TensorRT no longer runs them. Back-referenced.
- **Runtime code with `get_binding_index`, `execute_v2`, `num_bindings`, pycuda**: APIs removed in TensorRT 10. Rewritten as Listing 25.4.
- **TensorRT-LLM `QuantMode`, `LLaMAForCausalLM.from_hugging_face(...).build`, `quantize.py`, `convert_checkpoint.py`, `trtllm-build` flags (`--gemm_plugin`, `--paged_kv_cache`, `--tokens_per_block`), Triton `tensorrtllm` engine config keys (`engine_dir`, `batch_scheduler_policy`, `max_tokens_in_paged_kv_cache`, `kv_cache_free_gpu_mem_fraction`)**: removed in TRT-LLM 1.2/1.3. Replaced by the LLM API, `trtllm-serve`, ModelOpt `huggingface_example.sh`, and the `llmapi` `model.yaml`. One paragraph records the old flow for readers maintaining it.
- **`mtq.export(...)` and `mts.export(... .onnx)` calls, `W4A16_AWQ_CFG`, `W8A8_SMOOTHQUANT_CFG`, `INT4_BLOCKWISE_CFG`, `INT4_AWQ_CFG` as "W4A4"**: names that do not exist or were mislabelled. Replaced with verified names (Table 25.2).
- **Full C++ `IPluginV2DynamicExt` boilerplate (~120 lines) and plugin build commands**: the interface is deprecated in TensorRT 11; IPluginV3 is required. Replaced by a paragraph on the escalation ladder and IPluginV3 requirements; the plugin-distribution checklist folded into that paragraph and Table 25.6.
- **Illustrative A100 LLM results table (tok/s, perplexity for FP16/W8A16/GPTQ/SmoothQuant/FP8) and batch-size latency table**: unsourced numbers from an obsolete toolchain; the chapter now points to `trtllm-bench`/`perf_analyzer` measurement procedures and to Ch23's computed bounds.
- **"Deterministic recipe selection" pseudo-code and the recipe-by-phase table**: duplicated Ch23's decision procedure. Replaced by Table 25.4 (what TRT-LLM can serve per GPU) with a back-reference to Ch23.
- **FP8/E4M3/E5M2 format descriptions, KV-cache explanation, PagedAttention figure, SmoothQuant alpha explanation, entropy-calibration math, prefill/decode explanation**: homed in Ch19, Ch22, Ch18, Ch12, Ch17. Back-referenced.
- **IMMA 8×8×32 tile description, "cuBLAS FP8 API" pseudo-signature**: the tile figure conflicted with Ch11's m16n8k32 description; the cublasLt call was a non-compilable sketch. Replaced by a back-reference to Ch11 and the FP8 GEMM scale equation.
- **L2-residency "6x / 3–5x speedup" note**: unsupported generalisation; removed (the cache-residency effect is mentioned nowhere else, so this is a deliberate drop).
- **CUDA-graph snippet using `torch.cuda.graph` around a TensorRT engine**: incorrect as written; trtexec enables CUDA graphs by default in 11, and Triton's `optimization { cuda { graphs: true } }` covers serving.
- **MIG command `nvidia-smi mig -cgi 9,9,9,9,9,9,9 -C` described as 7 instances**: profile 9 is not the 1g profile; replaced with the list-then-create procedure.
- **Triton `parameters { key: "enable_cuda_graph" }` knob**: not a TensorRT-backend parameter; replaced with the `optimization` block.
- **`--strict-model-config=false`**: superseded; replaced with the auto-complete default and `--disable-auto-complete-config`.
- **Air-gapped model download options, HF gating instructions, NGC API-key URLs**: generic setup material; the NGC login line is kept.
- **Multi-GPU sizing table (7B–405B)**: estimates without a source; replaced by the TP/PP rules and one worked footprint example (70B BF16 vs FP8).
- Deliberate retained one-sentence statements introduce command blocks, as the Part V command-block rule requires.

## Failure-label mapping (old → Ch16 canonical)

- "Calibration Mismatch" → Calibration Drift (production vs calibration data); preprocessing mismatch between calibration/eval and serving → implementation bug (not a pattern), found by the three-way comparison, with Calibration Drift where the calibration set itself was preprocessed differently.
- "Resolution Collapse" → Resolution Collapse (unchanged).
- Entropy calibration clipping rare values → Tail Clipping.
- "Silent precision fallback" (INT8→FP16) → Silent Fallback; explained as a weak-typing (10.x) phenomenon; under strong typing the remaining runtime pattern is Fusion Loss.
- Reformat overhead / broken vertical fusion → Fusion Loss.
- FP16 accumulation NaN → Numerical Overflow.
- W4A16 slow at high batch → Dequantization Overhead.
- Added Merge Scale Mismatch and Graph Mismatch rows.
- "Weight-only escape", "KV Cache Memory Wall", "Hardware dictates the grid": not failure patterns; dropped.

## Old → new cross-references changed

- Ch3 (scale/zero-point contract) → Ch4 implied via Ch7/Ch8 references; Ch2 representational constraint → dropped.
- Ch4 "Life of a Tensor" → removed.
- Ch9 calibration → Ch12; Ch13 Calibration Mismatch → Ch16 Calibration Drift.
- Ch14 outliers → Ch17; Ch15 SmoothQuant → Ch18; Ch16 weight-only → Ch20; Ch17 GPTQ/AWQ → Ch21; Ch18 KV cache → Ch22; Ch20 Qualcomm → Ch24.
- New references added: Ch1 (roofline), Ch7 (INT32 accumulation, zero-point terms), Ch8 (numerical contract, scale-preserving ops), Ch9 (requantization in epilogue, merge scales, one-code agreement), Ch10 (epilogue fusion, fuse before calibrate), Ch11 (dp4a, mma.sync m16n8k32, INT4 tensor cores, Hopper no INT4), Ch12 (observers, range-exceedance test), Ch13 (outlier ratio), Ch14 (fake quant, QAT), Ch15 (sensitivity, mixed precision), Ch16 (three-way comparison, pattern names), Ch19 (FP8, NVFP4, Hopper accumulator), Ch20 (mixed-input kernels, Dequantization Overhead), Ch22 (k_scale/v_scale, paging), Ch23 (running-example scheme, H100 ridge 295 tokens, Listing 23.1, LLM symptom table).

## Conflicts with other chapters or Appendix A (not edited)

1. **Appendix A, TensorRT-LLM profile**: "paged KV caches with FP8 or INT8 storage". TensorRT-LLM's current support matrix (PyTorch backend) lists FP8 and NVFP4 KV caches; INT8 KV belonged to the removed TensorRT backend. Suggest "FP8 or NVFP4 storage".
2. **Appendix A, TensorRT profile**: "choosing precisions" — under TensorRT 11's strong typing the builder no longer chooses precisions; the ONNX graph fixes them. Also "Silent Fallback of unsupported layers to higher precision" applies to TensorRT 10.x weakly typed builds; in 11.x the corresponding failure is Fusion Loss (unfused Q/DQ) or a build error.
3. **Appendix A, Deployment matrix**: "TensorRT INT8 or FP8 engines from ONNX QDQ or ModelOpt" — consistent. ModelOpt profile says it "exports … ONNX QDQ models for TensorRT" — consistent.
4. **Chapter 23, hardware table and GPU walkthrough variants**: "Data-centre GPU without FP8 (Ampere, Turing): … W8A8 INT8 with SmoothQuant for prefill-heavy serving; INT8 KV" and "On an Ampere GPU … W8A8 INT8 with SmoothQuant … store the cache in INT8 or FP8". The strategy remains valid in vLLM (compressed-tensors INT8 W8A8) and in TensorRT via Q/DQ ONNX, but TensorRT-LLM no longer lists INT8 SmoothQuant or INT8 KV. Ch25 states this explicitly; Ch23 may want "(vLLM; TensorRT-LLM serves W4A16 + FP8 KV on Ampere)".
5. **Chapter 12 and Appendix D**: say TensorRT "10.1 deprecated the calibrator classes". The 10.6.0 release notes list the deprecation of implicit INT8 and calibrator APIs; whether 10.1 already deprecated the classes was not confirmed. Ch25 says "during the 10.x series" and "removed in 11.0". Both chapters could add "and TensorRT 11.0 removed them".
6. **Chapter 16** cites `trtexec --dumpProfile --dumpLayerInfo` — still valid; no conflict.
7. **Chapter 24 (being rewritten in parallel)**: the Ch25 bridge assumes Ch24 ends on the Hexagon NPU's static INT8/INT16 path with AIMET/QNN; adjust if Ch24's final summary frames it differently.
