# Review — Part V, Chapter 25 (NVIDIA)

The reviewer returned its findings as a message and did not write this file, so the coordinator recorded them here. All claims were checked against official NVIDIA sources: TensorRT release notes and the support matrix, the TensorRT "Migrating trtexec Usage from TensorRT 10.x to 11.x" page, the TensorRT-LLM release notes and its "TensorRT Backend Removed" migration guide, the ModelOpt source at tag 0.49.0, and the Polygraphy CHANGELOG.

## Writer's headline claims

| # | Claim | Verdict | Notes |
|---|---|---|---|
| 1 | TensorRT 11.0 exists; 11.5 is the latest (Dec 2026) | CONFIRMED | 11.5.0 requires compute capability ≥ 7.5 (no Volta). |
| 2 | TRT 11 removed implicit quantization, `IInt8Calibrator`, the per-precision builder flags and the trtexec `--fp16/--int8/--fp8/--best/--calib` options; strong typing is the default | CONFIRMED | Also removed: `--bf16`, `--int4`, `--calibProfile`, `--precisionConstraints`, `--layerPrecisions`, `--layerOutputTypes`, `--restricted`, `setDynamicRange`, the weak-typing APIs. |
| 3 | TRT-LLM removed `trtllm-build`, `convert_checkpoint.py` and the engine-based Triton models | CONFIRMED (corrected by version) | 1.2 removed the TensorRT backend, `trtllm-build/refit/prune` and `convert_checkpoint.py`; 1.3 removed the engine Triton models (only `llmapi` remains) and added `--kv_cache_dtype`. Latest is 1.4. |
| 4 | TRT-LLM KV-cache dtypes are FP8 and NVFP4 only | CONFIRMED | vLLM also lists only FP8 variants. |
| 5 | Calibrator deprecation in 10.6 | CORRECTED → 10.1 | 10.1 deprecated the INT8 implicit/calibrator APIs, 10.12 the remaining weak-typing APIs, and 11.0 removed them all. |
| 6a | `mtq.FP8_KV_CFG` | CONFIRMED | Listing 25.6 was broken: `quant_cfg` is a list in 0.49, and `export_hf_checkpoint` takes `dtype` second. Fixed with `mtq.update_quant_cfg_with_kv_cache_quant` and `export_dir=`. |
| 6b | Plain `torch.onnx.export` in Listing 25.2 | CORRECTED | PyTorch 2.9 changed the default to Dynamo; the listing now passes `dynamo=False`. |
| 6c | Polygraphy under TRT 11 | CORRECTED | `mark all` → `'*'` (0.50); `inspect capability` needs ≥ 0.53; the `--fp16/--int8`/calibration options are rejected on TRT 11. |
| — | ModelOpt example directory | CORRECTED | `examples/llm_ptq` → `examples/hf_ptq`. |

## Other Ch25 changes
- Added an "If You Are on TensorRT 10" section: the strongly typed route first, then the legacy implicit path (calibrator, calibration cache staleness, precision audit, `--layerPrecisions` with `--precisionConstraints=obey`).
- Table 25.3 gained `--noDataTransfers` and the I/O format flags. Listing 25.3 parses the version as an integer.
- NVLink vs PCIe corrected to 900 vs about 128 GB/s (about 7×). The Rubin claim was aligned with the support matrices.
- Canonical failure names used throughout. No old chapter numbers remain, and numbering is sequential.
- The writer's dropped list was checked against the original (`git show decc8f7:src/chapter21_nvidia_quantization_and_deployment.md`): the dropped material is obsolete or duplicated, and the content still valid for TRT 10 lives in the new section.

## Cross-file edits (applied by the coordinator)
- App A: the TensorRT paragraph now covers strong typing, FP8/NVFP4 KV storage, and Fusion Loss and Silent Fallback by version.
- Ch23: the Ampere advice now covers INT8 SmoothQuant via vLLM or TensorRT Q/DQ, plus an FP8 KV cache. The INT8-KV claim was removed.
- Ch12 and App D: "10.1 deprecated, 11.0 removed".

## Still unverified
- The status of trtexec `--sparsity` and `--plugins` in the 10.x CLI reference (that page returns 404).
- Whether `FP8_DEFAULT_CFG` already disables the LM head. The listing adds an explicit lm_head entry, which does no harm.
- vLLM INT8 W8A8 support on Ampere was taken from the writer and Appendix A, and was not re-checked.
