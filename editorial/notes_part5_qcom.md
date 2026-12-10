# Notes — Part V, Chapter 24 (Qualcomm), tag `qcom`

Word count: 11,082 → ~7,600. H1 unchanged. All `$$` math replaced with `\\( \\)` / `\\[ \\]`; `---` separators removed; 4 figures/tables/listings numbered per chapter (Figures 24.1–24.2, Tables 24.1–24.4, Listings 24.1–24.4).

## Facts verified (December 2026)

- **QAIRT as umbrella SDK** containing SNPE and QNN (AI Engine Direct); both convert/quantize and run on CPU/GPU/HTP. Source: Qualcomm Dragonwing docs "Qualcomm AI Runtime SDK" (dragonwingdocs.qualcomm.com/.../qairt).
- **Unified QAIRT API** (source-incompatible with QNN/SNPE): `qnn-net-run`→`qairt-net-run`, `qnn-context-binary-generator`→`qairt-dlc-prepare`, `libQnnHtp.so`→`libQairtHtp.so`; QNN `model.so` libraries not accepted; ION removed in favour of DMA-BUF; `--retrieve_context`→`--input_context_binary`. Source: QAIRT API Migration Guide (docs.qualcomm.com 80-63442-10, published Nov 2026).
- **QAIRT versions**: 2.43 (Jan 2026) … 2.52 (Oct 2026); AI Hub added 2.52 on Nov 23 2026. Both `qnn-net-run` and `qairt-net-run` named in 2.51 notes; no deprecation of `qnn-onnx-converter` found. Source: QAIRT general revision history (80-63442-10).
- **CLI flags**: `qairt-converter` (`--input_network`, `--output_path`, `--quantization_overrides`, `--float_bitwidth`); `qairt-quantizer` (`--input_dlc`, `--output_dlc`, `--input_list`, `--act_bitwidth` 8/16, `--weights_bitwidth` 2/4/8/16, `--bias_bitwidth` 8/32, `--use_per_channel_quantization`); `qnn-context-binary-generator` (`--backend`, `--model`, `--dlc_path` requiring `libQnnModelDlc.so`, `--binary_file`, `--output_dir`, `--config_file`); `qnn-net-run` (`--retrieve_context`, `--profiling_level basic|detailed|…`, `--perf_profile` values incl. burst, sustained_high_performance, balanced). Sources: Radxa QAIRT tools page; QNN tools page (QAIRT 2.44 docs mirror); `qnn-onnx-converter` flags (`--act_bw`, `--weight_bw`, `--algorithms cle`, `--param/act_quantizer_calibration`, `--float_fallback`) from the same.
- **HTP backend**: INT8 and INT16 on all SoCs; FP32 graphs run with FP16 math on select SoCs; "float32 math is not supported by QNN HTP"; BF16 on Windows V81+; VTCM option in MB (`vtcm_mb`) or bytes in multiples of 64 KB, max setting available; graph optimization level 1–3, default 2; weight sharing, graph switching. Source: QNN HTP backend page (QAIRT 2.44 docs mirror).
- **Hexagon arch per SoC + SoC model IDs** (Table 24.2): SM8250 V66/21, SM8350 V68/30, SM8450 V69/36, SM8550 V73/43, SM8650 V75/57, SM8750 V79/69, SM8850 V81/87, SC8380XP V73/60, SC8480XP V81/88. Source: QNN overview supported-SoC table (QAIRT 2.44 docs).
- **AIMET**: repo now `github.com/qualcomm/aimet` (docs moved to qualcomm.github.io/aimet-pages, v2.45.0); PyTorch and ONNX only; `aimet_torch.QuantizationSimModel(model, dummy_input, quant_scheme=None, default_output_bw=8, default_param_bw=8, in_place=False, config_file=None, default_data_type=...)`, config aliases `htp_v66 … htp_v81, htp_v85`; default scheme `post_training_tf_enhanced`; `compute_encodings(forward_pass_callback[, args])`; `sim.export` deprecated in favour of `sim.onnx.export(..., encoding_version=...)` with versions 0.6.1/1.0.0/2.0.0/2.1.0; `equalize_model(model, input_shapes=None, dummy_input=None)`; `Adaround.apply_adaround(..., default_param_bw=4, ...)` and `AdaroundParameters(...)`; `aimet_torch.seq_mse.apply_seq_mse(sim, data_loader, num_candidates=20, ...)`; LPBQ via `aimet_torch.quantsim.config_utils.set_grouped_blockwise_quantization_for_weights(sim, arg, bitwidth=4, symmetric=True, decompressed_bw=8, block_size=64, block_grouping=-1)`; block constraints (weights only, input-channel blocks, divisibility). Sources: AIMET API reference pages (quantsim, seq_mse, adaround, cle, lpbq).
- **Encodings 1.0.0**: `enc_type` ∈ {PER_TENSOR, PER_CHANNEL, PER_BLOCK, LPBQ}; LPBQ fields `compressed_bw`, `per_block_int_scale` (uint16[]); effective scale = per_block_int_scale × per_channel_float_scale; 1.0.0 required for blockwise/LPBQ to the Qualcomm runtime. Source: AIMET Encoding Format Specification.
- **AI Hub**: `submit_compile_job(model, device, name=None, input_specs=None, options='', ...)` exists module-level; docs now show `hub.Client()` methods; `submit_quantize_job(model, calibration_data, weights_dtype, activations_dtype)` with `QuantizeDtype` INT8 (weights) and INT8/INT16 (activations; INT16 on QNN/ONNX); `submit_profile_job` deprecated 2026-09-28 (inference jobs with `profile=True`); `--quantize_full_type` deprecated 2026-03-30; `qnn_context_binary` target removed 2026-09-14 (compile + link); `precompiled_qnn_onnx` deprecated; TorchScript deprecated 2026-06-22; LiteRT replaces TFLite for `tflite` runtime; LLM quantize configs `SeqMSE`, `AdaScale`, `SpinQuant`, `ConfigureLLM(kv_cache_type, backbone_weight_type, lm_head_weight_type)` with `INT4_LPBQ64`. Sources: AI Hub release notes, API docs, quantize and compile example pages.
- **Genie**: `genie-t2t-run -c genie_config.json -p ...`, `--prompt_file`, `--profile`; AI Hub Models export `python -m qai_hub_models.models.llama_v3_2_3b_instruct.export --chipset qualcomm-snapdragon-8-elite-gen5 --skip-profiling --output-dir genie_bundle`, `--context-length`; Hexagon V73+ required; Genie API additions (prefix caching, tokenizer API, LoRA). Sources: qualcomm/ai-hub-apps `tutorials/llm_on_genie` (README, export.md); QAIRT revision history.
- **LiteRT**: Qualcomm AI Engine Direct accelerator through the CompiledModel API, AOT or on-device compilation, Play AI Packs, runtime modules split by Hexagon version V69–V81, older QNN delegate still documented. Source: Google "Qualcomm NPU (AI Engine Direct) with LiteRT" and Google Developers Blog. Consistent with App A.
- **Tools**: `qnn-profile-viewer` with `libQnnHtpProfilingReader.so` and `--input_log`; `qairt-accuracy-debugger` (older name `qnn-accuracy-debugger`). Sources: Dragonwing "profile your model"; Cloud AI QAIRT tools page; QAIRT 2.39 notes.

## Unverified or softened

- VTCM sizes per SoC: no official table found. Removed the old per-generation VTCM/TOPS table (it was wrong: e.g. 8 Gen 2 listed as V73 with 2 MB, 8 Gen 3 as 4 MB, X Elite 8 MB). Text says sizes are not published in a table; cites a device log reporting 8 MB on SM8650 (forum log, unofficial).
- HVX described as 128-byte vectors; HMX named as the matrix unit (from public architecture descriptions, not re-fetched).
- INT4 weights/LPBQ "on V73 and later" inferred from Genie's V73+ requirement and LPBQ fixes on V73 in release notes.
- Exact `qairt-quantizer` behaviour with overrides (applies overrides and calibrates remaining tensors from `--input_list`) — consistent with docs but not quoted.
- Backend-extensions JSON keys (`graphs`/`graph_names`/`vtcm_mb`/`O`, `devices`/`dsp_arch`/`soc_model`) and the extensions library name `libQnnHtpNetRunExtensions.so`: from Qualcomm KBA and community examples; schema varies by SDK version.
- Op package flow: `qnn-op-package-generator -p/-o`, converter `--op_package_config`, `--op_packages lib:InterfaceProvider` at generator/net-run time — from memory of QNN docs; make targets left generic.
- `qnn-profile-viewer` `--reader`/`--output` flag names.
- Encodings JSON sample in 1.0.0 form (`"dtype": "INT"`, list fields): structure per spec, exact casing not checked; offset −128 vs 0 for symmetric weights stated as exporter-dependent.
- `sim.onnx.export` writing the `.encodings` file alongside the ONNX model.
- AIMET QuantAnalyzer and AMP names (exist in 1.x/2.x; not re-fetched).
- Snapdragon 8 Elite Gen 6 (SM8950) appears in AI Hub (Oct 2026); its Hexagon arch not verified, so not in Table 24.2. AIMET's `htp_v85` alias exists; not mapped to a SoC.
- The ai-hub-apps page says "v73 for 8 Elite"; the QNN SoC table says SM8750 is V79. Used V79.

## Dropped or merged, and why

- Duplicated pipelines (Stack diagram, "AIMET Workflow", "QNN Workflow", "Qualcomm Deployment Pipeline" steps 1–6, "QAIRT Workflow") merged into Figure 24.1, Listing 24.1 and one command sequence per stage.
- Duplicated checklists (transformer checklist, profile review list, pitfalls list, summary bullets) merged into Table 24.4 and the single production checklist.
- Re-derivations of concepts homed elsewhere replaced by back-references: symmetric/asymmetric formulas and ReLU6 example (Ch4), four-term MAC expansion (Ch7), requantization/HTP integer execution (Ch9), CLE math and AdaRound objective (Ch13), fake quant/STE/QAT walkthrough (Ch14), group-wise quantization (Ch20), KV sizing (Ch22).
- TinyLlama perplexity table ("empirical reality") and AI Hub model-zoo latency table: unsourced numbers; removed. Converter-only Resolution Collapse arithmetic kept as an illustrative sentence (recomputed: 6/0.255 ≈ 24 levels).
- VTCM/DDR bandwidth-latency-energy table (unsourced pJ figures): removed; Ch1 owns energy.
- Custom op C++ kernel and the `DEF_OPTIMIZATION(... set_vtcm_required ...)` VTCM-residency API: not found in QNN docs, appears fabricated; removed. Op package flow kept as a command block.
- Kotlin `QnnManager` and Python `qnn_wrapper` examples: not real Qualcomm APIs; removed. C++ QNN snippet reduced to prose naming the real calls.
- `qnn-context-binary-generator --vtcm_mb/--optimization_level/--enable_vtcm_limit_from_context/--log_level verbose` CLI flags: not CLI flags (VTCM and optimization level are backend config keys); replaced with the config-file form.
- `qnn-context-binary-generator --model resnet50.bin`: wrong (expects model .so or `libQnnModelDlc.so` + `--dlc_path`); replaced with the DLC flow.
- AI Hub: `--quantize_full_type` (deprecated), TorchScript tracing (deprecated), `submit_profile_job` (deprecated), invented result fields (`npu_operator_count`, `cpu_operators`) removed; replaced with Listing 24.3.
- `sim.quantizer_config(...)` call (not an AIMET API) removed.
- "Fused multi-head attention ops on 8 Gen 3/X Elite", "INT32 overflow at 4096-wide GEMMs handled by intermediate requantization", "each split adds 2–5 ms", "VTCM 10x latency" figures: unverified; removed or restated qualitatively (Ch16/Ch7 own the overflow analysis).
- SNPE→QNN migration list (snpe-dlc-convert etc.): replaced by the current QAIRT/QNN/SNPE relationship and the unified-API mapping.
- Old input-mismatch example used offset −128 for an asymmetric range [−2.12, 2.64]; recomputed (S = 0.018659, Z = 114, offset −114).

## Cross-references changed (old → new)

- Chapter 14 (transformer outliers, Resolution Collapse) → Chapters 17/18 and Chapter 16 for the pattern name.
- Chapters 14–18 (transformer topics) → 17, 18, 20, 21, 22 as appropriate.
- New back-references: Ch1, 4, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 20, 22, 23; App A.

## Failure-name mapping

"Resolution collapse" → Resolution Collapse; "Silent Fallback" → Silent Fallback; "zero-accuracy output / input scale mismatch" → Tail Clipping at the input boundary (preprocessing mismatch, Ch16 step 1); "QuantSim vs device divergence" → Graph Mismatch / implementation error; "INT8 overflow in accumulation" → Numerical Overflow (custom ops); "HTP↔HVX ping-pong / VTCM spill" described plainly (no canonical pattern); unfolded BN → Fusion Loss. Added Concentrated/Broad Sensitivity, Merge Scale Mismatch, Dequantization Overhead, Calibration Drift where they apply.

## Conflicts with other chapters / App A

- None found with App A (LiteRT QNN accelerator, ExecuTorch QNN backend, ONNX Runtime QNN EP) or Ch23 (LPBQ description, INT4/INT16/INT8-KV scheme, 4.12 GB / 68.7 ms figures reused).
- Ch23 Further Reading cites "Qualcomm AI Engine Direct (QNN)" without a year and in a combined Qualcomm/NVIDIA entry; Ch24 uses separate `Qualcomm. (2026). …` entries. Editor may want to align Ch23.
- Glossary (App D) "INT16 activations" says symmetric INT16; on QNN, 16-bit activations are typically asymmetric UINT16 with an offset. Ch24 says UINT16 with offset. Possible App D / Ch9 nuance to reconcile (not edited).
