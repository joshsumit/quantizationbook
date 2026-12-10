# Writer Notes — Part IV (b): Chapters 20, 21, 22 and Appendix A

Files written in full: `src/ch20_weight_only_and_groupwise.md`, `src/ch21_gptq_awq.md`, `src/ch22_kv_cache_quantization.md`, `src/appendix_a_tools_and_runtimes.md`. Listings are recorded in `editorial/code_manifest_part4b.md`. Recomputation scripts are in the session scratchpad (`p4b/`: `ch20_calc.py`, `nf4.py`, `gptq_ex.py`, `awq2.py`, `kv.py`, `kq2.py`, `listings.py`, `test_listings.py`).

## Fix-list items

- **26 (INT4 convention, group index).** Ch20 uses one symmetric convention (S = absmax/7, codes −7..7, −8 unused) and one asymmetric convention (UINT4, S = range/15, integer Z), plus the float-offset form m + S·q (used in ch22). The worked example uses 0-based group 17 = columns 2176–2303. A note flags the GPTQ-toolkit storage variant (UINT4, Z = 8, S = 2·absmax/15). The "linear 4× throughput" claim is replaced by a ridge-point analysis and a 3.9× bytes ratio.
- **27 (GPTQ example, dequant example).** Ch21's example uses four calibration vectors, the inverse-Hessian (OBS) update, and the Schur downdate. RTN SSE 0.014174 → GPTQ SSE 0.002874 (4.9×). Listing 21.1 (Cholesky form) reproduces it. Ch20's dequant example is a fused, memory-bound GEMV: FP16 16.8 µs, fused W4A16 4.3 µs, unfused 37.9 µs (illustrative 2.0 TB/s device).
- **28 (KV size, KV vs query heads).** Ch22 uses KV heads throughout. 128 KiB/token; batch 16 × 32,768 tokens = 64 GiB total, 2 GiB per layer. No sliding-window model. Mistral example removed.

## New concepts introduced (home = this file's chapter)

- Ch20: weight-only quantization (full), W4A16/W8A16 regime analysis via intensity 4M vs M, the book's INT4 conventions, float-offset asymmetric form, group-size metadata table, per-group zero-points, double quantization, nibble packing and interleaving, FP16 magic-number (0x6400) dequant trick, mixed-input GEMM, Marlin (and Machete as a pointer), fused vs unfused dequant analysis, achieved-bandwidth diagnostic, NF4 and LUT dequant.
- Ch21: RTN, layer-wise reconstruction objective, Hessian H = 2XᵀX, OBS/OBQ, Schur downdate, Cholesky form, lazy batch updates, damping (percdamp), act-order, `g_idx`, static groups, AWQ scaling transform, α grid search, AWQ clip search, folding targets (incl. GQA v→o skip), group-max side effect, SpQR, QuIP#, HQQ, OmniQuant.
- Ch22: KV cache function, GQA/MHA/MQA, KV size formula, KV share of decode traffic, key vs value error propagation (σ²Σp²), per-channel K / per-token V (KIVI), residual window, pre/post-RoPE (RoPE glossed here), attention-sink tokens kept in FP16 (IntactKV), FP8 KV with k_scale/v_scale and amax/448 calibration, INT4/INT2 KV formats table, PagedAttention and block tables, quantize-on-write, dequantize-in-kernel, position-bucketed evaluation procedure.
- App A: algorithm/format/runtime split (moved from old ch17), checkpoint formats (GPTQ/AWQ safetensors, compressed-tensors, GGUF, ONNX QDQ, EXL2, FP8), K-quants with exact byte layouts, Q4_K_M recipes, importance matrix, I-quants, device→runtime matrix, workload matrix, producer and runtime profiles.

Ledger additions suggested: RoPE (no home in the ledger; ch22 glosses it — ch17 is the better home), mixed-input GEMM (already under 20), OBQ/Schur/Cholesky (21), MHA/MQA (22), RadixAttention, compressed-tensors, EXL2, imatrix, I-quants (A).

## Cross-references relied on (please confirm the target chapters contain them)

- Ch1: roofline, ridge point, decode weight-bandwidth arithmetic, MAC = 2 FLOPs.
- Ch2: FP16 bit layout (for the 0x6400 trick). Ch3: non-uniform grids. Ch4: affine mapping, restricted range [−127, 127]. Ch5: per-group granularity, absmax. Ch6: S²/12 noise model, SQNR. Ch8: QDQ graphs.
- Ch11: INT4 unpack cost in instruction terms, weight pre-packing.
- Ch12: observers, static quantization, calibration-insufficiency tests. Ch15: dynamic quantization, mixed precision.
- Ch16: Dequantization Overhead, Concentrated Sensitivity, Calibration Drift, Tail Clipping, Resolution Collapse, Silent Fallback, Fusion Loss, per-layer diffing, diagnostic order.
- Ch17: attention mechanics, systematic outlier channels, attention sinks, WxAy notation, LLM.int8(), perplexity, an MLP width of 14,336 for the running example (ch21 uses it for the down-projection Hessian size).
- Ch18: the SmoothQuant equivalence and Hadamard/incoherence rotations. Ch19: E4M3 max 448, E4M3FNUZ on MI300, amax scaling, NVFP4.
- Ch23 (bridge target), Ch24 (Qualcomm), Ch25 (NVIDIA).

## Moved or dropped

- Old ch16's 70B decode-bandwidth calculation dropped (ch1 is the single home). Its regime table rewritten with ridge-point numbers; the "LLM Prefill (B=32) — Compute" contradiction is gone.
- Old ch16's KV section absorbed into ch22. Its 70B/80-layer per-token figure (327,680 bytes) was checked but not reused; ch22 uses the Part IV running example only.
- Old ch16's "Weight-Only Error Propagation" section reduced to two paragraphs in ch20 (no-requant-boundary statement) plus a short error-behaviour section. Ch8's "Fusion in the Weight-Only Regime" should become a forward pointer to ch20.
- Old ch17's NF4 and dequant-overhead sections moved into ch20. The "20% of matmul time" rule dropped, replaced by an achieved-bandwidth check.
- Old ch17's algorithm/format/runtime section and runtime-compatibility table moved to App A (the table dissolved into the format and runtime profiles; its stale "Limited"/"Unavailable" cells are gone). Old ch17's arbitrary β table replaced by the α-grid example. Duplicate "Choosing between GPTQ and AWQ" passages merged into one section.
- Ad hoc labels removed: "Error Insulation", "Runtime State Degradation", "Budget Waste", "Dequant Launch Overhead", "Dequantization Bottleneck". Only canonical ch16 names are used.
- Old ch18's ASCII boxes (static vs dynamic, capacity/bandwidth matrix) dropped; the PagedAttention diagram redrawn and fenced. The "Runtime Failure Diagnostic Signals" in its summary moved into ch22's evaluation section and mapped to canonical names. Ch23 owns LLM diagnosis in general; the ch22 mapping is KV-specific and can be shortened to a pointer if ch23 duplicates it.
- App A: TGI and Triton Inference Server dropped; POT reference dropped (NNCF kept); the per-profile "Decision guidance" paragraphs removed; the deployment workflow shortened to chapter pointers.

## Open questions

1. **Verification stamp.** App A says capabilities "reflect project documentation as of December 2026". The writer did not browse during this pass. These statements should be checked online before publication: AutoAWQ's development having moved into llm-compressor; GPTQModel as AutoGPTQ's successor; PT2E quantization APIs living in torchao; Optimum-Quanto's maintenance status; Transformer Engine FP4 support; vLLM's Machete kernel; SGLang's ModelOpt NVFP4 support; Core ML INT8 activation support; ExLlamaV3/EXL3 (deliberately not mentioned).
2. **Illustrative hardware numbers.** Ch20 uses a 2.0 TB/s, 300 TFLOP/s, 40 Tops/s vector device; ch22 uses 3.35 TB/s. The consistency pass should align these with whatever accelerator ch1 uses.
3. **NF4 simulation.** Gaussian blocks show asymmetric INT4 matching NF4 (20.8 vs 20.7 dB). The text states this plainly; this softens QLoRA's framing and may deserve a reviewer's look.
4. **AWQ example luck.** At α = 0.4 the scaled salient weight lands exactly on code 7, which exaggerates the gain (69×). The text says so. A reviewer may prefer a less lucky example.
5. **Listing count.** Ch20 has three listings (the brief named two); the extra C GEMV listing (20.2) supports the fused-dequant argument. NF4 is therefore Listing 20.3.
