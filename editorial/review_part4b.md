# Review Report: part4b (Ch20, Ch21, Ch22, Appendix A, Appendix B)

The recomputation scripts are in the session scratchpad, under `review_part4b/` (`ch20.py`, `ch21.py`, `ch22.py`, `nf4.py`).

## Changes per file

### Ch20 (`src/ch20_weight_only_and_groupwise.md`)
- **Illustrative accelerator.** Ch20 now uses Ch1's H100-class accelerator (3.35 TB/s, about 990 TFLOP/s dense FP16), which puts the ridge at about 295 FLOP/byte. The INT4 ridge moves from 37.5 to about 74 tokens, which now matches Ch23's figure of 74.
- **Regime table.** The regime table's batch examples changed: the memory-bound row is now batch 1–32, and the in-between row is now batch 128, since batch 64 now falls below the INT4 ridge.
- **Fused-vs-unfused example, recomputed.**
  - FP16: 16.8 → 10.0 µs.
  - FP16 compute: 0.11 → 0.03 µs.
  - Fused W4A16: 4.33/4.3 → 2.58/2.6 µs.
  - Unfused: 37.9 → 22.6 µs.
  - The ratios 3.9× and 2.3× are unchanged. The 1.68 µs of dequantization is still hidden under 2.58 µs of memory time; the text now quotes both numbers.
  - The 40×10¹² vector-ops figure is labelled illustrative.
- **Marlin speedup claim** is now attributed to the authors' measurement on large matrices. The Further Reading entry is now PPoPP 2025 (arXiv 2024).
- **Listings** 20.1, 20.2 and 20.3 are sequential and match `code_manifest_part4b.md`. Figures 20.1 and 20.2 are sequential too.

### Ch21 (`src/ch21_gptq_awq.md`)
- **RTN (terminology item 2).** The section now refers back to Ch13's definition and only extends it to group scales with Ch20's INT4 conventions. The chapter opening was adjusted to match.
- **Hessian (terminology item 4).** A new paragraph says this is the layer-wise reconstruction Hessian \\(H = 2X^\top X\\), which is exact and needs only the layer's inputs. It contrasts this with Ch15's task-loss Hessian (HAWQ, estimated through its trace) and ties the objective back to AdaRound in Ch13.
- **AWQ exponent (terminology item 6).** The AWQ α is now called the **scaling exponent**: in the text, which also notes that the symbol is shared with SmoothQuant's migration strength, and in the Listing 21.2 caption.
- **OBS index.** The OBS index changed from `q` to `j`, because Appendix C reserves q for integer codes. The OBS equations and the summary now use j, matching GPTQ's column index.
- **Survey corrections.**
  - SpQR: scales *and zero-points* are quantized to 3 bits; "near-lossless" is quantified as within about 1% perplexity.
  - HQQ: the scale is fixed and only the zero-point is optimized, under an ℓp norm with p < 1, by half-quadratic splitting with closed-form sub-problems. The "70B in minutes" claim was softened to "the largest models in a few minutes", the authors' own wording.
  - QuIP#: it uses an E8-lattice-based codebook and adds fine-tuning.
- **Arithmetic.** I recomputed the GPTQ example (SSE 0.014174 → 0.002874, 4.93×) and the whole α table, including the crossover at 0.391 and the MSE of 0.0074 at α = 0.05. All values match.

### Ch22 (`src/ch22_kv_cache_quantization.md`)
- **Per-channel keys (terminology item 7).** The text now states the exact granularity: one scale and offset per (KV head, key channel), computed over 32 consecutive tokens. That is Ch5's per-group granularity along the token axis, which is not Ch5's per-output-channel weight scale. Because the scale varies along the reduction axis of QKᵀ, the kernel dequantizes before the product (Ch5's group-wise arrangement).
- **KIVI corrected** against the paper. Values also pass through the full-precision residual window and are quantized per token, in groups of 32 channels, when they leave it. They are not quantized "as they arrive". Keys are quantized per channel once the window fills. Figure 22.1 and its caption were updated to match.
- **KV failure mapping.** The paragraph is now a pointer to Section 'Symptoms and Their Patterns' in Chapter 23. The only cache-specific sentence kept says that a slow quantized cache is Dequantization Overhead in the attention kernel.
- **Arithmetic.** All numbers were recomputed and match: 128 KiB per token; 64/12 GiB; 25.3/15.1/8.6 ms; 81%; RMS 0.090/0.104/0.0089; logit shifts 0.111/0.0037; format table.

### Appendix A (`src/appendix_a_tools_and_runtimes.md`)
- **AutoAWQ** is deprecated. vLLM adopted it, and AWQ continues in llm-compressor, whose API and checkpoint format differ. Existing checkpoints still load.
- **GPTQModel** is described as a fork of AutoGPTQ and the Transformers GPTQ backend.
- **PT2E.**
  - `torch.ao.quantization` is being deprecated.
  - The `prepare_pt2e`/`convert_pt2e` entry points and X86InductorQuantizer live in torchao (`torchao.quantization.pt2e`).
  - XNNPACKQuantizer and the QNN quantizer ship with ExecuTorch.
  - The device matrix was updated to match.
- **ModelOpt** is noted as formerly TensorRT Model Optimizer. It exports a unified HF checkpoint for TRT-LLM, vLLM and SGLang. NVFP4 checkpoints can be produced on Hopper but serve only on Blackwell.
- **llm-compressor** gains W4AFP8 and MXFP4, and is noted as AutoAWQ's maintained successor.
- **INC.** INC is the official Gaudi quantization tool. Its 3.x API covers FP8 static and dynamic quantization on Gaudi, and QAT is available only through the 2.x API.
- **Optimum-Quanto** is in maintenance mode (bug fixes only).
- **ExLlamaV2** is archived. I added ExLlamaV3 and EXL3 (a QTIP variant) to the format list, the runtime tables and the runtime profile.
- **LiteRT and NNAPI.** NNAPI was deprecated in Android 15. LiteRT now has a Qualcomm AI Engine Direct (QNN) accelerator through the CompiledModel API, with AOT or on-device compilation, alongside the older QNN delegate.
- **SGLang:** Marlin kernels for GPTQ and AWQ; ModelOpt FP8 on Hopper and Blackwell, NVFP4 on Blackwell.
- **MLC-LLM:** a compiled model library must match the runtime version.
- **HQQ:** wording aligned with Ch21.
- **GGUF K-quants.** All five byte layouts were verified against `ggml-common.h`. The text now says that types with minimums also store an FP16 super-block minimum.
- **RTN** now points to Ch13 as its home (it said Ch21).
- **Verification note** reworded to "were checked against project documentation in December 2026". I kept it because the facts were checked.

### Appendix B (`src/appendix_b_end_to_end_walkthroughs.md`)
- **H1** already matched SUMMARY.md ("Appendix B: End-to-End Walkthroughs"). No change.
- **`mbqm`.** The text before Listing B.2 now says that `mbqm` is a NumPy port of `multiply_by_quantized_multiplier` from Listing 9.2 (SRDHM followed by the rounding right shift), and that it is defined only in `code/appB/int8_classifier.py`.
- **BN-fold factor typo.** The text showed `sqrt(3.737337)`; it now reads `sqrt(3.737327 + 10^-5)`, with ε stated.
- **FP8 KV failure cases** now point to Ch22's position-bucketed evaluation and to Ch23's diagnosis table, since Ch22's mapping paragraph was removed.
- **Spot-checks.** I checked the BN fold, the codes [−108, −27, 127, −112], b_q = 6547, b′ = 16,027, A = 10,899, SRDHM 7743 → code 30, logit Z = 110.15 → 110, the budget total of 1.51e-4 with a 33% weight share, and the FP8 entries 0.6 → 0.6110 and −11 → −10.429. All match.
  - M differs in the 7th digit, 1,525,718,299 against 1,525,716,761, because I used the displayed (rounded) S_h1. The text is consistent with the unrounded scales.

## Fix-list items
- **26** (INT4 symmetric/asymmetric conventions; group index): verified. Group 17 covers columns 2176–2303, and every row of the example table was recomputed.
- **27** (GPTQ example sign and outcome; dequant example): verified. The GPTQ result is 0.014174 → 0.002874. The dequant example is fused and memory-bound, and has been recomputed at 3.35 TB/s.
- **28** (KV size 2 GiB per layer, 64 GiB total; KV heads): verified.
- **31** (App B UINT8/INT8 labels, weight-noise term): verified. Labels: UINT8 input and hidden, INT8 logits. The budget includes three weight-rounding rows, which supply 33% of it.

## Facts verified online (December 2026)
- **AutoAWQ** deprecated; adopted by vLLM into llm-compressor. Sources: vLLM docs (auto_awq page), the AutoAWQ README, the vLLM forum.
- **PT2E** moved to torchao; `torch.ao.quantization` deprecated. Sources: PyTorch quantization docs (2.11–2.15), dev-discuss migration threads, torchao PT2E tutorial.
- **XNNPACKQuantizer** location. Source: ExecuTorch 1.x docs (`executorch.backends.xnnpack.quantizer`).
- **ModelOpt.** Source: NVIDIA Model-Optimizer docs (unified HF checkpoint; vLLM `modelopt`/`modelopt_fp4`; NVFP4 runs only on Blackwell).
- **llm-compressor** schemes (NVFP4, MXFP4, W4AFP8, AWQ, GPTQ). Sources: vLLM llm-compressor docs; Red Hat blog, January 2026 (v0.9.0).
- **INC** (FP8 on Gaudi, AutoRound, QAT in the 2.x API only). Sources: INC README and docs; Intel Medium post on v3.0.
- **Optimum-Quanto** in maintenance mode. Source: GitHub README banner.
- **GPTQModel** as AutoGPTQ's successor. Sources: Hugging Face Transformers GPTQ docs; GPTQModel GitHub and PyPI.
- **HQQ** (zero-point only, ℓp with p < 1, closed form, minutes). Sources: Mobius HQQ blog (via its Dropbox Tech republication), mobiusml/hqq README, Transformers HQQ docs.
- **SGLang** quantization options. Source: SGLang docs (docs.sglang.io quantization page).
- **MLC-LLM/WebLLM** (TVM-based; `q4f16_1` in use; version pinning). Sources: WebLLM paper (arXiv 2412.15803 v2); HF model cards. These are secondary sources.
- **ExLlamaV2** archived; ExLlamaV3/EXL3 is a QTIP variant. Sources: ExLlamaV2 GitHub README; ExLlamaV3 `doc/exl3.md`.
- **NNAPI** deprecated in Android 15. Source: Android developers NNAPI migration guide.
- **LiteRT Qualcomm QNN accelerator.** Sources: Google Developers Blog (November 2025); LiteRT Qualcomm docs.
- **GGUF K-quants** byte layouts (84/110/144/176/210 bytes; Q4_0 is 18 bytes, Q8_0 is 34). Source: llama.cpp `ggml/src/ggml-common.h`.
- **Transformer Engine NVFP4.** Source: TE docs, release 2.19.
- **Core ML W8A8** (A17 Pro/M4, `linear_quantize_activations`). Source: coremltools docs.
- **Marlin:** about 3.9× at batch up to 16–32, measured on an A10. Sources: Frantar et al. (2024 arXiv / PPoPP 2025); IST-DASLab README.
- **KIVI:** per-channel K, per-token V, G = 32, R = 128, values also in the residual window, asymmetric. Source: Liu et al. 2024, arXiv 2402.02750 v2.
- **SpQR:** groups of 16; scales and zeros at 3 bits; FP16 outliers; under 1% relative error. Source: Dettmers et al. 2023 (ICLR 2024).
- **QuIP#:** randomized Hadamard transform, E8P codebook, fine-tuning. Checked from my knowledge of Tseng et al. 2024; I did not fetch it online.
- **OmniQuant:** LWC + LET, block-wise. Checked from my knowledge of Shao et al. (ICLR 2024); I did not fetch it online.

**Not verified online:**
- The default `k_scale` of 1.0 when a checkpoint has no scales (vLLM). I kept it.
- vLLM's Machete kernel. I kept it.
- Whether ExLlamaV3 loads EXL2. I removed that claim.

## Issues in OTHER files
1. **`src/ch18_activation_outliers.md:120`.** The text says AWQ uses the same fold positions "including v_proj→o_proj". Ch21 says that under GQA, implementations skip the v→o pair (1024 vs 4096 channels). Suggested fix: add "when the head counts match; with GQA, AWQ implementations skip that pair".
2. **`src/ch05_quantization_granularity.md:167`.** The table row cites "GPTQ and AWQ kernels (Chapter 21)". The kernels are homed in Ch20, so it should read "(Chapters 20, 21)".
3. **`src/appendix_c_notation_and_conventions.md`, symbol table.** α appears only as SmoothQuant's migration strength. Suggested fix: add a row "\\(\alpha\\) (Ch21): AWQ scaling exponent, \\(s_k = \bar x_k^{\alpha}\\)", or note that α is overloaded (absmax in Ch4/Ch20, PACT clip in Ch14).
4. **`src/appendix_d_glossary.md`.**
   - Line 259, HQQ: it says HQQ optimizes the scale and zero-point. It optimizes only the zero-point, with the scale fixed, under an ℓp (p < 1) norm by half-quadratic splitting.
   - Line 279, KIVI: values also sit in the FP16 residual window and are quantized per token when they leave it.
   - Line 559, SpQR: scales *and zero-points* are quantized to 3 bits.
   - Add EXL3 / ExLlamaV3.
   - Add "Scaling exponent (AWQ)".
5. **`src/00_preface.md:31`.** It describes Appendix B's first walkthrough as "a small convolutional and MLP model". Appendix B's model is an MLP classifier head (3 linear layers with BN). Suggested wording: "a small classifier head".
6. **`editorial/code_manifest_part4b.md`.** Optional: in the Listing 21.2 row, say "scaling exponent alpha" to match the new caption.

## Glossary-relevant changes (for Appendix D)
- **Scaling exponent (AWQ):** new term. It is the AWQ α in \\(s_k = \bar x_k^{\alpha}\\), chosen by grid search. It is distinct from SmoothQuant's migration strength.
- **Hessian (GPTQ):** Ch21 now states explicitly that this is the layer-wise reconstruction Hessian \\(H = 2X^\top X\\), as opposed to Ch15's task-loss Hessian. The glossary entry already matches.
- **Per-channel keys:** one scale and offset per (KV head, key channel) over a 32-token group, which is per-group along the token axis. The glossary's per-channel entry is compatible.
- **KIVI, HQQ, SpQR:** corrected definitions; see issue 4.
- **EXL3 / ExLlamaV3:** new in Appendix A.
- **RTN:** Appendix A now names Ch13 as the home, matching the glossary.
