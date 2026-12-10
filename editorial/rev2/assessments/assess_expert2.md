# Expert review (expert2): Chapters 17–25, Appendices A and B

Persona: senior engineer and researcher who has shipped quantized models on CPU, GPU and NPU, written quantized kernels and compiler passes, and follows the literature through 2026.

What I checked: I read every line of ch17–ch25, Appendix A and Appendix B. I recomputed each worked example with NumPy: the Ch17 granularity table, the Ch18 SmoothQuant cost table and the H8 rotation example, the Ch19 FP8/INT8 table, the 161-code count, the MXFP4 and NVFP4 excerpts, the Ch20 metadata table and the fused/unfused timings, the Ch21 GPTQ 3-weight example (H, H^-1, both SSEs) and the AWQ alpha table (including the 0.05 point), the Ch22 KV size and traffic figures, the Ch23 walkthrough budgets, the Ch24 encodings and input-mismatch arithmetic, and the App B channel-1 trace. **All of them are correct.** I also ran `code/run_all.sh` on ch17–ch25 and appB, and all 28 programs passed. The ch24/ch25 vendor scripts, however, only exercise local checks and print "skipped: … not installed", so none of the AIMET, QAIRT, ModelOpt, TensorRT or TRT-LLM API calls has been run against a real SDK.

---

## 1. Per-chapter depth findings

### Chapter 17 — Transformer anatomy
- [minor] Good: the channel-local / token-dynamic worked table (§"Channel-Local and Token-Dynamic") is the clearest explanation of why no single granularity works that I have seen. Experts will bookmark it.
- [major] ch17:136–138 (§"Systematic Outlier Channels") — the text names *where* the outliers are but never says *why* they form. Bondarenko et al. (2023) is in Further Reading but is not used in the text. — Add one paragraph on the mechanism: heads that "do nothing" must drive softmax toward a no-op, which needs very large logits or values. These come from a few residual channels plus FFN outputs, and they grow with training length. Include the evidence that training choices (weight decay, dropout, gating; Ahmadian et al. 2023 "Intriguing Properties of Quantization at Scale") control them. Then state the practical consequence: some 2024–2026 open models ship with smaller outliers, so measure before assuming.
- [minor] ch17:136 — "Beginning at roughly 6.7 billion parameters" presents a training-dependent observation as a law of scale. — Rewrite as "Dettmers et al. observed on OPT that … emerged near 6.7B; later work showed the onset depends on training recipe, and massive activations appear in models well below 1B."
- [major] ch17 §"The Running Example" — the running example is a dense model, and the chapter never shows a mixture-of-experts layer or multi-head latent attention. In 2026 most frontier open-weight models are MoE (DeepSeek-V3/R1, Qwen3-MoE, Llama 4, gpt-oss, Kimi K2), and several of them use MLA. — Add a half-page "Variants that change the quantization picture": (a) an MoE FFN, with router, N experts, top-k and shared expert, plus the parameter share of experts (>90% for DeepSeek-V3) and the tokens-per-expert arithmetic that makes expert GEMMs memory-bound even at large batch; (b) MLA, which caches a compressed latent instead of K/V. Then point forward to the gap sections below.
- [minor] ch17:113 (Perplexity) — the text gives no evaluation protocol. — Add one sentence on the protocol that changes PPL by more than typical quantization deltas: context length and stride, BOS handling, and the fact that PPL cannot be compared across tokenizers.
- [minor] ch17:238 — "about a fifth of the total probability disappears" is asserted from an unpublished illustration. — Either print the code or reference a listing so readers can reproduce it.

### Chapter 18 — SmoothQuant and rotations
- [minor] Good: the alpha cost table (ch18:69–77) and the per-layer sweep make the "fixed resolution budget" trade-off concrete. Both are correct.
- [major] ch18:140–146 (§"Orthogonal Invariance", §"Hadamard Transforms") — the claim that rotation "pulls its maximum down toward the RMS" is shown only by example. — Add the incoherence bound used by QuIP/QuaRot as a short derivation. For a randomized Hadamard R and a vector x of dimension n, each output coordinate is a Rademacher sum, so P(max_i |(xR)_i| > t) ≤ 2n·exp(−t²n/(2‖x‖²)). Hence max ≲ ‖x‖·sqrt(2 ln(2n/δ)/n). Plug in n = 4096 to recover the 30.6 → 3.6 max/RMS figure (the bound gives ≈4.3 at δ = 0.01).
- [major] ch18:175–177 (QuaRot) — there is no cost number for the online transforms, and "a small perplexity increase" has no number. — Add (a) the measured overhead of online Hadamard kernels (FWHT is memory-bound; give bytes/FLOPs per token for d = 14,336 with the 28×512 Kronecker split, and the prefill/decode overhead QuaRot reports); (b) QuaRot's and SpinQuant's published W4A4KV4 WikiText-2 perplexities next to FP16 for one Llama size.
- [major] ch18 §"QuaRot and SpinQuant" — the section assumes RMSNorm. LayerNorm models (OPT, BERT-class, many ViTs) need the mean subtraction absorbed first, which is SliceGPT's conversion. — Add two sentences on this conversion, since Ch23 recommends rotation for encoders.
- [major] ch18:181–194 — two developments are missing. The first is the 2024–2026 learned-transform family beyond SpinQuant: OmniQuant's learnable equivalent transformation is only mentioned in Ch21, and AffineQuant, DuQuant, FlatQuant and OSTQuant are absent. The second is the interaction of rotations with block-scaled formats: block-diagonal Hadamard at the MX or NVFP4 block size, as in MR-GPTQ and "Bridging the Gap Between Promise and Performance for Microscaling FP4" (2025). There, full rotations can *hurt* with 16/32-element scales, because they Gaussianize blocks that block scales were already handling. — Add a paragraph on "learned affine transforms" and a paragraph on "rotations under block scaling", each with one cited result.
- [minor] ch18 §"Where Smoothing Runs Out" — SmoothQuant's static and dynamic per-token variants (the O1/O2/O3 levels in the paper) are absent. Readers who deploy to static-only NPUs (Ch24) need to know which level they are using. — Add one sentence.

### Chapter 19 — FP8 formats and scaling
- [minor] Good: the FN/FNUZ table with reinterpretation rules (ch19:35–47) and the MXFP4/NVFP4 worked excerpt are bookmark material, and both are correct.
- [major] ch19:129–138 (§"FP8 and INT8 on the Same Tensor") — the comparison covers accuracy only. The other half of the INT8-versus-FP8 argument is silicon cost: INT8 MAC area and energy are well below FP8's (van Baalen et al. 2023, "FP8 versus INT8 for efficient deep learning inference"). This explains why NPUs stay integer, which Ch23 and Ch24 assert. — Add a short paragraph with the cited area/energy ratio, and cite the paper.
- [major] ch19:214–218 (NVFP4) — the section omits how the per-tensor FP32 global scale is set for *activations* at inference: a static calibrated amax, because a dynamic amax needs an extra reduction pass. It also omits that the block scale is UE4M3 (unsigned). — Add both. Add a one-row model-level comparison of NVFP4 and MXFP4 PTQ accuracy on one public model, because the 0.302 vs 0.194 excerpt MSE does not tell an engineer how large the real gap is.
- [major] ch19:238–244 (§"FP8 Training") — FP4 training is covered in one sentence. A 2026 expert expects the NVFP4 pretraining recipe: 2-D 16×16 weight blocks so forward and backward use the same quantized weight, random Hadamard transforms on Wgrad inputs, stochastic rounding on gradients only, a few BF16 layers, and a switch to BF16 near the end. They also expect the MXFP4 alternative (Quartet and related work) and the reason MXFP8 replaced 1×128/128×128 block FP8 on Blackwell. — Add a subsection "FP4 and MX Training" of about one page, with a table mapping each recipe element to the failure it prevents. Belongs here.
- [minor] ch19:246–257 (hardware table) — Google TPU (FP8 on v7/Ironwood) and AWS Trainium2/3 are missing. — Add rows or a footnote, since Ch23 says "FP8 is a GPU and data-centre accelerator feature".
- [minor] ch19:234 — "typically needs neither SmoothQuant nor rotation" is true in general. Production FP8 recipes (Llama 3 405B, row-wise FP8) nonetheless excluded the first/last blocks and attention. — Add one sentence on these standard exclusions.
- [minor] ch19 — the chapter has no for-experts note on FP8 GEMM layout constraints. On Hopper, FP8 wgmma needs K-major operands, so the backward pass needs FP8 transposes, which Transformer Engine caches. This is a common hidden cost in FP8 training throughput. — Add the note.

### Chapter 20 — Weight-only and group-wise
- [minor] Good: the fused-versus-unfused worked example (ch20:187–197) and the metadata table are correct and directly useful.
- [blocker] ch20 §"Mixed-Input GEMM Kernels" (ch20:155–185) — the only kernel listing is a scalar C GEMV. The chapter's own subject, dequant-in-register inside a tensor-core pipeline, gets prose only. The words tiling, ldmatrix, fragment layout and lop3 appear nowhere in the book. A kernel engineer will find nothing new here. — Add a "For experts: anatomy of a mixed-input GEMM" subsection (2–3 pages). It should include:
  - the CTA/warp/MMA tile hierarchy for m16n8k16 FP16 MMA, and why INT4 weights are pre-permuted so that one 128-bit load per thread yields exactly the B-fragment registers;
  - the lop3 magic-number derivation for two codes per 32-bit op (0x64006400 OR, subtract 0x64086408), with a bit-level worked example;
  - where the group scale is applied (FP16 FMA after conversion, per 128-k slice) and its register cost;
  - the pipeline depth needed to hide HBM latency (stages × tile bytes against shared-memory size);
  - why batch-1 decode uses split-K or stream-K GEMV-like schedules;
  - how Hopper differs (wgmma reads B from shared memory, so Machete converts in registers and restages, or uses the RS variant);
  - a CUDA-like pseudocode listing of the inner loop.
- [major] ch20 — W4A8 is recommended in Ch23 and Ch25 but never explained. — Add a subsection on W4A8: INT4 → INT8 unpacking, QServe/QoQ's progressive group quantization (per-channel INT8 scale, then per-group INT4 with integer scales so that dequant stays in INT8), the subtract-after-multiply trick that keeps zero-points out of the main loop, and FP8-activation W4A8 on Hopper.
- [major] ch20:236 (§"Error Behaviour of Weight-Only Models") — "a small, model-dependent increase in perplexity" has no number. — Add a table of published results for one model family: Llama-3-8B, W4 g128, RTN / AWQ / GPTQ, WikiText-2 PPL and one task metric. Cite Huang et al. 2024 ("How Good Are Low-bit Quantized Llama3 Models?") for the finding that heavily trained models quantize worse, and Kumar et al. 2024 ("Scaling Laws for Precision") for the precision–overtraining relation.
- [major] ch20:236 — embedding and LM-head handling gets one sentence. — Expand it to a subsection covering:
  - why the LM head is sensitive: its output feeds the sampler directly, vocabularies are 128–256k, and top-1 margins are small;
  - why the embedding is cheap to quantize but costs capacity: a gather reads only T rows, so bandwidth is negligible, while a 128k×4096 table is 1 GB in BF16;
  - tied embeddings: one tensor, two roles, so pick the stricter;
  - recommended granularity: per-row for the embedding, per-output-channel or g128 for the head;
  - a measured example: logit KL from quantizing only the LM head at INT8 vs INT4 g128.
- [minor] ch20 — FP4 weight-only formats and 3-bit packing are missing. — Add MXFP4/NVFP4 weight-only (gpt-oss ships its MoE expert weights natively in MXFP4) and the 3-bit packing problem (10 codes per 32-bit word or bit-plane splitting).
- [minor] ch20:128 Listing 20.1 — `import numpy as np` is missing from the excerpt. — Add it.

### Chapter 21 — GPTQ, AWQ
- [minor] Good: the 3-weight GPTQ example (verified, SSE 0.014174 → 0.002874) and the AWQ group-max side effect are the best pedagogical treatment of these algorithms I know. Both are bookmark material.
- [major] ch21:221–223 (§"Choosing Between GPTQ and AWQ") — the guidance is asserted without data, and "AWQ is the default first choice … generalizes across domains" is contested. Kurtic et al. 2024 (cited in Ch23) find GPTQ at g128 with act-order equal or better on Llama-3.x. — Add a small published-results table and soften the claim to "both are within noise at W4 g128 on most models; GPTQ pulls ahead at 3 bits."
- [major] ch21:225–233 (§"Beyond GPTQ and AWQ") — vector and codebook quantization gets one bullet (QuIP#). AQLM (additive codebooks), QTIP (trellis; its EXL3 use is already in App A), PV-Tuning, and the 2-bit Pareto frontier are absent. — See gap G5.
- [minor] ch21:59 — the Cholesky equivalence is stated without derivation. — Add a for-experts note that the GPTQ update is Babai's nearest-plane algorithm on the lattice defined by H (Chen et al. 2024). This explains both the column-order sensitivity and the error bound.
- [minor] ch21:145 and ch21:217 — calibration size guidance stops at "128 × 2048". Nothing covers sensitivity to sequence count and length. For MoE, rarely routed experts receive few tokens, so their H is rank-deficient. — Add that guidance, and cross-reference the MoE gap.

### Chapter 22 — KV cache
- [minor] Good: the KV-traffic arithmetic (25.3 → 15.1 → 8.6 ms), the key/value error-propagation argument (σ²Σp²) and the position-bucketed evaluation procedure are correct and practical.
- [major] ch22:15–30 — the size formula assumes MHA, GQA or MQA. MLA (DeepSeek-V2/V3/R1, Kimi K2) caches a 512-dim latent plus a 64-dim RoPE key per token per layer, independent of head count. Production stacks store it in FP8 (FlashMLA). — Add an MLA subsection covering: the size formula, why per-channel key tricks do not transfer directly, and FP8 latent caching.
- [major] ch22 §"INT4 and INT2 KV Caches" — NVFP4 KV appears in Ch25 (Tables 25.1 and 25.4) but not here. — Add FP4 block-scaled KV next to KIVI, comparing bits per element (4.5 vs 5.0) and where the attention kernel dequantizes it.
- [minor] ch22:99–105 — no low-precision attention method other than FA3 is covered. — Add SageAttention: INT8 QKᵀ with K mean-subtraction smoothing, FP8 PV, and a per-block or per-warp scale. It is the standard plug-in for diffusion and video models and a good contrast to FA3. See also G9.
- [minor] ch22 §"Quantize-on-Write and Dequantize-in-Kernel" — prefix caching and speculative-decoding rollback both interact with quantized blocks: scales must be per block or static so that shared prefix blocks remain valid. — Add 2–3 sentences.
- [minor] ch22:109 — the KIVI and KVQuant accuracy claims have no numbers. — Add one LongBench or RULER figure per method from the papers.

### Chapter 23 — Choosing a strategy
- [minor] Good: the technique × pattern matrix (ch23:100–115) and the LLM symptom table (ch23:166–179) are the most original contributions of Part IV, and experts will use them. The two walkthroughs are numerically correct.
- [blocker] ch23 §"Metrics" (ch23:127–156) — evaluation methodology lacks statistical rigour. The book never mentions standard error, confidence intervals or sample size. — Add a subsection "How Big Must a Difference Be?" covering:
  - the binomial standard error for accuracy-type metrics (GSM8K, n = 1319, at 80% accuracy gives ±2.2 pp at 95%; MMLU, n ≈ 14k, gives about ±0.7 pp);
  - paired tests (McNemar on per-item flips) and bootstrap CIs for PPL/KL;
  - seed and sampling variance for generative evals;
  - harness pitfalls: chat template, few-shot count, lm-eval-harness version, max length, greedy vs sampling;
  - "flips" (Dutta et al., cited but not defined in text);
  - long-generation and reasoning evals, since quantized reasoning models degrade on long CoT more than on short tasks;
  - a worked example showing that a 0.8-point MMLU drop is inside noise while a 3% flip rate is not.
- [major] ch23 §"Choosing by Workload" — the section has no subsections for MoE LLMs, vision transformers or diffusion models. — See G1 and G10.
- [minor] ch23:208 and ch25:494 — "neither TensorRT-LLM nor vLLM offers an INT8 KV cache" and "TensorRT-LLM no longer serves SmoothQuant W8A8" are strong, version-specific negatives that are easy to falsify. — Re-verify them against the December 2026 support matrices and phrase them as "as of release X".
- [minor] ch23:15 — the historical paragraph is fine. Add Kumar et al. 2024 (precision scaling laws) here or in Ch20: it explains why 2025–2026 models need more care at 4 bits than 2023 models did.

### Chapter 24 — Qualcomm
- [minor] Good: §"The Encodings File", the LPBQ derivation and the input-preprocessing mismatch example (all arithmetic verified) are things practitioners will bookmark. The tiling example for prefill in VTCM is unusually concrete.
- [major] ch24 overall — the vendor listings (24.1–24.3) were not executed against AIMET, QAIRT or AI Hub; `run_all.sh` takes the skip path. For a manuscript whose value is API precision, this is a risk. — Record the exact versions each listing was validated against (`aimet-torch==2.x.y`, QAIRT 2.xx, `qai-hub` x.y) in the listing captions, and run them once on a real SDK before submission.
- [minor] ch24:157–159 — LPBQ's prose defines b and b_d, but neither appears in the equation. — Add the constraint 1 ≤ s_{n,j} ≤ 2^{b_d−b} to the display.
- [minor] ch24:99 — "runs at a lower arithmetic rate" for A16 is not quantified. — Give the HMX throughput ratio of 16×8 to 8×8, or say that Qualcomm does not publish it and show how to measure it with the profiler on one layer.
- [minor] ch24 — the 8-bit KV cache in Genie is not specified: which granularity, and whether it is static. — Add one sentence.
- [minor] ch24:9, :43, :86–91 — QAIRT 2.52 (Oct 2026), the SoC model IDs and the Gen 6 mention are all perishable. — Move the SoC table to an appendix or a companion web page with an "as of" date.

### Chapter 25 — NVIDIA
- [minor] Good: §"How TensorRT Lowers Q/DQ", the TRT 10 → 11 option migration table, the Polygraphy three-stage method and the scale audit (Listing 25.7) are excellent.
- [major] ch25 overall — the chapter is the book's most version-bound content: TRT 11.5, TRT-LLM 1.2/1.3 removals, Rubin cc 10.7, Polygraphy 0.50/0.53, ModelOpt 0.49. The vendor listings also run only their skip paths. — Do a dated verification pass before press, pin versions in listing captions, and state an "as of" date in the chapter opening. I could not independently verify the TRT 11 and TRT-LLM 1.3 specifics.
- [major] ch25 §"The LLM Path" — the section has no MoE quantization (FP8/NVFP4 expert GEMMs, grouped GEMM, expert-parallel scales, NVIDIA's published NVFP4 DeepSeek-R1 checkpoints) and no speculative decoding (EAGLE-3/MTP with quantized target and draft, acceptance rate as a quantization metric). — See G1 and G7. Add a short "MoE models" subsection with a ModelOpt config that excludes the router and gate.
- [minor] ch25:77 — "2:4 sparsity … doubles it again" gives the peak only. End-to-end gains are usually 1.2–1.5× because only weight GEMMs benefit and the metadata reads cost bandwidth. — Add a qualifier.
- [minor] ch25:544 — "its degree must divide the number of attention heads and KV heads" is too strong: runtimes replicate KV heads when TP > n_kv. — Change it to "must divide the query heads; when it exceeds the KV-head count, KV heads are replicated, which multiplies KV memory".
- [minor] ch25 — run-to-run determinism in LLM serving (batch-composition dependence from split-K and atomics; batch-invariant kernels) is missing. The text covers tactic determinism only. — See G13.

### Appendix A
- [minor] Good: the algorithm / format / runtime separation (A:9–17) is the right mental model, and the GGUF K-quant table is correct (all five bits-per-weight values verified).
- [minor] A:43 — "I-quant types (IQ2, IQ3, IQ4) use lattice codebooks related to QuIP#" is wrong for IQ4_NL/IQ4_XS, which use a non-uniform 16-level scalar grid. — Restrict the lattice claim to IQ2/IQ3 and describe IQ4 separately.
- [major] Appendix A — compiler stacks are missing: TVM (only via MLC), IREE, XLA/StableHLO uniform-quantized types, Triton-language kernels, and Inductor's quantized lowering. — Add a "Compilers" section of about half a page with what each lowers quantization to (see G12).
- [minor] Appendix A — no evaluation tools are listed (lm-evaluation-harness, LightEval, RULER, LongBench). — Add a row group, to support the Ch23 methodology fix.
- [minor] Appendix A — gpt-oss's MXFP4 weights and llama.cpp/vLLM support for them are a 2025–2026 landmark. — Add it to the checkpoint formats list.

### Appendix B
- [minor] Good: both walkthroughs are exemplary and fully reproducible. The noise-budget-versus-measurement gap that diagnoses Tail Clipping is the best single demonstration of the book's method.
- [major] App B Walkthrough 2 — it covers weights (W4A16) and the KV cache but not activations, even though activations are Part IV's central problem (Ch17–19). — Add a Step 2b on the same synthetic X, which already has 16 salient channels. Quantize the q_proj input per token in INT8 under four treatments: plain, SmoothQuant at α = 0.5, randomized Hadamard, and FP8 E4M3 per token. Report output SQNR for each, and repeat on a SwiGLU down_proj input.
- [minor] App B:205–233 — the walkthrough compares only RTN and AWQ. — Add a GPTQ row to the eval table, with Listing 21.1 blocked to g128, so the reader sees the Ch21 trade-off at scale.

---

## 2. Coverage gaps (ranked), assigned to Parts IV–V and the appendices

Grep evidence (src/): no hits for MoE quantization (only "mixture-of-experts kernels" in ch25 and the glossary), speculative/draft/EAGLE, MLA (the hits are SMMLA), BitNet/ternary, AQLM, Winograd, diffusion/ViT, statistical significance/confidence interval/bootstrap, lm-eval, SageAttention, gpt-oss, Mamba/SSM, tiling/ldmatrix/lop3 (one hit in ch24, about VTCM). FP4 training appears in one sentence.

**G1 [blocker] — MoE and expert-weight quantization → new section in Ch20 or Ch21, with hooks in Ch17, Ch23 and Ch25.** Why: most 2026 frontier open models are MoE. Expert weights are over 90% of parameters, and the quantization trade-offs differ.
- MoE anatomy and per-expert arithmetic intensity: tokens-per-expert = B·k/E, so expert GEMMs stay memory-bound at batch sizes where dense layers are compute-bound. Weight-only formats therefore pay off longer.
- Calibration starvation: rarely routed experts see few calibration tokens, which gives a singular H in GPTQ and noisy AWQ statistics. Fixes: force routing to all experts during calibration, more samples, per-expert damping.
- Router and gate kept in high precision. Shared experts vs routed experts. Mixed precision by expert activation frequency.
- Kernels: grouped GEMM with per-expert scales, and MXFP4 experts in gpt-oss as a shipped example.
- Worked example: 8 experts, top-2, 512 calibration tokens. Show the per-expert token counts, the condition number of each expert's H, and GPTQ output error vs RTN for a starved expert. Code: `code/ch21/moe_calib.py`.

**G2 [blocker] — LLM evaluation methodology → Ch23 §Metrics.** Why: without significance testing, readers will "detect" differences that are noise. Experts will judge the book's claims by this.
- Binomial SE and CI per benchmark size, with a table for MMLU, GSM8K, HumanEval and ARC.
- Paired comparisons: per-item flips, McNemar test, bootstrap CI on PPL and KL.
- Harness hygiene: template, few-shot, max length, greedy vs sampled with seeds, harness version.
- Long-generation and reasoning evals: accuracy vs CoT length; free-running divergence.
- Worked example: simulate two models with a true 1-pp difference on GSM8K and show how often n = 1319 detects it. Code: `code/ch23/eval_significance.py`.

**G3 [major] — Quantized GPU kernel design → Ch20 (for-experts subsection).** Why: the book claims fused dequant is essential but never opens the kernel. Outline as in the Ch20 finding: tile hierarchy, permuted packing to fragments, lop3 conversion, scale application, pipelining, split-K for decode, Hopper wgmma differences, and W4A8 (QServe). Example: bit-level trace of one 32-bit word through the lop3 trick, and a Triton or CUDA-like pseudocode inner loop. Code: `code/ch20/lop3_dequant.py` (NumPy bit-exact emulation).

**G4 [major] — FP4/MX training and block-format accuracy → Ch19, plus a paragraph in Ch18.**
- The NVFP4 training recipe element by element (2-D weight blocks, RHT on Wgrad, SR on gradients, BF16 tail layers), and MXFP4 alternatives (Quartet).
- MXFP8 as the Blackwell successor to DeepSeek-style block FP8.
- PTQ accuracy of NVFP4 vs MXFP4, and block-wise rotations (G4 links to the Ch18 finding).
- Worked example: the bias of round-to-nearest vs stochastic rounding when accumulating 10,000 small gradient updates into E2M1 with block scales. Code: `code/ch19/fp4_sr.py`.

**G5 [major] — Sub-3-bit weights: vector/codebook and ternary → Ch21 §"Below 3 Bits" (native ternary training can cross-reference Ch14).**
- Why VQ beats scalar at 2 bits: the space-filling gain of E8 over a cubic lattice, in dB.
- AQLM (additive codebooks; decode cost of M LUT lookups per group), QuIP# / QTIP (trellis, procedural codebooks), PV-Tuning.
- BitNet b1.58 (ternary weights {−1, 0, 1} with absmean scaling, trained from scratch; INT8 activations) and ParetoQ. When post-training ternarization fails.
- Kernel reality: LUT-based GEMV (T-MAC/bitnet.cpp) on CPU.
- Worked example: 2-D VQ with a 16-entry codebook vs 2-bit scalar on Gaussian pairs at the same 2 bits per weight, showing SQNR for both. Code: `code/ch21/vq_vs_scalar.py`.

**G6 [major] — MLA and non-standard attention caches → Ch22.** Cover the latent cache size formula, FP8 latent storage, RoPE decoupling, and the hybrid sliding/global and linear-attention/SSM layers (Gemma 3, Mamba hybrids) whose state does not grow. Example: cache bytes per token for DeepSeek-V3-style MLA vs the running example in BF16 and FP8.

**G7 [major] — Speculative decoding and quantization → Ch23 (strategy), plus a short note in Ch25.**
- A quantized draft (or self-speculation with a low-bit copy of the target) makes the draft bandwidth cheap.
- Acceptance rate as a sensitive quantization metric: it measures distribution agreement directly.
- Interaction with W4A16 and the batch regime: speculation raises effective T per step, which pushes W4A16 toward its ridge point.
- Worked example: the expected speedup formula (1 − α^{k+1})/((1 − α)(1 + c·k)) evaluated with FP16 vs INT4 draft costs and measured α.

**G8 [major] — Embedding and LM-head handling → Ch20** (outline in the Ch20 finding). Example: logit KL and top-1 agreement from quantizing only the LM head at INT8 per-channel, INT4 g128 and INT4 per-channel, on a small open model or a synthetic head with a realistic logit-margin distribution.

**G9 [minor] — Low-precision attention beyond FA3 → Ch22 (or Ch19).** Cover SageAttention 1/2 (INT8 QKᵀ with K smoothing, FP8 PV, per-thread scales) and FA3's incoherent processing. Example: on the App B synthetic head, INT8 QKᵀ with and without K mean-subtraction, reporting logit RMS error.

**G10 [major] — Vision transformers and diffusion → Ch23 §"Choosing by Workload" (new subsections), or a short new chapter in Part IV.** Why: the book's CNN and LLM coverage leaves out the third large deployed family, and "complete manuscript" reviewers will ask for it.
- ViT: post-softmax and post-GELU distributions, and LayerNorm outliers (PTQ4ViT twin-uniform, RepQ-ViT reparameterized LayerNorm).
- Diffusion: timestep-dependent activation ranges (Q-Diffusion and time-step-aware calibration), and SVDQuant (a low-rank branch absorbs outliers for W4A4) as shipped in production.
- What transfers from Ch18–19 and what does not.
- Worked example: activation range vs diffusion timestep for one layer of a small UNet or DiT, using synthetic or random weights.

**G11 [minor] — Quantization with 2:4 sparsity → Ch20 or Ch23.** Cover SparseGPT (the same OBS machinery as GPTQ, which links cleanly to Ch21), Sparse-Marlin (2:4 + INT4), and real speedups vs peak. Example: storage bits per weight for 2:4 + INT4 g128 including metadata.

**G12 [minor] — Compiler stacks → Appendix A.** Cover TVM/MLC (`q4f16_1` lowering), IREE (linalg + quant), XLA/StableHLO uniform-quantized types (TPU), Triton-language kernels, and Inductor's quantized lowering. Ch08 covers the MLIR `quant` dialect, so link there.

**G13 [minor] — Numerical determinism across batches and devices → Ch25 §"Reproducibility and CI" (and Ch23).** Cover batch-dependent reductions (split-K, atomics, varying tile choice by M), batch-invariant kernels, FP8 accumulation-order effects, and the consequences for A/B accuracy testing. Example: show that the same prompt at batch 1 vs batch 64 gives different logits in a toy split-K reduction. Code: `code/ch25/batch_invariance.py`.

**G14 [minor] — QLoRA workflow beyond NF4 → Ch20 (or Ch14 if owned by the other expert).** Cover the train-on-NF4-then-serve-in-INT4 mismatch, QA-LoRA and LoftQ, and merging adapters into quantized weights.

---

## 3. Currency and accuracy issues (as of December 2026)

- [minor] ch17:136 — the "6.7B threshold" is presented as general. Soften it (see the Ch17 finding).
- [major] ch21:223 — "AWQ is the default first choice … generalizes … more robustly" is not supported by recent large-scale comparisons. Qualify it.
- [major] ch23:208, ch25:494 — the TRT-LLM INT8 KV and SmoothQuant removal claims, and "vLLM offers no INT8 KV", are perishable negatives. Re-verify them and date-stamp.
- [major] ch24 and ch25 throughout — version-specific facts (QAIRT 2.52, TensorRT 11.5, TRT-LLM 1.2/1.3, Rubin cc 10.7, Polygraphy 0.53, ModelOpt 0.49) were unverifiable for me and were not exercised by code; `run_all.sh` skips all vendor calls. Do a dated verification pass and pin versions in listing captions.
- [minor] ch19:216 — NVFP4 block scales are UE4M3 (unsigned). Say so.
- [minor] ch19:250–257 — TPU and Trainium are missing from the FP8 hardware table.
- [minor] ch25:77 — the 2:4 "doubles" figure is a peak, not end-to-end.
- [minor] ch25:544 — the TP divisibility rule is overstated.
- [minor] App A:43 — IQ4 is not lattice-based.
- [minor] ch20, App A — gpt-oss MXFP4 weights, a 2025 shipping example of FP4 weight-only, are not mentioned.
- [minor] ch18:177 — "small perplexity increase" should carry the paper's numbers.
- Numerically, I found **no errors** in any worked example in ch17–25 or App B. I recomputed all of them; see the preamble.

---

## 4. Expert value

**Bookmark:**
- Ch17 granularity table
- Ch18 α cost table
- Ch19 FN/FNUZ table and NVFP4 excerpt
- Ch20 fused-vs-unfused timing
- Ch21 GPTQ 3-weight example and AWQ group-max table
- Ch22 KV traffic arithmetic and evaluation procedure
- Ch23 technique × pattern matrix and LLM symptom table
- Ch24 encodings file, LPBQ, input-mismatch example and VTCM tiling
- Ch25 Q/DQ lowering, TRT 11 migration table, Polygraphy stages and scale audit
- All of Appendix B

**Skip as basic** (fine for the audience): the Ch17 primer and perplexity definition, Ch20 §"The INT4 Grid", Ch22 §"The KV Cache", and the Appendix A matrices.

**Where a short "For experts" note would add the most:**
- incoherence bound (Ch18)
- FP8 transposes in training (Ch19)
- lop3 and fragment layout (Ch20)
- GPTQ as Babai's nearest-plane algorithm (Ch21)
- MLA (Ch22)
- statistical significance (Ch23)
- HMX rates (Ch24)
- batch invariance (Ch25)

---

## 5. Verdict

Parts IV–V are accurate, well-sequenced and unusually concrete. Every worked number I checked is right, all companion code runs, and Ch23–25 plus App B are a real differentiator: no other book maps techniques to failure patterns and then to two vendor toolchains at this level. As a teaching text for engineers new to the field, it is close to publishable. For experts it is useful but not yet "deep" in the places they care most about:
- the inside of a mixed-input kernel;
- rigorous LLM evaluation;
- MoE models;
- sub-3-bit and codebook methods;
- FP4 training;
- MLA caches;
- ViT and diffusion.

The vendor chapters' value depends on API precision that has not been validated against real SDKs and will date quickly. With G1–G5 and G8 added, the version pass done, and Appendix B extended to activations, I would recommend the book to my team, experts included.

**Finding counts (tags in this file): blocker 4 (3 distinct: ch20 kernel internals, ch23 evaluation statistics = G2, G1 MoE), major 32 (several gap entries restate a chapter finding), minor 51 (including about 10 one-line "Good" notes).**
