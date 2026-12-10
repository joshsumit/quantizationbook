# Expert review: Parts I–III (Chapters 1–16) and Appendix C — expert1

Scope: src/ch01_* to src/ch16_*, src/appendix_c_notation_and_conventions.md. I read every chapter in full. Coverage gaps were checked by grepping all of src/. I re-ran these numeric claims and they hold: the Ch 6 clipping table (scipy), the Ch 12 Laplace observer table, the Ch 13 AdaRound and CLE examples, the Ch 14 QAT toy table and STE step, the Ch 7 worked fold, the Ch 9 add example and the Ch 16 FP16-subnormal and merge numbers. Scratch scripts are in /tmp/claude-1000/s/130280229267/scratchpad/assess_expert1/.

Persona verdict up front: Parts I–III are a correct, unusually careful treatment of **8-bit CNN-era integer inference**. Every number I checked is right, and Chapters 6, 9, 10, 12 and 16 are good enough to give to a team. The expert gaps sit at the edges of that core. The book has no quantized convolution (im2col, padding, depthwise, Winograd) and no integer non-linearities (LUT, softmax, LayerNorm). It has no kernel microarchitecture (register and cache blocking), and its treatment of LLM-scale and ultra-low-bit QAT is thin. Evaluation statistics (significance, flip rate) and determinism are also missing.

---

## 1. Per-chapter depth findings

### Chapter 1 — Why Quantize
- [minor] ch01:60 — The H100 is presented as "a current accelerator". In December 2026 it is two generations old. — Add one B200/GB300-class row: dense FP16 and FP8 rates, HBM3e bandwidth and the resulting ridge point. Keep the H100 as the worked example.
- [major] ch01:64–68 (Prefill and Decode) — The section says weight-only quantization helps only "as long as the kernel stays left of the ridge". It never computes where W4A16 crosses the ridge, which is the number experts care about. — Add a short calculation. At batch B, W4A16 intensity ≈ 2B FLOP / 0.5 byte = 4B FLOP/byte, so on the H100 (295 FLOP/byte) the bandwidth gain is gone by B ≈ 74. For W8A16 the crossover is B ≈ 148, and for FP16 it is B ≈ 295. Note that dequantization ALU work moves the real crossover lower (forward reference to Ch 16 Dequantization Overhead and Ch 20). One added column in Listing 1.1 (`batch`) would show it.
- [major] ch01:72–83 (Decode-Bandwidth Arithmetic) — The bound assumes a dense model. For mixture-of-experts models the bytes per step depend on batch size: batch 1 reads the shared weights plus the k active experts, and batch B reads the union of the experts it routes to. — Add a paragraph and an extension to `decode_step_lower_bound`. The expected number of distinct experts touched is E·(1 − (1 − k/E)^B). Work it for an illustrative 8-expert, top-2 model: at B = 1 the step reads about 25% of the expert bytes, and at B = 16 it reads about 99%. This explains why MoE serving quantizes expert weights first (capacity and bandwidth), and the paragraph is the natural place to forward-reference Part IV.
- Good: the KV figure (512 KiB per token, 2 GiB at 4,096 tokens), the 14 µs versus 4.2 ms contrast and the energy table are correct and well sourced.

### Chapter 2 — Number Representation
- [minor] ch02:5 and 215–219 — The chapter calls itself "the book's reference for number formats" but stops at FP8. — Add a compact table of the sub-byte and scale formats that later chapters use: E2M1 (FP4, value set ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}), E2M3 and E3M2 (FP6), E8M0 (scale-only, no sign, no zero) and the E4M3FN versus E4M3FNUZ split (NaN encoding, no inf, bias 7 versus 8). Each needs one line and a pointer to Ch 19.
- [minor] ch02:57 — Flush-to-zero is mentioned only in passing. — Add a sentence on FTZ/DAZ behaviour in GPU conversion instructions. FP8 and FP16 casts on some paths flush subnormals, so the smallest FP8 codes can silently become 0. This matters for the FP8 scale-choice discussion in Ch 19.
- Too basic for experts (fine for novices): the IEEE decode and rounding-mode tables.

### Chapter 3 — Quantization Grids
- [minor] ch03:100 — Codebook and vector quantization gets one clause ("k-means clustering"), yet AQLM, QuIP# (Ch 21) and llama.cpp I-quants (Appendix A) depend on it. — Add a 3–4 paragraph subsection, "Scalar versus vector quantization". A d-dimensional codebook of 2^(b·d) entries spends b bits per weight. VQ beats scalar quantization at the same rate through space-filling gain (at most 1.53 dB at high rate) and shape gain. State the rate-distortion bound D(R) = σ²·2^(−2R), which explains the 6.02 dB per bit seen in Ch 6. The cost is a table lookup per d weights and no integer arithmetic. Worked example: 2-D k-means with 256 entries (4 bits/weight) on Gaussian pairs, SQNR compared with scalar INT4. The code is 15 lines of NumPy.

### Chapter 4 — Affine Mapping
- [minor] ch04:159 — The text says "The quotient here is an exact tie, and round half to even resolves it to 128." In FP64, `5.1/0.04` evaluates to 127.49999999999999, which rounds to **127**, while `5.1/(10.2/255)` evaluates to 127.50000000000001. — Rewrite as "a tie in exact arithmetic; in FP64 it lands just below or just above 127.5 depending on how S is computed (the hazard of the Note above), which is why frameworks set Z = 128 directly."
- [minor] ch04:173–185 ("Why Weights Are Symmetric") — The argument is for integer kernels, but the conclusion is stated generally. At 4 bits group-wise, asymmetric weights with per-group zero-points are the common default (GPTQ/AWQ `zero_point=True`, llama.cpp Q4_1 and K-quant mins), because the dequantization happens in float and the zero-point costs one FMA per group. — Qualify the claim: "in integer (W8A8) kernels". Add one sentence that weight-only kernels make the zero-point nearly free (forward reference to Ch 20).

### Chapter 5 — Granularity
- [minor] ch05:169 — "llama.cpp blocks of 32" describes only the legacy Q4_0/Q4_1 formats. — Update to "K-quants: 256-element super-blocks with 6-bit sub-block scales over 16 or 32 elements" (Appendix A already says so).
- [minor] ch05:99 and 152–153 — The NVFP4 description and table row omit the second-level per-tensor FP32 scale. — Add "plus one FP32 per-tensor scale" (Ch 19:265 already states it).
- [minor] ch05:95 (per-group kernels, "first approach") — The integer-partial-sum approach is presented as cost-free. — Quantify it. It adds one float FMA per group per output (K/g extra operations), but its real cost is that the integer reduction must leave the tensor-core K-loop every g elements, so g must be a multiple of the MMA k-tile and the partial sums need float registers. That is why W4A8 group-wise kernels use two-level (progressive) scales. Forward-reference the W4A8 discussion in Part IV.
- [minor] expert depth note for ch05:91–93 — Add one sentence: for Gaussian weights, the absmax of a 128-element group is about 2.6–2.9σ, close to the 2.47σ INT4 MSE optimum of Ch 6. Group-wise absmax therefore lands near the optimal clip without searching, while per-channel absmax over 4,096 elements (≈3.8σ) does not. I measured 16.1 dB for per-channel INT4 absmax against 18.9 dB at the optimum.

### Chapter 6 — Quantization Error (bookmark-worthy)
- [major] ch06:149–157 — The chapter treats weight error and activation error separately ("the same conclusion holds") but never combines them, so readers cannot predict W8A8 output SQNR. — Add the composition rule for independent errors: 1/SQNR_out(linear) ≈ 1/SQNR_w + 1/SQNR_x (+ requantization term). Worked number: 38.9 dB + 38.9 dB gives 35.9 dB, and adding one requantization at 38.9 dB gives 34.1 dB. Tie it to the depth-compounding discussion in Ch 9.
- [minor] ch06:57 (noise-model limits) — The failure conditions are described qualitatively. — Add the Widrow quantizing-theorem condition: the error is uniform and uncorrelated when the input's characteristic function is negligible beyond 2π/S. Add a number: at 2 bits (S ≈ 1σ for a 1.5σ clip) the S²/12 prediction errs by more than 10%. A 5-line extension of Listing 6.1 sweeping bits 2–8 would show where the model breaks.
- [minor] ch06 (no section) — Experts expect the bridge from tensor MSE to task loss to appear here rather than only in Ch 13 and 15. — Add one paragraph: ΔL ≈ ½ Δwᵀ H Δw, so equal-MSE errors can have very different loss impact. Forward-reference AdaRound, GPTQ and HAWQ.

### Chapter 7 — Integer Arithmetic
- [major] (missing section) — There is no quantized convolution. See Coverage gap 1.
- [major] ch07:53–74 — Accumulator sizing is analysed only for 8-bit operands into INT32. — Add (a) INT4 × INT4 and INT4 × INT8 bounds with 16-bit accumulators, as used on some NPUs and DSPs, and how many terms they hold. Add (b) accumulator-aware quantization (A2Q, Colbert et al., 2023): constraining ‖q_w‖₁ per output channel to (2^(P−1) − 1)/max|q_x| guarantees no overflow in a P-bit accumulator. Add (c) a forward reference to the Hopper FP8 tensor-core accumulator, which keeps about 14 bits (Ch 19), as the floating-point analogue. Worked example: the largest K that INT16 accumulation of INT4 × INT8 supports.
- Good: the four-term expansion, the fold walkthrough and the cost accounting are exemplary.

### Chapter 8 — Quantized Computation Graphs
- [minor] ch08:1 (and ch09–13, ch15, ch17, ch18, ch20–22) — The files start with a UTF-8 BOM (EF BB BF). — Strip it; some mdBook and pandoc pipelines render it as a stray character in the heading.
- [minor] ch08:27 — "Both accept an `axis` attribute" is dated. — Add that since opset 19 Q/DQ accept FP8 types with a `saturate` attribute, and since opset 21 they accept INT4/UINT4 and a `block_size` attribute for block-wise (group-wise) quantization. Also add that later opsets add FP4 (E2M1); check the exact opset against the ONNX changelog. Group-wise QDQ graphs (Ch 20) need this.
- [major] ch08:156–184 — IR coverage is MLIR `quant`, TOSA and TFLite only. See Coverage gap 7.

### Chapter 9 — Requantization (bookmark-worthy)
- [major] (missing section) — There is nothing on requantizing through non-linear operators. The Ch 8 table says "often a lookup table or float" and stops there. See Coverage gap 2.
- [minor] ch09:113–117 (Listing 9.2) — `x * (1 << left)` can overflow INT32 when the shift is positive. — Add a comment that TFLite bounds `left` (the add kernel guarantees 29-bit inputs) or uses a saturating shift.
- [minor] ch09:37–61 — There is no treatment of hardware that restricts scales or shifts: power-of-two-only scales on some NPUs (mentioned only in Ch 14:258), limited shift ranges, and per-tensor-only multipliers. — Add a paragraph. Rounding S to a power of two changes it by up to √2 in log space. Rounding up costs up to 3 dB of SQNR; rounding down adds clipping. Give the HAWQ-V3 "dyadic" approach a sentence.
- [minor] ch09:122–130 — Bit-exactness is discussed only for integer pipelines. GPU INT8 and FP8 kernels requantize with an FP32 multiply in the epilogue (CUTLASS), so they are reproducible only up to FP32 rounding and kernel choice. — Add one sentence, and see Coverage gap 6.

### Chapter 10 — Operator Fusion (bookmark-worthy)
- [minor] ch10:13–64 — BN folding pitfalls are missing. A channel with running variance near 0 and non-trivial γ produces a huge s_n, so its folded row explodes. Under per-tensor weights this collapses every other channel; under per-channel it is harmless but can overflow FP16 scale storage. BN placed after ReLU, or BN without a preceding linear layer, cannot be folded. — Add a short "Folding pitfalls" paragraph with the dead-channel example (MobileNet is the classic case) and the remedy: zero or prune dead channels, or clamp var + eps.
- [minor] ch10:151–158 (Fusion Recipes table) — The table predates transformers. — Add rows for RMSNorm/LayerNorm → per-token quantize (the fused norm-quant kernel of Ch 15:106), SiLU·Mul (SwiGLU) → quantize, and quantize-on-store into the KV cache (Ch 22).

### Chapter 11 — Hardware Execution Constraints
- [major] (missing section) — There is no kernel microarchitecture. Listing 11.2 computes 1 row × 16 channels and reloads 64 bytes of weights per 64 MACs, so each instruction needs one weight load: a load-bound kernel that the chapter does not call load-bound. See Coverage gap 5.
- [minor] ch11:13–20 — The instruction table covers x86, Arm and NVIDIA only, although the book targets NPUs and DSPs (Ch 24). — Add one documented DSP/NPU row, e.g. Hexagon HVX `vrmpy` (4-way u8 × s8 into 32-bit lanes), citing the public HVX programmer's reference, and say whether HMX is publicly specified.
- [minor] ch11:86 — Blackwell is described only as "adds 4-bit and 6-bit floating-point formats". — Add that Blackwell-generation parts change INT8 dense throughput relative to FP8 (verify the B200 and B300 datasheet numbers), and that INT4 tensor-core paths are gone after Ada. Both facts change which W4A4 and W8A8 kernels make sense.
- [minor] ch11:177 (symptom table) — The table lists integer overflow but not the floating-point analogue that matters in 2026. — Add a row: "FP8 tensor-core accumulation precision (~14 bits on Hopper): drift on long reductions; check the promotion interval" (Ch 19).

### Chapter 12 — Calibration (bookmark-worthy)
- [minor] ch12:141 — The TensorRT history (calibrators deprecated in 10.1, removed in 11.0) must be checked against the release notes current at publication. — Verify and cite the release-notes URL; Ch 25 depends on the same fact.
- [minor] ch12:38–40 — Weight observers are presented as MinMax/absmax only. At 4 bits per-channel absmax is far from optimal: I measured 16.1 dB for Gaussian 4096-wide rows against 18.9 dB at the MSE-optimal clip. — Add one paragraph saying that MSE-searched weight ranges are standard at INT4 (PyTorch `PerChannelMinMaxObserver` versus MSE-based alternatives; GPTQ and AWQ use clipping searches). Reuse Listing 12.2.
- [major] (missing section) — Non-stationary activation distributions are not covered. See Coverage gap 9 (diffusion timesteps, ViT post-softmax and post-GELU).

### Chapter 13 — PTQ
- [major] ch13:207–230 — AdaRound is the newest PTQ method in Part III. BRECQ appears only in Further Reading, and QDrop and block reconstruction, which beat AdaRound at W4A4 and underlie OmniQuant-style LLM methods, are missing. See Coverage gap 10.
- [minor] ch13:101–105 ("When PTQ Works") — The chapter jumps from ResNet to LLMs. ViT, DETR and Whisper encoders fall between the two (LayerNorm, GELU, softmax, no BN) and are what many readers deploy on NPUs. — Add a paragraph naming the hard tensors (post-softmax, post-GELU, LayerNorm inputs with channel outliers) and what works: log2 or twin-uniform softmax grids, per-channel-to-per-tensor LayerNorm reparameterization (RepQ-ViT). Cite PTQ4ViT and RepQ-ViT.
- [minor] (missing) — There is no data-free or synthetic calibration, although the DFQ paper cited for CLE already uses BN statistics. — Add one paragraph on ZeroQ-style distilled data, which optimizes inputs to match BN running statistics, for when calibration data is unavailable or restricted.

### Chapter 14 — QAT
- [major] ch14:270 — LLM QAT is a single paragraph. See Coverage gap 3.
- [major] (missing) — Ternary and 1-bit QAT (BitNet b1.58) is absent from the whole book. See Coverage gap 3.
- [minor] ch14:165–173 — PACT and LSQ assume non-negative (ReLU) activations. GELU and SiLU outputs are signed and asymmetric. — Add LSQ+ (a learnable offset) in two sentences.
- [minor] ch14:264–266 — Practical pitfalls are missing: weight decay on latent weights pulls codes toward 0, so exclude scales and consider lower WD; the optimizer and LR for scale parameters; EMA/SWA interacting with frozen codes. — Add a short "Recipe pitfalls" list.
- Good: the STE worked step, the oscillation toy (verified) and the conversion-mismatch list are genuinely useful to experts.

### Chapter 15 — Dynamic and Mixed Precision
- [major] ch15:134–142 — The illustrative sensitivity table uses per-layer drops of 0.03–0.09 points against a 0.1-point threshold. On ImageNet-50k at about 76% top-1, the binomial standard error of one accuracy number is about 0.19 points, so every "robust" layer's drop is inside the noise, and the text never says so. See Coverage gap 4. — At minimum, add a sentence and switch the proxy recommendation (line 132) to paired metrics: KL or flip rate on the same samples.
- [minor] ch15:84–100 (Listing 15.2) and ch04:189 — These use `torch.ao.quantization.quantize_dynamic` and "PyTorch eager/FX" without the deprecation note that Ch 13:71 carries. — Add the same note, pointing to the torchao equivalents (`torchao.quantization.quantize_` with an int8 dynamic-activation config).
- [minor] ch15:110 — The cost example compares the quantization pass against the GEMM at peak. — Add that a real INT8 GEMM reaches 60–80% of peak, so the unfused overhead ratio shown is an upper bound. One clause is enough.

### Chapter 16 — Diagnosing Failures (bookmark-worthy)
- [major] ch16:82–86 (Step 1) — The "trustworthy comparison" assumes the float reference is deterministic. It is not: PyTorch enables TF32 for cuDNN convolutions by default, split-K and atomic reductions make GPU GEMMs order-dependent, and kernel selection changes with batch size, so outputs are not batch-invariant. — Add a checklist covering fixed seeds, `torch.backends.cudnn.allow_tf32 = False` for the reference, evaluation at the deployed batch size, and a float-versus-float noise floor measured first. See Coverage gap 6.
- [major] ch16 (Step 1 and Step 8) — There is no statistical-significance method. See Coverage gap 4.
- [minor] ch16:25–29 — Misaligned or padded shapes, described in the text at line 33, have no pattern name although every other mechanism does. — Either add a runtime pattern "Shape Penalty" or state explicitly that it reports as Silent Fallback.

### Appendix C — Notation
- [minor] appendix_c:22 versus ch07/ch09/ch13 — The shift symbol is inconsistent and collides with an index. Appendix C says "M, n" for the multiplier and shift. Ch 9 uses e and e_n (with total shift 31 − e) and indexes channels with n (M_n). Ch 13:96 uses n_j. Ch 7 uses n as the output-channel index. — Pick one channel index (the chapters use o in Ch 5, n in Ch 7 and 9, and j in Ch 12, 13 and 15) and one shift symbol, then update the chapters and this table.
- [minor] appendix_c:25 — s is listed only for SmoothQuant and AWQ, but Ch 10 uses s_n for the BN fold factor and Ch 13 uses s_i for the CLE factor. — Add these uses, or rename them, e.g. to κ.
- [minor] appendix_c:7–26 — Symbols used across chapters are missing: Δ (step, Ch 3, equal to S), m (real rescale factor, Ch 9), A (accumulator, Ch 7 and 9), ρ (outlier ratio, Ch 13 and 16), u and p (unit roundoff and mantissa bits, Ch 2), Q_N and Q_P (Ch 14), H (Hessian, Ch 15), P, B and I (roofline, Ch 1). — Add rows.
- [minor] appendix_c:82 — "C-like pseudocode that compiles with a standard C compiler" is not true for Listing 11.2 (AVX-512 VNNI intrinsics). — Add "with target flags (e.g. `-mavx512vnni`) for the intrinsics listings".

---

## 2. Coverage gaps, ranked (Parts I–III assignments)

Grep results across src/: Winograd 0 hits; im2col 0; BitNet or ternary 0; speculative decoding 0; diffusion or ViT 0; IREE, XLA and StableHLO 0 (TVM only via MLC-LLM in Appendix A); AQLM 0 (QuIP# is in Ch 21); significance, bootstrap or McNemar 0; LLM-QAT, EfficientQAT and Gemma QAT only at ch14:270; MoE only in Ch 25 and the glossary; QLoRA covered in Ch 20 and Appendix A.

**1. Quantized convolution: im2col/implicit GEMM, padding, depthwise, Winograd. Target: Ch 7 (new section), with a layout note in Ch 11.** Why it matters: the book repeatedly targets CNNs on NPUs, but convolution only ever appears as "a GEMM". Experts look here for the padding and Winograd pitfalls.
- Convolution as GEMM: K = C_in·kH·kW; im2col versus implicit GEMM; per-output-channel scales along axis 0.
- Padding with code Z_x: the folded bias of Ch 7 assumes every tap carries Z_x. An im2col buffer zero-filled with code 0 instead of Z_x gives wrong border outputs. Work it with the 3×3, 64-channel corner example of Ch 4:121 (320 padded taps × Z_x × Σw).
- Depthwise: K = 9, so the accumulator is tiny and arithmetic intensity is low, and these are separate kernels on most backends. Explain why per-channel scales are mandatory.
- Winograd F(2,3): the input transform BᵀdB grows the range by up to 4× (2 bits) and F(4,3) has non-integer coefficients. INT8 runtimes therefore disable Winograd or quantize in the transformed domain with extra bits. Cite Fernandez-Marques et al. (2020) and the "LoWino" line of work.
- Code: a NumPy `qconv2d_im2col` that pads with Z_x, checked against a float conv, plus a 10-line demonstration of the wrong-padding bug.

**2. Integer non-linearities: LUTs, integer softmax, GELU and LayerNorm. Target: Ch 9 (new section "Requantizing Through Non-Linear Operators"), with Ch 10 recipes.** Why it matters: every NPU deployment of transformers hits this, and "often a lookup table or float" (ch08:124) is the whole treatment today.
- Any unary elementwise op on an INT8 input is exactly a 256-entry table, with output requantization built in. Build the table for sigmoid on the running example's domain.
- INT16 inputs: TFLite's interpolated 513-entry LUT, with its error bound.
- Softmax: max-subtraction, exp by base-2 decomposition (shift plus polynomial), integer normalization (I-BERT), and the output scale fixed at 1/256 (TFLite).
- LayerNorm and RMSNorm: an integer mean and variance need 32-bit or wider sums and an integer inverse square root (I-BERT Newton iteration). Explain why many stacks keep norms in FP16 and how that creates precision boundaries (Ch 11).
- GELU: I-BERT's second-order polynomial with its error, against a LUT.
- Code: `build_lut(fn, S_in, Z_in, S_out, Z_out)` and an integer-softmax reference compared with float.

**3. QAT for LLMs and ultra-low-bit QAT (BitNet b1.58, ParetoQ, QAT plus LoRA). Target: Ch 14 (two new sections).** Why it matters: in 2026, 4-bit QAT checkpoints (Gemma 3 QAT, Llama 3.2 QAT+LoRA) and ternary models (BitNet b1.58 2B4T) are mainstream, and Ch 14 gives them one paragraph.
- Distillation objectives (logit KL, optional hidden-state MSE). Data: self-generated text (LLM-QAT) versus a pretraining mix. Token budgets, citing ParetoQ (2025) on the transition below about 3 bits.
- Block-wise then end-to-end training (EfficientQAT Block-AP followed by E2E-QP), with memory arithmetic for an 8B model.
- QAT with LoRA adapters on a fake-quantized base (QA-LoRA, LoftQ initialization) versus QLoRA (Ch 20), which is not QAT.
- BitNet b1.58: absmean ternary quantizer q = round(clip(W/mean|W|, −1, 1)), 8-bit per-token absmax activations, trained from scratch; why ternary needs training rather than PTQ; inference via LUT and bit-plane kernels (bitnet.cpp). Cross-reference Part IV.
- Code: a torchao QAT flow (`prepare` → train with distillation loss → `convert`) for an 8-bit-dynamic-activation, 4-bit-weight scheme on a small model, plus a 20-line `TernaryLinear` with STE.

**4. Evaluation methodology: significance, paired tests, flip rate. Target: Ch 15 (sensitivity) and Ch 16 (Step 1 and Step 8).** Why it matters: sub-0.5-point decisions are made throughout Part III without noise estimates, and the Ch 15 example is inside the noise.
- The binomial SE of an accuracy number; why paired comparisons on the same samples have much lower variance.
- McNemar's test and a paired bootstrap CI for Δaccuracy; how many samples are needed to resolve 0.1 points.
- Flip rate and KL as metrics that reveal changes accuracy hides (Dutta et al., 2024, "Accuracy is Not All You Need").
- Multiple-comparisons caution for per-layer sweeps (100 layers × noisy Δ).
- Code: `paired_bootstrap_ci(correct_float, correct_quant)` and `flip_rate(pred_a, pred_b)`, about 25 lines. Re-run the Ch 15 table with CIs.

**5. Quantized kernel design: register blocking, cache tiling, microkernels. Target: Ch 11 (new section after Weight Pre-Packing).** Why it matters: experts who write kernels will find Listing 11.2 naive, and the chapter never explains why INT8 kernels reach or miss peak.
- Microkernel shape MR × NR bounded by registers (AVX-512 has 32 zmm, e.g. 4 rows × 64 channels = 16 accumulators); loads per `vpdpbusd` (one broadcast per row, one weight load per 16 lanes); compute-to-load ratio.
- GotoBLAS/BLIS cache blocking (KC, MC, NC) and how pre-packing produces the panel layout.
- GPU analogue: thread-block tile, warp tile, MMA fragment; where the epilogue of Ch 10 sits; a forward reference to Marlin and mixed-input kernels (Ch 20).
- Code: a 4×64 VNNI microkernel extending Listing 11.2, with a short benchmark against the 1×16 version.

**6. Numerical determinism across devices and runs. Target: Ch 9 (bit-exactness section) and Ch 16 (Step 1).** Why it matters: the three-way comparison of Ch 16 fails silently if the float reference or the GPU kernels are non-deterministic.
- Integer pipelines are deterministic per runtime (already covered). Float epilogues and FP8/FP16 GEMMs are not: split-K, atomics and kernel autotuning by shape.
- Batch invariance: outputs change with batch size because kernel choice changes. Explain the consequence for evaluating at batch 1 versus serving at batch 64.
- Framework defaults: TF32 for cuDNN convolutions, deterministic-algorithm flags.
- Code: run the same INT8 or FP8 model at batch sizes 1 and 32 and report the max-abs and code-level differences; measure the float-versus-float noise floor.

**7. Compiler stacks and IRs beyond MLIR `quant` and TOSA. Target: Ch 8 (Lowering section).** Why it matters: compiler engineers (an explicit expert audience) will look for StableHLO, PT2E, IREE and TVM.
- PT2E's representation: `quantized_decomposed.quantize_per_tensor` and related ops in the exported graph, and how Inductor and ExecuTorch delegates pattern-match them.
- StableHLO uniform quantized types (which share MLIR's `!quant.uniform`), and the XLA and IREE consumption paths.
- IREE lowering of a quantized matmul to `linalg` integer ops with zero-point arguments (one IR snippet).
- TVM/Relax QNN in one paragraph, linked to MLC-LLM in Appendix A.
- A comparison table: IR → where scales live → how requantization is expressed (rescale op, attribute, or epilogue).

**8. Narrow and accumulator-aware arithmetic. Target: Ch 7.** See the Ch 7 major finding above. Outline: product bounds for INT4 and INT8 mixes; the INT16 accumulator capacity table; the A2Q ℓ1 constraint with derivation; a forward reference to FP8 accumulator precision. Code: an extension of the Ch 7 accumulator-bits formula plus an A2Q projection of a weight row.

**9. Non-LLM transformers and diffusion models. Target: Ch 12 (calibration of non-stationary activations) and Ch 13 ("When PTQ Works").** Why it matters: ViT/DETR on NPUs and diffusion UNets/DiTs are major quantization workloads. Neither appears anywhere in the book (0 grep hits).
- Diffusion: activation ranges change with the timestep. Calibration data must sample timesteps (Q-Diffusion, PTQ4DM), and per-timestep or dynamic scales are options.
- ViT: post-softmax (power-law, use a log2 grid), post-GELU (asymmetric, twin-uniform), LayerNorm inputs with channel outliers (RepQ-ViT reparameterization).
- Worked example: SQNR of a synthetic post-softmax tensor under a uniform UINT8 grid versus a log2 grid. Reuse the Ch 3 `snap` function.

**10. Block reconstruction PTQ and data-free calibration. Target: Ch 13.**
- BRECQ: reconstruct at block granularity, Fisher-weighted output loss, which removes AdaRound's layer-independence assumption.
- QDrop: randomly drop activation quantization during reconstruction to find flatter solutions.
- Representative W4A4 ResNet and MobileNet results from the papers, to show where block reconstruction beats AdaRound.
- ZeroQ-style distilled calibration data from BN statistics.
- Code: a block-reconstruction loop reusing the AdaRound h(V) over a two-layer block (the Part II running block).

**11. Vector and codebook quantization theory. Target: Ch 3.** See the Ch 3 finding above. Part IV methods (AQLM, QuIP#) are owned by the other expert; Ch 3 should supply the theory they rely on.

**12. MoE bandwidth arithmetic. Target: Ch 1.** See the Ch 1 finding above. Expert-weight quantization itself, and the MoE GEMM/grouped-GEMM kernels, belong in Part IV (other expert).

Gaps that I checked but that belong in Parts IV–V (for the other expert, not assigned here): speculative decoding with quantized drafts (0 hits); SageAttention (0 hits; FA3 FP8 is covered); 2:4 sparsity combined with quantization (only ModelOpt mechanics in Ch 25); AQLM (0 hits); FP4/MX training (partly covered in Ch 19).

---

## 3. Currency and accuracy issues (consolidated)
- [minor] ch04:159 — The FP64 "exact tie" claim is wrong as computed: `5.1/0.04` gives 127.49999999999999, which rounds to 127.
- [minor] ch05:169 — "llama.cpp blocks of 32" is outdated; K-quants use 256-element super-blocks.
- [minor] ch05:99 and 153 — NVFP4's per-tensor FP32 second-level scale is omitted.
- [minor] ch08:27 — ONNX Q/DQ capabilities (FP8 with saturate, INT4, `block_size`, FP4) are dated.
- [minor] ch12:141 and Ch 25 — Verify the TensorRT 10.1 deprecation and 11.0 removal of the calibrators against the release notes.
- [minor] ch15:84 and ch04:189 — The `torch.ao` dynamic and eager APIs are shown without a deprecation note pointing to torchao (Ch 13 has one).
- [minor] ch01:60 — The H100 as "current"; add a Blackwell-class row.
- [minor] ch11:86 — Blackwell-generation INT8 and INT4 tensor-core changes are not stated; verify the datasheets.
- [minor] Appendix C — The shift and channel-index symbols collide (n, e, j, o).
- [minor] BOM characters at the head of ch08–13, ch15, ch17, ch18 and ch20–22.
No arithmetic errors found in any worked example I recomputed.

---

## 4. Expert value
- **Would bookmark:** Ch 6 (the clipping-versus-rounding table, verified exactly, and the dot-product error analysis with the biased-rounding collapse); Ch 9 (the Q31 derivation, the SRDHM tie semantics, the TFLite add with the 20-bit shift worked numerically, the INT16 accumulation limits); Ch 10 (the fused-versus-unfused BN sweep showing the error drop from 0.0274 to 0.0181 with the noise-model explanation, which is rare and excellent); Ch 11 (the instruction table, `vpmaddubsw` saturation, signed-input compensation); Ch 12 (the observer comparison and the "100 large values" KL-versus-MSE divergence); Ch 14 (the conversion-mismatch checklist and the oscillation toy); Ch 16 (the taxonomy, the diagnostic order and the bug signatures, e.g. the FP16-subnormal scale).
- **Would skip:** Ch 2 except the format table; Ch 3; most of Ch 4; the roofline basics in Ch 1.
- **Where a short "For experts" note would add value:** Ch 1 (W4A16 ridge crossover by batch); Ch 5 (group absmax ≈ optimal clip); Ch 6 (error composition and the quantizing theorem); Ch 7 (A2Q); Ch 9 (the power-of-two scale penalty); Ch 11 (microkernel register blocking); Ch 12 (MSE weight ranges at INT4); Ch 14 (LSQ+ and weight-decay pitfalls).

---

## 5. Overall verdict
I would recommend Parts I–III to engineers new to the field without hesitation, and to experts as a precise reference for integer-pipeline mechanics: requantization, fusion, calibration and diagnosis. Accuracy is excellent; no recomputed number was wrong beyond one FP64 tie claim. It is not yet the book an expert expects in 2026. It lacks quantized convolution and integer non-linearities (the NPU expert's daily work) and kernel microarchitecture (the kernel writer's). It has thin LLM-scale and ultra-low-bit QAT and no evaluation statistics or determinism guidance. Closing gaps 1–6 would make Parts I–III expert-grade; gaps 7–12 are polish.

Finding counts (Parts I–III and Appendix C): blocker 0, major 16, minor 39.
