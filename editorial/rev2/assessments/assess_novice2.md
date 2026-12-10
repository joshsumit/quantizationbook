# Fresher-reader assessment, Chapters 7–11 (tag: novice2)

Persona: software engineer, 3–5 years, Python/C++, knows matmul and roughly what a layer does; no prior quantization, numerics or GPU architecture. Prior knowledge = Summaries of Ch1–6 + Appendix C.

All arithmetic in the five chapters was re-checked by hand or with the companion code. I found no numerical errors. Every companion file runs and reproduces the prose numbers (`.py` with python3; `.c` with `gcc -O1 ... -lm`; `dot16_vnni.c` skipped the AVX-512 path on this machine and verified the AVX-VNNI path). Part II is the strongest stretch I have read: one running example carries through all five chapters, and every number in it can be traced.

---

## Chapter 7 — Integer Arithmetic and Accumulators

**Self-test** (promises from the opening):
1. *Define MAC/GEMM/GEMV and count MACs.* Done: Linear1 = 256·512 = 131,072 MACs/row; T·N·K for a GEMM. OK.
2. *Work out the accumulator width.* For K = 4096, UINT8×INT8: A_max = 4096·32,640 = 133,693,440 < 2^27, so 1 + 27 = 28 bits. INT32 is fine. OK from text alone.
3. *Derive what zero-points do to a dot product.* Reproduced the four-term expansion and the K = 3 example (-25 → -36). OK.
4. *Fold every input-independent correction into an INT32 bias.* Reproduced b' = 1477 − 79·67 = −3816 and A = 12,106. OK.
5. *Know which real value the INT32 represents.* S_acc = S_x·S_w,n, Z = 0, so 12,106 × 0.000237 = 2.869. OK.

The text was sufficient for all five.

**Findings**
- [minor] ch07 "Folding Zero-Point Corrections into the Bias", steps 1–3 — the step results are given without the division, so I had to work out 1.20/0.0290196 = 41.35 → 41, +79 = 120 myself. Fix: show the arithmetic for one element in each of steps 1–3 (e.g. "1.20/0.0290196 = 41.35 → 41; 41 + 79 = 120"; "0.35/0.000237 = 1476.8 → 1477").
- [minor] ch07:64 — "kernels that add pairs of products in 16-bit registers": at this point I don't know why a kernel would add pairs in 16-bit registers. Fix: add a clause, e.g. "(some x86 instructions do this to double throughput; Chapter 11)".
- [minor] ch07 "What the Correction Terms Cost" — the chapter never says when Z_w ≠ 0 actually occurs in practice. Without that, Term 3 feels hypothetical. Fix: add one sentence, e.g. "asymmetric weights appear in some 4-bit group-wise schemes (Chapter 20) and some NPU toolchains".
- [minor] ch07:136 "Every quantized linear and convolution kernel" — convolution is never shown to be a GEMM. Fix: add one sentence saying a convolution is lowered to a GEMM with K = C_in·kH·kW (im2col), so everything here applies to it.
- [minor] ch07:222 "comes entirely from rounding the inputs and weights" — the bias rounding and the rounding of S_acc to 0.000237 also contribute, although the amounts are tiny. Fix: write "almost entirely".
- Good: the saturation-vs-clipping disambiguation (l.74) and the "integer accumulation adds no error" paragraph are exactly what a newcomer needs.

**Code:** all three listings run and print the prose numbers. `int_gemm_zero_points.py` also prints the Z_w ≠ 0 check and the K = 3 example, which is useful. The prose could add one line saying that the full file covers Z_w ≠ 0.

**Rating: 9/10.**

---

## Chapter 8 — Quantized Computation Graphs

**Self-test:**
1. *Read a quantized graph.* I could read Figure 8.1 and Listing 8.2: DQ(x), DQ(w, axis 0), DQ(b at S_x·S_w) → Gemm → Relu → Q. OK.
2. *Predict where conversions happen.* For the running block: B0, B1 (with the ReLU folded in), B2, B3. Adding a Reshape → MaxPool between them adds none. OK.
3. *Check each tensor's parameters against its producers and consumers.* I could check the concat conflict (0.0891 vs 0.0471) and the bias scale (S_x·S_w). The text never lists the checks a reader should actually run, so I had to assemble them myself. Partial.

**Findings**
- [major] ch08:5, 160–180 ("Lowering and the Numerical Contract") — this is a jargon dump for this persona. "Compiler IR", "MLIR", "dialect", "flatbuffer" and "TOSA, a lower dialect" are all used without definition. This is where I nearly stopped reading. Fix: define IR in one sentence (an intermediate program representation that a compiler rewrites step by step) and dialect (MLIR's name for a named set of operations and types). Point to Appendix A for the toolchains. Explain the type syntax field by field: `u8:f32, 0.0291:79` = storage:expressed, scale:zero-point; Z omitted means 0; `:0` after the expressed type = quantized axis.
- [minor] ch08 Figure 8.2, `quant.scast ... to tensor<?x256xi8>` — the source type is u8, yet the cast goes to `i8`. A novice reads this as a signedness bug. Fix: add a caption note saying that MLIR integers are signless, so `i8` is just 8 raw bits.
- [minor] ch08:117 table row "MaxPool, Max, Min" — two-input Max and Min preserve the domain only when both inputs share it, as with Concat. Fix: move Max/Min to a "same as input only when inputs share one domain" row, or say MaxPool and single-input reductions only.
- [minor] ch08:184 — "depthwise convolution" is undefined. Fix: add "(one filter per channel)".
- [minor] ch08 "Quantization Boundaries"/self-test 3 — add a short checklist (or extend Listing 8.3) for the consistency checks: bias scale = S_x·S_w,n; per-axis axis = output-channel dimension after any layout change; Concat/Add inputs share a domain; ReLU output Z = q_min where fusion is wanted. The chapter promises this skill but never states the checks.
- [minor] ch08:25 — "PyTorch's export-based quantization flow" names a thing without explaining it. Fix: cut it, or add a one-clause gloss with a pointer to Appendix A.
- [minor/filler] ch08:188 — "The running block from Chapter 7 now has every element it needs… It is the one place in the book that walks through this block's domains; later chapters refer back to it." This is announcement and meta-commentary. Cut both sentences and start with "This section traces the block end to end and counts its boundaries."
- Good: the domain/boundary definitions (l.9–17), the "ReLU is a clamp" argument and the three walkthrough details (l.210) are clear and memorable.

**Code:** all three run. `build_qdq_block.py` builds the graph, runs it in ONNX Runtime and matches the Listing 7.3 integer path with 100% identical codes. That is the best "proof" listing in the Part, and the prose should say it does this.

**Rating: 7/10.** I could explain domains and QDQ vs QOperator to a colleague. I could not explain the MLIR part.

---

## Chapter 9 — Requantization

**Self-test:**
1. *Compute a kernel's multiplier and shift by hand.* For a new value, m = 0.3: frexp gives 0.6 × 2^-1, so M = round(0.6·2^31) = 1,288,490,189 and e = −1, a total right shift of 32. For B1 I reproduced M = 1,462,313,444, e = −8. Applying it, SRDHM(47,382, M) = 32,264.43 → 32,264, and the rounding shift by 8 gives 126.03 → 126. OK.
2. *Predict where two runtimes produce different outputs.* At ties and near-ties: half-even vs half-away vs ties toward +∞, plus double rounding. Expect at most one code of difference at isolated positions. OK. I could not construct a double-rounding example from the prose alone; the code supplied one.
3. *Requantize per channel and fuse ReLU/ReLU6.* ReLU6 bounds [0, 67]. OK.
4. *Integer add with different scales.* Reproduced the steps (q = 71). I could not say *why* the common scale is 2·max(S1, S2). Partial.
5. *Explain the compounding across depth.* Reproduced 0.036 + 0.0135 + 0.0125 + 0.004 = 0.066. OK.

**Findings**
- [major] ch09 "SRDHM and the Rounding Right Shift" (l.87–91) — the chapter never says why the rescale is split into a 31-bit high multiply plus a separate shift, rather than one 64-bit multiply followed by a shift of 39. I asked this immediately. Fix: add 2–3 sentences. The high multiply keeps every intermediate in 32-bit SIMD lanes and maps to one NEON instruction (`SQRDMULH`). The 64-bit single-rounding variant (l.126) is the alternative and costs wider lanes. Also say that M is always positive here, so the saturation case A = M = −2^31 never arises from Listing 9.1.
- [minor] ch09:128 — double rounding is described only in words. Fix: add the numeric case that `fixed_point_requant.c` prints (exact 1.3, double rounding gives 2, single gives 1), with the intermediate value shown.
- [minor] ch09:174 — "The compiler picks a common scale of 2·max(S1, S2)" gives no reason. Fix: add one sentence. Each factor ≤ 0.5 keeps every multiplier below 1 (right shifts only), and the sum of two rescaled 29-bit values still fits in 30 bits, leaving headroom in INT32.
- [minor] ch09:61 — for m ≥ 1, the left shift of A can itself overflow INT32. Fix: state the bound that makes it safe (|A| < 2^(31−e)), or say that compilers check it.
- [minor] ch09:61 vs Listing 9.1 — the prose names two edge cases, but the code handles three: m = 0, renormalisation, and flush-to-zero when shift < −31. Fix: mention flush-to-zero in the prose.
- [major] ch09:230 — "Qualcomm's QNN toolchain, which names the combination A16W8 (W8A16 in AIMET and AI Hub)" names three products and two naming conventions the reader has never met. Fix: keep "Qualcomm NPU toolchains (Chapter 24) use asymmetric UINT16" and move the naming detail to Chapter 24.
- [minor] ch09:226 — "The observer at the add (Chapter 12)": "observer" is undefined here and is used again in Ch10:170. Fix: gloss it on first use, e.g. "the component that records a tensor's value range during calibration".
- [minor/filler] ch09:236 — "This section quantifies the propagation." This is an announcement. Cut it.
- Good: the three-outcome worked example for B1 (in range, collision, clip) and the concat-unification arithmetic are excellent.

**Code:** all four listings run and reproduce the prose. `add_int8.c` additionally reports that all 65,536 input pairs land within one code, off by one at 0.59%. That figure belongs in the prose next to l.183.

**Rating: 8/10.**

---

## Chapter 10 — Operator Fusion and Graph Rewrites

**Self-test:**
1. *Predict which boundaries a compiler will remove.* For Conv → BN → ReLU → Add(skip): BN is folded offline, ReLU becomes the epilogue clamp, and the Add joins the epilogue if the backend has that recipe. That leaves one boundary. OK.
2. *Verify that it did.* Save the optimized graph and count Q/DQ/requantize nodes. OK, but the text names no concrete command (e.g. the ONNX Runtime `optimized_model_filepath` session option). Partial.
3. *Explain the numerical difference between fused and unfused.* One rounding vs two. RMS 0.0180 vs sqrt((0.0625² + (0.8·0.0891)²)/12) = 0.0274. OK.
4. *BN fold by hand.* s = 2.39995, b' = −0.97998. The codes stay [127, −73, 35]. OK.

**Findings**
- [major] ch10:107 and table row "Q → DQ with equal parameters | cancelled" — this identity is the wrong way round. A Q followed by a DQ is the rounding step itself, and removing it changes the numerics. The identity that holds on codes is **DQ → Q** with equal parameters: q → S(q−Z) → round(·)+Z = q. The phrase "around a scale-preserving operator" adds further ambiguity. Fix: rewrite as "A DequantizeLinear → (scale-preserving op) → QuantizeLinear with identical parameters reduces to the op applied to codes, and a DQ → Q pair with different parameters becomes one requantization". Change the table row to "DQ → Q with equal parameters".
- [major] ch10:68 — "The accumulator scale is 0.000237 in both cases; folding changes the weight scale and bias, which the comparison accounts for by working with real values." This sentence contradicts itself: folding scales the weights by 0.8, so the accumulator scale changes. I could not follow it. Fix: use the previous section's result. With per-channel symmetric weights, the folded codes are identical, S_w (and S_acc) is multiplied by 0.8, and the bias absorbs −1.5. So the same integer A appears in both paths, and only the real value it is mapped to differs. Also state that the intermediate is INT8 with Z = 0, which differs from the running example's UINT8 h.
- [minor] ch10:105 — "CUTLASS composes epilogue functors and visitors, oneDNN attaches post-ops…" is a run of library names the reader has not met. Fix: keep one example, or point to Appendix A.
- [minor] ch10:145 — "verify that it did" is a chapter promise, but the text gives no concrete command. Fix: add one ONNX Runtime snippet (`SessionOptions.optimized_model_filepath`) plus a 3-line node-type count, or extend `fuse_qdq_gemm.py` to print before/after counts.
- [minor] ch10:160 — "bottleneck blocks" is undefined. Fix: add "(1×1 → 3×3 → 1×1 convolution blocks)" or drop the term.
- [minor] ch10 "Fusion Recipes", GELU/SiLU row — the terms are used before Chapter 17. Acceptable with the forward reference.
- Good: the memory-traffic arithmetic (l.164) and "Fuse Before You Calibrate" are concrete and convincing.

**Code:** all four run. `bn_fold_sweep.py` reproduces 28.7% / 0.0181 / 0.0274. Note: it models the folded path as BN applied in float to the unfolded accumulator. That is fine, but it is another reason to fix the l.68 sentence.

**Rating: 8/10** (it would be 9 with the two majors fixed).

---

## Chapter 11 — Hardware Execution Constraints

**Self-test:**
1. *Read a target's specification.* No sample specification or support table is shown, so I had nothing to practise on. Insufficient.
2. *Predict which parts of a quantized model will run fast.* I can reason qualitatively. Conv/MatMul/ReLU/Add inside the envelope run fast. LayerNorm/GELU/softmax may fall back at about 9× the traffic (14.45 MB vs 1.61 MB for a [1, 256, 56, 56] tensor). Alternating INT8/FP16 layers cost two boundaries per FP16 layer. OK.
3. *Recognise the signatures of slow parts.* The symptom table answers this. OK.
4. *Instruction-level reasoning.* For SDOT with UINT8 activations: add −128 to each activation to make it INT8 and fold +128·Σq_w into the bias. For vpmaddubsw: two products of 255·127 give 64,770 > 32,767, so use 7-bit activations. OK.

**Findings**
- [major] ch11 whole chapter / promise "read a target's specification" — there is no worked example of applying an envelope. Fix: add a short worked example. Give a hypothetical target support table (e.g. INT8 Conv/MatMul/Add/ReLU, per-channel weights, per-tensor asymmetric activations, no LayerNorm/GELU, channels multiple of 16). Apply it to a small transformer MLP block, or to the running block plus a LayerNorm and a GELU. Show the resulting partitions, the fallback boundaries and the traffic estimate. A runnable `partition_cost.py` would complete it.
- [major] ch11:86 (NVIDIA paragraph) — "compute capability 6.1", "warp level", "matrix fragments", "warpgroup instructions (`wgmma`)" and six architecture names appear in one paragraph with no definitions. My persona has never studied GPU architecture, and this is the second place I would have stopped reading. Fix: define warp (32 threads that execute one instruction together) and fragment (the slice of a tile held in each thread's registers) in one sentence each, and move the per-generation history (Turing/Ampere/Ada/Hopper/Blackwell INT4/FP8 support) into a small table.
- [minor] ch11:82 (Arm paragraph) and ch11:50 (Cascade Lake, AVX-VNNI-INT8, `vpdpbssd`, AMX `TDPBUSD`) — these are dense lists of extensions. Fix: keep the instruction semantics in the prose and move the version and availability details into the table at l.13 as an "available from" column.
- [minor] ch11:178 symptom table, "small systematic errors for large activations" — `x86_int8_lanes.py` shows that 67.8% of random K = 64 dot products with full-range 8-bit activations come out wrong. "Small" is misleading without that figure. Fix: quote the frequency and a typical magnitude in the prose and soften "small".
- [minor] ch11:165 — NCHW is never spelled out (N, C, H, W = batch, channels, height, width). "NC/4HW4" and "nChw16c" are left as notation puzzles. Fix: spell out NCHW/NHWC once and give a one-line reading of nChw16c ("channels split into blocks of 16, with each block innermost").
- [minor] ch11:149 — "TFLite delegate support lists": "delegate" is undefined. Fix: add "(a backend that TFLite hands supported subgraphs to)".
- [minor] ch11:18 table row I8MM "SMMLA, USDOT … 32 MACs" — USDOT performs 16 MACs, like SDOT. Fix: split the row or annotate it.
- [minor/filler] ch11:184 — "The checklist below covers the properties that this chapter showed to matter." Cut it. The sentence before already introduces the checklist.
- Good: the fallback-cost arithmetic and the "integer overflow never produces NaN" paragraph are precise and practical.

**Code:** all four run. `pack_weights_vnni.py` verifies packed dot products, the zero-point fold and the signed-input compensation, which is good. Missing: anything runnable for the envelope, fallback or partition material, which makes up half the chapter (see the major above).

**Rating: 6/10.** I could explain the instructions and the fallback cost. I could not walk a colleague through evaluating a real target.

---

## Cross-chapter

- **Assumed concepts.** Toolchains (ONNX Runtime, TFLite, MLIR/TOSA, QNN/AIMET/AI Hub, CUTLASS, oneDNN, XNNPACK, TensorRT) arrive from Ch8 onward with no orientation. Fix: at the first toolchain mention in Ch8, add a sentence pointing to Appendix A, and give each toolchain a one-clause gloss on first use. The terms "observer" (Ch9/10) and "calibration" are used before Ch12. Calibration gets a gloss in Ch7:11; observer gets none.
- **Sequencing.** The order works well: arithmetic → graph → requant → fusion → hardware. The forward references are short and appropriate. The running example (S_x = 0.0290196, Z_x = 79, S_acc = 0.000237, S_h = 0.0891, A = 12,106 → 32, 47,382 → 126) is consistent across all five chapters and the code. This is the best feature of the Part.
- **Where I would have given up:** (1) Ch8 "Lowering and the Numerical Contract" (MLIR types); (2) Ch11 NVIDIA paragraph. Both are jargon walls placed in the middle of chapters that are otherwise well paced.
- **Filler** is rare: about 4 sentences across five chapters, all announcements (listed above).
- **Experts:** the depth is good (double rounding, the TOSA rounding_mode attribute, signed-input compensation, INT64 accumulation for 16×8).

## Counts
Blocker 0 · Major 7 · Minor 27
