# Fresher-reader assessment: Chapters 17–23 (tag novice4)

Persona: SWE, 3–5 yrs, Python/C++, knows matmul and "a transformer is attention plus MLP", nothing more; has read the Summaries of Ch1–16 and Appendix C.

All seven chapters' listings were run (`python3 code/chNN/*.py`, `gcc` for `w4a16_gemv.c`). All passed. Each one reproduces the numbers its chapter quotes. I also checked every worked table by hand or with a script: the Ch17 granularity table, the Ch18 cost table and Hadamard example, the Ch19 INT8/E4M3 table and the MXFP4/NVFP4 examples, the Ch20 group example, metadata table and fused/unfused timings, the Ch21 GPTQ and AWQ examples, the Ch22 key example and traffic numbers, and the Ch23 walkthrough tables. I found no arithmetic errors. Part IV is in good shape. Most of the problems below are places where an expert step is asserted to a novice without being shown, plus some symbol clashes.

---

## Chapter 17 — Transformer Anatomy and Quantization Challenges

**Self-test (promises: read a layer as a list of tensors; say which are easy/hard to quantize and why; define prefill/decode/perplexity/WxAy).**
1. *List the tensors of a layer.* Done from Figure 17.1: X (norm output), Q/K/V, S, P, O, o_proj out, MLP X, gate/up outputs, SwiGLU product, down_proj out, plus 7 weight matrices. Weight count 218,103,808 reproduced. **Passed.**
2. *Easy vs hard.* Weights are easy (near-Gaussian). X into q/k/v/gate/up is hard (channel-local, token-dynamic outliers). The down_proj input is hardest. P is hard on a uniform grid. GELU/SiLU outputs need an asymmetric grid. **Passed**, and the worked 4×3 table is the best teaching device in Part IV.
3. *Define prefill/decode/perplexity/WxAy.* **Mostly passed.** I could not say how p(t_i | t<i) is produced: the primer never describes the final norm, the LM head, the logits or the softmax over the vocabulary. Ch20, Ch23 and Ch25 later lean on "LM head", "logits" and "next-token distribution".
4. *Why does softmax need 1/√d_h?* Not explained. I could not answer it. This is minor, but the factor appears in three later chapters.

**Findings**
- [major] ch17:13–51 (primer) — The primer stops at the residual stream. It never shows how the model produces a next-token probability: final RMSNorm → LM head [vocab, d] → logits → softmax. Perplexity (l.107) and every later use of "logits", "LM head" (Ch20 l.236, Ch23), "top-1 agreement" and "next-token KL" depend on it. — Fix: add 3–4 sentences and one line to Figure 17.1 after the 32 layers: "final RMSNorm, then the output matrix (LM head, [128,256, 4096]) turns the last hidden vector into one score (logit) per vocabulary entry; softmax turns the logits into p(next token)." Name "LM head" there.
- [major] ch17:27, 78 — `S = QK^T/√d_h` reuses \(S\), which Appendix C reserves for the quantization scale. The clash becomes real at l.198 (the scale S) and in Ch22, where the scores are quantized. — Fix: call the scores \(A\) or \(L\) (logits). Also add the symbol to Appendix C.
- [minor] ch17:11 — "query heads", "key/value heads" and "head dimension" are used before l.73 explains them. — Fix: move the head explanation ahead of the running-example dimensions, or add "(Section Attention defines heads)".
- [minor] ch17:78–81 — Softmax is never written out, and \(1/\sqrt{d_h}\) is unmotivated. — Fix: give \(\mathrm{softmax}(z)_i = e^{z_i}/\sum_j e^{z_j}\) and one clause: "dividing by √d_h keeps the dot products of d_h-dimensional vectors near unit variance".
- [minor] ch17:61 — "channel 2533" appears from nowhere. — Fix: say "a channel j" or note that it is the index reported for Llama models by a cited paper.
- [minor] ch17:113 — "0.023 nats" is the first use of "nats". — Fix: "(natural-log units, nats)".
- [minor] ch17:117 — "The notation compresses the most important design decision into four characters." is filler. — Cut.
- [minor] ch17:136 — "OPT", "Llama-class" and "BLOOM" (Ch18) are model families the persona does not know. — Fix: add one parenthetical, "(OPT, BLOOM, Llama: public decoder-only model families)", at first use.
- [minor] ch17:183 — The prose describes what the probe "typically reports" but shows no output. The companion file actually builds a full decoder layer with planted outliers and prints a table, which is a valuable runnable mini-transformer the text never mentions. — Fix: add "Running `code/ch17/outlier_probe.py` on a scaled-down synthetic layer prints ch_ratio ≈ 24 for q/k/v, 36 for gate/up and 185 for down_proj" and state that the outliers are planted.
- [minor] ch17:219 — The LLM.int8() equation uses \(\bar{\mathcal O}\) (the complement) without defining it, makes \(S_x\) a vector while Appendix C has it as a scalar, and ends with a dangling comma. — Fix: "where \(\bar{\mathcal O}\) is the set of other channels and \(S_x\), \(S_w\) are vectors of per-token and per-output-channel scales"; end the equation with a full stop.
- [minor] ch17:238 — The claim "4,096 random logits … sink holds 77% … about a fifth disappears" cannot be reproduced: the logit distribution is not stated and no code exists. With N(0,1) logits I get 23% lost and only the sink surviving, not "a handful". — Fix: state the logit distribution and add `code/ch17/softmax_uint8.py` that prints surviving codes and lost mass.

**Listing 17.1:** clear, runs in 3 s, and helps. The demo layer deserves a sentence in the text (see above).

**Rating: 8/10.**

---

## Chapter 18 — SmoothQuant and Rotation Methods

**Self-test (promises: compute smoothing factors; predict their cost on the weight quantizer; fold them into a Llama layer; explain when rotation is better).**
1. *Compute s.* x=62, w=0.3, α=0.5 → s=√(62/0.3)=14.38, giving activation max 4.31 and weight column max 4.31. **Passed.**
2. *Predict weight cost.* Typical row with outlier-column entry 0.06: 0.06·14.38 = 0.863 > 0.49, so the ordinary weight code is 0.49/0.863·127 = 72. **Passed.** The cost table is excellent.
3. *Fold into a Llama layer.* q/k/v and gate/up are clear (γ/s). up→down is clear. For v→o I had to work out myself why scaling a value channel passes through \(PV\): P mixes tokens, not channels. The text only says "linear in V". **Partly passed.**
4. *When is rotation better?* At 4 bits, with token-dynamic outliers, or when the weights have no headroom. **Passed.**
5. *(Implied) apply QuaRot's residual-stream rotation.* **Failed.** I could not derive why writers get \(R^\top W\), why the per-head Hadamard folds "at no cost", or what happens at the LM head.

**Findings**
- [major] ch18:175–177 — This is the most jargon-dense passage in Part IV and the point where I would have given up. Within two paragraphs it introduces "commutes with any orthogonal R", writers getting \(R^\top W\) (unjustified), "Kronecker product", "order of a known Hadamard matrix", "Hadamard across the 32 heads applied online", "per-head Hadamard folded into W_v and W_o at no cost", RoPE, and "the two rotations cancel". — Fix: (a) add the one-line derivation \(yR = xW^\top R = x(R^\top W)^\top\) for writers. (b) Add one sentence for why a per-head rotation passes through \(PV\): P mixes tokens and the rotation mixes channels. (c) Mention the final norm and the LM head (\(W_{\text{head}}R\)). (d) Split l.177 into three short paragraphs, one per online rotation. (e) Replace "Kronecker product" with a concrete sentence: "apply a 28-point Hadamard across blocks of 512 and a 512-point FWHT inside each block".
- [major] (missing code) — Nothing runnable demonstrates QuaRot's computational invariance: fold γ into the readers, rotate the residual stream, check that the outputs match, and compare outlier ratios. — Fix: add `code/ch18/quarot_invariance.py` reusing the Ch17 demo layer. It should fold γ, apply \(R\) to the embedding/readers and \(R^\top\) to the writers, assert identical outputs, and print the channel outlier ratio before and after.
- [minor] ch18:117 — The v_proj→o_proj fold is justified only by "linear in V". — Fix: add "because \(P\) mixes tokens and leaves channels alone, dividing value channel c by \(s_c\) divides channel c of \(O_h\) by \(s_c\)".
- [minor] ch18:28 (Figure 18.1) — The figure uses "alpha = 0.5" before α is defined at l.50. — Fix: move Figure 18.1 after the "Choosing the Smoothing Factors" equation, or say "with the factors defined in the next section".
- [minor] ch18:144 — "the same butterfly structure as an FFT" and "prevents an adversarial input from aligning with a row of H" are unexplained to a reader who knows neither. — Fix: replace the FFT reference with "each of the log₂n passes adds and subtracts pairs of entries", and add: "if x happens to equal a row of H, Hx is a single spike, which would create an outlier; random signs make that vanishingly unlikely."
- [minor] ch18:150–159 (Listing 18.2) — The `fwht` reshaping trick (`view(..., n//(2h), 2, h)`) is opaque and no prose explains it. — Fix: add one sentence or a comment, e.g. "at stride h, pair element i with i+h and replace them by (a+b, a−b)".
- [minor] ch18:179 — "Cayley parametrization" is named without explanation. — Fix: "(a map from an unconstrained matrix A to the orthogonal matrix \((I−A)(I+A)^{-1}\), with A skew-symmetric)", or drop the name.
- [minor] ch18:120 — "for a different purpose" is vague, and the passage duplicates Ch21 l.169 (single-home rule). — Fix: keep the AWQ fold positions only in Ch21 and leave one cross-reference here.
- [minor] ch18:183 — "The two families solve the same problem with different trade-offs." is filler. — Cut.
- [minor] ch18:128 — "moving range into the weights destroys them" is vague. — Fix: give the number: "a factor-3 column growth leaves ordinary weights 2 of 7 codes".

**Listings:** both run and reproduce every table, including the α sweep. Good.

**Rating: 7/10.** SmoothQuant 9/10; rotations 5/10.

---

## Chapter 19 — FP8 Formats and Scaling

**Self-test (promises: encode/decode FP8 by hand; choose a scaling granularity for a tensor; read an FP8 checkpoint's scale metadata correctly).**
1. *Encode 0.352 to E4M3.* Binade [0.25, 0.5) → e−7 = −2 → e = 5; 0.352/0.25 = 1.408 → m = round(3.26) = 3 → 0.34375, bits 0.0101.011 = 0x2B. *Decode 0x7E* → e=15, m=6 → 448. **Passed.** The text is sufficient.
2. *Choose a granularity.* I can follow the mechanisms: per-tensor, per-row, 1×128/128×128 blocks, MX, NVFP4. There is no decision rule ("for a weight of a W8A8 inference model, use X; for activations, Y; go to blocks when Z"). The only criterion is "dynamic range exceeds the format's" (l.152), and I cannot measure that without a definition of "smallest important value". **Partly passed.**
3. *Read checkpoint scale metadata.* **Failed.** The only content is "Libraries store either s or 1/s; a checkpoint's metadata says which" (l.150). The chapter never shows a tensor name, dtype or shape.

**Findings**
- [major] ch19:5, 150 — The opening promise "read an FP8 checkpoint's scale metadata correctly" is not delivered. — Fix: add a short subsection with a real-world-shaped example of a Hugging Face FP8 checkpoint layer: `weight` (float8_e4m3fn [N,K]), `weight_scale` (FP32 scalar or [N,1]), `input_scale` (static activation scale), and `k_scale`/`v_scale`. Explain how to tell dequant-scale from reciprocal (for example multiply back a decoded weight and compare magnitudes to a BF16 reference) and how to spot FN vs FNUZ. Alternatively, drop the promise.
- [major] ch19:13 vs 147 — \(s\) is the sign bit in the E4M3 formula and the scale six paragraphs later. Appendix C uses \(S\) for scales and Ch18 uses \(s\) for smoothing factors. — Fix: use \(S\) (or \(S_{\text{fp8}}\)) for the FP8 scale, matching Appendix C, and keep the sign as \(\sigma\) or "sign".
- [major] ch19:209–212 — The MX block scale is written \(X\), the book's activation-matrix symbol. — Fix: rename it \(S_{\text{blk}}\) or \(2^{E}\).
- [minor] ch19:216 — The NVFP4 two-level scale sentence ("each block's E4M3 scale is its own amax divided by 6, expressed in units of the global scale") is hard to parse, and the worked example at l.218 silently ignores the global scale. — Fix: add a two-line numeric example with tensor amax A = 30: global = 30/(6·448) = 0.01116; block amax 7.5 → 7.5/6/0.01116 = 112 stored as E4M3 (exactly representable); reconstruct = q·112·0.01116.
- [minor] ch19:138 — "E4M3's SQNR is almost constant at about 31.6 dB" is stated but not derived. — Fix: add a one-line derivation: relative error is uniform in ±2^-4 of the binade, so SQNR ≈ 10log₁₀(3·2^{2(M+1)}) + a small binade-position term ≈ 31 dB for M = 3. This links to Ch6's model.
- [minor] ch19:170 — "CUDA cores" is undefined, and "tensor cores" is assumed throughout. — Fix: "(the GPU's general-purpose scalar/vector units, as opposed to the matrix-multiply tensor cores)".
- [minor] ch19:242 — "Adam's first and second moments" is unexplained. — Fix: "(two running averages per parameter that the Adam optimizer keeps)".
- [minor] ch19:29 — "which suits gradients" is asserted. — Fix: one clause: "gradients span many orders of magnitude within one tensor".
- [minor] ch19:47 — This is a dense vendor paragraph (MI350, Gaudi 2/3 behaviour) in the middle of the format definition. — Fix: move the Gaudi/MI350 sentences to the Hardware Support table, where they already partly appear.
- [minor] ch19:248 — "The table summarises current support." is filler. — Cut.
- [minor] ch19:77 (Figure 19.1) — The caption's "scale 1/128" comes before scales are defined (l.147). — Fix: "scaled so that 448 maps to 3.5 (scale 3.5/448 = 1/128)".

**Listings:** both run and are thorough. The exhaustive bit-exact check against torch is impressive. Good.

**Rating: 7/10.**

---

## Chapter 20 — Weight-Only and Group-Wise Quantization

**Self-test (promises: compute storage cost of any group-wise format; predict when a W4A16 kernel is memory-bound; quantize and pack a weight matrix).**
1. *Storage cost.* g=64, asymmetric, FP16 scale + INT4 zero: 4 + 20/64 = 4.3125 b/w. For a 4096×14336 matrix that is 31.7 MB, versus 117 MB in FP16. **Passed.**
2. *Memory-bound?* Ridge 295 FLOP/B; W4A16 intensity 4T → memory-bound below T ≈ 74 on H100. **Passed.**
3. *Quantize and pack.* Done from Listing 20.1, including the sign-extension. **Passed.**
4. *(Implied) explain how a Marlin-style kernel turns nibbles into FP16.* **Partly passed.** The 0x6400 trick is clear for one code. I could not connect it to Figure 20.2's interleaved layout or to the book's two's-complement storage.

**Findings**
- [major] ch20:155–159 — The Mixed-Input GEMM section is a jargon dump for this persona: "asynchronous copy", "global memory", "shared memory", "MMA instructions", "tensor-core fragment", "copy engine", "streaming multiprocessors", "16-byte vector access". None of these terms is defined in Ch1–16 or in the glossary. Figure 20.1 also relies on "registers / shared memory". — Fix: give the GPU memory hierarchy one short paragraph, once (here or in Ch11): HBM/global memory → per-SM shared memory (software-managed cache, ~100–200 KB) → registers; an SM is one of ~100 processor clusters; an MMA is one tensor-core matrix-multiply instruction on a small tile ("fragment") held in registers. Replace "copy engine" with "asynchronous copy instructions" (the copy engine is the host↔device DMA unit, so the term is likely wrong here).
- [major] ch20:120–124, 151 (Figure 20.2 and bit trick) — The interleaved row "[q7 q5 q3 q1 | q6 q4 q2 q0] one mask -> four even codes" does not match l.151's "one 32-bit logic instruction converts two codes at once into an FP16 pair". I could not work out what the mask is or which codes come out. The trick is also stated for UINT4 with zero-point 8, while the book's own convention (l.43–49, Listing 20.1) is two's-complement symmetric, and the text never says how a kernel bridges the two (XOR 0x8). — Fix: work one example: word w, `(w & 0x000F000F) | 0x64006400` → two FP16 lanes = (1024+u0, 1024+u1); subtract 0x64086408 → (u0−8, u1−8). Correct the figure caption to say which two codes one mask yields. Add "two's-complement nibbles are first XOR-ed with 0x8 to become offset-8 unsigned codes".
- [minor] ch20:69–86 — The worked example sits under "Why per-channel INT4 is too coarse" but compares the group scale with a *whole-tensor* scale, not the per-row scale that is the actual alternative. — Fix: replace (or add) a "row 0 per-channel" line with S = 0.48/7 (row 0 absmax ≥ 0.48), which shows the real per-channel→group gain.
- [minor] ch20:63 — "Per-channel INT4 therefore leaves most weights on only a few codes" has no number behind it. — Fix: "for a Gaussian row of 4096, absmax ≈ 3.7σ, so S ≈ 0.53σ and ±1σ spans codes −2…2: five codes for 68% of the weights".
- [minor] ch20:201–207 — The text does not say how the NF4 levels are derived or why there are 7 negative and 8 positive levels. — Fix: one sentence: "levels are the quantiles of N(0,1) at evenly spaced probabilities, computed separately for each sign so that 0 is exact, then divided by the largest".
- [minor] ch20:157 — "fetches tile t + 2 or later" is unexplained (pipelining depth). — Fix: "keeps 2–4 tiles in flight so the next load is already in progress".

**Listings:** all three run (the C file compiles under `-Wall` and self-checks). Good.

**Rating: 8/10** (kernel section 5/10).

---

## Chapter 21 — GPTQ, AWQ and Output-Aware Weight Rounding

**Self-test (promises: run both algorithms by hand on a small example; explain hyperparameters; choose between them).**
1. *GPTQ by hand.* By following the recipe, I reproduced column 0 of the worked example (δ = 0.0014747·H⁻¹[:,0]). **Mechanically passed.** I could not justify the OBS update formula or the "loss rises by e²/(2[H⁻¹]_jj)" claim from the text, so I could not explain to a colleague *why* the formula is optimal.
2. *AWQ by hand.* α=0.4: s = [1.741, 0.787, 0.787, 0.980]; row 0 scaled max 0.400 → S = 0.0572; channel-0 effective step 0.0329. **Passed.**
3. *Hyperparameters.* Damping (0.01·mean diag), block size B = 128, act-order/`desc_act`, `g_idx`, static groups, group size, calibration size; AWQ α grid and clip search. **Passed.**
4. *Choose.* AWQ as the default; GPTQ for 3-bit, small groups and small models; the two compose. **Passed.**

**Findings**
- [major] ch21:37–47 — The OBS update and the loss increase are stated without derivation, and l.59's claim that the downdates "are equivalent to reading rows of the upper Cholesky factor" is also asserted. These are the two steps the method rests on, and the persona cannot check either. — Fix: add a 4-line derivation: minimise \(\tfrac12\delta^\top H\delta\) subject to \(e_j^\top\delta = -e\) with a Lagrange multiplier, which gives \(\delta = -eH^{-1}e_j/[H^{-1}]_{jj}\) and \(\Delta L = e^2/(2[H^{-1}]_{jj})\). For Cholesky, add: "with \(H^{-1}=U^\top U\), row 0 of U is \(H^{-1}_{0,:}/\sqrt{H^{-1}_{00}}\), and removing it leaves \(\sum_{i\ge1}u_i^\top u_i\), the downdated inverse. So row j of U is exactly the row needed at step j." The worked example's 2×2 check (l.88) is a good hook for this.
- [minor] ch21:11 vs 37 — The chapter defines \(\Delta = \hat w - w\) (l.11), then \(e = w_j - \hat w_j\) (l.37), the opposite sign. Ch6 uses \(\varepsilon = \hat r - r\). — Fix: keep one sign convention, or flag the flip: "note e has the opposite sign to Δ; GPTQ's papers use this form".
- [minor] ch21:145 — "running sum of \(2xx^\top\)" switches to column-vector notation for a token. — Fix: "\(2x_t^\top x_t\) for each token row \(x_t\)".
- [minor] ch21:169 — The fold positions are restated from Ch18 l.115–120 (single-home rule). — Fix: keep one sentence here with a cross-reference.
- [minor] ch21:219 — "run the insufficiency checks of Chapter 12" does not match Ch12's names (variance, range-exceedance, domain-shift tests). — Fix: use Ch12's names.
- [minor] ch21:217 — "C4" and "the Pile" are named without explanation. — Fix: "(public web-text corpora)".
- [minor] ch21:229–232 — "E8 lattice", "half-quadratic splitting" and "ℓ_p, p<1" are name-drops. Acceptable in a survey list, but each could get a half-clause of meaning ("a codebook of 8-D points packed as densely as possible"; "alternates between a closed-form weight step and a closed-form zero-point step").
- [minor] editorial/code_manifest.md (ch21 row) — "Code-pass notes: x." is a stray placeholder. — Fix: replace it with the actual status.

**Listings:** both run, reproduce the worked examples exactly, and extend to g128, act-order and static groups. Very helpful.

**Rating: 7/10** (AWQ 9, GPTQ 6, held back by the missing derivation).

---

## Chapter 22 — KV-Cache Quantization

**Self-test (promises: size a cache; pick a KV format and granularity; test whether the choice holds at served context).**
1. *Size.* Running example, FP8, 8K tokens, batch 4: 2·32·8·128·1 B = 64 KiB/token × 8192 × 4 = 2 GiB. **Passed.**
2. *Pick format and granularity.* The pieces are all present: FP8 per-tensor static, INT8 per-token, KIVI per-channel keys/per-token values, pre-RoPE, sinks in FP16. The chapter never states a selection rule. I assembled one from Ch23 l.56 ("FP8 first, then INT4 per-channel K, then 2–3 bit"). **Partly passed in this chapter; passed with Ch23.**
3. *Test.* The 5-step procedure is clear and actionable. **Passed.**

**Findings**
- [minor] ch22:99–120 — There is no explicit "which format when" rule here; it lives in Ch23 l.56. — Fix: end "INT4 and INT2 KV Caches" with a three-line rule: FP8 per-tensor static by default; INT4 KIVI layout when memory still binds; 2–3-bit with pre-RoPE keys and FP16 sinks only past that. Or cross-reference Ch23 explicitly.
- [minor] ch22:91 — The RoPE explanation is clear, but the claim that "post-RoPE per-channel ranges are wider and less stable" has no number or code. — Fix: add a tiny example: pair (a, 0.1a) rotated by θ·pos spreads |value| over [−a, a] in both channels. Optionally add `code/ch22/rope_ranges.py` printing per-channel absmax before and after RoPE for a synthetic key with one outlier channel.
- [minor] ch22:164 — "passkey", "needle-in-a-haystack", "RULER" and "LongBench" are named only. — Fix: one clause: "(hide a random number or sentence at a chosen depth in long filler text and ask the model to retrieve it)".
- [minor] ch23:208 vs ch22:115, ch22 Listing 22.2, ch23:214 — Ch22 presents an INT8 per-token KV format and a listing that writes one. Ch23 l.208 says "neither TensorRT-LLM nor vLLM offers an INT8 KV cache", and the mobile walkthrough uses INT8 KV. A novice cannot tell where INT8 KV is actually available. — Fix: in Ch22, add one sentence on which runtimes implement the INT8 row (NPU stacks, older TRT-LLM if applicable) and verify the Ch23 claim.
- Good: the key-versus-value error analysis (l.56) and the "per-channel key = per-group along tokens" clarification (l.60) are exactly the explanations a novice needs.

**Listings:** both run. `kv_quant_write.py` adds a KIVI per-channel vs per-token comparison that the text could cite (logit RMS error 0.355 vs 0.743).

**Rating: 8/10.**

---

## Chapter 23 — Choosing a Quantization Strategy

**Self-test (promises: pick a starting scheme for a new model and target; predict its systems gain from first principles; name the next step when it misses budget).**
1. *Pick.* 7B model on an Ada GPU (FP8), single user, 8K context → W4A16 AWQ + FP8 KV. The same model on an Arm phone → INT4 weights + INT16 activations + INT8 KV, static. **Passed.**
2. *Predict gain.* For decode at batch 1: weights 14 GB → 3.6 GB plus KV, bound = bytes/BW, ≈3.9× on weights. Prefill: none for W4A16, 2× for FP8. **Passed.**
3. *Next step.* Diagnose → the ladder in Figure 23.1 → the symptom table. **Passed.**

**Findings**
- [major] ch23:100–115 (technique × pattern matrix) — The matrix has 168 cells and the prose (l.119) justifies about six of them. Several cells puzzled me: FP `+` for Dequantization Overhead, OAR `−` for Dequantization Overhead, WO `+` for Merge Scale Mismatch and Numerical Overflow, Rep `+` for Resolution Collapse. A novice has to take them on trust, and an expert will dispute some. — Fix: add a footnote key with one clause per non-obvious cell (e.g. "OAR −: act-order g_idx adds a gather"), or cut the matrix to the rows whose entries the text defends.
- [minor] ch23:175, 181, 129 — "teacher-forced", "free-running generation", "greedy decoding", "chat template" and "tokenizer" are used without definition. — Fix: define teacher-forced vs free-running in one sentence at l.129, where the KL ladder is introduced.
- [minor] ch23:160 — "bisection by block … needs at most 10 evaluations for 32 blocks" leaves the arithmetic unshown (log₂32 = 5). — Fix: "5 halvings, two evaluations each".
- [minor] ch23:71 — This is the third statement of the NPU "W4A16 means INT16 activations" note (after Ch17 l.128 and Appendix C). — Fix: keep it in Ch17 and Appendix C, and cross-reference it here.
- [minor] ch23:15 — The history sentences ("INT8 inference became the norm … around 2018 and 2019 …") do not feed the decision procedure. — Fix: cut, or keep only the last sentence (edge = integer, data centre = float).
- [minor] ch23:98 — "The matrix gives one view:" is filler. — Fix: "The matrix maps each technique onto the canonical patterns of Chapter 16."
- [minor] code/ch23/logit_agreement.py — The demo prints identical KL for "prose" and "code" (0.0081 vs 0.0081), so it does not illustrate the domain split the text describes at l.156. — Fix: make the two synthetic domains differ (e.g. a token distribution that excites different channels), or drop the domain line from the demo.
- Good: both walkthroughs (GPU/NPU) are fully computed and check out to the decimal. This is the most useful section of the chapter for a newcomer.

**Rating: 8/10.**

---

## Cross-chapter

**Concepts that felt assumed**
- The GPU execution model (SM, shared memory, registers, MMA/fragment, CUDA vs tensor cores, async copy) is assumed from Ch19 l.170 onward, and heavily in Ch20 l.155–159. Ch11 covers instruction sets but not this hierarchy. One paragraph in Ch11 or Ch17 would fix it.
- The LM head, logits and the next-token distribution are never introduced (Ch17 primer), yet they are central to Ch20, Ch21 and Ch23.
- The Lagrange multiplier / Schur complement / Cholesky reasoning in Ch21 is assumed.

**Symbol clashes** (Appendix C promises one meaning per symbol)
- \(S\): scale vs attention scores (Ch17).
- \(s\): sign bit vs FP8 scale (Ch19) vs smoothing/AWQ factor (Ch18/21).
- \(X\): activations vs MX block scale (Ch19).
- \(H\): Hadamard (Ch18) vs Hessian (Ch21).
- Error sign: \(\varepsilon=\hat r-r\) (Ch6) and \(\Delta=\hat w-w\) vs \(e=w-\hat w\) (Ch21).
- Fix: rename (S for scores → A; FP8 scale → S; block scale → \(S_{\text{blk}}\)) and add the remaining overloads to Appendix C.

**Sequencing**
- Ch17 uses heads before defining them.
- Ch18 Figure 18.1 uses α before its definition.
- Ch19 Figure 19.1 uses a scale before the scale section.
- RoPE is first used in Ch17 l.230 and Ch18 l.177 but explained only in Ch22 l.91. Move the two-sentence RoPE explanation into the Ch17 primer (Attention subsection).
- Single-home violations: the fold positions (Ch18 l.117–120 and Ch21 l.169) and the NPU W4A16 note (Ch17, Ch23, Appendix C).

**Where I would have given up**
1. Ch18 l.175–177 (QuaRot placement paragraph).
2. Ch20 l.155–159 (Mixed-Input GEMM kernels, GPU jargon).
3. Ch21 l.37–59 (OBS formula and the Cholesky equivalence, taken on faith).
4. Ch23 matrix (unverifiable cells).

**Strengths (one line each)**
- Every worked number in Ch17–23 checks out, and every listing runs in seconds and reproduces its chapter.
- The Ch17 granularity table, the Ch18 α cost table, the Ch21 GPTQ 3-weight example and the Ch23 two-target walkthrough are first-rate teaching material.
- There is little filler: about five sentences in seven chapters.

**Finding counts:** blocker 0, major 11, minor 46.
