# Fresher-reader assessment, novice1: Preface and Chapters 1–6

Persona: a software engineer with 3–5 years' experience. Knows Python, C++, matmul and basic probability. Has never studied quantization, numerical analysis or GPUs.
Method: I read the Preface and Chapters 1–6 in full and in order. I ran all 9 companion files in code/ch01–ch06, and all of them print "All checks passed". I recomputed every worked number in the prose by hand or in Python, and nearly all of them agree (the exceptions are listed below).

**Overall:** Part I is strong. The prose is dense but it flows. The worked numbers are correct and the code reproduces them. The main gaps are: (1) Chapter 1 leans on LLM/attention vocabulary that the reader has not been given; (2) a few derivations stop one step short (FP16 overflow threshold, E4M3 max, the clipping-MSE formula, the cosine–SQNR relation); (3) Chapter 5 has two forward-reference name-dump paragraphs; (4) some promises in chapter openings are not backed by an example (reading the qparams of a deployed model; computing KV-cache size).

Finding counts: blocker 0, major 9, minor 27.

---

## Preface

Rating: n/a (orientation only). It works. The "running examples" paragraph helps.

- [minor] 00_preface.md:21–29 (Roadmap) — the reader hits a wall of unexplained names: SQNR, AdaRound, SmoothQuant, GPTQ, AWQ, cross-layer equalization, microscaling. That is fine for a preface, but Chapter 1 repeats the roadmap twice (see Ch1 f-findings). — Keep the roadmap here and cut the repetitions in Chapter 1.
- [minor] 00_preface.md:17 — the preface says "Part I follows one activation tensor [−2.3, 5.1]", but Chapters 1 and 5 never use it and Chapter 2 does not need it. — Either say "Chapters 3, 4 and 6 follow…", or have Chapter 5 use the tensor once (for example, show that per-tensor and per-token scales coincide for a 1-row tensor). Rewording is simpler.

---

## Chapter 1 — Why Quantize

**What the opening promised:** (1) estimate the best-case speed-up of a quantized model from its size and the hardware bandwidth; (2) say which quantization scheme can deliver that speed-up; and, from the body, (3) place prefill and decode on the roofline.

**Self-test:**
1. *13B model, INT4-g128, 2 TB/s, batch 1.* The weight bytes are 13e9 × 4.125/8 = 6.70 GB, so the bound is 6.70/2000 = 3.35 ms/token (≤ 298 tok/s). FP16 needs 26 GB, or 13 ms, so the best-case speed-up is 3.9×. I could do this from the text and Listing 1.1. **Gap:** adding KV-cache traffic for this model was not possible. The text gives only the final number for the 7B model ("512 KiB per token") without the product that produces it, so I cannot redo it for a model with 40 layers and 40 heads.
2. *Which scheme?* Weight-only for memory-bound decode. Full-integer (W and A) is needed to speed up prefill. I could do this from the text.
3. *Roofline.* Decode at batch B has intensity of about B FLOP/byte (FP16), and the ridge is P/B_mem ≈ 295 on H100. I could do this from the text.

Rating: **8/10**.

**Findings:**
- [major] ch01:125 (KV-cache paragraph) — (c) "each token of context occupies 512 KiB" has no arithmetic behind it, and the terms "key-value heads", "query heads" and "grouped-query attention" (d) are undefined for a reader who has never seen attention. — Add the one-line product: 2 (K and V) × 32 layers × 32 heads × 128 dims × 2 bytes = 524,288 B = 512 KiB. Then 4,096 × 512 KiB = 2 GiB. Add one sentence saying that attention stores, for every past token, a key vector and a value vector per layer and per head. Move the GQA sentence to Chapter 22 or define it.
- [major] ch01:53 and 106 — (a) the chapter uses "token", "autoregressive", "attention keys and values" and "prompt" without definitions. The preface promises a transformer primer only in Chapter 17, yet Chapter 1's central argument (prefill vs decode) depends on these ideas. — Add a 3–4 sentence paragraph before "Prefill and Decode". It should say that an LLM maps a sequence of tokens (word pieces) to the next token, generates one token at a time by feeding each output back in, and runs every token through the same stack of linear layers.
- [minor] ch01:59–65 and 174 — (f) the chapter repeats the preface roadmap twice: "Part I … Part II … Part V" after Figure 1.1, and again at line 174 ("What the rest of the book provides…"). Line 59 ("Before the systems argument, it helps to see…") announces what comes next. — Cut line 65 and line 174, and keep Figure 1.1 with its caption.
- [minor] ch01:63 / diagrams/pipeline.svg — (e) the figure labels "rounding error" only on the weight path and "clipping error" only on the activation path, which suggests that weights don't clip and activations don't round. "ZP" is not expanded. The caption names about 10 terms the reader cannot know yet (affine parameter derivation, observers, requantization, fused nonlinearities). — Put both error labels on both paths, or caption it "both errors apply to both paths". Expand ZP. Add a sentence saying that none of the terms need to make sense yet.
- [minor] ch01:71, 102, 139 (ch02) — (a) "HBM" and "tensor cores" are used without definitions. — Add a gloss: "HBM (the stacked DRAM on data-centre GPUs)" and "tensor cores (the matrix-multiply units of NVIDIA GPUs)".
- [minor] ch01:81–98 (Figure 1.2) — (e) the decode "*" is drawn above and left of the sloped line, which places it above the attainable bound. — Put the decode marker on the slope.
- [minor] ch01:114 — the text says "illustrative sustained bandwidth of 900 GB/s, the peak bandwidth of … V100" and so conflates sustained and peak. — Say "a bandwidth of 900 GB/s (the V100's peak; sustained bandwidth is lower)".
- [minor] ch01:141 (Listing 1.1) — (c) "int4-g128" with metadata 0.125 bits is not explained until Chapter 5. — Add an inline comment: `# one FP16 scale per 128 weights = 16/128 bits (Chapter 5)`.
- [minor] ch01:116 vs 125 — the chapter mixes decimal GB (weights) and binary GiB (cache) in one comparison without saying so. — Add "(binary units)" after 2 GiB, or convert it to 2.1 GB.

Code: decode_bandwidth.py runs and reproduces the table, the 14.1 µs figure and the 512 KiB/2 GiB figures. It helps. The prose does not mention that the file also prints "FP16 + KV at 4K = 17.9 ms/token", which is the number that would make the KV paragraph concrete. Quote that number at line 125.

---

## Chapter 2 — Number Representation

**What the opening promised:** (1) decode any binary FP value by hand; (2) predict when FP16 overflows; (3) predict when BF16 loses an integer; (4) state the exact range of any integer type.

**Self-test:**
1. 0xC1480000: s=1, E=0x82=130 → e=3, m=0x480000=4,718,592, so the significand is 1+4718592/2^23 = 1.5625 and the value is −12.5. For FP16 0x3C00: E=15, bias 15, so the value is 1.0. I could do this from the text. **Gap:** encoding 0.1 by hand. The text states "0x4CCCCD" without showing 0.6×2^23 = 5,033,164.8 → 5,033,165. It also never gives the stored exponent 123 in the prose.
2. FP16 overflow: the text states the 65,520 threshold, but I could not derive it from the text. I had to work out that the next would-be value is 2^16 = 65,536, the midpoint is 65,520, and a tie goes to the even mantissa (65,536), which overflows to inf.
3. BF16: the ULP in [256, 512) is 2^(8−7) = 2, so 257 is the first integer lost. I could do this from the text.
4. Signed range: I derived −2^(b−1) … 2^(b−1)−1 from the two's-complement weights. The formula is never written.
5. Extra check: E4M3 max using the chapter's rules. The bias is 7, the all-ones exponent is reserved, so the max is E=14 and the value is 1.875×2^7 = **240**. The text says 448. **Contradiction with the rules just taught.**

Rating: **8/10**.

**Findings:**
- [major] ch02:217 — (b) "largest finite value is 1.75 × 2^8 = 448" contradicts the IEEE rules from earlier in this chapter. A reader who applies them gets 240. — Add one sentence: "E4M3 departs from IEEE 754. It has no infinities and uses the all-ones exponent for normal values, keeping only mantissa 111 for NaN, so its largest value is 1.75 × 2^(15−7) = 448. E5M2 follows the IEEE rules: E = 30 gives 1.75 × 2^15 (Chapter 19)."
- [major] ch02:135 — (b) "Any result of magnitude 65,520 or more rounds to infinity" is unexplained. — Add: "65,520 is halfway between 65,504 and 2^16 = 65,536, the next value the format would have if it had another exponent. Ties go to the even mantissa, which is 2^16, and that overflows."
- [minor] ch02:47 — (c) the 0.1 encoding skips arithmetic. — Add: "e = −4, so E = 123 = 01111011₂. The mantissa is round(0.6 × 2^23) = round(5,033,164.8) = 5,033,165 = 0x4CCCCD. Packing gives 0 01111011 1001100…1101 = 0x3DCCCCCD."
- [minor] ch02:135–137 vs 147 — sequencing: "round down", and 257 → 256 (ties to even), are used before the rounding modes section defines RNE. Line 150 uses "two's-complement" before line 188 defines it. — Add "(ties go to the even neighbour; see Rounding Modes below)" at line 137. Move the right-shift remark at line 150 into the Integer Formats section.
- [minor] ch02:107 — (b) "half an ULP, which is a relative error of at most 2^−(p+1)" skips the step that the value is at least 2^e. The text also uses 24 (= p+1) for "7.2 digits" without saying that the 24 includes the implicit bit. — Add "because every value in the window is at least 2^e" and "(24 = 23 stored bits + the implicit 1)".
- [minor] ch02:186–199 — the explicit signed-range formula is missing. — Add "a signed b-bit format covers −2^(b−1) to 2^(b−1) − 1".
- [minor] ch02:131 vs code/ch02/fp_decode.py — the table shows TF32 smallest subnormal as "—", but the code prints 1.148e-41. — Align them, and explain the dash: "TF32 never stored, so no subnormal policy applies".
- [minor] ch02:110–120 (Figure 2.2) — (e) the ASCII marks near 1.0 and near 1024 are drawn at similar density, so the figure does not show the growth in spacing. — Draw wider tick gaps near 1024, or drop the figure. The sentence before it already makes the point.
- [minor] ch02:165 — "Listing 2.2 implements each mode", but the excerpt prints only two modes. — Print all five, which the full file already does.

Code: fp_decode.py and rounding_modes.py both help. The bias table printed by rounding_modes.py (mean error per mode) is a good demonstration and should be quoted in the prose at line 163.

---

## Chapter 3 — Quantization Grids

**What the opening promised:** (1) compute the step size of any uniform grid; (2) predict how one large value degrades the resolution of the others; (3) explain why integer kernels use uniform grids.

**Self-test:**
1. UINT4 over [0, 6] gives Δ = 6/15 = 0.4. I could do this from the text.
2. Data in [−2, 2] plus one value of 20 makes Δ 10× coarser (40/255 vs 4/255). I could do this from the text.
3. On a uniform grid every value is (code − offset) × constant, so the dot product is an integer sum times one float. A non-uniform grid needs a table lookup first. I could do this from the text.

Rating: **9/10**. This is the cleanest chapter.

**Findings:**
- [minor] ch03:76 — (f) this re-explains the two senses of "saturation" already given in ch02:201, and ends with the filler "Where the context leaves any doubt, later chapters say which sense they mean." — Cut ch02's forward note or this paragraph's re-explanation, and cut the last sentence.
- [minor] ch03:138 (Listing 3.1) — 0.0 is an exact tie between −0.0667 and +0.0667, and argmin picks the first, so the code is 7. That is neither RNE nor explained. — Add a comment: `# 0.0 is a tie; argmin keeps the lower level`.
- [minor] ch03:84 — "observers" appears with only a forward reference. — Either drop "and the observers that implement it" or gloss it: "(the code that records min/max during calibration)".

Code: grids.py helps, and it reproduces the step table and the 79.26 off-grid figure.

---

## Chapter 4 — The Affine Mapping

**What the opening promised:** (1) compute S and Z for any range and format; (2) quantize and dequantize by hand; (3) read the quantization parameters of a deployed model.

**Self-test:**
1. [−1.2, 0.8] on INT8 gives S = 2/255 = 0.0078431 and Z = round(−128 + 153) = 25. I could do this from the text.
2. r = 0.5 gives 0.5/S = 63.75, which rounds to 64, so q = 89 and r̂ = 64S = 0.50196. I could do this from the text.
3. *Reading a deployed model's parameters:* **I could not do this from the text.** Line 199 says ONNX stores them on QuantizeLinear nodes and TFLite stores them in a "quantization field", but it shows no example.

Rating: **9/10**. All 20+ worked numbers check out against my own arithmetic and code/ch04/affine_quant.py.

**Findings:**
- [major] ch04:197–203 — (c) the promise "read the quantization parameters of a deployed model" has no example behind it. — Add a ≤10-line listing (and a code file) that builds a tiny ONNX QDQ graph, or loads a TFLite model, and prints each tensor's scale, zero_point and axis. Show the expected output, for example `x_scale=0.0290196 x_zero_point=79 (uint8)`. Otherwise, drop that promise from line 5.
- [minor] ch04:181 — (c) "Expanding the product … yields the integer dot product plus three terms" leaves the reader to do the expansion. — Show it in one line: Σq_w q_x − Z_x Σq_w − Z_w Σq_x + K Z_w Z_x. Then say which terms vanish when Z_w = 0. Chapter 7 still owns the kernel treatment.
- [minor] ch04:181 — (a) "folded into the bias" is unclear: the reader does not know that the bias is stored as an integer at scale S_w S_x. — Add "(Chapter 7 shows the bias is stored in the accumulator's integer units, so the constant can be subtracted there)".
- [minor] ch04:80 (Note) — (d) dense for a novice: FP64 last-bit behaviour, two different ways of computing S, and FP32. It is correct (verified), but it is a digression. — Keep the first and last sentences ("3.7/S is a tie; ties depend on the rounding mode and on the last bit of S, so implementations can disagree on a few codes") and move the rest to a footnote or to the code file's printout.
- [minor] ch04:199 — (a) "IR type" is undefined. — Add "(the compiler's intermediate representation, Chapter 8)".
- [minor] ch04:203 — (f) this re-defines static and dynamic quantization, already introduced at ch03:84. — Keep one home. Here is fine; reduce ch03:84 to a forward pointer.

Code: affine_quant.py is excellent. It prints the FP64 and FP32 tie behaviour, which makes the Note checkable.

---

## Chapter 5 — Quantization Granularity

**What the opening promised:** (1) choose a granularity for a weight or activation tensor; (2) compute its scales; (3) explain why per-channel weight scales are nearly free; (4) explain why a GEMM cannot use per-input-channel activation scales.

**Self-test:**
1. A CNN conv weight gets per-channel (axis 0) symmetric scales. LLM INT4 weight-only gets g = 128. LLM W8A8 activations get per-token dynamic scales. I could do this from the text using the table.
2. For row maxima [0.12, 0.45, 0.08, 2.1], the per-channel scales are max/127. I could do this from the text.
3. The metadata cost is 32 bits / 4096 = 0.0078 bits per weight. I could do this from the text.
4. S_x[k] sits inside Σ_k and cannot factor out. I could do this from the text.
Extra: *How does a 128×128 per-block FP8 weight scale satisfy the axis rule?* I could not answer this from the text (see finding).

Rating: **8/10**.

**Findings:**
- [major] ch05:83 — (d) this paragraph is about KV-cache keys, the "head dimension" and the "query–key product". It is a jargon-dense forward reference to Chapter 22 that the reader cannot follow (attention has never been explained). — Cut it to one sentence, or move it to Chapter 22: "Chapter 22 uses 'per-channel' for keys along a reduction axis, where the scales cannot factor out."
- [major] ch05:99 — (d) the per-block paragraph names FP8 recipes, 1×128 activation tiles, Microscaling, OCP, E8M0 and NVFP4 in five sentences. It never explains how a 128×128 weight tile, which varies along the reduction axis, is computed. — Add one sentence: "Each 128-wide slice of the reduction is computed as an integer/FP8 partial sum, scaled, and accumulated in FP32, which is the first approach of the per-group section applied with a block of 128." Keep MX and NVFP4 to one sentence that points to Chapter 19.
- [minor] ch05:49 vs 59 — sequencing: "depthwise convolutions" is used at line 49 and explained at line 59. "Projection layers of transformers" is undefined. — Move the definition up, and replace "projection layers" with "the linear layers of transformers".
- [minor] ch05:81, 87 — (a) "the accumulator of output channel o has scale S_x S_w[o]" uses "accumulator" before Chapter 7 defines it. "Rank-one rescale" is used without saying that it means the outer product from line 69. — Add "(the INT32 register that holds the integer dot product)" and "rank-one (the outer product above)".
- [minor] ch05:178 — (a) "hidden dimension" appears for the first time. — Add "(the 'in' dimension of the next linear layer)".
- [minor] ch05:180 — the SmoothQuant sentence is a single run-on sentence of 70+ words. — Split it into two sentences.
- [minor] ch05:57 vs code — the prose says 26.3× and granularity_scales.py prints 26.2 (the true value is 26.25). — Write "26×" in both places, or print with 2 decimals.
- [minor] ch05:101–126 / code/ch05/groupwise_matvec.py — the listings print relative GEMM errors (W8A8 per-token×per-channel: 1.2%; W4 g=128: 12.2%) that the prose never mentions. A reader who runs the code sees 12% and has no context for it. — Quote both numbers after Listing 5.2 and note that 4-bit ≈ 18 dB SQNR (Chapter 6). Add the per-tensor and per-channel comparison to Listing 5.1's printout so the benefit is measured and not only asserted.

Code: both files run and help. Listing 5.1's excerpt has no print statement, so the reader does not know what to look for. Add `print(rel_err)` with the expected value.

---

## Chapter 6 — Quantization Error

**What the opening promised:** (1) predict the error of a quantizer from its parameters; (2) measure it on real tensors; (3) name the source that dominates.

**Self-test:**
1. *Predict.* For N(0,1) on INT8 absmax at 4.9σ: S = 4.9/127 = 0.0386, S²/12 = 1.24e-4, SQNR = 39.1 dB, which matches the text. I could do this from the text. **Gap:** I could not compute the clipping MSE for any α (for example 2σ). The text gives only the table values, and the formula for "expected squared excess beyond ±α" is not stated.
2. *Measure on real tensors.* I could do this with Listing 6.1's functions. However, every example uses synthetic Gaussians. No real weight or activation tensor appears.
3. *Name the dominant source.* Rounding vs clipping can be compared with the table. "Grid–distribution mismatch" is hard to distinguish from the range–resolution trade-off of Ch3.
Extra: the cosine ≈ 1/√(1+10^(−SQNR/10)) relation is given without derivation. I derived it in two lines.

Rating: **8/10**.

**Findings:**
- [major] ch06:128–137 — (b)(c) the clipping-MSE column cannot be reproduced. — Give the formula for N(0,1): E[(|x|−α)²; |x|>α] = 2[(1+α²)Q(α) − αφ(α)], where Q is the upper-tail probability and φ is the density. Work one row, for example α = 2: Q = 0.02275 and φ = 0.05399, giving 2[5 × 0.02275 − 2 × 0.05399] = 0.0115, which matches the table's 1.2e−2.
- [major] ch06:143–147 — (b)(c) it is unclear how "Grid–distribution mismatch" differs from the outlier/range–resolution example of ch03:68. Line 147 promises that the SQNR "scores far below…" but gives no number. — Give a number: compute the SQNR of the 95%-in-[−0.1, 0.1] tensor on [−1, 1] vs on a grid fitted to [−0.1, 0.1] plus clipped tails. Add one sentence that names the difference from Ch3 (Ch3: one value sets the range; here: the density shape wastes levels even with no outlier). Or merge the concept into the clipping section.
- [minor] ch06:85 — (b) the cosine–SQNR relation needs its two-line derivation. — Add: "With r̂ = r + ε and ε ⟂ r, r·r̂ = ‖r‖² and ‖r̂‖² = ‖r‖² + ‖ε‖², so cos = 1/√(1 + 1/SNR)."
- [minor] ch06:55 — (b) "The variance is that of a uniform distribution of width S" gives no derivation. — Add "(∫_{−S/2}^{S/2} ε² dε / S = S²/12)".
- [minor] ch06:45 — (f) the sentence "Every calculation in the book uses this zero-point form…; the endpoint-anchored form … would place the same code at a different real value" restates ch04:125. — Cut it.
- [minor] ch06:151 — the phrasing "the activations have E[x²]" is an incomplete clause. — Write "the activations have second moment E[x²]".
- [minor] ch06:170 — (c) "cancellation" has no example. — Add one number: a K = 512 output whose true value is 0.1 (vs typical 4.5) still carries error std 0.051, so its SQNR is about 6 dB.
- [minor] ch06:59–96 — (c) "measure it on real tensors" is promised but never shown. — Add a short listing that loads one real weight matrix (for example a torchvision ResNet-18 conv layer) and prints the per-tensor vs per-channel SQNR at INT8 and INT4. That also gives Chapter 5's claim a measurement.
- [minor] ch06:193–200 (table) — (d) "accumulator", "requantization", "fixed-point multiplier" and "merges" appear as a preview. This is acceptable as a map, but "accumulator" has still not been defined in the book. — Define the accumulator once in Ch5 or Ch6 (see the Ch5 finding).

Code: error_metrics.py helps a lot. It reproduces the noise model, the full clipping table, the optimum α and the floor-bias dot-product collapse (39 → 0.2 dB). The floor-bias column (33.1/18.1/9.4/0.2 dB) is more convincing than the prose numbers. Quote it at line 168.

---

## Cross-chapter

**Concepts assumed but not given:** token, prompt, autoregressive, attention keys/values/heads, GQA (Ch1, Ch5); HBM and tensor cores (Ch1–2); depthwise conv and channels/taps (Ch4–5); the accumulator (Ch4–6, defined only in Ch7); IR (Ch4–5). The biggest one is the LLM vocabulary in Ch1. The preface defers the transformer primer to Chapter 17, but Ch1's central prefill/decode/KV argument needs a minimum version of it now.

**Sequencing problems:** RNE and two's complement are used before they are defined, within Ch2. Depthwise conv is used before it is defined within Ch5. Static and dynamic quantization and the two senses of saturation each have two homes (Ch2/Ch3 and Ch3/Ch4), which goes against the "single home" goal. The roadmap appears three times (Preface, ch01:65, ch01:174).

**Where I would have given up (or skipped):**
1. ch01:125, the KV-cache paragraph (heads, GQA, an unexplained 512 KiB).
2. ch05:83, the KV-keys/head-dimension paragraph.
3. ch05:99, the per-block/MX/NVFP4 name list.
4. ch04:80, the Note on FP64/FP32 ties (I would skip it but continue reading).

**What works well:** every chapter opens with a recap and closes with a summary. The running example is used consistently in Ch3, Ch4 and Ch6. All 9 code files run, check themselves and reproduce the prose numbers. The axis-rule derivation (Ch5) and the dot-product SQNR argument (Ch6) are exactly at the right level.
