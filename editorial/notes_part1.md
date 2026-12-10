# Writer Notes — Part I (Chapters 1–6)

Files written: `src/ch01_why_quantize.md`, `src/ch02_number_representation.md`, `src/ch03_quantization_grids.md`, `src/ch04_affine_mapping.md`, `src/ch05_quantization_granularity.md` (new), `src/ch06_quantization_error.md`, plus `editorial/code_manifest_part1.md`. All arithmetic was recomputed with Python scripts. They are kept in the session scratchpad under `p1/`: ch1.py, ch2.py, ch34.py, ch5.py, ch6.py, ch6b.py, and l2–l6 for the listings. Every listing was extracted from the chapter text and executed, and its printed output matches the comments and prose.

## 1. Concepts introduced that are not in the ledger

| Concept | Where | Comment |
|---|---|---|
| Fixed-point Q format (integer + implicit power-of-two scale) | Ch 2 | Sub-item of "fixed point vs floating point". |
| Signed zero; unit roundoff \\(u = 2^{-(p+1)}\\) | Ch 2 | Sub-items of the FP home. |
| Saturation vs wraparound on overflow (one paragraph); float→int cast hazard (NumPy `[300, -200] → [44, 56]`) | Ch 2 | Ledger homes overflow/wraparound in Ch 7. Ch 2 gives only the behaviour of the integer type, and Ch 7 should refer back for the type-level fact. |
| Loss scaling (one clause, FP16 training) | Ch 2 | No ledger home. Suggest Ch 19 (FP8 training section) or Ch 14. |
| Endpoint-aligned grid | Ch 3 | Used to motivate the zero-point. |
| Many-to-one collapse | Ch 4 | In ledger (Ch 4). The plan mapped ch2 Example 3 to Ch 6; the ledger wins, so many-to-one is defined in Ch 4 with running-example values (1.50 and 1.51 → code 131). |
| Granule; **axis rule** (scales must be constant along the reduction dimension to factor out of an integer GEMM) | Ch 5 | New named concept. Later chapters (7, 8, 9, 17, 18, 20) should cite "the axis rule of Chapter 5". |
| Rank-one rescale (per-token × per-channel) | Ch 5 | Ch 9 per-channel requantization should refer back. |
| Correlated (biased) rounding error grows as N; cancellation | Ch 6 | Part of the dot-product noise home. |
| Deterministic sawtooth view of error | Ch 6 | From old3:806–816. |
| Gaussian rounding-vs-clipping MSE table; optimal α ≈ 2.47σ (INT4), 3.92σ (INT8) | Ch 6 | Ch 12 (MSE-search observer) should refer back and not recompute. |
| Arithmetic intensity in FLOP/byte; roofline ridge point named \\(I_{\mathrm{ridge}}\\) | Ch 1 | In ledger. Ch 11 should reuse the H100 ridge numbers (≈295 FLOP/B dense FP16, ≈590 OP/B INT8/FP8). |
| Grouped-query attention (one-clause gloss) | Ch 1 | Home Ch 22 (ledger) / Ch 17. |
| Toolchain default-scheme table (PyTorch, TFLite/LiteRT, ORT, TensorRT, vLLM) | Ch 4 | Overlaps App A. App A should refer back, or the table should move there and Ch 4 keep one sentence. |
| Depthwise-conv per-tensor failure (qualitative) | Ch 5 | Ch 13 can cite it. |

## 2. Cross-references relied on

### Forward references from Part I

| Target | What Part I relies on there |
|---|---|
| Ch 7 | Four-term zero-point expansion and N=3 example (single home); bias folding of the \\(Z_x \sum q_w\\) term; −128×−128 corner case; accumulator overflow/wraparound; per-channel bias scale \\(S_x S_w[o]\\); GEMM/GEMV/MAC defined formally. |
| Ch 8 | Quantization parameters carried in IR types; quantization axis recorded in the IR. |
| Ch 9 | Requantization (glossed in Ch 2 and Ch 6); fixed-point multiplier (Ch 2 mentions Q31 / multiplier + shift); integer tie-breaking and bit-exactness; compounding error across depth, with the numeric example (Ch 6 deliberately gives no numbers); merges. |
| Ch 10 | BN folding (glossed in Ch 5); calibration/deployment graph mismatch (Ch 6). |
| Ch 11 | The ISA instructions behind the MAC engine (Fig 1.1 caption). |
| Ch 12 | Calibration/observers (glossed in Ch 3); MSE-search for the clipping range (Ch 6). |
| Ch 13 | First/last layers kept in higher precision (Ch 6). |
| Ch 14 | Weights cluster on grid points after QAT (Ch 6 noise-model caveat). |
| Ch 15 | Dynamic quantization (glossed in Ch 3, Ch 4, Ch 5); per-layer sensitivity (Ch 6). |
| Ch 16 | Per-layer SQNR diffing (Ch 6). No failure-pattern names are used in Part I. |
| Ch 17 | Prefill/decode full treatment; WxAy notation (named once in Ch 1 as a pointer: "W4A16, W8A8"); channel-local outliers measured. |
| Ch 18 | SmoothQuant (described mechanically in Ch 5) and rotations. |
| Ch 19 | FP8 E4M3/E5M2 (preview in Ch 2: max 448 and 57,344); stochastic rounding in training; 128×128 / 1×128 block scaling; MX (E8M0, 32-element blocks) and NVFP4 (16-element blocks, E4M3 scale). |
| Ch 20 | Group-wise weight-only quantization, packing, per-group zero-points, NF4. |
| Ch 21 | GPTQ/AWQ kernels (named in the Ch 5 table). |
| Ch 22 | KV-cache size formula (Ch 1 states only 512 KiB/token and 2 GiB at 4,096 tokens for Llama-2-7B MHA); KIVI-style per-channel K / per-token V (Ch 5 table). |
| Ch 23 | Decision procedure (Ch 1). |
| App A | Toolchain profiles (Ch 4 table). |
| App C | Notation, RNE convention, clamp argument order, [out, in] layout. |

### Backward references other writers should use

- Ch 1 is the single home for decode-bandwidth arithmetic. Numbers for a 7B model at 900 GB/s:
  - FP32: 28 GB, 31.1 ms per token;
  - FP16: 14 GB, 15.6 ms per token;
  - INT8: 7 GB, 7.8 ms per token;
  - INT4: 3.5 GB, 3.9 ms per token.
  At 3.35 TB/s the FP16 time is 4.2 ms. Decode compute at the FP16 peak is about 14 µs.
- Running example (Ch 4):
  - [-2.3, 5.1] UINT8: S = 0.0290196, Z = 79 (from 79.257);
  - reconstructed range [-2.29255, 5.10745]. **The old ch2 value 5.10902 was wrong.**
  - Symmetric INT8: S = 5.1/127 = 0.0401575 (1.384× the asymmetric step), 70 of 255 codes wasted (27%).
- Ch 6 SQNR reference values: INT8 38.9 dB and INT4 14.3 dB on grids over [-1, 1] with σ = 0.2. The gap is 24.6 dB (289× noise power).

## 3. Moved, merged or dropped, and why

- **Old ch2 intro (memory footprint, compute efficiency)**: merged into Ch 1. Ch 1 is the single home.
- **Old ch2 §5 and ch3 four-term dot-product derivation with the N=3 example**: not reproduced in Part I, because Ch 7 is its single home. Ch 4 states only the outcome (which terms survive when Z_w = 0), with corrected costs (fix 12): weight sums are precomputed per output channel; the activation sum is computed once per input row and shared; about 0.05% extra arithmetic for 4096×4096; the real cost is structural.
- **Old ch2 §6 observers**: not reproduced; they belong in Ch 12. The percentile/MSE conflation is left for the Ch 12 writer to avoid.
- **Old ch2 "Figure Specifications" and the [-1,1]/[-10,10]/[-0.5,0.5] repeat**: dropped. Replaced by Figure 3.2 and the single trade-off table in Ch 3.
- **Old ch2 glossary table**: dropped; App D covers it. **Old ch2 broken tables and the "OR" artifact**: gone (fix 32).
- **Old ch2 Example 2 ([-1.2, 1.0] grid, cases A/B/C)**: replaced by running-example values (1.0 → 113, error 0.01333 vs bound 0.01451; 6.0 and 6.5 clipped) in Ch 4 and Ch 6, following the "one running example per Part" rule. The [-1.2, 1.0] numbers are dropped.
- **Old ch2 Example 3 (0.3021/0.3058 → code 167) and old2's min-offset variant (code 166)**: dropped in favour of 1.50/1.51 → 131 in Ch 4.
- **Old ch3 invariant subsections ("weight of 0.003", "bias drift")**: replaced by the zero-padding argument (from ch2:515 and old2:221–246), with a computed example of −0.00745 per padded tap and 320 padded taps at a 3×3×64 corner, plus ReLU-as-max(q, Z), sparsity and masks.
- **Old ch3 "half the error" claim**: replaced by the per-value table and the systematic 1.38× step ratio, with the old3:578 caveat (fix 13).
- **Old ch3 vague "24-layer transformer, significant percentage" claim**: dropped.
- **Old ch5 duplicate H3 definitions and the copied trade-off**: removed. Rounding, clipping and mismatch are each defined once.
- **Old ch5 "representation error"**: renamed "grid–distribution mismatch". The text acknowledges that it is distribution-weighted rounding error.
- **Old ch5 "20 dB threshold" rule of thumb**: dropped as unsupported. The text says SQNR is used comparatively (Ch 16).
- **Old ch5 "INSERT DIAGRAM" propagation figure**: rebuilt as fenced Figure 6.2 without the unsupported "+/-0.004 → 0.012 → 0.03 → 0.06" budget numbers. The numeric compounding example stays in Ch 9 (its single home).
- **Old ch5 "Accuracy pattern" tags and the dangling "Failure Signals" list**: removed. Labels belong to Ch 16.
- **Old ch5 QAT orphan bullet**: folded into the noise-model caveats, with a pointer to Ch 14.
- **Old ch1 hypothetical 1 TFLOP/s / 50 GB/s accelerator**: dropped; it added nothing to the H100 numbers. **Mid-chapter "Sources" blocks**: moved to Further Reading.
- **App C "INT8 representation" section**: folded into Ch 3. **App C Fraction/Significand terminology**: replaced by the plan's convention: "mantissa (significand)" defined once in Ch 2, then "mantissa".
- **Old ch3 pointer "Appendix B uses exactly this setup"**: dropped, because App B is being rewritten. The Ch 4 toolchain table carries the convention instead.

## 4. Fix-list items addressed

| Fix | Where | How |
|---|---|---|
| 1 | Ch 4 toolchain table | TensorRT is symmetric for activations. |
| 2 | Ch 4 | INT8 [-3, 2]: Z = 25. |
| 3 | Ch 4 | Symmetric UINT8 has Z = 128. |
| 4 | Ch 6 | Recomputed exactly. The old 24.4 dB came from σ values rounded to 0.0023/0.038; the exact gap is 20·log10(17) = 24.6 dB = 289× noise power (17× amplitude). For reference, 24.4 dB would be 275×. |
| 5 | Ch 6 | Dot-product SQNR is independent of N, shown in a table and confirmed by simulation at 38.9–39.2 dB. Width matters through biased error (floor rounding: bias 12.8 at N = 4096, equal to the signal σ) and through cancellation. |
| 6 | Ch 6 | Zero-point form and \\(\hat r\\) throughout. The 0.5023 example is redone as code 192 → 0.50196. |
| 7 | Ch 2 | RNE is the book default, with a mode table; Ch 4 states the convention. |
| 12 | Ch 4 | Correction cost corrected, as in section 3. |
| 13 | Ch 4 | "Half the error" claim replaced, as in section 3. |
| 30 | Ch 2 | Subnormal spacing corrected: uniform 2^-149, equal to the lowest normal binade, with falling relative precision. No math in backticks. |
| 32 | Ch 2 / Ch 3 | All tables rewritten as valid GFM. |

## 5. Open questions

1. **`src/diagrams/pipeline.svg` has stale chapter labels.** It still shows the old numbering:
   - "Chapter 3: Scale & ZP" should be Ch 4 (granularity is Ch 5);
   - "Chapter 9: Calibration" should be Ch 12;
   - "Chapter 4: Hardware Arithmetic" should be Ch 7 / Ch 11;
   - "CHAPTER 6" (accumulator) should be Ch 7;
   - "Chapter 7: Requantization" should be Ch 9;
   - "Chapter 8: Elementwise Fusion" should be Ch 10.

   It also has a hard-coded dark background (`#121214`). The Figure 1.1 caption gives the correct mapping, but the SVG itself needs editing (outside my files).
2. **The Ch 4 toolchain default table needs verification** against current versions of ORT (`ActivationSymmetric`/`WeightSymmetric` defaults), vLLM and LiteRT before publication. It could move to App A.
3. **H100 dense FP16 figure.** I used "about 990 TFLOP/s" (the datasheet's 989.4, rounded). The original text used the 1,979 sparse figure (≈590 FLOP/B); both are now stated.
4. **Ch 1 names "W4A16, W8A8"** once, as a pointer to Ch 17. The concept-order checker may flag it; it is a gloss with a pointer, as the style guide permits.
5. **Ch 6 references "Chapter 13: first/last layers in higher precision" and "Chapter 10: calibration on unfused vs fused graphs".** Those chapters' writers should confirm that these topics are present.
6. **Ch 5 "Which Granularity Where" table** names llama.cpp blocks of 32 and MX/NVFP4 hardware support. Ch 19 and Ch 20 should stay consistent with these numbers: MXFP4 at 4.25 bits/element, NVFP4 at 4.5, INT4 g128 with an FP16 scale at 4.125, and 7B INT4 g128 at about 3.61 GB.
