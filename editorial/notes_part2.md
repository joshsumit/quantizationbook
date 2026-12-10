# Notes — Part II (Chapters 7–11)

Files written in full: `src/ch07_integer_arithmetic.md` (new), `src/ch08_quantized_computation_graphs.md`, `src/ch09_requantization.md`, `src/ch10_operator_fusion.md`, `src/ch11_hardware_execution_constraints.md`. Listings are recorded in `editorial/code_manifest_part2.md`. Recomputation scripts are in the session scratchpad under `part2/` (`ch7.py`, `ch9.py`, `ch9b.py`, `ch10.py`, and the tested listing drafts in `part2/lst/`).

## Running example (fixed numbers other Parts may cite)

- Block `Linear1 (512→256) → ReLU → Linear2 (256→64)`, \\(Y = XW^\top + b\\), W as [out, in].
- x: UINT8, S = 0.0290196, Z = 79 (the Part I tensor). Weights: INT8 symmetric per-channel, restricted [-127, 127]. h: UINT8, S = 0.0891, Z = 0 (range [0, 22.72]). y: INT8, S = 0.05, Z = -4 (range [-6.2, 6.55]).
- Example channel of Linear1: weight absmax 1.0372 → S_w = 0.0081669 → S_acc = 0.000237 (exactly 0.00023700108; Ch 9 uses 0.000237).
- Ch 7 four-input channel: q_x = [120, 53, 186, 93], q_w = [64, -127, 31, 99], b_q = 1,477, b' = -3,816, acc = 12,106 → 2.8691 (float 2.8509). Ch 9: 12,106 → code 32.
- Ch 9 boundary B1: m = 0.00265993; 47,382 → 126.0329 → 126 (err 0.0029); 47,490 → 126 (collision); 98,000 → 261 → clamp 255 (err 0.5055).

## Fix-list status (items 7–15)

| # | Item | Status |
|---|---|---|
| 7 | One rounding mode (RNE) | Part II uses RNE throughout. The original round-half-up boundary example is gone. Ch 9 "Rounding Modes and Bit-Exactness" explains where runtimes use half-away-from-zero (gemmlowp/TFLite double rounding), half-up (TFLite single rounding), RNE (ONNX QuantizeLinear, ORT float requant), and TOSA `double_round`. |
| 8 | S_w reused from an activation scale | Fixed. Ch 7 bias example uses a real per-channel weight scale (0.0081669), S_acc = 0.000237, b = 0.35 → 1,477. |
| 9 | Multiplier example | Fixed and recomputed. n = 31: M = **5,712,162** (the plan's 5,712,150 came from a truncated ratio), relative error **1.9e-8** (the plan's "~2e-7" overstates it; the rounding bound is 8.8e-8). Q31-normalised: M = 1,462,313,444, e = -8, total shift 39, relative error 2.4e-10. |
| 10 | Rescale value ≈ 126.03 | Fixed (126.0329), used consistently. |
| 11 | Overflow wraps, no NaN | Fixed in Ch 7 (wraparound/saturation section) and Ch 11 (symptom table and paragraph). |
| 12 | Correction-term cost overstated | Fixed in Ch 7 "What the Correction Terms Cost": weight sums offline, activation row sum once per row shared by all N outputs; 0.05% for 4,096 × 4,096. |
| 13 | "Half the error" claim (ch3:117) | Not in Part II scope: that claim sits in the symmetric-vs-asymmetric comparison table, whose home is Ch 4. Part II does not reproduce it. **The Ch 4 writer must fix it.** |
| 14 | ResNet-50 has 16 blocks | Fixed in Ch 10 (3 + 4 + 6 + 3 = 16 bottleneck blocks, 16 residual adds). |
| 15 | Unexplained BN numbers | Fixed. Ch 10 uses explicit BN parameters (γ = 1.2, β = 0.1, μ = 0.5, σ² = 0.25) for the fold, and explicit scales (0.0891 intermediate, 0.0625 output, BN affine 0.8z − 1.5) for the unfused-vs-folded comparison, with a full sweep: 28.7% one-code disagreement, RMS 0.0274 vs 0.0181, matching the S²/12 model. |

Also fixed from the review reports: the `$$…$` rendering bug (all math now `\\( \\)` / `\\[ \\]`), the INSERT DIAGRAM placeholders and "Annotate:" notes (replaced with fenced figures), the duplicate 24/25-bit derivation, the triple definition of requantization, the int8→int8 boundary example (replaced by the INT32→UINT8 B1 example), the four-times-repeated scale-alignment trade-off, the BN-as-kernel conflation in old ch4/ch8, the unsupported "90% int8 / 10% float" claim (replaced by a quantified 9× fallback traffic figure), and the 13.567/0.067 arithmetic in the amplification example (recomputed: 5.4248, 13.566, total error 0.066, layer-1 share 0.036).

## New concepts not in the concept ledger

Suggest adding these rows (home in parentheses):

- GEMM main loop vs epilogue (Ch 10; "epilogue" first used in Ch 10 only).
- Requantization chaining (composed multipliers) and Q/DQ cancellation (Ch 10).
- Quantization-parameter propagation pass; domain-conflict detection (Ch 8).
- MLIR `quant.qcast` / `quant.dcast` / `quant.scast`, storage-range types, TOSA `rescale` (Ch 8; TOSA attributes in Ch 9).
- Double rounding vs single rounding in requantization (Ch 9).
- TFLite 16×8 mode / A16W8; INT64 accumulators and bias for INT16 activations (Ch 9).
- Signed-input (+128) compensation for VNNI; `reduce_range` / 7-bit activations (Ch 11).
- AMX `TDPBUSD`, Arm I8MM (`USDOT`, `SMMLA`), SVE/SME (mentions only, Ch 11).
- INT4 unpacking cost (Ch 11 mechanism; Ch 20 keeps the full dequantization-overhead analysis).
- Graph partitioning by the capability envelope; fallback device (Ch 11).
- Blocked layouts NC/4HW4 and nChw16c (Ch 11).

## Cross-references relied on

Part I (must exist as the ledger says):

- Ch 1: memory-bound vs compute-bound, GEMV/decode memory-boundness, integer-vs-FP energy figures, weight-only vs full-integer distinction (Ch 10, Ch 11).
- Ch 2: rounding modes (Ch 9 refers back), two's complement, mantissa/exponent decomposition (Ch 9 relies on it to explain `frexp`, which returns a mantissa in [0.5, 1), and explains that range itself).
- Ch 4: S, Z, \\(\hat r\\), clamp/round conventions; restricted range [-127, 127]; symmetric weights + asymmetric activations convention; symmetric activations waste half the codes after ReLU; exact zero (padding, ReLU); many-to-one mapping; static parameters as a compile-time contract.
- Ch 5: per-channel granularity with axis = output channel; per-group (Ch 11 INT4 listing uses group 128); absmax scales (Ch 10 BN-folding argument).
- Ch 6: rounding vs clipping error, S/2 bound, S²/12 noise model (used quantitatively in Ch 10), error propagation intro, partial cancellation in dot products (Ch 9).
- Appendix C: Y = XWᵀ, W as [out, in], MAC = 2 ops, RNE default.

Forward references (one-clause glosses only): Ch 12 (calibration, observer at an add), Ch 14 (fake quantization, BN during QAT), Ch 15 (mixed precision), Ch 16 (failure names), Ch 19 (FP8), Ch 20 (weight-only, mixed-input kernels).

Canonical failure names are used exactly once each, in the "Chapter 16 names this …" form: Ch 7 Numerical Overflow, Ch 9 Merge Scale Mismatch, Ch 10 Graph Mismatch. Ch 8 and Ch 11 use none (Ch 11's symptom table is name-free).

## Moved or dropped

- **Moved in from other chapters:** the four-term dot-product derivation and the N = 3 example (old ch2 §5 / ch3) now live only in Ch 7 — **Part I writers must not keep a copy**. The error-amplification example from old ch13 Pattern 2 now lives in Ch 9 "Compounding Across Depth" — **the Ch 16 writer should delete it and refer back**.
- **Dropped:** the old ch6 int8→int8 boundary example (2.13 → 107 → 61); the old ch7 188,000 multiplier example and the wrong M = 5,718,573; the old ch7 diagnostic checklist and accuracy-pattern tags (diagnosis belongs to Ch 16); the old ch4 failure-pattern table with its legacy names (Residual Ghost, Numerical Explosion, Throughput Collapse, Outlier Explosion) and the "10:1 channel ratio" magic number; the old ch4 "Backend Capability Differences" traffic calculation (5.3 µs, 265 µs, 13%), superseded by the single memory-traffic section in Ch 10; the old ch8 checklist.
- **Single homes established:** Linear→ReLU→Linear boundary walkthrough (Ch 8); requantization formula, scale alignment, residual merges, compounding (Ch 9); memory-traffic saving of fusion, including the weight-only case (Ch 10); fallback cost and capability envelope (Ch 11).

## Open questions

1. **Smart punctuation breaks primes in math.** The installed mdBook converts `'` to `’` even inside `\\( \\)`. Part II writes primes as `^{\prime}`. Either adopt this book-wide (add to the style guide) or set `smart-punctuation = false` under `[output.html]` in `book.toml`.
2. **Underscores after punctuation open emphasis.** `}_{` and `'_n` inside math became `<em>` in a test build. Part II escapes these as `\_`. Recommend adding this rule to the style guide and grepping other Parts for `}_` and `)_`.
3. **Listing 8.2 is untested** (`onnx` is not installed, and the writing session did not install packages). It passed `py_compile`.
4. **Vendor facts to verify in the review pass:** ONNX Runtime CPU requantization uses an FP32 scale with round-half-to-even; TFLite single-rounding ties toward +∞; TOSA `RESCALE` has a `double_round` attribute; Hopper tensor cores lack INT4; Intel Gaudi 2/3 support FP8; MLIR `quant.scast` result element type for `u8` storage (written as `i8`); TFLite 16×8 uses INT64 bias and accumulators; PyTorch `reduce_range` rationale.
5. **Ch 10 mentions transformer residual counts** ("two residual adds per layer, so a 32-layer model has 64") before the transformer primer in Ch 17. It is a one-sentence aside; remove it if the concept-order pass is strict.
6. **Ch 9 uses S_acc = 0.000237 exactly** where the Ch 7 channel gives 0.00023700108. The difference (5e-6 relative) is below every printed digit but means M would be 1,462,320,113, not 1,462,313,444, if recomputed from Ch 7's unrounded scales (all output codes in the chapter are unchanged; 47,382 rescales to 126.0335). Ch 9 says it uses the Chapter 7 channel's scale; consider adding "(rounded)" if the review pass wants it explicit.
7. **Glossary (App D) candidates:** accumulator domain, folded bias, quantization domain, quantization boundary, QDQ, QOperator, simulated graph, scale-preserving operator, requantization, fixed-point multiplier, Q31, SRDHM, scale unification, scale alignment, batch-norm folding, epilogue fusion, fusion recipe, weight pre-packing, capability envelope, fallback.
