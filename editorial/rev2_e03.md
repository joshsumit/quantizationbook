# Revision 2 — e03

## Assessment findings

| Source | Finding | Status |
|---|---|---|
| novice2, Ch7 | Show the divisions and rounding in the three bias-fold steps. | Fixed: the input, weight and bias examples now show division, rounding and zero-point addition. |
| novice2, Ch7 | Explain why pairwise products use 16-bit SIMD sums. | Fixed: the text explains packing multiple products per instruction and the overflow restriction. |
| novice2, Ch7 | State when asymmetric weights occur. | Fixed: affine group-wise INT4 is linked to Chapter 20. |
| novice2, Ch7 | Relate convolution to GEMM. | Fixed: im2col and implicit GEMM are defined with dimensions and reduction length. |
| novice2, Ch7 | Qualify the rounding-source explanation. | Fixed: the 0.0182 difference is attributed primarily to input/weight quantization; bias and scale contributions are quantified. |
| novice2, Ch8 | Remove the walkthrough announcements. | Fixed: the redundant recap and meta-commentary were cut; Table 8.3 is introduced directly. |
| novice2, Ch8 | Say what the QDQ code verifies. | Fixed: the text says the companion runs ONNX Runtime against the Listing 7.3 integer path, with the ONNX reference evaluator as fallback. |
| novice2, Ch8 | Explain IR, dialect, FlatBuffer and MLIR type fields; orient PT2E. | Fixed: first-use definitions, type-field explanations and an Appendix A pointer were added. |
| novice2, Ch8 | Clarify `i8`, Max/Min conditions and depthwise convolution. | Fixed: the caption defines signless `i8`; binary Max/Min require matching domains; depthwise is defined at first use. |
| novice2, Ch8 | Add domain checks for bias, axis, merges and ReLU. | Fixed: added a four-item consistency checklist. |
| expert1, Ch7 | Add convolution, narrow INT4 accumulation and A2Q. | Fixed: added padding arithmetic, grouped/depthwise cases, Winograd trade-offs, INT16 capacities and a worked A2Q bound with runnable listings. |
| expert1, Ch7 | Add a Hopper FP8 accumulator comparison. | Corrected: Hopper WGMMA supports FP8 inputs with FP16 or FP32 accumulators. The assessment's “about 14 bits” claim was not supported by the NVIDIA API card and was not repeated. |
| expert1, Ch8 | Broaden coverage beyond MLIR `quant` and TOSA. | Fixed: added PT2E, StableHLO, XLA, IREE, TVM Relay QNN/Relax, a compiler-role table and lowering details. |
| expert1, Ch8 | Update ONNX Q/DQ capabilities. | Fixed: opset 19 FP8/`saturate`, opset 21 INT4/UINT4/`block_size`, and opset 23 FP4/FP6 are now identified. |
| publisher | Remove the Chapter 8 BOM; American spelling; number/cite tables and figures; keep code excerpts within 80 columns; normalize references. | Fixed for the assigned chapters. All table captions are numbered and cited; code excerpts are within 80 columns. |
| publisher | Replace ASCII figures with vector artwork. | Deferred per the editor brief's later SVG pass; the existing ASCII figures remain. |

## Sections added or expanded

- **Chapter 7, Convolution as a Matrix Product:** derives the GEMM dimensions, explains zero-point padding, grouped/depthwise reductions and Winograd range growth.
- **Chapter 7, narrow accumulation/A2Q material:** bounds INT16 INT4 products and derives a bias-aware A2Q row-norm constraint for a symmetric activation path.
- **Chapter 8, Lowering and the Numerical Contract:** defines IR, dialect and FlatBuffer; maps the compiler stacks and explains quantized type fields and integer lowering.
- **Chapter 8, Domain-Consistency Checklist:** gives four producer/consumer checks before accepting a converted graph.

## Glossary and notation merge requests

**Appendix D terms**

- **im2col:** materializes each sliding convolution patch as a matrix row for GEMM.
- **Implicit GEMM:** computes convolution patch addresses during tile loads without materializing im2col.
- **Grouped convolution:** partitions input channels into groups; each output channel reads one group's channels.
- **Depthwise convolution:** grouped convolution with one spatial filter per input channel, optionally with a channel multiplier.
- **Winograd convolution:** transforms input tiles and filters to reduce multiplications for small spatial kernels.
- **Accumulator-aware quantization (A2Q):** constrains weight-code row norms to guarantee a selected accumulator width under a stated activation bound.
- **Intermediate representation (IR):** compiler-readable program form rewritten through compiler passes.
- **Dialect:** a named set of operations and types within an IR.
- **FlatBuffer:** compact binary serialization format used for TFLite models.
- **PT2E:** PyTorch 2 Export graph quantization flow.
- **StableHLO:** portable specification of high-level tensor operations used by OpenXLA.
- **TOSA:** Tensor Operator Set Architecture, a portable accelerator-oriented operator set.
- **Relax / Relay QNN:** TVM high-level graph IR / Relay's explicit quantized operator set.
- **Lowering:** replacing higher-level graph operations with forms closer to target instructions.

**Appendix C symbols**

- \\(C_{\mathrm{in}}, C_{\mathrm{out}}\\): convolution input and output channel counts.
- \\(k_H, k_W\\): convolution kernel height and width.
- \\(H_{\mathrm{out}}, W_{\mathrm{out}}\\): convolution output height and width.
- \\(G\\): convolution group count.
- \\(M\\): flattened convolution output-position count, \\(B H_{\mathrm{out}}W_{\mathrm{out}}\\).
- \\(P_{\max}\\): largest absolute integer product in an accumulator bound.
- \\(P_{\mathrm{acc}}\\): accumulator width in bits for the A2Q bound.
- \\(X_{\max}\\): maximum absolute centered activation code in that bound.
- \\(b_q\\): integer bias code in the accumulator domain.

## New and changed listing manifest rows

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch07/qconv2d_im2col.py` | Ch 7 / Listing 7.4 | INT32 convolution via im2col; checks padding with \(Z_x\), grouped and depthwise cases against FP64 convolution. |
| `code/ch07/narrow_accum_a2q.py` | Ch 7 / Listing 7.5 | Checks INT16 term limits and a symmetric-path A2Q row-norm bound. |
| `code/ch07/int_gemm_zero_points.py` | Ch 7 / Listing 7.2 (changed) | Corrected the return-type docstring; the NumPy reductions widen to INT64 although the tested accumulators fit INT32. |
| `code/ch08/propagate_qparams.py` | Ch 8 / Listing 8.3 (changed) | Propagates domains through matching Concat/Add/Max/Min inputs and reports mismatches. |

## Cross-file issues (not edited)

- Add the terms and symbols above to Appendix D and Appendix C during the back-matter merge.
- Add the new listing rows to `editorial/code_manifest.md`; it was intentionally left untouched.
- Align Appendix A's tool profiles with the Chapter 8 PT2E, StableHLO, XLA, IREE, TVM, MLIR and TOSA overview, including its MLC-LLM pointer.
- Chapter 11 can refer back to Chapter 7's im2col padding and depthwise layout constraints.
- Verify Chapter 19's Hopper FP8 accumulation wording against the NVIDIA API card: this revision uses FP16/FP32 accumulator types, not a 14-bit accumulator claim.

## Word counts

| File | Before | After |
|---|---:|---:|
| `src/ch07_integer_arithmetic.md` | 3,640 | 4,482 |
| `src/ch08_quantized_computation_graphs.md` | 3,136 | 3,549 |

Eight filler/announcement sentences were removed or rewritten across the two chapters.
