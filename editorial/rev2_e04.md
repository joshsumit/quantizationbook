# Revision 2 — e04

## Assessment findings

| Source | Finding | Status |
|---|---|---|
| novice2, Ch 9 | Explain why requantization uses a 31-bit high multiply and a separate shift. | Fixed: the text connects the high product to 32-bit SIMD lanes and Arm NEON `SQRDMULH`; it contrasts the wider one-rounding path and notes why the exceptional negative multiplier pair cannot occur. |
| novice2, Ch 9 | Show double rounding with numbers. | Fixed: \(13 \times 0.2\) rounds 2.6 to 3, then \(3/2\) to 2; one rounding of 1.3 gives 1. |
| novice2, Ch 9 | Explain TFLite Add's \(2\max(S_1,S_2)\) common scale. | Fixed: each input multiplier is at most 0.5, avoiding positive exponents; the pre-shifted inputs and sum fit their stated intermediate widths. |
| novice2, Ch 9 | Bound positive-shift overflow and describe flush-to-zero. | Fixed: the safe INT32 range is stated, the C example saturates, and multipliers with exponent below -31 flush to zero. |
| novice2, Ch 9 | Clarify Qualcomm's UINT16 naming and the observer. | Fixed: the chapter uses the generic Qualcomm NPU-toolchains label and points to Ch 25; it glosses an observer as the calibration component that records tensor ranges. |
| novice2, Ch 9 | Remove the section announcement and report the exhaustive Add result. | Fixed: the announcement was cut; 388/65,536 pairs (0.59%) differ by one code. |
| expert1, Ch 9 | Add integer nonlinearities: INT8 and interpolated INT16 LUTs, integer softmax, GELU, and LayerNorm; explain FP16 normalization. | Fixed: the new section covers each method, measured error, deployment trade-offs, and the INT8-to-FP16-to-INT8 rounding boundary. |
| expert1, Ch 9 | Make positive left-shift arithmetic overflow-safe. | Fixed: the prose gives the range condition and the C companion saturates. |
| expert1, Ch 9 | Cover target-specific scale and shift constraints, including dyadic scaling. | Partially fixed: the HAWQ-V3 example and conditional power-of-two trade-off are described with scoped claims. The text explicitly avoids asserting universal NPU restrictions; unverified vendor-specific limits are not repeated. |
| expert1, Ch 9 | Mention GPU floating-point output epilogues in bit-exactness discussion. | Fixed: the text says FP32 epilogue scaling depends on precision and kernel choice, without generalizing it to all GPU kernels. |
| expert1, Appendix C | Reconcile the multiplier, shift, and accumulator symbols. | Cross-file: see notation issues below; Appendix C is outside this revision's scope. |
| publisher | Remove the Ch 9 BOM, use US spelling, cite numbered listings, and keep code excerpts within 80 columns. | Fixed: the BOM is removed, spelling and citations checked, and all code-excerpt lines are at most 80 columns. |
| publisher | Normalize sources for new methods. | Fixed: I-BERT, HAWQ-V3, and TensorFlow documentation/source entries include publication years and venues or documentation labels. |
| publisher | Replace ASCII figures with vector artwork. | Not applicable: this chapter has no figures. |

Two announcement or repeated-promise sentences were removed or rewritten,
including the propagation announcement; the chapter opening now states its
worked outcomes without a topic inventory.

## Sections added or expanded

- **From a Real Multiplier to Integers:** derives normalized Q31 encoding,
  safe positive shifts, flush-to-zero, and target-scoped scale constraints.
- **SRDHM and the Rounding Right Shift:** explains the 32-bit high multiply,
  separate exponent shift, and a numeric double-rounding case.
- **Integer Addition with Different Scales:** derives TFLite's common-scale
  choice and quantifies the exhaustive INT8 test.
- **Integer Softmax, GELU, and LayerNorm:** covers INT8/INT16 tables,
  Q30 softmax arithmetic, integer GELU and normalization, and FP16 boundaries.

## Glossary and notation merge requests

**Appendix D terms**

- **Q31 multiplier:** normalized signed INT32 encoding of a positive
  rescale factor, paired with a power-of-two exponent.
- **Q30 arithmetic:** integer fixed-point arithmetic with 30 fractional bits.
- **SRDHM:** saturating rounding doubling high multiply; rounds a product
  divided by \(2^{31}\) and returns its high 32 bits.
- **Double rounding:** rounding an intermediate result and then rounding
  again, which can differ from one rounding of the exact result.
- **Flush-to-zero:** representing a multiplier too small for the supported
  right-shift range as zero.
- **Lookup table (LUT):** precomputed outputs indexed by quantized inputs.
- **Interpolated LUT:** sparse table whose neighboring entries are combined
  to approximate outputs between stored knots.
- **I-BERT:** integer-only BERT quantization methods for nonlinear operators.
- **Softmax:** normalizes a row of scores into probabilities that sum to one.
- **GELU:** Gaussian error linear unit, \(x[1+\mathrm{erf}(x/\sqrt2)]/2\).
- **Error function (\(\mathrm{erf}\)):** Gaussian error function used in GELU.
- **Layer normalization (LayerNorm):** normalizes a row using its mean and
  variance.
- **Precision boundary:** conversion between numeric formats that introduces
  a new rounding step.
- **Dyadic scaling:** scaling constrained to power-of-two factors.
- **Observer:** calibration component that records tensor values or ranges.

**Appendix C symbols**

- \(A\): integer accumulator before requantization.
- \(m\): real-valued rescale factor; distinguish it from the stored floating-
  point mantissa already listed in Appendix C.
- \(M\): normalized Q31 multiplier.
- \(e\): remaining power-of-two exponent in \(M2^{e-31}\).
- \(p\): bounded residual in softmax base-2 range reduction.
- \(z\): nonnegative integer exponent used for the softmax power-of-two shift.
- \(S_1,S_2,Z_1,Z_2\): scales and zero-points of the two Add inputs.
- \(S_{\mathrm{in}},S_{\mathrm{out}},Z_{\mathrm{in}},Z_{\mathrm{out}}\):
  input and output domains of the nonlinear operators.
- \(h_{\mathrm{LUT}}\): input-code spacing between adjacent INT16 LUT knots.
- \(f''\): second derivative of \(f\), used to bound interpolation error.

Appendix C currently assigns \(e\) to floating-point exponents and \(M,n\)
to a multiplier and shift; it also uses \(m\) for the stored mantissa.
The back-matter pass should reconcile those meanings, the Ch 9 multiplier
exponent, and the channel-index convention across chapters.

## New and changed listing manifest rows

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch09/quantize_multiplier.py` | Ch 9 / Listing 9.1 (changed) | Computes and tests normalized Q31 multiplier/exponent pairs, including flush-to-zero. |
| `code/ch09/fixed_point_requant.c` | Ch 9 / Listing 9.2 (changed) | Demonstrates saturating high multiply, rounding shift, and two rounding pipelines. |
| `code/ch09/add_int8.c` | Ch 9 / Listing 9.4 (changed) | Implements TFLite-style INT8 Add and exhaustively checks all input-code pairs. |
| `code/ch09/lut_int8.py` | Ch 9 / Listing 9.5 (new) | Builds and tests a 256-entry UINT8 sigmoid table. |
| `code/ch09/lut_int16.py` | Ch 9 / Listing 9.6 (new) | Tests a 513-knot INT16 sigmoid table with interpolation. |
| `code/ch09/int_softmax.py` | Ch 9 / Listing 9.7 (new) | Computes row softmax with Q30 integer range reduction, polynomial, and normalization. |
| `code/ch09/int_nonlinearities.py` | Ch 9 / Listing 9.8 (new) | Tests integer GELU and LayerNorm reference arithmetic. |

## Cross-file issues (not edited)

- Add the Appendix D terms and Appendix C symbols above during the back-matter
  merge; resolve the existing \(e\), \(m\), \(M\), and shift-symbol collisions.
- Add the new and changed listing rows to `editorial/code_manifest.md`.
- Ch 10's observer discussion should use the first-use gloss added here or
  supply its own local gloss.
- Ch 25 can retain the Qualcomm encoding details; this chapter intentionally
  avoids the A16W8/W8A16 naming ambiguity.

## Word count

| File | Before | After |
|---|---:|---:|
| `src/ch09_requantization.md` | 4,196 | 5,606 |

Counts use word tokens in prose, headings, captions, citations, and math,
excluding fenced code and table rows.
