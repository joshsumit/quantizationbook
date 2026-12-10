# Revision notes: e02 — Chapters 4–6

## Assessment findings

### Fresher-reader assessment

- **Fixed — Ch4, deployed-model parameters:** Added Listing 4.2 and
  `code/ch04/read_qparams.py`. The example reads a serialized ONNX Q/DQ
  model's scale, zero-point, dtype and axis; the demo reports the Part I
  activation parameters.
- **Fixed — Ch4, integer-dot expansion and bias:** Expanded all four terms
  and clarified that the constant correction is folded into a bias stored in
  accumulator units.
- **Fixed — Ch4, floating-point tie note:** Kept the real-arithmetic tie and
  explained how floating-point computation can move the quotient across the
  rounding boundary.
- **Fixed — Ch4, IR and static/dynamic definitions:** Defined IR at first use.
  Ch4 retains the full static/dynamic definitions; Ch3 should point here
  instead of defining them again.
- **Fixed — Ch5, KV-cache forward reference:** Reduced it to one sentence
  about keys scaled along a reduction axis.
- **Fixed — Ch5, block/MX/NVFP4 preview:** Explained block partial sums,
  E8M0/UE8M0 and NVFP4's two scale levels, with the full treatment left to
  Chapter 19.
- **Fixed — Ch5, sequencing and definitions:** Introduced depthwise filters
  before using them, replaced transformer projection jargon, defined the
  accumulator and rank-one rescale, clarified the hidden dimension, and
  split the SmoothQuant explanation.
- **Fixed — Ch5, channel-step mismatch:** The four-channel example and code
  now agree on the 26.25× step shrink.
- **Fixed — Ch5, measured listing results:** Listing 5.1 compares per-tensor
  and per-channel SQNR and states the W8A8 output error. Listing 5.2's 12.2%
  W4A16 output error is contextualized as about 18.3 dB.
- **Fixed — Ch6, clipping MSE:** Added the Gaussian tail-integral formula and
  worked the \\(2\\sigma\\) row.
- **Fixed — Ch6, grid–distribution mismatch:** Added the four measured SQNRs
  and distinguished density mismatch from an extreme value setting the
  range.
- **Fixed — Ch6, cosine and noise derivations:** Showed the orthogonality
  steps for cosine/SQNR and the integral for \\(S^2/12\\).
- **Fixed — Ch6, K-model notation:** Wrote the activation second moment
  explicitly, stated the independence and uncorrelated-error assumptions,
  and distinguished linear SQNR ratios from dB.
- **Fixed — Ch6, cancellation:** Added the \\(K=512\\), 0.1-output example
  with 0.051 error standard deviation and 5.8 dB SQNR.
- **Partially fixed — Ch6, real-tensor measurement:** Listing 6.2 measures a
  real PyTorch convolution-weight tensor at INT8 and INT4, but initializes
  the layer locally rather than downloading pretrained weights. This keeps
  the example deterministic, offline and within the code brief.
- **Fixed — Ch5/Ch6, accumulator preview:** Defined the INT32 accumulator
  before Chapter 6's arithmetic-error table.

### Expert assessment

- **Fixed — Ch4, tie behavior:** The text now calls \\(3.7/S\\) a tie in exact
  arithmetic and states why FP64 implementations can disagree.
- **Fixed — Ch4, symmetric weights scope:** Restricted the zero-point kernel
  expansion to W8A8 integer kernels and described the small per-group
  weight-only correction without an activation-dependent reduction.
- **Fixed — Ch5, K-quants:** Updated the description to 256-element
  super-blocks with 6-bit sub-block scales over groups of 16 or 32.
- **Fixed — Ch5, NVFP4 metadata:** Added the global per-tensor FP32 scale to
  both the format description and storage accounting.
- **Fixed — Ch5, group-kernel cost:** Quantified the per-group floating-point
  partial-sum work and the tensor-core K-loop/register constraints; pointed
  to the W4A8 discussion in Chapter 20.
- **Fixed — Ch5, Gaussian absmax:** Added seeded INT4 measurements for groups
  of 128 and channels of 4096, compared with Chapter 6's 2.47\\(\\sigma\\)
  clipping optimum.
- **Fixed — Ch6, dot-product composition:** Derived the K-independent
  expected SQNR, then gave the linear-ratio composition rule for weight,
  activation and requantization errors.
- **Fixed — Ch6, noise-model limits:** Added the characteristic-function
  condition at nonzero harmonics of \\(2\\pi/S\\) and the two-bit clipping
  example (0.213 measured MSE versus 0.1875 rounding-only prediction).
- **Fixed — Ch6, task loss:** Added the stationary-point second-order
  approximation, defined the Hessian, and distinguished the later methods'
  sensitivity/reconstruction approaches.

### Publisher assessment

- **Fixed — Ch4, trademark spelling:** Normalized ARM to Arm.
- **Fixed — Ch6, print width:** Shortened the INT4/INT8 clipping-table
  headers and values to fit a print-width table.
- **Fixed — code width and chapter openings:** All chapter code blocks and
  companion Python files are within 80 columns. Shortened the Ch4 and Ch6
  topic lists and removed repeated/announcing prose.

## Sections added or expanded

- **Chapter 4:** Expanded the exact-zero explanation and integer correction
  derivation; added an ONNX Q/DQ parameter-reading example.
- **Chapter 5:** Quantified group-kernel costs and metadata, added seeded
  granularity/SQNR measurements, and glossed MX, E8M0/UE8M0 and NVFP4.
- **Chapter 6:** Added reproducible clipping and grid-mismatch calculations,
  the SQNR-versus-\\(K\\) derivation, error composition and a task-loss bridge.

## Glossary terms for the back-matter pass

- **Grid–distribution mismatch:** Tensor-level rounding error caused by how
  source values are distributed across a uniform grid, distinct from clipping.
- **Rank-one rescale:** The outer product of per-token activation scales and
  per-output-channel weight scales applied after an integer GEMM.
- **UE8M0:** The OCP 1.1 name for the unsigned exponent-only E8M0 MX scale.
- **UE4M3:** The unsigned 8-bit E4M3 block-scale format used by NVFP4.
- **Stationary point:** A point where the first derivative of the loss with
  respect to the weights is zero, permitting the second-order loss
  approximation used in Chapter 6.
- **Linear SQNR:** Signal-to-quantization-error power ratio before conversion
  to decibels.
- **NVFP4:** Update the existing entry to specify the unsigned UE4M3 block
  scale and the second per-tensor FP32 scale.

## Symbols for Appendix C

- \\(R_w\\), \\(R_x\\), \\(R_{out}\\), \\(R_q\\): Linear signal-to-error power
  ratios for weights, activations, the dot-product output and output
  requantization; distinguish from SQNR in decibels.
- \\(H\\): Hessian of task loss with respect to weights in the local
  second-order approximation; distinguish from layer-reconstruction Hessians.

## Listing and code-manifest rows

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch04/read_qparams.py` | Ch4 / Listing 4.2 | Read ONNX Q/DQ scales, zero-points, dtypes and axes from a model path or an in-memory demo |
| `code/ch05/granularity_scales.py` | Ch5 / Listing 5.1 | Compare scale granularities, integer GEMM rescaling, SQNR, Gaussian absmax and metadata |
| `code/ch05/groupwise_matvec.py` | Ch5 / Listing 5.2 | Compute group-scaled partial dot products and compare with dequantize-then-multiply |
| `code/ch06/error_metrics.py` | Ch6 / Listings 6.1 and 6.3 | Measure MSE, SQNR, cosine, clipping, grid mismatch and dot-product error |
| `code/ch06/weight_sqnr.py` | Ch6 / Listing 6.2 | Compare per-tensor and per-output-channel SQNR on a seeded PyTorch convolution tensor |

## Cross-file issues

- **Chapter 3:** Reduce its static/dynamic-quantization definition to a
  pointer to Chapter 4.
- **Appendix C:** Add the linear-ratio symbols above and distinguish the
  task-loss Hessian from the reconstruction Hessian.
- **Appendix D:** Add the terms above and update NVFP4's block-scale name.
  Existing entries for Granule, E8M0, MXFP4, NVFP4, MSE, SQNR and Hessian
  should be checked for consistent wording.
- **Chapters 13 and 15:** Reconcile any claim that shorter reductions have
  lower SQNR because they provide less error averaging with Chapter 6's
  K-independent expected-SQNR result. Explain first/last-layer sensitivity
  using distributions, channel count, grid resolution and downstream
  transformations instead.
- **Chapter 20:** Keep the full weight-only kernel and group-zero-point
  treatment there; Chapter 4 gives only the W8A8 correction and short
  weight-only preview.
- **Code manifest:** Merge the rows above during the back-matter pass.

## Word counts

Counts use the same word-token rule before and after and exclude fenced code
blocks; headings, tables, captions and Further Reading remain included.

| File | Before | After |
|---|---:|---:|
| `src/ch04_affine_mapping.md` | 3,725 | 3,383 |
| `src/ch05_quantization_granularity.md` | 3,378 | 3,048 |
| `src/ch06_quantization_error.md` | 3,905 | 3,638 |
| **Total** | **11,008** | **10,069** |

**Filler/repetition removed:** 8 standalone announcement/repetition sentences,
plus redundant clauses in the Ch4 zero-point explanation and chapter openings.

## Verification

- All six Chapter 4–6 Python examples ran with assertions passing.
- Tested the ONNX file-path branch by serializing and reading the demo model.
- Pylance reported no syntax errors in the five changed or new Python files.
- `mdbook build` passed with output outside the repository at
  `/home/sesa500059/.copilot/session-state/df0409ca-b86b-4027-b329-7e95386168e4/book-e02`.
- `code/run_all.sh` was not run because it uses `mktemp`; the chapter scripts
  were run individually without creating temporary directories.
