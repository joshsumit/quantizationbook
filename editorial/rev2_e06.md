# Revision e06 — Calibration and PTQ

## Finding disposition

### Novice 3

| Finding | Status |
|---|---|
| Ch 12: unsigned ReLU zeros were counted as saturation | Fixed: exclude `q_min` when `Z = 0`; count float range exceedances directly where possible. |
| Ch 12: the 0.1% exceedance limit appeared only inside an example | Fixed: state `max(0.1%, 10 × nominal tail)` first and explain the floor and multiplier. |
| Ch 12: SQNR was used to imply task accuracy; second comparison was absent | Fixed: identify SQNR's MSE objective, state that it does not predict task accuracy, and add Table 12.3 with the existing MinMax/KL/percentile/MSE results. |
| Ch 12: KL candidate threshold, redistribution, clipped mass, and entropy name were unexplained | Fixed: explain the 128-bin floor, separate clipped reference `P` from reconstructed `Q`, justify nonempty-bin redistribution, and work through two candidates in an 8-bin/2-level example. |
| Ch 12: fake quantization was used before definition | Fixed: define it as quantize-then-dequantize in floating point and point to Chapter 14. |
| Ch 12: percentile example faked its result with MinMax | Fixed: add `percentile_qparams` using the 0.01th and 99.99th percentiles; the demo asserts the Part I scale and zero-point. |
| Ch 12: implicit INT8 and explicit Q/DQ were undefined | Fixed: define both graph forms at first use. |
| Ch 12: histogram re-binning as the range grows was unexplained | Fixed by cutting the unsupported claim. |
| Ch 12: percentile-noise claim was unsupported | Fixed by removing the claim. |
| Ch 12: “some toolchains accept it silently” was vague | Fixed by removing the claim. |
| Ch 12: awkward observer-comparison cross-reference | Fixed: refer to “the comparison below.” |
| Ch 12: recap and roadmap opening | Fixed: retain a short bridge and the chapter outcome; remove the topic list. |
| Ch 12 reader self-test: no runable way to decide if tail values carry signal | Fixed: prescribe same-example held-out task-metric and prediction-flip comparisons; Chapter 16 owns paired uncertainty tests. A universal observer decision table was not added because model/backend trade-offs differ. |
| Ch 13: first-layer sensitivity contradicted Chapter 6 on reduction length `K` | Fixed: state that expected rounding-noise SQNR does not worsen merely because `K` is smaller; explain sensitivity through input distribution and downstream propagation. |
| Ch 13: AdaRound lacked an actionable formulation | Fixed: include the stretched sigmoid, why it reaches exact endpoints, regularizer, expected reconstruction objective, warmup and beta schedule, initialization, Adam learning rate, and runnable INT4 and two-weight examples. |
| Ch 13: mixed “nearest” and up/down labels | Fixed: label every row up/down and mark the RTN row. |
| Ch 13: “channel 1” was ambiguous | Fixed: identify the second channel and its range. |
| Ch 13: CLE output-preservation identity was missing | Fixed: show the matrix identity using positive ReLU homogeneity. |
| Ch 13: undefined “total relative precision” | Fixed by removing the term. |
| Ch 13: bias absorption rationale and ReLU identity were missing | Fixed: derive the three-sigma offset from the approximate batch-normalization distribution and show the equality for `z ≥ c`. |
| Ch 13: ATen graph, Inductor, and freezing were unexplained | Fixed: gloss the exported operator graph, compiler backend, and constant-parameter behavior. |
| Ch 13: outlier-ratio threshold covered only INT8 | Fixed: define `rho` over values sharing a scale and give the available-code formula plus INT4 and INT8 examples. |
| Ch 13: awkward AdaRound cross-reference and roadmap | Fixed: use a direct cross-reference and remove the roadmap. |
| Ch 13: per-tensor/per-channel code and `rho` lacked code | Fixed: Listing 13.2 reproduces codes `[1, 1]` versus `[76, 89]` and `rho = 104`. |

### Expert 1

| Finding | Status |
|---|---|
| Ch 12: TensorRT implicit calibrator history required current release-note verification | Fixed: TensorRT 10.1.0 deprecates the APIs; TensorRT 11.0.0 removes them. Both official NVIDIA release-note URLs are cited in Further Reading. |
| Ch 12: INT4 per-channel absmax can waste resolution | Fixed: contrast `PerChannelMinMaxObserver` with MSE-searched clipping and reproduce the seeded Gaussian-row SQNR comparison (16.4 dB to 19.3 dB). |
| Ch 12: non-stationary ViT and diffusion activations were missing | Fixed: cover ViT post-softmax/GELU/LayerNorm ranges and timestep sampling for diffusion; cite PTQ4DM and Q-Diffusion. |
| Ch 13: BRECQ, block reconstruction, and QDrop were missing | Fixed: explain block granularity, Fisher-weighted reconstruction, and random activation-quantization drops; add a runnable two-layer block-reconstruction illustration (Listing 13.6) and cite the papers. It is explicitly not presented as a full BRECQ implementation. |
| Ch 13: ViT, DETR, and Whisper guidance was missing | Fixed: name sensitive tensors and specify representative resolution/query, audio-length, language, and preprocessing data; cite PTQ4ViT and RepQ-ViT. |
| Ch 13: ZeroQ-style synthetic calibration was missing | Fixed: describe matching synthetic inputs to stored batch-normalization statistics and state its CNN limitation; cite ZeroQ. |
| Appendix C shift/channel-index conflicts referenced by Ch 13 | Not changed: Appendix C is outside scope. See cross-file issues below. |

### Publisher

- Stripped UTF-8 BOMs from Chapters 12 and 13.
- Numbered and cited all chapter tables, figures, and listings. Chapter 12 now has Tables 12.1–12.3 and Listings 12.1–12.4; Chapter 13 has Tables 13.1–13.2, Figure 13.1, and Listings 13.1–13.6.
- Reworked Table 13.2 to avoid long error-vector cells; the two illustrative vectors remain in the prose.
- Rewrapped chapter code/text blocks and all code files in `code/ch12` and `code/ch13` to at most 80 columns.
- Normalized spelling to US English and completed the TensorRT documentation year/URL entries.
- Removed eight explicit roadmap, announcement, or summary sentences, plus the unsupported histogram/noise claims.

## New or expanded sections

- Chapter 12: INT4 MSE-searched weight ranges; real percentile qparams; KL threshold search with an 8-bin example; task-level tail-signal test; transformer and timestep-aware calibration; explicit held-out exceedance rule.
- Chapter 13: PT2E terminology and pipeline; first/last-layer sensitivity consistent with Chapter 6; outlier ratio and code example; CLE identity and bias absorption derivation; AdaRound optimization; BRECQ/QDrop; ViT/DETR/Whisper and ZeroQ guidance.

## Glossary candidates

Add or update these entries; the back-matter pass should deduplicate existing terms:

- **Fake quantization:** quantize a floating-point value to integer codes and immediately dequantize it for simulation.
- **Percentile observer:** chooses a range from configured lower and upper percentiles of observed values.
- **MSE-search observer:** sweeps clipping thresholds and selects the one with least quantize-dequantize mean squared error.
- **Entropy/KL calibration:** selects a histogram threshold by minimizing KL divergence between a clipped reference and its coarse quantized reconstruction.
- **Implicit-quantization graph:** a floating-point operator graph whose precisions are selected during engine building.
- **Explicit Q/DQ graph:** a graph with quantize/dequantize operators and their parameters at chosen boundaries.
- **PT2E:** PyTorch 2 Export quantization flow that prepares, calibrates, and converts an exported graph.
- **ATen graph:** exported graph of PyTorch operators.
- **Inductor:** PyTorch compiler backend that lowers supported graph patterns to kernels.
- **Outlier ratio:** largest absolute value divided by the 99.9th percentile over values that share a scale.
- **AdaRound:** data-aware optimization of relaxed weight-rounding decisions using layer reconstruction error.
- **BRECQ:** post-training quantization method that reconstructs adjacent-layer blocks with Fisher-weighted output error.
- **QDrop:** reconstruction method that randomly bypasses activation quantization during optimization.
- **Bias absorption:** shifts an activation offset into the following layer's bias while preserving outputs in the ReLU linear region.
- **PTQ4DM:** diffusion-model PTQ method with timestep-aware calibration.
- **ZeroQ:** data-free calibration method that synthesizes inputs to match stored batch-normalization statistics.
- **Prediction-flip rate:** fraction of paired examples whose top prediction changes between two models.

## Appendix C symbol candidates

- `\\(\\alpha\\)`: candidate clipping-threshold magnitude.
- `\\(t\\)`: observer's nominal clipped-tail fraction.
- `\\(\\rho\\)`: outlier ratio over the values sharing one scale.
- `\\(P\\)`: normalized clipped reference histogram in KL calibration.
- `\\(Q\\)`: normalized coarse reconstruction of retained histogram bins.
- `\\(D\\)`: diagonal matrix of CLE channel-rescaling factors.
- `\\(s_i\\)`: positive CLE rescaling factor for channel `i`.
- `\\(\\widetilde W\\)`: AdaRound's relaxed quantized weight tensor.
- `\\(V\\)`: trainable AdaRound rounding-variable tensor.
- `\\(h(V)\\)`: stretched-sigmoid, clipped fractional rounding decision.
- `\\(\\zeta,\\eta\\)`: upper and lower stretch constants in `h(V)`.
- `\\(\\beta\\)`: annealed exponent in the AdaRound rounding regularizer.
- `\\(\\lambda\\)`: regularizer weight in the AdaRound objective.
- `\\(f_{\\mathrm{reg}}\\)`: penalty that drives relaxed rounding decisions toward zero or one.
- `\\(f_a\\)`: layer activation applied in the reconstruction objective.
- `\\(\\widehat x\\)`: input produced by already-quantized preceding layers.

## Proposed code-manifest rows

The manifest itself was not edited. Replace its stale Chapter 12 and 13 listing
numbers and merge these rows:

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch12/observers.py` | Ch 12 / Listing 12.1 | MinMax and moving-average observers with asymmetric UINT8 qparams. |
| `code/ch12/observers.py` | Ch 12 / Listing 12.2 | Real asymmetric percentile qparams. |
| `code/ch12/observers.py` | Ch 12 / Listing 12.3 | Fake quantization and MSE threshold search for signed grids, including INT4. |
| `code/ch12/observers.py` | Ch 12 / Listing 12.4 | Histogram KL threshold search. |
| `code/ch13/ptq_pt2e.py` | Ch 13 / Listing 13.1 | PT2E prepare, calibrate, convert, and compile flow. |
| `code/ch13/ptq_diagnostics.py` | Ch 13 / Listing 13.2 | Per-tensor/per-channel code collapse and outlier ratio. |
| `code/ch13/cross_layer_equalization.py` | Ch 13 / Listing 13.3 | Function-preserving two-layer CLE. |
| `code/ch13/bias_correction.py` | Ch 13 / Listing 13.4 | Empirical bias correction from calibration inputs. |
| `code/ch13/adaround.py` | Ch 13 / Listing 13.5 | Two-weight discrete search and soft INT4 AdaRound. |
| `code/ch13/brecq_block.py` | Ch 13 / Listing 13.6 | Joint two-layer block reconstruction illustration. |

## Cross-file issues

- **Chapter 16:** its Tail Clipping signature inherits the unsigned-ReLU zero-counting error. Exclude `q_min` when it equals the real zero-point, or use float range exceedance.
- **Chapter 15:** reconcile any claim that short reductions average rounding error poorly with Chapter 6's `K`-independent expected SQNR result.
- **Chapter 25:** align its TensorRT calibrator history with the verified 10.1.0 and 11.0.0 release notes cited in Chapter 12.
- **Appendix C:** reconcile channel index `j` and shift `n_j` in Chapter 13 with the book-wide channel-index and multiplier/shift notation. Do not silently change Chapter 13's notation without the shared pass.
- **Appendix B:** its 0.1% exceedance reference now points to Chapter 12's explicitly stated screening rule.

## Word count

Approximate source word counts exclude fenced code and display math:

| Chapter | Before | After |
|---|---:|---:|
| Chapter 12 | 3,811 | 3,922 |
| Chapter 13 | 3,332 | 3,282 |
| Total | 7,143 | 7,204 |

All seven Chapter 12–13 scripts passed when run individually. `code/run_all.sh`
was not invoked because it creates a temporary directory; the equivalent
chapter scripts were run directly. mdBook 0.5.4 built successfully to a
directory outside the repository. No commit was made.
