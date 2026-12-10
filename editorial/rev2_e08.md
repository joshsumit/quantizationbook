# Revision notes — e08

## Assessment findings

| Finding | Status | Change |
|---|---|---|
| Expert 1: evaluation statistics and paired uncertainty absent from Chapter 16 | Fixed | Added standard errors, paired difference variance, exact McNemar testing, paired bootstrap intervals, prediction flips, sample-size planning, and a multiple-comparisons caution. |
| Expert 1: TF32, split-K, atomics, and repeatability absent from Step 1 | Fixed | Added explicit precision/runtime controls, reduction-order effects, batch-shape considerations, and a float-to-float noise-floor check. GPU execution was not available for a device-specific experiment. |
| Novice 3: no worked end-to-end diagnosis | Fixed with a stated scope limit | Added the measured `fc6` Resolution Collapse case, per-channel evidence, a function-preserving equalization, recalibration, and post-remedy SQNR. The synthetic CPU model has no labels or deployed engine, so it does not claim task-accuracy or runtime results. Appendix B's INT8 classifier walkthrough is cross-referenced for the labeled Tail Clipping example. |
| Novice 3: predicted \(S^2/12\) SQNR formula and application missing | Fixed | Derived the predicted SQNR and recomputed Chapter 15 token 1: 48.2 dB predicted versus 49.0 dB measured. |
| Novice 3: ReLU `q_min = Z = 0` counted as saturation | Fixed | Defined saturation using float inputs strictly outside the real interval. Added a zero-at-the-lower-endpoint assertion to `per_layer_sqnr.py`. |
| Novice 3: overflow wording conflated wrap and saturation | Fixed | Changed the description to “wrap or saturate silently.” |
| Novice 3: SQNR profile and cumulative-error explanation absent | Fixed | Added the measured ten-layer profile as Table 16.4 and explained why later layers inherit earlier error. |
| Novice 3: bisection's one-region/first-half limitation unstated | Fixed | Documented the first-half tie bias and rerun-after-remedy procedure; renumbered its listing to 16.3. |
| Novice 3: deployed-versus-simulated layer comparison unspecified | Fixed | Named ONNX Runtime `qdq_loss_debug` and TensorRT Polygraphy's layer comparison, noting compiled-engine output limits. |
| Novice 3: feature-pyramid networks undefined | Fixed | Added a short definition at first use. |
| Novice 3: roadmap opening contains announcements | Fixed | Replaced the topic roadmap with a concise diagnostic promise. |
| Publisher: Chapter 16 taxonomy table too wide; tables and code need house formatting | Fixed | Recast taxonomy as two-column tables, numbered/captioned every table, and kept all Chapter 16 listing/code lines within 80 columns. |
| Publisher: incomplete documentation citations | Fixed for Chapter 16 | Added years and documentation titles to the Chapter 16 Further Reading list; verified new statistical-paper citations. |
| Publisher: Chapter 16 ASCII figure needs vector redraw | Deferred | The book-wide figure-to-SVG pass is a later revision step; no files outside this row's scope were changed. |

## Sections added or expanded

- **Measuring Accuracy Reliably** — Paired and unpaired uncertainty, McNemar, bootstrap, flips, sample planning, and nondeterminism controls.
- **Worked Diagnosis: Resolution Collapse at fc6** — Measured range/channel evidence, equalization, and remeasurement.
- **Step 6: Classify the Mechanism** — Strict float-range saturation counting, predicted SQNR derivation, and screening-threshold limits.
- **Step 4: Localise with Per-Layer SQNR** — Printed the fixed-seed isolated/accumulated profile.
- Three opening roadmap/announcement sentences were removed or consolidated while retaining the diagnostic promise.

## New terms and symbols for back matter

- **Accuracy standard error:** Estimated sampling uncertainty in an accuracy proportion.
- **Paired accuracy difference \(D_i\):** Per-item reference correctness minus quantized-model correctness.
- **Paired accuracy effect \(\Delta\), estimate \(\hat\Delta\):** Population and sample mean of \(D_i\), respectively.
- **Correctness discordance rate \(f\):** Fraction of paired items for which the two models differ in correctness.
- **McNemar test:** Exact paired test of whether the two directions of correctness change are equally likely.
- **Paired bootstrap confidence interval:** Percentile interval made by resampling paired item indices jointly.
- **Prediction flip rate:** Fraction of inputs for which the predicted label or answer changes between models.
- **Paired sample-size planning:** Normal-approximation estimate using target difference, pilot discordance, type-I error, and power.
- **TF32:** NVIDIA TensorFloat-32 matrix arithmetic with fewer significand bits than FP32.
- **Split-K reduction:** Matrix reduction partitioned across blocks and combined from partial sums.
- **Deterministic algorithm:** Same-input operation that returns the same output on the same software and hardware configuration when supported.
- **Channel contrast:** Ratio between one channel's percentile magnitude and the median percentile magnitude of peer channels.
- **\(\hat p\):** Measured accuracy proportion.
- **\(n\):** Number of paired evaluation items.
- **\(b,c\):** Paired counts changing from correct to wrong and wrong to correct.
- **\(f\):** Correctness-discordance proportion.
- **\(\delta\):** Target accuracy difference for sample-size planning.
- **\(\alpha,\beta\):** Type-I and type-II error probabilities; \(1-\beta\) is power.
- **\(z_q\):** Standard-normal quantile at cumulative probability \(q\).
- **\(\mathrm{SQNR}_{\mathrm{pred}}\):** SQNR predicted from signal mean-square power divided by \(S^2/12\).

## Listings and code files

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch16/accuracy_stats.py` | Chapter 16 / Listing 16.2 | Paired accuracy uncertainty, exact McNemar test, bootstrap CI, flips, and sample-size planning. |
| `code/ch16/per_layer_sqnr.py` | Chapter 16 / Listing 16.1 (expanded) | Emits layer profiles, diagnoses channel contrast/saturation, applies equalization, and asserts recovered SQNR. |
| `code/ch16/bisect_blocks.py` | Chapter 16 / Listing 16.3 (renumbered) | Block bisection with one-region search behavior. |

## Cross-file issues

- Chapter 15's sensitivity decisions should use the paired uncertainty method introduced here; editing Chapter 15 was outside e08 scope.
- The novice report refers to “Appendix B §B3”; the current appendix has no B3 heading. The chapter now points to Appendix B's INT8 classifier walkthrough by name.
- Add the listed terms and symbols to Appendix C and the glossary during the back-matter pass.
- The ASCII Figure 16.1 remains for the planned book-wide SVG redraw.

## Word count

Chapter 16 contains **3,962 words before** and **5,480 words after** this revision (**+1,518**), counting alphanumeric tokens in Markdown after removing fenced code blocks. Tables and captions are included.

## Verification

- `python3 code/ch16/accuracy_stats.py` — passed; 50,000-item SE 0.19 points, paired SE 0.063 points, McNemar \(p=2.7\times10^{-10}\), bootstrap interval [0.270, 0.526] points, and sample sizes 156,970 / 39,237 / 6,272.
- Recomputed Chapter 15's token-1 prediction: \(E[x^2]=49.0625\), \(S=12/127\), predicted SQNR \(48.1918\) dB versus 49.0 dB measured.
- `python3 code/ch16/per_layer_sqnr.py` — passed; `fc6` isolated SQNR 1.9 to 34.0 dB after equalization; final accumulated SQNR 2.9 to 25.2 dB; zero-at-`q_min` assertion passed.
- `python3 code/ch16/bisect_blocks.py` — passed; one block found in 8 evaluations; interaction and cumulative cases passed.
- The requested `bash code/run_all.sh` wrapper was not invoked because it creates a `mktemp` directory. An equivalent direct loop over every Python and C companion program passed: **87 passed, 0 failed**.
- The requested `/tmp` mdBook destination was not used. `mdbook build -d .e08-book-build` passed with mdBook 0.5.4; its repository-local output was removed.
- `git diff --check` — passed after final edits.

## Unresolved

Chapter 16's statistics and determinism checks ran on CPU; TF32, split-K, and atomic-order behavior were documented but not experimentally measured on a GPU. The two requested commands that would write to `/tmp` or invoke `mktemp` were replaced by the safe equivalents noted above.
