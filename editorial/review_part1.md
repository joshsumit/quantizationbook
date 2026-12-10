# Review Report — Part I (tag: part1)

Files reviewed in full: `src/00_preface.md`, `src/ch01`–`ch06`, `src/appendix_c_notation_and_conventions.md`, `src/diagrams/pipeline.svg`. All arithmetic was recomputed with scripts kept in the session scratchpad under `review_part1/`: `checks.py` (Ch 1, 2, 4), `ch6.py` (Ch 6, including the Gaussian clipping table and the optimum search) and `l3.py` (listings 2.2 and 3.1). `mdbook build` was not run.

## Changes per file

**All Part I chapters.** Removed the UTF-8 byte-order marks before the H1 in ch01, ch02, ch03 and ch06.

**Preface.** Checked the roadmap against SUMMARY.md: every Part and chapter title matches. Reworded the Ch 18 sentence to "activation-outlier methods, SmoothQuant and rotations", matching the chapter title. Rewrote the stiff closing sentence of the Part V paragraph.

**Ch 1.**
- The 900 GB/s bandwidth is now attributed to an older GPU such as the V100. "Previous-generation" was inaccurate.
- The 640 pJ DRAM figure is attributed to Han et al.'s tabulation of Horowitz's 45 nm numbers, and Han et al. (2015) is added to Further Reading.
- Removed the batch symbol \\(b\\), which collided with \\(b\\) = bit width in App C, and split the overlong batching sentence.
- "Saturate" in the opening section became "pinned to its edge". This avoids using the term before Ch 3 defines it.

**Ch 2.**
- Corrected the FP16 claim. Small gradients underflow below the smallest *subnormal* (the text said "smallest normal").
- Added a one-clause gloss of loss scaling, which had been used without definition.
- Added one sentence marking the arithmetic sense of "saturation" and pointing to Ch 3's quantization sense (Terminology 8).

**Ch 3.**
- Added a paragraph on the two senses of saturation (Terminology 8). Quantization saturation means clamping a value as it is encoded, which produces clipping error (Ch 6). Arithmetic saturation means instructions that clamp an overflowing result (Ch 2, 7, 11).
- Fixed "each value is its code times a constant". With a zero-point the value is (code − offset) × constant.
- Replaced an inflated sentence ("Zero is the most important value").
- The table lead-in now mentions both bit widths.

**Ch 4.**
- **Corrected the tie note.** \\(3.7/S\\) evaluates to exactly 127.5 in FP64, not 127.50000000000001. RNE sends it to 128. A round-down tie rule would give code 206.
- Rewrote the −128 × −128 sentence to match Ch 7. The single product (16,384) fits in INT16; the sum of two such products (32,768) overflows it.
- Fix 3: added that symmetric UINT8 is an exact tie, resolved to 128 by RNE, and that frameworks set Z = 128 directly.
- Renamed the dimensions in the correction-cost paragraph to K inputs (reduction) and N outputs, matching Ch 7.
- Verified the ORT row of the toolchain table against `quantize.py`. Defaults are QInt8/QInt8, ActivationSymmetric=False, WeightSymmetric=True and per_channel=False. Updated the row to say "per-tensor unless per-channel is requested".
- Added a pointer from α to App C.

**Ch 5.**
- Changed the reduction length from N to K, matching Ch 7.
- Glossed GEMM at its first use in the chapter opening.
- **Terminology 7:** added a paragraph that generalises "per-channel" as one scale per index along a channel axis, shared across all other axes. It covers Ch 22's per-channel keys: one scale per key channel, shared across a group of tokens. It also notes that this axis is the reduction axis of QKᵀ, so the scales cannot be factored out of an integer dot product. The KV row of the granularity table now carries the gloss.
- Corrected "default in every major toolchain": ORT defaults to per-tensor.
- SmoothQuant now divides *every* input channel by a factor (largest for the outlier channels), not only the outlier channels.
- Rewrote the intro claim "rows differ by orders of magnitude", the contrastive "not by a few extremes" and "fails ... where it should work".

**Ch 6.**
- **Corrected the max-of-a-million-normals claim.** The largest magnitude is about 4.9σ, not 4.7σ (simulated over 20 seeds: mean 4.99, median 4.91). The resulting numbers are now 39.1 dB at 8 bits (1.5 dB below the optimum) and 13.9 dB at 4 bits (5 dB below). The summary is updated to match.
- **Corrected the QAT caveat.** The text claimed QAT moves weights onto grid points. Ch 14 and Nagel et al. (2022) show latent weights concentrating near the rounding boundaries, where they oscillate. The caveat now says QAT leaves weights at particular positions relative to the grid.
- Removed a duplicated clause in the definition of grid–distribution mismatch.
- Merged an orphan one-sentence paragraph.
- Changed the dot-product length from N to K throughout (table, prose, summary).
- "Chapter 7 sizes accumulators" → "shows how to size accumulators".

**Appendix C.**
- Added a row for \\(T, K, N\\) (tokens, reduction length, output features) and a row for \\(s\\).
- Replaced the single α row with a section titled "The Symbol α" that lists its four meanings:
  1. range magnitude (absmax or clipping threshold), Chapters 4, 6, 20;
  2. PACT clipping level, Ch 14;
  3. SmoothQuant migration strength, Ch 18;
  4. AWQ scaling exponent, Ch 21, explicitly distinguished from migration strength.

**pipeline.svg.**
- Removed the dark background rect, so the background is now transparent.
- Text outside the boxes now uses mid-tone colours readable on both light and dark themes:
  - title and subtitle #64748b;
  - error labels #dc2626;
  - the GRAPH BOUNDARY label now sits on its own dark chip.
- Boxes keep their dark fill with light text.
- Relabelled the stages:
  - Scale & ZP → Ch. 4–5;
  - Calibration → Ch. 12;
  - MAC → Ch. 7, 11;
  - Accumulator → Ch. 7;
  - Requantization → Ch. 9;
  - Fusion → Ch. 10;
  - next-layer boundary → Ch. 8;
  - rounding/clipping errors → Ch. 6.
- These labels now match the Figure 1.1 caption.
- Validated as XML with minidom.

## Fix-list status

| Fix | Status |
|---|---|
| 2 | Verified. INT8 [−3, 2]: Z = −128 + 153 = 25; 153 codes below zero, 102 above. |
| 3 | Verified. Z = 128 for symmetric UINT8; tie handling made explicit. |
| 4 | Verified. 20·log10(17) = 24.61 dB = 289× power. |
| 5 | Verified. SQNR is independent of K (table recomputed). Floor bias: 0.20 / 1.60 / 12.8 at K = 64 / 512 / 4096. |
| 6 | Verified. Code 192 → 0.50196; error −0.00034; the endpoint form would give 0.50588. |
| 7 | Verified. RNE is the default; the mode table and Listing 2.2 outputs were recomputed. |
| 12 | Verified. (K + N)/(K·N) = 0.049% for 4096²; the notation is now aligned with Ch 7. |
| 13 | Verified. Per-value errors 0.00667/0.01811, 0.00902/0.01417, 0.01098/0.01181; step ratio 1.384. |
| 30 | Verified. Subnormal spacing is 2^-149; there is no math inside backticks. |
| 32 | Verified. All Ch 2/Ch 3 tables are valid GFM; no "OR" artifact remains. |

Other numbers were recomputed and are correct:
- Ch 1: the decode table, 295/590 FLOP/B, 14 µs, 512 KiB and 2 GiB of KV cache, 4.01 ms for INT4-g128.
- Ch 2: the 0x3DCCCCCD and 1e-40 decodes, the BF16 and FP16 limits, the digit counts, the NumPy cast [44, 56].
- Ch 4: the running-example table, the 61.5× ratio for the clipped value, the 27% waste.
- Ch 5: the steps, the factors 17.5 / 4.7 / 26.3, the metadata table.
- Ch 6: the S²/12 values, the Monte Carlo MSE/SQNR/cosine, the full Gaussian clipping table, the optima 2.47σ / 3.92σ.

## Facts verified online

- **640 pJ per 32-bit DRAM access (45 nm).** Han, Pool, Tran and Dally (2015), "Learning both Weights and Connections…", citing Horowitz. The EIE paper notes the figure refers to LPDDR2.
- **ONNX Runtime `quantize_static` defaults.** onnxruntime `quantization/quantize.py` on GitHub main: QInt8 activations and weights, ActivationSymmetric=False, WeightSymmetric=True, per_channel=False.

Not re-verified online; left as stated, with "as of this writing" wording already present:
- the TensorRT, vLLM and LiteRT rows of the Ch 4 toolchain table;
- the H100 datasheet numbers (989.4 dense FP16, 1,979 INT8/FP8, 3.35 TB/s), which agree with the known datasheet;
- the V100 at 900 GB/s.

## Issues in other files

1. **`ch22_kv_cache_quantization.md`:60** (Terminology 7). It defines per-channel keys inline without citing Ch 5. Add: "per-channel in the sense of Chapter 5, with the head dimension as the channel axis". Also add one sentence that key channels lie on the reduction axis of QKᵀ (the axis rule of Chapter 5), so kernels dequantize keys before the product.
2. **`ch21_gptq_awq.md`:209.** Listing 21.2 caption says "migration exponent alpha". Rename it to "scaling exponent alpha" to match App C, and update the code manifest row (Terminology 6).
3. **`ch14_quantization_aware_training.md`:175.** "the two errors of Chapter 3": rounding and clipping error are homed in Chapter 6. Change to "Chapter 6".
4. **`ch12_calibration_and_observers.md`:119.** The MSE-search threshold is named \\(T\\), which collides with App C's \\(T\\) = tokens, and Ch 6 calls the same quantity α. Rename to α, or to \\(\tau\\). Also cite Ch 6's Gaussian optimum (2.47σ INT4, 3.92σ INT8) as the expected result, per notes_part1.
5. **`ch20_weight_only_and_groupwise.md`:46 vs :242.** The symmetric INT4 clamp is written as [−8, 7] at line 46, while line 242 (and App C/D) say codes are in [−7, 7]. Use \\(\mathrm{clamp}(\cdot, -7, 7)\\) at line 46 for consistency. (The result is the same because |w| ≤ α.)
6. **Ch 7 and other Part II–IV chapters.** App C now fixes T = tokens, K = reduction length and N = output features (the Ch 7 convention). Chapters that use N for the reduction length should be checked for consistency.
7. **`chapter20_*` / `chapter21_*` H1s** still read "Chapter 20/21", while the preface and SUMMARY order make them 24/25 (already in review_inputs; outside scope).

7 cross-file issues.

## Glossary-relevant changes (for Appendix D)

- **Saturation:** two named senses, "quantization saturation" (Ch 3) and "arithmetic saturation" (Ch 2; Ch 7, 11). The existing D entry is consistent; it could adopt the two names.
- **Per-channel:** generalised to "one scale per index along a channel axis, shared across the other axes"; the weight axis is the output channel; Ch 22 keys use the head-dimension channel axis. Update the D entry.
- **α:** App C now lists four meanings. AWQ's α is the "scaling exponent", not migration strength. The D entry for AWQ is fine; avoid "migration" for AWQ anywhere.
- **Loss scaling:** now glossed in Ch 2 (one clause). D could add an entry pointing to Ch 2 (and Ch 19 if it discusses it).
- **Notation:** App C adds \\(T, K, N\\) and \\(s\\).
