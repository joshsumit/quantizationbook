# Code notes, writer d (Chapters 17–23 and Appendix B)

All files were run with `python3 <file>` (numpy 2.5, torch 2.10 CPU) and exit 0 with every assert passing. The C file was built with `gcc -std=c11 -Wall -Wextra -O2` and produced no warnings. Runtimes were measured on an 8-core machine under load from other jobs.

| File | Status | Runtime |
|---|---|---|
| code/ch17/outlier_probe.py | runs | 1.9 s |
| code/ch18/smoothquant.py | runs | 11 s |
| code/ch18/hadamard_rotation.py | runs | 1.6 s |
| code/ch19/fp8_e4m3.py | runs | 11 s |
| code/ch19/fp8_scaling.py | runs | 1.7 s |
| code/ch20/groupwise_int4.py | runs | 0.1 s |
| code/ch20/w4a16_gemv.c | compiles, runs (`_Float16` half; also tested with the `float` fallback) | < 0.01 s |
| code/ch20/nf4_dequant.py | runs | 1.5 s |
| code/ch21/gptq_core.py | runs | 0.6 s |
| code/ch21/awq_search.py | runs | 0.4 s |
| code/ch22/kv_size.py | runs | < 0.1 s |
| code/ch22/kv_quant_write.py | runs | 0.2 s |
| code/ch23/logit_agreement.py | runs | 2.9 s |
| code/appB/int8_classifier.py | runs | 0.3 s |
| code/appB/awq_vs_rtn_qproj.py | runs | 20–30 s (the 4096 × 4096 alpha search; close to the limit when the machine is busy) |
| code/appB/fp8_kv_head.py | runs | 5 s |

None of these files needs onnx.

Notes on the checks:
- The Ch19 E4M3 encoder (Listing 19.1, with the fix below) and the generic E4M3FN, E5M2, E4M3FNUZ and E5M2FNUZ encoders match `torch.float8_*` bit for bit, in both saturating and non-saturating modes. The test set has 33.6M float32 inputs: all BF16 bit patterns, a stride-257 sweep over all 2^32 float32 patterns, every grid point and midpoint with their float32 neighbours, overflow thresholds, ±Inf, ±NaN and −0. All 256 codes also decode identically.
- The Appendix B generators reproduce every number in the walkthroughs. The three exceptions are the rounding slips listed below.

## Book text changes needed

1. **src/ch19_fp8_formats_and_scaling.md:100–101 (Listing 19.1).** After line 100 (`    code = np.where(a > 464.0, 0x7F, code)                 # rounds past 448 -> NaN`), insert:
   `    code = np.where(np.isnan(a), 0x7F, code)               # NaN stays NaN`
   Why: as printed, the encoder sends a NaN input to code 0x7D (416, or 0xFD for −NaN) instead of 0x7F/0xFF. The NaN comparisons all return False, so `up` is False and the clipped index 126 yields code 125. PyTorch keeps NaN as 0x7F/0xFF. With this line, the prose claim at line 79 (bit-for-bit agreement) holds for every float32 input, not just values up to 464.

2. **src/ch21_gptq_awq.md:86.** `0.03/20.3425 = 0.0014748` → `0.03/20.3425 = 0.0014747`. Why: 0.03/20.34254 = 0.00147474, which rounds to 0.0014747.

3. **src/appendix_b_end_to_end_walkthroughs.md:87.** `0.710468 \times 2^{-8}` → `0.710467 \times 2^{-8}`, and `\mathrm{round}(0.710468 \times 2^{31})` → `\mathrm{round}(0.710467 \times 2^{31})`. Why: frexp(m₁) = 0.71046723. M = 1,525,716,761 is correct as printed.

4. **src/appendix_b_end_to_end_walkthroughs.md:168.** `| \\(y\\) (B3) | 36.8 dB | 0.0168 | 0.284 |` → `| \\(y\\) (B3) | 36.8 dB | 0.0167 | 0.284 |`. Why: the RMS logit error is 0.016748, which rounds to 0.0167 (the original 0.01675 was rounded up twice).

5. **src/appendix_b_end_to_end_walkthroughs.md:170.** `\\(2.81 \times 10^{-4}\\)` → `\\(2.80 \times 10^{-4}\\)`. Why: the measured logit error variance is 2.8047e-4.

6. **src/appendix_b_end_to_end_walkthroughs.md:116–118, 130, 133–134 (Listings B.1, B.2).** Replace the rounded literal constants with the calibrated parameters:
   - 116: `prepare_layer(W1_fold, b1_fold, 7.4 / 255, 79, 0.0152799)` → `prepare_layer(W1_fold, b1_fold, S_x, Z_x, S_h1)`
   - 117: `prepare_layer(W2_fold, b2_fold, 0.0152799, 0, 0.0157612)` → `prepare_layer(W2_fold, b2_fold, S_h1, 0, S_h2)`
   - 118: `prepare_layer(W3, b3, 0.0157612, 0, 0.0205968)` → `prepare_layer(W3, b3, S_h2, 0, S_y)`
   - 130: `np.round(x / (7.4 / 255)) + 79` → `np.round(x / S_x) + Z_x`
   - 133: `requant(..., T3, 110, -128, 127)` → `requant(..., T3, Z_y, -128, 127)`
   - 134: `return 0.0205968 * (qy - 110)` → `return S_y * (qy - Z_y)`

   Why: with the 7-digit literal S_h1 = 0.0152799, channel 1 gets M = 1,525,719,137. The text (line 87) and the summary state 1,525,716,761, which comes from the calibrated S_h1 = 0.01527992…. The literals also hard-wire the first calibration of B3, so the listing cannot run the recalibrated logit boundary (S = 0.0215955, Z = 99) that line 172 describes. The full file uses the names. Every other number is unchanged either way; the logit SQNR is 36.76 dB with both.

7. **src/appendix_b_end_to_end_walkthroughs.md:290–291 (Listing B.4).** `K_hat = k_scale * e4m3(K / k_scale)` → `K_hat = bf16(k_scale * e4m3(K / k_scale))`, and likewise `V_hat = bf16(v_scale * e4m3(V / v_scale))`. Why: the appendix numbers come from a kernel that reads the dequantized cache back in BF16. Without the BF16 rounding the results are:

   | Quantity | Book | Listing as printed |
   |---|---|---|
   | V SQNR | 31.4 dB | 31.5 dB |
   | Largest logit error | 0.315 | 0.3145 |
   | Output SQNR, only V in FP8 | 31.6 dB | 31.7 dB |

   `bf16` is defined in the full file, as `mbqm` is for B.2. If this change is made, line 265 ("read back as 0.6110", "−10.429") still describes the value before BF16 rounding. Optionally add "before BF16 rounding" there.

Count: 7 text changes. Items 1, 6 and 7 are listing fixes; items 2–5 correct last-digit rounding.
