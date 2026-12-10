# Review — Part II (Chapters 7–11), reviewer tag `part2`

Recomputation scripts: `/tmp/claude-1000/s/130280229267/scratchpad/review_part2/` (`ch7_9.py`, `srdhm.py`, `ch10.py`). Every number in Chapters 7–11 was recomputed. Except for the three errors fixed below, all matched.

## Changes per chapter

**Ch 7**
- Rewrote the overflow paragraph (Terminology 8). It now refers back to Chapter 2 for wraparound and saturation, names the two senses of "saturation" explicitly (Chapter 3: clipping to the grid ends when the range is set; here: overflow handling inside a register), and keeps the forward reference to Numerical Overflow (Ch 16).
- Accumulator scale: the exact value is now given as 0.00023700, with a note that Ch 7 and Ch 9 use the rounded 0.000237 and no computed code changes (writer open question 6).
- Style: removed the doubled "negligible"; rewrote "on representational grounds" as "Chapter 4 previewed this choice".

**Ch 8**
- Scale-preserving table, AvgPool row: "needs a rescale by 1/window" was misleading. It now reads "sums codes and divides by the window size, with rounding | same as input; adds one rounding".
- Rewrote one negative construction in the QDQ paragraph as an affirmative.

**Ch 9**
- **SRDHM tie direction was wrong.** The text and the Listing 9.2 comment said ties go away from zero. The gemmlowp nudge `1 - 2^30` for negative products, followed by truncating division, sends ties toward +∞ (−0.5 → 0, −1.5 → −1), the same as NEON `SQRDMULH`. Only the rounding shift goes away from zero. I fixed the prose, the code comment and the "Rounding Modes" paragraph. The listing's computed outputs do not change.
- TOSA `RESCALE`: the text now says that earlier spec versions used the Boolean `double_round` and that TOSA 1.0 uses a `rounding_mode` enumeration.
- Multiplier precision: replaced "stays near that level for any m" with the actual bound (relative error ≤ 2^-31 ≈ 4.7e-10, because M ≥ 2^30). Fixed the mismatched "error of 10^-10 → 3e-8 of a step" so that it uses 2.4e-10.
- B1 example: noted that S_acc = 0.000237 is the Ch 7 value, rounded.
- INT8 add: "fits in 9 bits … 29 bits plus sign" is now "9 signed bits … 29 bits including the sign" (off by one).
- Concat example: the error is 0.0159, not 0.0157 (3.15294 − 3.137).

**Ch 10**
- The transformer residual-count aside now carries a "(Chapter 17)" pointer (writer open question 5). The GELU/SiLU row in the fusion-recipe table also points to Ch 17.

**Ch 11**
- Corrected the ISA facts (see the verified list below):
  - INT4 tensor cores are on Turing, Ampere **and Ada**.
  - Hopper `wgmma` has INT8/FP8 and no INT4 type.
  - Blackwell is added to the FP8-capable list, and AMD is now "MI300-series and later".
  - The dp4a row now says sm_61.
  - Added a clause on AVX-VNNI-INT8 `vpdpbssd` (s8×s8).
- Renamed `col_sum` to `w_sum` in Listings 11.2 and 11.4. In the [out, in] layout the sum runs along a row, and the old name contradicted Appendix C and Chapter 7's "weight sum".
- Concept order: transformer operators in the capability-envelope paragraph now point to Ch 17. Rewrote one "instead" framing.

Running example: Linear1 (512→256) → ReLU → Linear2 (256→64) is consistent across Ch 7–10. It uses the Part I values (S = 7.4/255 = 0.0290196, Z = 79; the general Z formula gives round(79.26) = 79). The chain checks out:
- q_x = [120, 53, 186, 93], q_w = [64, −127, 31, 99];
- b_q = 1,477, b′ = −3,816, acc = 12,106 → 2.8691 (float 2.8509);
- B1: 12,106 → 32; 47,382 → 126.0329 → 126; 47,490 → 126; 98,000 → 255;
- h covers [0, 22.7205], and y covers [−6.2, 6.55] at (0.05, −4).

The Ch 10 BN variant uses an INT8 intermediate at 0.0891 and is labelled as a variant. Appendix B uses its own separate example (S_h1 = 0.0152799), which is fine.

## Fix-list items

| # | Status |
|---|---|
| 7 | OK. RNE is the default throughout. Runtime-specific modes appear only in Ch 9 "Rounding Modes and Bit-Exactness", with SRDHM's tie direction now corrected. |
| 8 | OK. The bias uses a real per-channel weight scale, 0.0081669. |
| 9 | **Verified.** m = 0.000237/0.0891 = 0.00265993. n = 31 gives M = 5,712,162 with relative error 1.89e-8 (rounding bound 8.75e-8); 5,712,162 < 2^23, so 8 leading zero bits. Q31 gives M = 1,462,313,444 with e = −8, shift 39 and relative error 2.38e-10, a ratio of about 79×. From unrounded scales M = 1,462,320,113; no code changes. |
| 10 | OK. 126.0329. Fixed-point SRDHM gives 32,264 (exact 32,264.43), then 126. |
| 11 | OK in Ch 7 and Ch 11 (wraps or saturates, no NaN). |
| 12 | OK. Weight sums are computed offline and the activation row sum is shared. 8,192 / 16.8M = 0.049%. |
| 13 | Not in Part II (Ch 4 table). |
| 14 | OK. 3 + 4 + 6 + 3 = 16. |
| 15 | OK. BN parameters are explicit. The sweep reproduces 28.7% one-code disagreement (max 1 code) and RMS 0.0181 vs 0.0274; the theory gives 0.0180 and 0.0274. The INT8 clip limit is 47,745. |

## Facts verified online
- `vpdpbusd`: the first source is unsigned and the second signed; plain add with no saturation; AVX512_VNNI and AVX-VNNI forms (felixcloutier.com x86 reference).
- `pmaddubsw`: destination/first operand unsigned, source signed; pair sums use SaturateToSignedWord (felixcloutier.com).
- AVX-VNNI-INT8 `vpdpbssd` exists for s8×s8 in 128/256-bit forms (clang `avxvnniint8intrin.h`; Intel community forum). I did not confirm which CPUs ship it, so the text names none.
- `dp4a` / `dp2a` require sm_61 (NVIDIA PTX ISA).
- SDOT is optional in Armv8.2/8.3 and mandatory from 8.4. SMMLA/USDOT (I8MM) are optional in 8.2–8.5 and mandatory from 8.6. Arm expects SMMLA to deliver at least the throughput of two SDOTs (Arm A64 instruction pages).
- Hopper `wgmma`: s8/u8 (mixed from PTX 8.4) and e4m3/e5m2, sm_90a (PTX 8.4 release notes; CUTLASS CuTe DSL docs). I found no source listing s4 for `wgmma`, and the H100 materials list no INT4 throughput. The text says "no INT4 type". Not verified: whether `mma.sync .s4` is still emulated on sm_90.
- Ada INT4 tensor throughput is listed in the RTX 4090 spec tables (third-party spec tables, e.g. Vast.ai), and FP8 on Ada is widely documented. I could not open the Ada whitepaper table directly.
- TOSA RESCALE: `double_round` was replaced by `rounding_mode` (TOSA reference-model and translator commits).
- SRDHM tie behaviour: derived from the gemmlowp code reproduced in Listing 9.2 (scratchpad `srdhm.py`). No web source was needed.
- Not re-verified (left as written, low risk): ORT CPU requant (FP32 scale, RNE); TFLite single-rounding ties toward +∞ (consistent with its `x*M + 2^(s-1) >> s` form); TFLite 16×8 INT64 bias; Gaudi 2/3 FP8; MLIR `quant.scast` result `i8` for `u8` storage; that ONNX Runtime "recommends" QDQ.

## Issues in other files
1. `src/ch04_affine_mapping.md:183` — re-explains the correction-term cost that Ch 7 "What the Correction Terms Cost" now covers, and swaps the notation: "adds N additions per row against the N × K multiply-accumulates of a layer with N inputs and K outputs". In Ch 7, K is the reduction length (inputs) and N is the outputs. Suggest cutting the cost to one back-reference sentence ("Chapter 7 shows the activation sum costs about 0.05% for a 4,096 × 4,096 layer and adds a reduction pass to the kernel"), or at least fixing it to "K additions per row … with K inputs and N outputs".
2. `src/ch04_affine_mapping.md:183` glosses "epilogue" (homed in Ch 10). The gloss is acceptable as a one-clause forward use, but it should add "(Chapter 10)".
3. `src/ch16_diagnosing_failures.md:112` — "INT32 holds at least 131,071 worst-case INT8×INT8 products". This is correct for (−128)², but Ch 7 quotes 133,144 (restricted range) and 65,793 (UINT8×INT8). Suggest "at least 65,793 worst-case UINT8×INT8 products (Chapter 7)" so that the bound covers the running example's operand types.
4. `src/appendix_d_glossary.md:517` (SRDHM) — optionally add "with ties rounded toward +∞, as NEON `SQRDMULH` does". `:143` (Double rounding) is fine.

## Glossary-relevant changes
- SRDHM: ties go toward +∞ (previously stated as away from zero). The rounding right shift remains ties away from zero.
- TOSA `RESCALE` rounding attribute: `double_round` (older) → `rounding_mode` (TOSA 1.0).
- The Listing variable `col_sum` is renamed `w_sum` (per-output-channel weight sum). No glossary term changes.
- Suggested ledger rows from notes_part2.md still apply (epilogue / main loop in Ch 10, AVX-VNNI-INT8 as a mention in Ch 11).
