# Review Report — part4a (Chapters 17, 18, 19, 23)

Recomputation scripts: `/tmp/claude-1000/s/130280229267/scratchpad/review_part4a/` (`ch17.py`, `ch18.py`, `ch18b.py`, `ch19.py`, `ch19b.py`).

## Changes per chapter

### Chapter 17
- **Terminology 1:** Renamed the Listing 17.1 statistic (largest channel max / median channel max) to **channel outlier ratio**. Defined it in "Measuring Outliers" and related it to Chapter 13's \\(\rho = \max|x|/P_{99.9}\\). Renamed the listing key `ratio` to `ch_ratio`, and the follow-up sentence now says "channel outlier ratios".
- **Terminology 3:** Replaced the re-derivation of the axis rule (the paragraph after the worked table) with a short back-reference to "the axis rule of Chapter 5" that restates the result.
- **WxAy:** Added a `> **Note:**` after the WxAy table. On Qualcomm Hexagon stacks, "W4A16"/"W8A16" means INT16 integer activations; the note points to Chapter 23.
- LayerNorm paragraph: rewrote the rhetorical "Nothing in the operation constrains a column" as an affirmative statement.
- Glossed RoPE (one clause, pointer to Chapter 22) at its first use.
- Long-context softmax example: the old figures (4,090 zeros, 21.5% lost) depend on the logit spread and could not be reproduced exactly. The scratchpad gives 4,077–4,095 zeros and 11–23% lost, depending on the logit standard deviation. The text now reads "all but a handful … about a fifth of the total probability disappears".

### Chapter 18
- **Terminology 3 (related):** The W8A8 baseline is now attributed to the axis rule of Chapter 5, where it had been "Chapter 17 derived". The per-column weight-scale remark now cites the axis rule.
- **Terminology 6:** α is called "migration strength" throughout, which matches Appendix C. No change was needed.
- **QuaRot correction (verified against the paper, arXiv 2404.00456):** QuaRot applies **three** online Hadamards: before down_proj, across heads before o_proj (the per-head part is fused into W_v/W_o), and on Q/K after RoPE. The text had said two. I fixed the text, the comparison table and the Summary. I also generalized the description of non-power-of-two widths: the paper's rule is \\(d = 2^n m\\) with a Kronecker construction, and 14,336 = 28 × 512 is now given as an example only.
- SmoothQuant α values are now quoted from the paper: 0.5 for OPT/BLOOM, 0.75 for GLM-130B, and 0.8–0.9 for the Llama families.
- Fold reasoning (review item) is **verified correct and kept**:
  - The o_proj input is linear in V. Row c of W_v → columns of W_o, with 1,024 free factors under GQA.
  - The down_proj input is \\(\mathrm{SiLU}(\cdot)\odot\) (the up_proj output), which is linear in up_proj. Row c of W_up → column c of W_down.
  - In a GELU MLP, FC2's input comes after a non-homogeneous nonlinearity, so it has no fold target.
- Style: rewrote "Nothing moves from one operand to the other" affirmatively. Merged the orphan "three limits" sentence into the next paragraph. Glossed GPTQ and AWQ at their forward mentions.

### Chapter 19
- **Terminology 3:** Both axis-rule mentions (per-row scaling and block-wise scaling) now credit Chapter 5. They had credited Chapter 17.
- **Gaudi (verified):** Gaudi 2 reserves the top E4M3 exponent, so its range is ±240. Gaudi 3 reaches ±448.
  - Added a sentence to the FN/FNUZ section.
  - Split the hardware-table row into Gaudi 2 and Gaudi 3.
  - Extended the closing table sentence: checkpoints moving between vendors or generations need their scales recomputed.
- Added Blackwell to "GPUs implement OFP8". Changed "FP8 is a datacenter feature" to "a GPU and data-centre accelerator feature", because Ada and Blackwell consumer GPUs also have FP8.
- Rewrote a contrastive sentence ("it does not double the step size …") affirmatively. Clarified "magnitude 240 before scaling" to "magnitude 240 in FNUZ". Removed "Consider again": the 16-element slice appears nowhere else. Merged the orphan "listing agrees bit for bit" sentence into the listing lead-in.

### Chapter 23
- Corrected the count: Resolution Collapse appears in **five** rows of the LLM symptom table, reached by four routes (the down_proj row is the channel route).
- XNNPACK attribution: "Arm's XNNPACK and torchao on x86" became "XNNPACK on Arm CPUs and torchao on x86 CPUs". XNNPACK is Google's library; its QD8×QC4W kernels are verified, and so is torchao's DA8W4 (`Int8DynamicActivationInt4WeightConfig`, X86 CPU).
- "INT16 at about half the INT8 rate" **could not be verified**. I softened it to "at a lower arithmetic rate than INT8".
- Hexagon block-wise INT4: named Qualcomm's mechanism, LPBQ (verified in the AIMET docs), with a one-clause description. Reordered the sentence so that "AdaRound serves the same purpose" still refers to AWQ/GPTQ.
- The ρ = 100 INT16 example now names \\(\rho\\) (Chapter 13) and the code counts (2.6 of 255; 655 of 65,535; 48 dB, all recomputed). The LLM table's first check now reads "Channel outlier ratio … Listing 17.1".
- GPU walkthrough: added one sentence. The decode bounds count all weight bytes, embedding included, as Chapter 22 does, so they overstate the time by at most 0.3 ms. The NPU walkthrough excludes the embedding, so the two treatments are now explicit.
- Glossed K-quants with a pointer to Appendix A. Merged the orphan opening sentence of "Three Questions". Rewrote "no technique is free".
- **Matrix check:**
  - The 14 rows match Chapter 16's 14 canonical names exactly and in order.
  - The entries agree with the claims in Ch13–22. Specific checks: FP `−` for Rounding Noise (1/14 vs 1/127); FP `−` for Numerical Overflow (non-saturating casts); WO `+` across activation patterns; Grid `−` for Dequantization Overhead (small groups, Ch20); OAR `−` for Dequantization Overhead (act-order g_idx, Ch21); SQ/OAR `−` for Calibration Drift (Ch18, Ch21).
  - Counts confirmed: seven `+` for Resolution Collapse, the most of any row, and one `+` for Broad Sensitivity.

## Fix-list items
- **23** LayerNorm axis (per token, across channels) and outlier location (X before W): **verified**.
- **24** Softmax:
  - the fixed UINT8 1/256 grid is consistent;
  - codes [0,1,1,3,8,38,90,115] **recomputed and correct**;
  - long-context numbers softened (see Chapter 17).
- **25** Smoothing cost on per-output-channel rows: the table is **recomputed and exact**, all 5 α rows. Further checks:
  - \\(50^{0.7}=15.46\\), \\(s=30.9\\), 1.62 and 3.09 are all correct;
  - the degenerate Layer B is removed;
  - a reproduction of the synthetic α sweep gives 8.43/3.45/2.26/2.12/2.51/4.03/6.88% and 1.48/1.29/1.24/1.23/1.24/1.31/1.44%, which matches the table within its rounding.
- **29** Ch19 FP8 checks:
  - FN/FNUZ table **verified** by enumerating the bit patterns and against `torch.finfo`: 448/240/57,344/57,344; 2^-6/2^-7/2^-14/2^-15; 254/255/248/255 finite codes; the FN→FNUZ ratio is exactly 2.
  - 1.0625 is absent; 0.91 → 0.9375 and 0.352 → 0.34375 are correct.
  - Code counts 5 vs 161 are correct; 95 E4M3 codes lie below 0.25 at scale 1/128; MAE 0.120 vs 0.011 is correct.
  - SmoothQuant is described as W8A8; loss scaling has been replaced by amax scaling.
  - PyTorch casts confirmed non-saturating: 500 → NaN, 70,000 → inf in E5M2.
  - Delayed-scaling example (616) is correct.
  - MXFP4 example (MSE 0.302) and NVFP4 example (MSE 0.194, max error 1.2) recomputed and correct.
  - The SQNR table is consistent with a re-run. Its absmax/std and INT8 SQNR depend on the random draw but follow the 6 dB-per-doubling relation; E4M3 stays at about 31.6 dB.

Other recomputed figures, all correct:
- **Ch17:** the worked per-tensor/token/channel table (every cell); parameter counts (218,103,808 per layer; 6.98B; 1.05B; 81% MLP); 0.0235 nats; attention break-even T = 26,624; SiLU minimum −0.278 at −1.28; GELU minimum −0.170 at −0.75.
- **Ch18:** the Hadamard example (norm 12.08; max 5.34; steps 0.094 → 0.042); the 4096-wide rotation (ratio 32.9 → 3.5; INT8 8.6% → 0.8%; INT4 67% → 14%).
- **Ch23:**
  - roofline: ridge points 295/590, 74 tokens, 3.88×;
  - walkthrough: all GPU and NPU table values, including 84.8 GB, 25.3 ms, 28.9 ms, 4.6 GB, 4.125 GB, 68.7 ms, 14.5 tokens/s, 256 MiB and 4.5 ms;
  - perplexity: 5.47 → 5.58 for 0.02 nats; 0.9 → 0.33 probability.

## Facts verified online
- **Gaudi 2 E4M3 ±240 vs Gaudi 3 ±448:** Lee et al., 2025, "Faster Inference of LLMs using FP8 on the Intel Gaudi" (arXiv 2503.09975).
- **AMD MI350/MI355X (CDNA 4):** OCP FP8, MXFP8, MXFP6 and MXFP4 in hardware (AMD product pages; ROCm MI350 microarchitecture docs). MI300 uses FNUZ: established, no change.
- **NVFP4:** E2M1 elements, an E4M3 scale per 16 elements, and an FP32 per-tensor scale of amax/(448·6); 4.5 bits per element (NVIDIA Technical Blog "Introducing NVFP4"; Transformer Engine NVFP4 docs).
- **OCP MX v1.0 (Sept 2023):** block of 32 with an E8M0 shared scale for MXFP8/6/4 and MXINT8 (OCP MX spec listing; Rouhani et al. 2023; TE MXFP8 docs).
- **QuaRot online Hadamard placements, Kronecker rule and Llama-2-70B result** (≤0.47 perplexity loss, 99% zero-shot): Ashkboos et al., 2024.
- **SmoothQuant α values and smoothed layers:** Xiao et al., 2023 (arXiv 2211.10438v7).
- **XNNPACK QD8-QC4W** (dynamic INT8 activations with INT4 weights; Arm Learning Paths / KleidiAI integration) and **torchao `Int8DynamicActivationInt4WeightConfig` on X86 CPU** (torchao docs; PyTorch blog on Intel CPU inference).
- **Qualcomm LPBQ** (blockwise INT4 weight encodings expanded onto a per-channel grid): AIMET documentation.
- **Kurtic et al., 2024**, arXiv 2411.02355, and **Dutta et al., 2024**, arXiv 2407.09141 (NeurIPS 2024; flips and KL): both titles and IDs correct.

**Not verified:**
- INT16 activations at "about half" the INT8 rate on Hexagon. No public source gives this; the text is softened.
- QuaRot's exact Hadamard factor for 14,336. The paper gives only the general rule; the text now presents 28 × 512 as an example.
- Sun et al.'s "thousands of times larger than the median". The paper cites up to roughly 10^4×, so the text is kept, as it is conservative.

## Issues in other files
1. **`editorial/code_manifest_part4a.md`, Listing 17.1 row:** "the max/median outlier ratio". Change it to "the channel outlier ratio (max/median channel absmax, key `ch_ratio`)".
2. **`src/appendix_d_glossary.md`:**
   - Add an entry: "**Channel outlier ratio**: largest per-channel absmax of a linear layer's input divided by the median per-channel absmax, measured by Listing 17.1; a per-channel relative of the outlier ratio \\(\rho\\). (Chapter 17)"
   - Add an LPBQ entry if Appendix D covers vendor terms (Chapter 23).
3. **`src/appendix_d_glossary.md:463` (QuaRot):** it could name the three online transforms (before down_proj, across heads before o_proj, and on Q/K).
4. **`src/appendix_c_notation_and_conventions.md:54`:** the WxAy definition says W4A16 means 16-bit floating-point activations. Add "(on Qualcomm NPU stacks, A16 denotes INT16 activations; Chapter 17)".
5. **`src/appendix_a_tools_and_runtimes.md:55`:** the AMD Instinct row mentions only E4M3FNUZ on MI300. Add that MI350/MI355X uses OCP E4M3FN/E5M2 plus MXFP8/6/4.
6. **`src/ch22_kv_cache_quantization.md:50`:** the decode-step bound counts the full 16.1 GB of weights, embedding included, although the embedding lookup reads one row. This is consistent with Ch23 as now annotated, but a footnote-level clarification would match the Ch23 NPU walkthrough.
7. **Book-wide Further Reading style is mixed.** Ch5, Ch23 and others use "Author, X., et al. (2021). *Title.*"; Ch17–19 use "Author et al., 2022. "Title."" The style guide should pick one.

## Glossary-relevant changes
- New term: **channel outlier ratio** (Chapter 17). It is distinct from the Chapter 13 **outlier ratio \\(\rho\\)**.
- **QuaRot** now has three online Hadamard placements.
- **Gaudi 2 E4M3 range (±240)** is a third E4M3 behaviour, distinct from E4M3FN (448) and E4M3FNUZ (240, bias 8).
- **LPBQ** (low-power blockwise quantization, Qualcomm) is mentioned in Chapter 23.
- **α** stays "migration strength" (SmoothQuant) in Chapter 18, consistent with Appendix C.
