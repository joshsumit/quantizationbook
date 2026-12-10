# Notes — Part III Rewrite (Chapters 12–16)

Files written in full: `src/ch12_calibration_and_observers.md`, `src/ch13_post_training_quantization.md`, `src/ch14_quantization_aware_training.md`, `src/ch15_dynamic_and_mixed_precision.md`, `src/ch16_diagnosing_failures.md`. Listings are recorded in `editorial/code_manifest_part3.md`. All arithmetic was recomputed with the scripts in `/tmp/claude-1000/s/130280229267/scratchpad/p3/` (`ch12.py`, `obs.py`, `ch13.py`, `ch14*.py`, `ch15.py`). That scratchpad is temporary; move the scripts somewhere durable if they are needed.

## New concepts (proposed ledger additions)

| Concept | Home | Notes |
|---|---|---|
| outlier ratio \\(\rho = \max\lvert x\rvert / P_{99.9}(\lvert x\rvert)\\), threshold 10 | 13 | The book-wide outlier heuristic. It replaces the three old heuristics (max/median > 10, 10:1 channel ratio, p99.9/max < 0.1). Used in ch16 step 6; Part IV should reuse it. |
| round-to-nearest (RTN) as the PTQ baseline | 13 | **Conflicts with the ledger**, which homes RTN in 21. See the open questions. |
| bias absorption (one sentence, with CLE) | 13 | |
| sequential (layer-by-layer) calibration | 12 | One paragraph; points to fake quantization in 14. |
| PT2E prepare/convert flow | 13 | Also the QAT variant in 14. |
| latent weights | 14 | |
| QAT oscillation; iterative freezing | 14 | |
| observer/BN freeze schedule (three phases) | 14 | Already in the ledger as "observer freeze schedule". |
| per-token × per-channel outer-product epilogue | 15 | Uses the ch10 epilogue concept. |
| greedy cumulative search; Hutchinson trace estimator; HAWQ V1/V2/V3; HAQ | 15 | |
| three-way comparison (float / simulated / deployed) | 16 | |
| accumulated vs isolated per-layer SQNR | 16 | |
| implementation bugs: zero-point, signedness, bias scale, export (axis, transpose, FP16 scale), grid range | 16 | Not given a canonical pattern name (see the open questions). |

## Cross-references this part relies on (other writers must provide them)

- **Ch3:** the range–resolution trade-off; clipping.
- **Ch4:** restricted range [-127, 127]; exact-zero invariant; the asymmetric UINT8 Part I example (S = 0.0290196, Z = 79).
- **Ch5:**
  - per-channel axis 0;
  - per-token granularity;
  - absmax;
  - the statement that per-input-channel activation scales do not factor out of the dot product, so kernels use per-tensor activations.
- **Ch6:** the S²/12 model; SQNR and cosine.
- **Ch7:**
  - INT32 bias at \\(S_x S_w\\);
  - folding the zero-point corrections into bias;
  - **the INT32 bound of 131,071 worst-case INT8×INT8 products**. Ch16 says "Chapter 7 showed …", so ch7 must state the bound: \\(\lfloor (2^{31}-1)/16384 \rfloor = 131{,}071\\).
- **Ch8:** QDQ form; the simulated (fake-quant) graph as a representation; boundaries.
- **Ch9:**
  - multiplier M and shift n;
  - rounding-mode differences across runtimes;
  - integer add with aligned scales;
  - shared observer at merges;
  - INT16 activations;
  - compounding across depth. The old ch13 Pattern 2 amplification example moves here, per the plan; ch16 does not repeat it.
- **Ch10:** BN folding; fuse-before-calibrate; epilogue fusion.
- **Ch11:**
  - VNNI `vpdpbusd` (u8×s8, INT32 accumulation);
  - **`vpmaddubsw` INT16 pair saturation**, which the ch15 hardware note uses (\\(2 \times 255 \times (-128) = -65{,}280\\); with 7-bit activations, \\(-32{,}512\\));
  - fallback round trip;
  - capability envelope;
  - precision-boundary cost;
  - alignment and padding.
- **Ch17:**
  - transformer activation outliers (systematic channels);
  - the claim that percentile and KL calibration fail on LLMs because the large values carry signal;
  - ch16's closing bridge.
- **Ch18:** SmoothQuant as range migration between activations and weights (ch13 points to it as "the same idea as CLE").
- **Ch19:** FP8 per-token dynamic scaling. Ch15 lists FP8 hardware as NVIDIA Ada, Hopper and Blackwell, and AMD MI300 and later (fix item 22).
- **Ch20:** NF4; dequantization overhead (the latency crossover across batch sizes).
- **Ch21:** GPTQ as the scalable form of the \\(\mathbb{E}[xx^\top]\\) objective that AdaRound uses.
- **Ch23:** the strategy comparison table, including the SmoothQuant, GPTQ/AWQ, weight-only and FP8 rows, plus FP8 availability.
- **App A:**
  - PT2E / torchao locations;
  - debugging tools: the PyTorch Numeric Suite and PT2E numeric debugger, TFLite `QuantizationDebugger`, ORT `qdq_loss_debug`, TensorRT Polygraphy, `trtexec --dumpProfile --dumpLayerInfo`.

## Moved, merged or dropped

**Old ch9 (calibration):**
- The fake-quantization section moved to ch14 (its single home).
- The timeline diagram moved to ch13 as Figure 13.1, redrawn.
- The static-vs-dynamic table moved to ch15, which now holds the only copy.
- "Calibration and Validation" was folded into the "Calibration Data" subsection.
- The pattern tags (Observer Misfit, Mutable Domain, Calibration Mismatch) were dropped. Mutable Domain survives only as the explanation of why freezing is required.

**Old ch2 §6 observers:** merged into ch12. The "Figure Specifications" block was dropped.

**Old ch10 (PTQ):**
- The 24-layer sensitivity bar chart and the PTQ flowchart were dropped. Sensitivity analysis lives in ch15, and the next-step logic is now the prose section "Choosing the Next Step".
- The per-channel outlier example was rebuilt under per-tensor scales.
- The "Failure Signals" lists were dropped.

**Old ch11 (QAT):**
- The PTQ-vs-QAT single-weight example and the hand-waved two-layer end-to-end example were replaced by one computed toy, built around loss. It has no rounding ties, shows one real STE step, and runs to convergence, which exposes oscillation.
- The ResNet/BERT/70B QAT-cost numbers were dropped because they were inconsistent across chapters.
- "QAT Is Static Quantization" was folded into "From QAT to Deployment".

**Old ch12 (dynamic and mixed precision):**
- The 70B / bandwidth digression was dropped (it lives in ch1); this covers fix item 19.
- "Dynamic precision selection" was dropped.
- The strategy table moved to ch23. Ch15 keeps only the PTQ, dynamic, mixed and QAT rows.
- The decision checklist was folded into "Choosing Among the Remedies".

**Old ch13 (diagnosis):**
- Patterns 2 and 5 were merged into Merge Scale Mismatch, with a new residual-add example (S = 0.0315 / 0.00394 → 0.0354, 19.1 dB).
- The unsourced 350M table was dropped.
- The "Transformer-Specific Failure Characteristics" bridge was reduced to the ch16 closing paragraph.
- The GELU latency arithmetic was redone like for like: three extra kernels per site against native epilogue fusion, 360 µs, 18% of 2 ms, labelled illustrative.

**Old ch4 failure table:** its names were mapped as follows.

| Old name | New name |
|---|---|
| Silent Fallback | Silent Fallback |
| Residual Ghost | Merge Scale Mismatch |
| Numerical Explosion | Numerical Overflow |
| Throughput Collapse | Covered as a symptom; see the open questions |
| Outlier Explosion | Resolution Collapse |

## Fix-list items addressed

| Item | Where | What changed |
|---|---|---|
| 16 | ch12 | The observer example uses the 99.99th percentile consistently and UINT8 asymmetric (255 steps). The variance test is explicitly symmetric INT8, so a 5% scale change is 6.35 steps at code 127. The exceedance example now has saturation ≥ exceedance (the old numbers had saturation < exceedance, which is impossible). |
| 17 | ch14 | The STE limits are ordered: plain STE at the clamp, then clipped STE giving no range signal, then oscillation; learnable scales follow. |
| 18 | ch14 | \\(\partial y/\partial \hat w = x\\) is explicit, with x = 1.5. |
| 19 | ch1 | Dropped from Part III; ch1 owns the corrected 70 GB and batched-decode statement. |
| 20 | ch15 | The dynamic-cost example states MAC = 2 ops. |
| 21 | ch15 | The sum of individual drops is neither an upper nor a lower bound, with an illustrative example (sum 6.73 vs combined 4.5). |
| 22 | ch15 | FP8 hardware now lists Ada, Hopper, Blackwell and MI300. The table moves to ch23, which must carry the fix too. |

Review errors fixed:
- **Old ch10:** the weak example; the three heuristics; the misuse of pattern names.
- **Old ch11:**
  - the "error within S/2" claim was removed;
  - the module names were updated (`FakeQuantize`, `_LearnableFakeQuantize`);
  - BN during QAT was added.
- **Old ch13:**
  - the naming conflicts;
  - the unfenced tree, now Figure 16.1;
  - overflow and throughput coverage;
  - SQNR diffing and bisection were added;
  - zero-point, bias and export bugs were added.

All math uses `\\( \\)` and `\\[ \\]`. `mdbook build` renders the five chapters with no stray single-backslash delimiters.

> **Note:** Running `mdbook build` with `create-missing` enabled created stub files for `ch23_choosing_a_strategy.md` and `appendix_d_glossary.md`, because they were not written yet. I deleted both stubs straight away. The `book/` output directory was regenerated.

## Open questions

1. **RTN home.** Ch13 defines round-to-nearest as the PTQ baseline (it is needed for AdaRound), but the ledger homes RTN in ch21. Either move the RTN home to ch13, which I recommend, or have ch13 use a gloss with a pointer.
2. **"Throughput Collapse" is not in the ledger.** Ch16 treats misaligned-shape slowdowns as "slow kernel selection", an unnamed class that shares Silent Fallback's symptom. Decide whether to add a fourth runtime pattern.
3. **Implementation bugs are unnamed.** These are zero-point, signedness, bias scale and export axis bugs. Ch16 groups them as "implementation bugs" in the tree and the text. A canonical name (for example "Export Mismatch") would let ch23 and chapters 24–25 refer to them.
4. **Claims to verify in the code and fact pass:**
   - the PT2E module paths (`torch.ao.quantization.quantize_pt2e` vs `torchao.quantization.pt2e`) and `torch.export.export` vs `export_for_training`;
   - that the x86 Inductor default config uses a histogram observer for activations;
   - that PyTorch dynamic Linear uses `reduce_range=True` on x86;
   - the ORT `DynamicQuantizeMatMul` fusion;
   - the TensorRT guidance of about 500 calibration images;
   - Nagel 2019 (MobileNetV2 per-tensor INT8 recovered to within about 1 point by CLE + bias correction);
   - AdaRound (4-bit ResNets within about 1 point);
   - LSQ (4-bit ResNets close to FP);
   - Gemma 3 QAT checkpoints;
   - PyTorch's QAT tutorial schedule (BN freeze after 3 epochs, observers after 4 of 8).
5. **Ch14 toy outcome.** In the toy, QAT ends no better than bias-corrected RTN (oscillation, then freezing), while the best grid solution, (2, 3) with a re-fitted bias, is 3.5× lower again. The text presents this honestly as a property of a two-weight deterministic case. A reviewer may prefer a toy where QAT wins outright; I could not find a natural two-weight case where it does.
6. **Ch15 uses "prefill-sized" and "decode token".** These rely on the ch1 gloss, as the ledger allows.
