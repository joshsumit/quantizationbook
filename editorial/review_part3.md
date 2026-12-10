# Review — Part III (Chapters 12–16), tag `part3`

The recomputation scripts are in `/tmp/claude-1000/s/130280229267/scratchpad/review_part3/`: `verify_part3.py`, plus copies of the writer's `p3/*.py`, which were re-run. The observer table, the QAT toy (2000 steps, about 1560 flips, final loss 3.4e-4, iterative freezing reaching 1.01e-4), the AdaRound and CLE examples, the per-token example, the deployed-layout table and all Ch16 arithmetic were reproduced exactly.

## Changes per chapter

**Ch12**
- The opening bridge now names Chapter 11, which is the actual previous chapter.
- An orphan one-sentence paragraph was merged into the paragraph before the table.
- MinMax example: "44 of the 256 codes / 212 codes" became "44 of the 255 steps / 211 steps" (fix-list item 16 consistency).
- "MinMax loses 3 dB to every clipping observer" was false, because the 99.9th percentile is worse than MinMax. It now reads "to the MSE, KL and 99.99th-percentile observers".
- The TensorRT entropy calibrator is now described as the recommended calibrator of TensorRT's implicit INT8 workflow (`IInt8EntropyCalibrator2`), deprecated since TensorRT 10.1 in favour of explicit QDQ. It previously said "default".
- The Ch17 forward claim was softened. Ch17 does not discuss percentile or KL calibration. The sentence now says that the outlier channels carry signal the model relies on, so clipping observers damage LLMs.
- The "500 images" claim is now attributed to NVIDIA's TensorRT guidance.

**Ch13**
- **RTN definition** generalised for Ch20 and Ch21: \\(q = \mathrm{clamp}(\mathrm{round}(w/S), q_{\min}, q_{\max})\\), where S is the per-channel scale here and the per-group scale in Ch20, and the code range depends on the format. The definition adds that RTN needs no data and is the reference baseline.
- **Bias absorption** now has a proper paragraph with a bold definition: \\(c_i = \max(0, \beta_i - 3\gamma_i)\\), \\(b_1 - c\\), \\(b_2 + W_2 c\\) (Nagel 2019).
- The CLE paragraph was split into two.
- CLE result is now precise: MobileNetV2 per-tensor INT8 goes from 0.1% to 71.2% against 71.7% float. It previously said "within about one point".
- AdaRound:
  - The cost "a few minutes per layer" was wrong and was replaced by the paper's figures: 10k iterations per layer, about 10 min for the whole ResNet-18 on one GPU.
  - Results now carry numbers: ResNet-18 W4 at 68.7 against 69.7 FP, with RTN at 24.0.
  - "Factor of 17" became "about 18" (the exact ratio is 17.6).
- Outlier-ratio paragraph:
  - "1 element in 4096" became "1 of every 4096 elements, fewer than the 0.1% the percentile excludes".
  - The bulk-steps statement was clarified.
- Removed the unsupported claim that "every target does [per-tensor] for depthwise convolutions on older toolchains".
- Primes inside math now use `^{\prime}` (in \\(W_1'\\), \\(b_1'\\), \\(W_2'\\) and \\(b'\\)).

**Ch14**
- The LSQ result now carries numbers: ResNet-18 W4A4 at 71.1% against 70.5% FP.
- The PyTorch tutorial schedule was reworded to the verified form: batch norm frozen after 3 epochs and observers after 4. The unverified "eight epochs" was dropped.
- An orphan sentence ("The STE is a heuristic…") was merged into the following paragraph.

**Ch15**
- **Hessian (Terminology 4):** the text now states explicitly that this is the Hessian of the *task loss* with respect to one layer's flattened weights. It states the near-zero-gradient assumption behind \\(\tfrac12\Delta w^\top H\Delta w\\) and contrasts this Hessian with the label-free layer-wise \\(\mathbb{E}[xx^\top]\\) of Ch13 and Ch21. The mixed \\(\Delta W\\)/\\(\Delta w\\) notation was also fixed.
- The hardware note re-explained the `vpmaddubsw` arithmetic that Ch11 homes, including `reduce_range`. It is now a two-sentence back-reference.
- The dynamic-cost example was re-based on Ch1's H100 figures (1,979 dense INT8 TOP/s, 3.35 TB/s). That gives a GEMM time of 34.7 µs, traffic time of 7.5 µs and an overhead of about 22%. The old figures were an unattributed 600 TOPS and 2 TB/s, giving 11%. The Summary was updated from "a tenth" to "a fifth".
- ORT fusion wording corrected. `MatMulInteger` + rescale first fuses into `MatMulIntegerToFloat`; the `DynamicQuantizeMatMulFusion` graph transformer then fuses `DynamicQuantizeLinear` with it into the `DynamicQuantizeMatMul` contrib op.
- HAQ now says it uses hardware-simulator latency and energy feedback. It previously said "measured on the target device".
- An orphan paragraph was merged.

**Ch16**
- Taxonomy table: the Distribution Mismatch background now cites Chapter 6 (Terminology 5).
- The Cumulative Rounding Noise bullet now points back to Ch9's four-layer chain in one sentence and does not re-derive it.
- Numerical Overflow: "Chapter 7 showed … 131,071 worst-case INT8×INT8 products" did not match Ch7, which states 65,793 UINT8×INT8 and 133,144 restricted INT8×INT8. It now cites 65,793 UINT8 × INT8.
- Signedness bug: "Half the values flip sign" was wrong in general. It now says that every code above 127 reconstructs 256S too low and codes at or below 127 are exact.
- Bias-scale bug: the direction is now stated correctly. The stored integer is \\(S_x\\) times the correct one, which is 34.5× too small.

## Fix-list items

| Item | Status |
|---|---|
| 16 | Verified. The 99.99th percentile is used consistently. UINT8 has 255 steps and symmetric INT8 uses code 127. Saturation ≥ exceedance. Arithmetic recomputed. |
| 17 | Verified. Ch14 orders the limits as plain STE at the clamp, then clipped STE giving no range signal, then oscillation, then LSQ/PACT. |
| 18 | Verified. \\(\partial y/\partial\hat w = x = 1.5\\) is explicit. The update 0.34 → 0.3475 → 0.355 → code 4 is correct. |
| 19 | Verified absent from Part III (Ch15 has no 70B or prefill-batch digression). Ch1 owns it. |
| 20 | Verified. MAC = 2 ops is stated in Ch15. The numbers were re-based on H100 (see above). |
| 21 | Verified. "No guarantee in either direction"; the sum is 6.73 and the robust subset sums to 0.53. |
| 22 | Verified. Ch15 lists Ada, Hopper, Blackwell and MI300. |
| Old ch10 → Ch13 review errors | Verified. The weak per-channel example was rebuilt under per-tensor; one outlier heuristic is used; there are no pattern names; CLE, bias correction, AdaRound, first/last layers and code were added; the order is now process → applicability → limits. |
| Old ch11 → Ch14 review errors | Verified. The ties were removed (the toy has no ties, and 3.5 → 4 under RNE is stated); the S/2 claim was removed; the example is rebuilt around loss; BN, LSQ/PACT, the freeze schedule, conversion pitfalls and LLM-QAT were added. |
| Old ch13 → Ch16 review errors | Verified. One taxonomy with consistent names; the tree is fenced; Patterns 2 and 5 are merged; Overflow is covered; FPN is spelled out; there is one diagnostic order. |

**Sequential calibration and bias absorption (notes_part3):**
- Both were already in the text. Sequential calibration is in Ch12, "The Calibration Process", third practical detail. Bias absorption was a single italic clause in Ch13.
- Bias absorption is now a defined paragraph. Sequential calibration was left as one glossed paragraph, which is adequate for its scope.
- Both can go into the ledger: sequential calibration → 12, bias absorption → 13.

**Canonical failure names in Ch12–15:** a grep for all 14 names returns zero hits.

## Facts verified online

- **PT2E:**
  - `prepare_pt2e`, `convert_pt2e` and `prepare_qat_pt2e` live in `torch.ao.quantization.quantize_pt2e` (PyTorch ≤ 2.6) and in `torchao.quantization.pt2e.quantize_pt2e` in current torchao. Graph capture is `torch.export.export(...).module()`. Sources: torchao PT2E PTQ and QAT tutorials; Debian PyTorch 2.6 source.
  - The X86InductorQuantizer default uses `HistogramObserver` with UINT8 per-tensor affine activations and `PerChannelMinMaxObserver` with INT8 per-channel symmetric weights. Source: torchao `x86_inductor_quantizer.py`.
  - The Ch13 note is accurate.
- **PT2E QAT tutorial:** `num_batch_norm_update_epochs = 3`, `num_observer_update_epochs = 4`. BN is frozen by setting arg 5 (`training`) of the batch-norm nodes to False and calling `recompile()`, which matches Listing 14.3 and the manifest helper.
- **quantize_dynamic:** `torch.ao.nn.quantized.dynamic.Linear.forward` calls `linear_dynamic(..., reduce_range=True)` for version ≥ 4 (PyTorch source).
- **ONNX DynamicQuantizeLinear:**
  - scale = (max(0, max x) − min(0, min x)) / 255; zero-point = saturate(round(qmin − min/scale)); ties to even; UINT8 output (onnx.ai).
  - The ORT `DynamicQuantizeMatMulFusion` transformer exists (onnxruntime source).
- **LSQ (Esser et al. 2020):**
  - The three-case gradient is confirmed.
  - g = 1/√(N·Q_P), and the initialisation is 2⟨|v|⟩/√Q_P.
  - ResNet-18 W4A4 reaches 71.1 against 70.5 FP.
- **PACT (Choi et al. 2018):** α is a learned activation clipping level (abstract). The L2 regulariser on α and the weight-quantization detail were not re-read in the full text, because ar5iv was empty. They are standard and were left as written.
- **AdaRound (Nagel et al. 2020):**
  - ζ = 1.1 and γ = −0.1.
  - Runs use 10k iterations, batch 32 and 1024 images.
  - ResNet-18 W4: 68.71 against FP 69.68 and Nearest 23.99. ResNet-50 W4: 75.23 against 76.07 and 35.60.
  - About 10 min for ResNet-18 on a 1080 Ti.
- **CLE / DFQ (Nagel et al. 2019):**
  - MobileNetV2 per-tensor INT8: 0.12% baseline, 69.91 with CLE, 70.92 with CLE+BA, 71.19 with full DFQ, against 71.72 FP32.
  - Bias absorption uses c = max(0, β − 3γ).
- **HAWQ:**
  - V2 (NeurIPS 2020) uses the average Hessian trace, not the top eigenvalue that V1 used.
  - V3 (Yao et al., arXiv 2011.10680) chooses bit precision by ILP under memory and latency constraints.
- **TensorRT entropy calibrator:**
  - `IInt8EntropyCalibrator2` was the preferred calibrator and is required for DLA; it was deprecated in TensorRT 10.1 (NVIDIA API docs).
  - The "about 500 images for ImageNet" figure is quoted from the TensorRT docs in an NVIDIA developer-forum thread. I did not find the primary page.
- **Not re-verified online, kept from memory:** the 2048 bins / 128 levels in Migacz 2017; the PyTorch `HistogramObserver` L2 search; the `MovingAverageMinMaxObserver` default of 0.01; the Gemma 3 QAT checkpoints; EfficientQAT; LLM-QAT. All are standard and consistent with my knowledge.

## Issues in other files

1. **ch17_transformer_challenges.md.** Ch12 used to claim that Ch17 "shows … percentile and KL calibration fail on large language models". Ch17 contains no such statement. I softened Ch12. Optionally, Ch17 could add one sentence near "Systematic Outlier Channels" on why clipping observers hurt LLMs.
2. **ch20_weight_only_and_groupwise.md:29, 189.** This is already in review_inputs. Ch20 uses 2.0 TB/s; Ch15 now uses Ch1's H100 3.35 TB/s and 1,979 TOP/s, so Ch20 is the outlier.
3. **ch21_gptq_awq.md:9.** It says "Chapter 13 defined RTN for per-channel INT8 weights". Ch13 now defines RTN generally, with any scale and any code range. The sentence is still correct, but it could read "Chapter 13 defined RTN; here the scale is per group".
4. **ch09_requantization.md:248.** "avoiding clipping, whose errors are an order of magnitude larger than rounding errors" is a sweeping claim. It is true only for clipped values that lie well outside the range. Suggest "whose errors can exceed a rounding error by orders of magnitude".

## Glossary-relevant changes (Appendix D)

- **Round-to-nearest (RTN):** now defined generally in Ch13 as \\(q = \mathrm{clamp}(\mathrm{round}(w/S), q_{\min}, q_{\max})\\) per weight, independently, with no data.
- **Bias absorption** (Ch13, new defined term): move a per-channel offset \\(c\\) that a ReLU's input almost always exceeds from \\(b_1\\) into \\(b_2\\) via \\(W_2 c\\), which shrinks the intermediate activation's range.
- **Sequential calibration** (Ch12): calibrate layer by layer with the upstream layers already fake-quantized.
- **Hessian (Ch15 sense):** the Hessian of the task loss with respect to one layer's weights, used by HAWQ. It is distinct from the layer-wise reconstruction matrix \\(\mathbb{E}[xx^\top]\\) / \\(2X^\top X\\) of Ch13 and Ch21.
- **Entropy (KL) calibrator:** the description should say "TensorRT's recommended implicit-INT8 calibrator (deprecated in TensorRT 10.1)", not "default".
