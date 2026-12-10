# Review — Part V, Chapter 24 (Qualcomm), tag `part5_qcom`

Scope: `src/ch24_qualcomm_deployment.md`, `editorial/code_manifest_part5_qcom.md`, the 16-bit-activation passage of `src/ch09_requantization.md`, the matching entries in `src/appendix_d_glossary.md`, and the Qualcomm citation line of `src/ch23_choosing_a_strategy.md`. Ch24 is now about 7,900 words (it was 7,614 after the rewrite).

## Changes

### Ch24
- **16-bit activations.** The text now says that QNN's default schema is unsigned asymmetric, so activations become UINT8/UINT16 codes with an offset, and that HTP guidance recommends asymmetric activations. It adds that HTP operator definitions also accept signed 16-bit, selected with `--act_quantizer_schema`. W8A16 is now described as the asymmetric counterpart of TFLite's symmetric 16×8 mode (Ch9). The old text called it "the 16×8 mode of Chapter 9". "Levels ×256 at roughly half the INT8 rate" became "257× the steps, at a lower arithmetic rate": the half-rate figure is unverified, and this matches Ch23.
- **INT16 weights.** Added A16W16 (selected SoCs, convolution-type operators), the symmetric requirement and the 0x8000–0x7F7F code limit with `--restrict_quantization_steps`, both in the data-types paragraph and in the Sensitivity section.
- **Converter-only path.** Replaced the vague observer list with the real `--act_quantizer_calibration` / `--param_quantizer_calibration` values (min-max, sqnr, entropy, mse, percentile). Added the `--enable_float_fallback` alternative for complete AIMET encodings.
- **Context-binary portability.** "A V75 binary does not load on a V73 device" became the documented "indeterminate results on a different HTP arch".
- **VTCM.** "Byte count in multiples of 64 KiB" became the documented `vtcm_size`, available from V81. The 8 MB device log is now marked unofficial. "The weight exceeds an 8 MB VTCM" became "fills an 8 MiB VTCM" (the weight is exactly 8 MiB).
- **Profiling.** `--reader libQnnHtpProfilingReader.so` is not in the tool docs, so I removed it. The default reader writes CSV, and the prose now mentions HTP reader libraries such as optrace.
- **Op packages.** The made-up interface-provider name became a placeholder, plus the documented naming rule `<package_name><backend>InterfaceProvider`.
- **adb block.** Fixed the input-list path: it now uses the pushed `calib/` directory.
- **Restored lost value.** Added a host-side CPU-backend reference run of the float DLC (`qnn-net-run` with `libQnnCpu.so` + `libQnnModelDlc.so --dlc_path`), which was in the original's QNN workflow. Added layout operators (transposes, gathers) to the latency triage order, from the original's DDR-spill section. Added that AI Hub compile jobs accept an AIMET export directory.
- **AI Hub.** Removed `submit_compile_and_quantize_jobs`, which I could not verify. Glossed AdaScale.
- **Dates.** QAIRT 2.52 was released in October 2026, not November (fixed in Table 24.1 and the text).
- **Style.** "Universally called" became "commonly called". Replaced the cross-section "above" with Section references. Glossed DLC at first use. Removed two unsourced frequency claims ("roughly by frequency", "produces most … reports").
- Recomputed every number with no errors found: S = 0.018659, Z = 114, q = 6974, threshold pixel 3; 65/255 = 0.255 giving about 24 codes; KV 65,536 B/token and 256 MiB; 68.7 ms; tile sizes 1 MiB, 8 MiB, 512 KiB and 128 KiB with a 2.25 MiB double buffer; Part I S = 0.0290196, Z = 79.

### Ch9 (16-bit activation passage and Summary sentence)
The passage now separates the two encodings. TFLite's 16×8 mode uses symmetric INT16 with zero-point 0. Qualcomm's A16W8/W8A16 defaults to asymmetric UINT16 with an offset. I added the UINT16 numbers: step 22.7205/65,535 = 0.000347, 257× finer than UINT8, and an INT32 bound of 258 worst-case terms against 516 for INT16. The generic hardware sentences now say "16-bit activations", and the Summary sentence matches.

### Appendix D
- "INT16 activations" now gives the runtime-dependent encoding (TFLite symmetric INT16; Qualcomm UINT16 with an offset by default) and cites Chapters 9 and 24.
- "WxAy notation" now reads "16-bit integer activations, UINT16 with an offset by default" and cites Chapters 17 and 24.

### Ch23
- I split the combined Qualcomm/NVIDIA Further Reading line. The Qualcomm entry now uses Ch24's style: `Qualcomm. (2026). *Qualcomm AI Runtime SDK (QAIRT): QNN HTP Backend, Tools and Migration Guide*. Documentation.` The NVIDIA text is unchanged.

## Checks
- **Old numbering.** All Chapter references in Ch24 map to new numbers. No old-numbered reference remains (checked against chapter_remap.md).
- **Failure names.** Canonical names are used exactly.
- **Command blocks.** Every block is ≤ 15 lines and preceded by a sentence. Listings are ≤ 25 lines, numbered 24.1–24.4, and match the manifest.
- **Math and rules.** All math uses `\\( \\)`/`\\[ \\]`, and there are no `---` rules.
- **Bridges.** The opening bridges from Ch23's Summary. The Summary bridges to Ch25, whose opening picks it up.
- **Re-explanation.** None remains beyond one-sentence back-references to Ch4, Ch7, Ch9, Ch12–16, Ch20 and Ch22. LPBQ has no other home, so its formula stays in Ch24.
- **Dropped list.** The writer's dropped list checks out against the original (`decc8f7`). The removed C++ VTCM API, the Kotlin and Python wrappers, the CLI flags `--vtcm_mb`/`--optimization_level`/`--enable_vtcm_limit_from_context`, and the made-up compiler log messages are not in the current docs. The three items restored are listed above.

## Facts verified online (December 2026)
- **QAIRT migration guide** (Qualcomm docs 80-63442-10, last published 9 Nov 2026): `qnn-net-run`→`qairt-net-run`, `qnn-context-binary-generator`→`qairt-dlc-prepare`, `libQnnHtp.so`→`libQairtHtp.so`, model.so not accepted, ION→DMA-BUF, `--retrieve_context`→`--input_context_binary`.
- **QAIRT revision history:** 2.52.0 released October 2026. No deprecation of the `qnn-` tools.
- **QNN tools reference** (QAIRT 2.44 docs mirror):
  - `qairt-converter` and `qairt-quantizer` flags: `--act_bitwidth` 8/16, `--weights_bitwidth` 4/8/16, `--bias_bitwidth` 8/32, calibration and schema options with asymmetric as the default, `--enable_float_fallback`, `--apply_algorithms cle`, `--restrict_quantization_steps`.
  - `qnn-context-binary-generator --dlc_path` (requires `libQnnModelDlc.so`) and the `--config_file` JSON.
  - `qnn-net-run` `--retrieve_context`, `--profiling_level`, `--perf_profile` values and `--op_packages`.
  - `qnn-profile-viewer` flags, and `qnn-op-package-generator -p/-o`.
- **QNN HTP backend page:**
  - INT8/INT16 on all SoCs; FP32 runs as FP16 math; no FP32 math; BF16 on Windows V81+.
  - Weights symmetric; "Activation data is recommended to be asymmetric"; A16W16 = INT16 weights with **uint16 activations**; INT16 weight range 0x8000–0x7F7F; `vtcm_mb`/`vtcm_size`/`O`/`dsp_arch`/`soc_model` keys.
  - A different-arch context binary gives indeterminate results.
- **QNN supported-SoC table:** every row of Table 24.2 confirmed. QNN lists SC8380XP as "8cx Gen 4"; this is the same chip as the X Elite.
- **QNN quantization page:** the default schema is unsigned asymmetric; per-channel weights have offset −2^(bw−1).
- **HTP Op Definition Supplement:** Conv2d accepts both UFIXED_POINT_16 and SFIXED_POINT_16 activations.
- **ONNX Runtime QNN EP docs:** QNN operators "typically support uint8 and uint16"; the 16-bit example uses `QUInt16` activations.
- **TFLite 16×8:** symmetric INT16 activations with zero-point 0, per the TensorFlow int16 operator spec in the 16-bit reference-kernel PR. The LiteRT page itself does not state symmetry.
- **AIMET 2.45 API reference:**
  - QuantSim: `QuantizationSimModel` signature, import paths `aimet_torch.QuantizationSimModel` and `aimet_torch.common.defs.QuantScheme`, config aliases `htp_v66`…`htp_v85`.
  - Export: `sim.onnx.export(..., encoding_version)` with versions 0.6.1/1.0.0/2.0.0/2.1.0 and `force_activation_as='unsigned'`; `sim.export` deprecated.
  - PTQ functions: `apply_seq_mse` (default num_candidates 20); `Adaround.apply_adaround` (default_param_bw=4); `equalize_model`; `set_grouped_blockwise_quantization_for_weights`.
  - LPBQ constraints.
- **AIMET encoding spec:** 1.0.0 fields, including LPBQ `compressed_bw` and `per_block_int_scale`, and the 0.6.1 fields.
- **AI Hub:**
  - `submit_inference_job(..., profile=True)`; `submit_quantize_job(model, calibration_data, weights_dtype, activations_dtype, ..., passes=None)`.
  - Pass classes: `ConfigureLLM`, `LlmQuantizationType` (INT4, INT8, INT16, INT4_LPBQ64), `SeqMSE`, `AdaScale`, `SpinQuant`.
  - Compile: `--quantize_io`; link jobs; `torch.export` compile; `hub.Client()`.
  - Release notes: profile job deprecated 2026-09-28; `qnn_context_binary` removed 2026-09-14; `--quantize_full_type` deprecated 2026-03-30; TorchScript deprecated 2026-06-22; LiteRT; QAIRT 2.52 on 2026-11-23.
- **ai-hub-apps `llm_on_genie`:** export command and chipset names, `genie-t2t-run -c/-p/--prompt_file/--profile`, V73+ minimum.

## Could not verify (softened or left as the writer had them)
- `submit_compile_and_quantize_jobs`. Removed.
- `libQnnHtpProfilingReader.so`. Replaced with the default reader.
- The INT16 activation rate relative to INT8 ("about half"). Softened to "lower".
- The VTCM size per SoC. Marked as an unofficial log.
- INT4/LPBQ "V73 and later". Kept as the writer inferred it from Genie's minimum.
- QuantAnalyzer and AMP names. Not re-fetched, but long-standing AIMET features.
- The exact `qnn-op-package-generator` make targets. Already generic.

## Issues in other files (not edited)
1. `src/appendix_c_notation_and_conventions.md:71`: "On Qualcomm NPU stacks, A16 denotes INT16 activations". Suggest "16-bit integer activations (UINT16 with an offset by default; Chapter 24)".
2. `src/ch17_transformer_challenges.md:128`: "with **INT16** integer activations". Same suggestion: "16-bit integer (by default asymmetric UINT16) activations".
3. `src/ch23_choosing_a_strategy.md:71`: "**INT16 integer** activations" and "16-bit integer grid has 257 times as many steps" (correct for UINT16, about 257 for INT16 as well). Line 216 says "16-bit codes leave it 655 of 65,535". Suggest "16-bit integer" in place of "INT16" where Qualcomm is meant. Not edited because the assignment allowed only the citation line.
4. `src/ch25_nvidia_deployment.md:3`: "activations run in INT8 or INT16" for Hexagon. Suggest "8- or 16-bit integers". The Ch25 reviewer should also give the NVIDIA line of Ch23 Further Reading (now on its own line) the `NVIDIA. (Year). *Title*. Documentation.` style.
5. `src/appendix_d_glossary.md`, LPBQ entry: cites only Chapter 23. Suggest "(Chapters 23, 24)", since Ch24 holds the formula. Left alone because it is outside the conflict.

## Glossary-relevant changes
- **INT16 activations** has been redefined as runtime-dependent: symmetric INT16 in TFLite, asymmetric UINT16 with an offset by default on Qualcomm. The term itself is unchanged and already updated in App D. Consider renaming the entry to "16-bit integer activations".
- **WxAy**: Qualcomm A16 now reads "16-bit integer, UINT16 with an offset by default" (updated).
- New Ch24 terms to consider adding: QAIRT, HTP, HVX/HMX, VTCM, DLC, context binary, encodings file/offset, QuantSim, Sequential MSE, Genie.
