# e13 Companion-Code Notes

## Changes

- Wrapped the touched Chapter 25, Chapter 26, and Appendix B source files to
  80 columns without changing their intended code behavior.
- Added `appB/activation_quantization.py` for per-token INT8, SmoothQuant,
  randomized Hadamard, and per-token FP8 on q_proj and down_proj inputs.
- Added `appB/gptq_qproj_slice.py` for the GPTQ/RTN comparison in Appendix B.
- Added `ch26/batch_invariance.py` as a synthetic split-K reduction-order
  demonstration. It illustrates floating-point order dependence; it is not a
  TensorRT benchmark.
- Corrected the new listing identifier to Chapter 26 Listing 26.8 in both the
  source docstring and chapter caption.

## Companion files

| Path | Listing or role |
|---|---|
| `appB/int8_classifier.py` | Listings B.1–B.2: INT8 classifier steps |
| `appB/awq_vs_rtn_qproj.py` | Listing B.3: RTN/AWQ projection comparison |
| `appB/gptq_qproj_slice.py` | Listing B.4: GPTQ/RTN slice comparison |
| `appB/activation_quantization.py` | Listing B.5: activation-only experiment |
| `appB/fp8_kv_head.py` | Listing B.6: FP8 KV-cache experiment |
| `ch25/aimet_ptq.py` | Listing 25.1: AIMET PTQ |
| `ch25/aimet_lpbq.py` | Listing 25.2: LPBQ |
| `ch25/ai_hub_loop.py` | Listing 25.3: AI Hub workflow |
| `ch25/compare_device_sim.py` | Listing 25.4: QuantSim/device comparison |
| `ch26/make_calib_data.py` | Listing 26.1: calibration data |
| `ch26/modelopt_ptq_cnn.py` | Listing 26.2: ModelOpt CNN PTQ |
| `ch26/build_engine.py` | Listing 26.3: TensorRT build |
| `ch26/run_engine.py` | Listing 26.4: TensorRT runtime |
| `ch26/triton_parity.py` | Listing 26.5: Triton parity |
| `ch26/modelopt_llm_ptq.py` | Listing 26.6: ModelOpt LLM PTQ |
| `ch26/audit_qdq_scales.py` | Listing 26.7: Q/DQ audit |
| `ch26/batch_invariance.py` | Listing 26.8: illustrative reduction order |
| `ch26/calib_loader.py` | Supporting calibration loader |

## Validation

- `bash code/run_all.sh`: passed; 95 programs passed and zero failed.
- `python -m black --check --line-length 80 code/ch25 code/ch26 code/appB`:
  passed (18 files unchanged).
- Final targeted run: `python code/ch26/batch_invariance.py` printed
  `batch 1=96.0, batch 64=100.0`.
- Every touched e13 companion source line is at most 80 columns.
- Live vendor SDK, service, and GPU integrations remain unverified without
  their external dependencies, credentials, or hardware.
