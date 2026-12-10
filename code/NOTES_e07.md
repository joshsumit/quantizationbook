# Code notes — e07

All eight focused Chapter 14–15 scripts passed. `qat_loop.py` took 17.21 s;
the other seven completed in 0.11–6.32 s. `quantize_dynamic.py` exercised
both its PyTorch and ONNX Runtime paths; neither was skipped.

| Script | Result |
|---|---|
| `ch14/fake_quant_ste.py` | Pass |
| `ch14/lsq.py` | Pass |
| `ch14/qat_toy.py` | Pass |
| `ch14/qat_loop.py` | Pass, 17.21 s |
| `ch15/per_token_dynamic.py` | Pass |
| `ch15/quantize_dynamic.py` | Pass, PyTorch and ONNX Runtime |
| `ch15/sensitivity.py` | Pass |
| `ch15/hawq_trace.py` | Pass |

The QAT toy distinguishes latent nearest-code candidate transitions from
effective forward-code changes. At `freeze_at=0.02`, it records two candidate
transitions and zero forward-code flips; the final codes are `(3, 3)`, bias
`0.03875`, and bias-correction loss `1.011875e-4`. It does not reach the
enumerated `(2, 3)` minimum. The plain-STE run records 2,558 flips. This
resolves the draft's false assertion that the freeze run has two forward-code
flips without weakening the assertion: the script now tests both metrics.
The novice assessment's `(2, 4)` freeze endpoint is not reproduced by the
supplied draft or the corrected script.

The chapter excerpts are synchronized with the scripts. All code and
listing lines remain within 80 columns. `git diff --check` passed. The mdBook
build completed without warnings at
`/home/sesa500059/.copilot/session-state/df0409ca-b86b-4027-b329-7e95386168e4/mdbook-e07`.
