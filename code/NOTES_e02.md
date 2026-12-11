# Code notes: e02

| File | Status | Runtime |
|---|---|---:|
| `code/ch04/affine_quant.py` | Runs; assertions pass (unchanged control) | 0.11 s |
| `code/ch04/read_qparams.py` | Runs; assertions pass; ONNX path branch passes | 0.24 s |
| `code/ch05/granularity_scales.py` | Runs; assertions pass | 1.02 s |
| `code/ch05/groupwise_matvec.py` | Runs; assertions pass | 0.12 s |
| `code/ch06/error_metrics.py` | Runs; assertions pass | 2.11 s |
| `code/ch06/weight_sqnr.py` | Runs; assertions pass | 2.17 s |

**Book text changes needed:** None remain. Listing 5.1's prose reports the
script's 1.21% W8A8 relative output error; Listing 5.2 contextualizes its
12.2% W4A16 error as about 18.3 dB. Listing 6.2 states that its deterministic
convolution weights are initialized locally, not pretrained.

All six Chapter 4–6 scripts were invoked individually. `code/run_all.sh` was
not used because it creates a `mktemp` directory.

The first standalone path-test harness import resolved Python's standard
library `code` module instead of the repository folder; rerunning the test
with `importlib` succeeded, including the ONNX save/load path.
