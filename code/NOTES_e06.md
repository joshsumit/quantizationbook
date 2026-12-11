# Code notes — e06

## Runtime status

| File | Status | Runtime |
|---|---|---:|
| `code/ch12/observers.py` | Runs; assertions pass | 15.3 s |
| `code/ch13/ptq_pt2e.py` | Runs; assertions pass | 14.3 s |
| `code/ch13/ptq_diagnostics.py` | Runs; assertions pass | 0.2 s |
| `code/ch13/cross_layer_equalization.py` | Runs; assertions pass | 2.0 s |
| `code/ch13/bias_correction.py` | Runs; assertions pass | 1.5 s |
| `code/ch13/adaround.py` | Runs; assertions pass | 9.0 s |
| `code/ch13/brecq_block.py` | Runs; assertions pass | 4.9 s |

The Chapter 12 observer run reproduced both tables, percentile
\\((S,Z)=(0.0290196,79)\\), and INT4 SQNR of 16.4 dB (absmax) versus 19.3 dB
(MSE search). Chapter 13 runs reproduced the PT2E 44.1 dB/100% agreement
check, per-tensor codes `[1, 1]`, per-channel codes `[76, 89]`, `rho = 104`,
the CLE and bias-correction examples, AdaRound codes `[2, 4]`, and the block
MSE reduction from 0.000767 to 0.000433.

Pylance syntax checks found no syntax errors in the indexed changed files;
signature compatibility confirmed both `mse_threshold` call sites remain
compatible. Pylance's selected `/usr/bin/python3` does not contain NumPy or
PyTorch and reports only those imports unresolved. The terminal Python
environment successfully ran every script. No dependency was installed.

`code/run_all.sh` was not run because it creates a temporary directory,
prohibited for this task; every Chapter 12 and 13 Python file was run directly.

## Book text changes needed

No further text changes are outstanding. These source adjustments were made to
keep captions and examples aligned with the code:

| File:line | Old → new | Why |
|---|---|---|
| `src/ch12_calibration_and_observers.md:68` | MSE-search reference `Listing 12.2` → `Listing 12.3` | Listing 12.2 is now the genuine percentile-qparams function. |
| `src/ch13_post_training_quantization.md:179–236` | One-dimensional weight vector → `(4096, 1)` output-channel tensor; row scales computed from the tensor | Makes the per-channel codes and per-tensor `rho` example agree with the code's tensor axes. |
| `src/ch13_post_training_quantization.md:451–481` | BRECQ discussion only → explicitly limited block-reconstruction example and Listing 13.6 | Makes the pedagogical loop's fixed scales/plain-MSE scope clear and matches the new runnable file. |

The editorial notes include the complete assessment disposition, glossary and
Appendix C proposals, cross-file issues, and manifest rows. The code manifest
was not edited.
