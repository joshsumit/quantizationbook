# Code notes — e09

| File | Status | Runtime |
|---|---|---:|
| `code/ch17/outlier_probe.py` | Runs; assertions pass | 1.66 s |
| `code/ch17/softmax_uint8.py` | Runs; assertions pass | 0.09 s |
| `code/ch18/hadamard_rotation.py` | Runs; assertions pass | 2.58 s |
| `code/ch18/quarot_invariance.py` | Runs; assertions pass | 2.88 s |
| `code/ch18/smoothquant.py` | Runs; assertions pass | 10.73 s |
| `code/ch19/fp8_checkpoint_scales.py` | Runs; assertions pass | 2.61 s |
| `code/ch19/fp8_e4m3.py` | Runs; assertions pass | 14.77 s |
| `code/ch19/fp8_scaling.py` | Runs; assertions pass | 2.52 s |

All runtimes are from direct CPU execution with `PYTHONDONTWRITEBYTECODE=1`.
No C programs are present in these chapter directories.

## Book-text synchronization

No further substantive book-text changes are needed. Listings 17.1, 17.2,
18.1, 18.2, 18.3, 19.1, 19.2, and 19.3 match their companion files. The
following excerpt changes were mirrored in the full source; behavior and
output are unchanged:

- `src/ch17_transformer_challenges.md:187–188`: removed inline comments from
  the two output assignments to keep each code line within 80 columns; the
  surrounding prose explains the ratios and channel IDs.
- `src/ch18_activation_outliers.md:123–124`: wrapped the column-maximum and
  smoothing-factor expressions to fit the line limit.
- `src/ch18_activation_outliers.md:188–189`: wrapped the FWHT docstring.
- `src/ch19_fp8_formats_and_scaling.md:96, 103, 105`: shortened spacing and
  wrapped the tie-to-even expression/comment.
- `src/ch19_fp8_formats_and_scaling.md:216, 219–220`: moved explanatory
  comments onto their own lines and split the reshape/return expressions.

## Verification limits

The eight scoped programs were run individually and passed. `code/run_all.sh`
was not run because the harness unconditionally calls `mktemp -d`. The
requested mdBook destination `/tmp/quantizationbook-e09` was not used. These
restrictions leave the repository-wide harness and mdBook build unverified.
