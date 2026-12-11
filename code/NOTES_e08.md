# Code notes — e08

| File | Status | Runtime |
|---|---|---:|
| `ch16/accuracy_stats.py` | Runs; assertions pass | 1.22 s |
| `ch16/per_layer_sqnr.py` | Runs; assertions pass | 1.55 s |
| `ch16/bisect_blocks.py` | Runs; assertions pass | 0.03 s |

`accuracy_stats.py` reports 76.0% versus 75.6% accuracy on 50,000 paired
items; one-model SE 0.19 points; paired SE 0.063 points; 2.0% prediction
flips; exact McNemar \(b=600,c=400,p=2.7\times10^{-10}\); and paired
bootstrap 95% interval [0.270, 0.526] points for the drop. The 1,000-item
subset gives \(b=12,c=8,p=0.50\). At 2% discordance, the estimated counts
for 0.1, 0.2, and 0.5 percentage-point differences are 156,970, 39,237,
and 6,272 pairs.

`per_layer_sqnr.py` finds `fc6` at 1.9 dB isolated SQNR, with a 32.5 dB
gap to the next-worst layer. Its global max/p99.9 ratio is 1.49, but the
channel-0-to-median-channel p99.9 ratio is 194.8; 0.0031% of test values lie
outside the calibrated range. Equalization preserves the float function to
within \(1.67\times10^{-6}\), changes the `fc6` scale from 3.500 to 0.0571,
raises isolated SQNR to 34.0 dB, and raises final accumulated SQNR from 2.9
to 25.2 dB. The zero-at-`q_min = Z = 0` saturation assertion passes.

`bisect_blocks.py` finds the faulty block in 8 evaluations, stops over the
paired interaction range after 3 evaluations, and returns all blocks for the
cumulative case after 2 evaluations.

## Suite and build

- The exact `bash code/run_all.sh` wrapper was not run because it creates a
  `mktemp` directory. A direct equivalent loop ran every companion Python
  and C file: **87 passed, 0 failed**.
- `mdbook build -d .e08-book-build` passed with mdBook 0.5.4. The requested
  `/tmp` output path was avoided, and the repository-local build output was
  removed.
- `git diff --check` passed.

No new dependencies were added. NumPy 2.5.1 and SciPy 1.18.0 were available.

## Book text changes needed

None remain. `src/ch16_diagnosing_failures.md` now contains the paired
statistics listing, the expanded `fc6` diagnosis, and the renumbered
bisection caption; these excerpts match the code files.
