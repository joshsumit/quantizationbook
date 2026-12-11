# Code notes — e10

## Chapter 20 programs

| File | Status | Runtime |
|---|---|---:|
| `code/ch20/groupwise_int4.py` | Runs; assertions pass | 0.2 s |
| `code/ch20/lop3_dequant.py` | Runs; all 256 code pairs pass | 0.2 s |
| `code/ch20/nf4_dequant.py` | Runs; assertions pass | 1.8 s |
| `code/ch20/w4a16_gemv.c` | Compiles with the runner's `-Wall -Wextra -Werror` flags; self-test passes | 0.4 s |

- `TMPDIR=/home/sesa500059/systems-lab/gits/quantizationbook/code/ch20 bash code/run_all.sh ch20` — **4 passed, 0 failed**.
- `TMPDIR=/home/sesa500059/systems-lab/gits/quantizationbook/code/ch20 bash code/run_all.sh` — **91 passed, 0 failed**.

## Listing and text changes

| File | Change |
|---|---|
| `code/ch20/lop3_dequant.py` | New Listing 20.4 companion; NumPy emulation of the masked FP16 magic-number conversion with exhaustive pair assertions. |

| Book file:line | Old → new | Why |
|---|---|---|
| `src/ch20_weight_only_and_groupwise.md:146` | No import in Listing 20.1 → `import numpy as np` | Makes the excerpt self-contained. |
| `src/ch20_weight_only_and_groupwise.md:242–245`; `code/ch20/w4a16_gemv.c:26–29` | One 85-column C comment → a four-line comment | Keeps the listing and full code within 80 columns. |
| `src/ch20_weight_only_and_groupwise.md:334–336`; `code/ch20/nf4_dequant.py:21–23` | Inline comment on the return line → standalone comment and return | Keeps the listing and full code within 80 columns. |
| `src/ch20_weight_only_and_groupwise.md:184–205` | No bit-level companion listing → Listing 20.4 and `code/ch20/lop3_dequant.py` | Adds a runnable, exhaustive check of the two-code magic-number conversion. |

## Build and hygiene

- `mdbook build -d code/ch20/.e10-build` — passed; output written there and removed. The requested `/tmp/quantizationbook-e10` destination was not used because temporary-directory writes are prohibited.
- `git diff --check` — passed.

The run-all script creates its temporary compiler/log directory with `mktemp`;
`TMPDIR` was set to the absolute `code/ch20` path so the runner kept that
temporary output within the assigned scope. The script removed it on exit.
