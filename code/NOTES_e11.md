# Code notes: revision e11

## Changed and added files

| Path | Change |
|---|---|
| `code/ch21/vq_vs_scalar.py` | Added runnable, asserted equal-rate scalar/VQ comparison used by Listing 21.3. |
| `code/ch22/kv_size.py` | Added MLA cache-size and NVFP4 effective-bits assertions. |

## Validation

- Chapter 21 GPTQ and AWQ scripts passed. The VQ script reported MSE 0.08927867
  for scalar quantization and 0.00601067 for vector quantization.
- Chapter 22 cache-size and paged-write scripts passed. The MLA example
  reported 2,048 versus 576 values per layer/token; the NVFP4 estimate was
  4.5 bits/element.
- Full companion-code suite run manually: 84 Python files and 8 C files
  passed. C compilation used `gcc -std=c11 -Wall -Wextra -Werror -O2`.
- `bash code/run_all.sh` was not invoked because it unconditionally runs
  `mktemp -d`; using `mktemp` is prohibited in this environment. The full
  Python/C coverage was instead run manually.
- `mdbook build -d .e11-build/book` succeeded. The requested `/tmp` output was
  not used because temporary-directory writes are prohibited.
- `git diff --check` passed.

The repository code manifest is maintained in a separate editorial pass and
was not changed in this revision.
