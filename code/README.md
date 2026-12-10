# Companion Code

This directory holds the full programs behind every numbered listing in the book. Each listing in the text is an excerpt. The file named in its caption (`*Listing N.M — … Full code: code/chNN/file.py*`) contains the excerpt plus the imports, helpers and a self-test that reproduces the numbers the chapter states.

## Layout

One directory per chapter (`ch01` … `ch26`) plus `appB` for the Appendix B walkthroughs. `editorial/code_manifest.md` maps every listing to its file and gives a one-line purpose.

## Running

```bash
code/run_all.sh              # every file, with a pass/fail summary
code/run_all.sh ch09 ch19    # selected chapters
python3 code/ch04/affine_quant.py   # any single file
```

Each Python file runs on a CPU in well under a minute, needs no network access and uses fixed random seeds. Its `__main__` block prints the key results and `assert`s the values quoted in the book. C files build with `gcc -std=c11 -Wall -Wextra -O2` (`run_all.sh` adds `-Werror -lm`) and run their own self-test from `main`.

## Requirements

- Python 3.10+ with `numpy` 2.x, `scipy` and `torch` (CPU build is enough; tested with 2.10).
- `onnx` for `code/ch08/build_qdq_block.py` (optional; the file skips cleanly without it).
- A C11 compiler.

Some files depend on hardware or vendor SDKs that most machines lack:

- **x86 VNNI** (`code/ch11/`): the AVX-512 VNNI kernel compiles everywhere and runs only on CPUs with `avx512_vnni`. A portable scalar reference always runs, and an AVX-VNNI path runs where available.
- **Qualcomm and NVIDIA stacks** (`code/ch26/`, `code/ch26/`): AIMET, QAIRT, Qualcomm AI Hub, TensorRT, ModelOpt and TensorRT-LLM are imported lazily. Without them, each file prints `skipped: … not installed` and exits 0 after running its vendor-independent checks.

## Conventions

The notation follows Appendix C: `S` and `Z` for scale and zero-point, `q_min`/`q_max`, weights shaped `[N, K]` (out, in), and round-half-to-even (`np.rint`) unless a chapter says otherwise. The files are independent of each other, so any one can be read and run on its own.

The `NOTES_*.md` files record the code-pass results: per-file status and the corrections each pass made to the book's text.
