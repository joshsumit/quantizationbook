# Code-file pass brief (shared by all code writers)

You are creating the companion code files for a technical book on neural-network quantization. Repo root: /home/sesa500059/systems-lab/gits/quantizationbook. Execute directly; do not delegate.

`editorial/code_manifest.md` lists every file. Each chapter listing (`*Listing N.M — … Full code: \`code/chNN/file\`.*`) is an excerpt of its full file. Your assignment names the chapters you own.

## Rules
- **The listing is the contract.** Read each listing in its chapter (src/chNN_*.md) together with the surrounding prose. The full file must contain the listing's code, verbatim or with only trivial changes (imports, a missing helper the excerpt calls). It must reproduce every number the prose attributes to that listing or example. If the listing in the book has a bug, or the prose's numbers don't reproduce, fix the code file, do NOT edit src/, and report the exact text change needed (file, line, old → new).
- **Self-contained and runnable.** `python3 code/chNN/file.py` runs on CPU in under ~30 s with no network access and no downloads. Use fixed random seeds. Each file has a module docstring giving the book reference (chapter, listing, one-line purpose) and an `if __name__ == "__main__":` demo that prints the key results and `assert`s the numbers the book states (with sensible tolerances).
- **Dependencies.** Python 3 with numpy (2.x), scipy and torch (2.10, CPU) are available. `onnx` and `onnxruntime` are NOT installed. Do not install packages. Code that needs onnx must import it lazily, print a clear "skipped: onnx not installed" message and exit 0 without it, and you must syntax-check it (`python3 -m py_compile`). C files: `gcc -std=c11 -Wall -Wextra -O2`, zero warnings, with a `main` self-test. Code needing special ISA support (for example VNNI) must use a portable scalar reference path by default, with the intrinsic path behind `#ifdef`/cpuid, and must exit 0 on this machine.
- **Style.** Readable for engineers: clear names, short functions, comments that explain *why*. No dead code. The `dtype` and notation follow src/appendix_c_notation_and_conventions.md (S, Z, q_min/q_max, round = RNE via `np.rint` unless the chapter says otherwise, W shaped [out, in] = [N, K]).
- **Shared helpers.** Keep files independent; avoid a shared package so each file can be read alone. Small duplication is acceptable.
- **Only create files under `code/` for your own chapters.** Do not edit src/, editorial/code_manifest.md or other writers' directories.
- Do not commit. Do not run `mdbook build`.

## Verify
Run every file you create and confirm exit 0 and passing asserts. Compile every C file with the flags above.

## Report
Write `code/NOTES_<tag>.md` (it will be merged later) containing:
- a table of file | status (runs / compiles / skipped-onnx) | runtime;
- the book text changes needed, each as file:line, old → new, and why.

Final message: ≤ 150 words, giving file counts, pass/fail, and the number of text changes needed.
