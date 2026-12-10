# Code notes — e05

## Status and runtimes

All seven Python programs ran successfully. All three C programs compiled
with `gcc -std=c11 -Wall -Wextra -Werror -O2` and passed their self-tests.
Times below are observed local wall time, rounded to hundredths; C times
include compilation and execution.

| File | Status | Runtime |
|---|---|---:|
| `code/ch10/bn_fold_sweep.py` | runs; numeric assertions pass | 0.10 s |
| `code/ch10/fold_bn.py` | runs; numeric assertions pass | 1.52 s |
| `code/ch10/fuse_qdq_gemm.py` | runs; graph rewrite assertions pass | 0.03 s |
| `code/ch10/inspect_ort_graph.py` | runs; no-argument call reports required paths; fixture graph optimized and counted | 0.03 s / 0.24 s |
| `code/ch10/gemm_epilogue.c` | compiles and runs; self-test passes | 0.41 s |
| `code/ch11/x86_int8_lanes.py` | runs; seeded error assertions pass | 0.48 s |
| `code/ch11/pack_weights_vnni.py` | runs; packing assertions pass | 0.10 s |
| `code/ch11/partition_cost.py` | runs; 6,400-byte assertion passes | 0.02 s |
| `code/ch11/unpack_int4.c` | compiles and runs; all byte values pass | 0.27 s |
| `code/ch11/dot16_vnni.c` | compiles and runs; reference checks pass; unsupported AVX-512 path skips safely | 0.62 s |

The ONNX Runtime fixture used an Identity graph, so counts of
`QuantizeLinear`, `DequantizeLinear`, and `QLinearMatMul` were all zero before
and after optimization, as expected. The separate QDQ fusion example asserts
the book's six-to-one node-count change. The 4×64 path is CPUID-guarded; the
local CPU ran the AVX-VNNI 1×16 path and correctly skipped AVX-512 VNNI.

The standard `code/run_all.sh` was not invoked because it creates a
`mktemp -d` build directory. An equivalent direct runner used the repository-
local `code/.e05-build` directory to avoid writing to a temporary directory.

## Book text changes needed

None remain. The chapter excerpts correspond to their companion sources, and
the asserted book numbers reproduce. All new or changed code lines and chapter
code blocks are at most 80 columns.
