# Code pass notes — e04

All eight Chapter 9 programs passed when run individually. C examples were
compiled with `gcc -std=c11 -Wall -Wextra -Werror -O2 -lm`; runtimes below
include compilation for C files.

| File | Status | Runtime |
|---|---|---:|
| `code/ch09/quantize_multiplier.py` | runs; self-tests pass | 0.09 s |
| `code/ch09/fixed_point_requant.c` | compiles with zero warnings; self-test passes | 0.25 s |
| `code/ch09/requantize_per_channel.c` | compiles with zero warnings; self-test passes | 0.24 s |
| `code/ch09/add_int8.c` | compiles with zero warnings; exhaustive self-test passes | 0.22 s |
| `code/ch09/lut_int8.py` | runs; assertions pass | 0.10 s |
| `code/ch09/lut_int16.py` | runs; assertions pass | 0.13 s |
| `code/ch09/int_softmax.py` | runs; accuracy assertions pass | 0.98 s |
| `code/ch09/int_nonlinearities.py` | runs; assertions pass | 0.24 s |

The initial softmax draft failed its stated error bound: guard=8 measured
2.65 output steps worst error, and guard=0 measured 5.65. The range-reduction
constant and polynomial coefficients had been rounded at the coarse input
code scale, so errors accumulated across right shifts; additional guard bits
could not recover that lost precision. The corrected implementation keeps
range reduction, coefficients, and normalization in Q30 integer arithmetic.
It retains the strict accuracy assertion: the worked row matches exact
rounding, and 20 seeded rows of width 4,096 have a worst error of 0.503 output
steps against FP32.

The exhaustive INT8 Add test found 388 of 65,536 pairs (0.592%) off by one
code; no pair differed by more than one code. The INT16 LUT uses 513 knots
(1,026 bytes) and passes its interpolation assertions.

No further Chapter 9 text changes are needed.
