# Code pass notes — e03

All Chapter 7 and 8 examples were run individually with Python 3; the C
example was compiled with `gcc -std=c11 -Wall -Wextra -Werror -O2`. Each
example exited successfully.

| File | Status | Runtime |
|---|---|---:|
| `code/ch07/fold_zero_point_bias.py` | runs | 0.17 s |
| `code/ch07/int_gemm_zero_points.py` | runs | 0.16 s |
| `code/ch07/narrow_accum_a2q.py` | runs | 0.14 s |
| `code/ch07/qconv2d_im2col.py` | runs | 0.13 s |
| `code/ch07/qgemm_u8s8_s32.c` | compiles with zero warnings; self-test passes | 0.00 s |
| `code/ch08/build_qdq_block.py` | runs; ONNX Runtime matches integer path | 0.28 s |
| `code/ch08/propagate_qparams.py` | runs | 0.10 s |
| `code/ch08/qdq_reference.py` | runs | 1.64 s |

The QDQ build asserts 100% identical output codes against the Listing 7.3
integer path. The convolution demo asserts correct zero-point padding,
detects the `-3200` wrong-padding result, and checks grouped and depthwise
outputs against an FP64 reference.

## Book text changes needed

1. **`src/ch07_integer_arithmetic.md`, Listing 7.2 docstring.** The previous
   wording claimed an INT32 return dtype, while NumPy widens the reductions
   to INT64. Every tested value remains within INT32.
   - Old: `qx: [T, K] codes, qw: [N, K] codes. Returns INT32 acc = sum (qx-zx)(qw-zw).`
   - New: `Return sum (qx-zx)(qw-zw); every accumulator fits INT32.`

2. **`src/ch08_quantized_computation_graphs.md`, Listing 8.3.** The previous
   pass treated binary Max/Min as unary-preserving operations and checked
   domains only for Concat/Add. The excerpt now lists `SAME_DOMAIN` as
   `{"Concat", "Add", "Max", "Min"}`, propagates an output only when every
   input domain matches, and records mismatches otherwise. No other listing
   discrepancy was found.

## New listing files

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch07/qconv2d_im2col.py` | Ch 7 / Listing 7.4 | Convolution lowering, zero-point padding and grouped/depthwise checks. |
| `code/ch07/narrow_accum_a2q.py` | Ch 7 / Listing 7.5 | INT16 capacity and A2Q norm-bound assertions. |
