# Code-pass notes, writer a (ch01–ch08)

All Python files were run with the project interpreter (`python3` = `~/hexagon-venv/bin/python3`, NumPy 2.x, SciPy, torch). The C file was compiled with `gcc -std=c11 -Wall -Wextra -O2 ... -lm` and produced zero warnings.

| File | Status | Runtime |
|---|---|---|
| `code/ch01/decode_bandwidth.py` | runs | 0.03 s |
| `code/ch02/fp_decode.py` | runs | 0.10 s |
| `code/ch02/rounding_modes.py` | runs | 0.12 s |
| `code/ch03/grids.py` | runs | 0.08 s |
| `code/ch04/affine_quant.py` | runs | 0.14 s |
| `code/ch05/granularity_scales.py` | runs | 1.2 s |
| `code/ch05/groupwise_matvec.py` | runs | 0.16 s |
| `code/ch06/error_metrics.py` | runs | 3.6 s |
| `code/ch07/qgemm_u8s8_s32.c` | compiles (0 warnings), self-test runs | < 0.01 s |
| `code/ch07/int_gemm_zero_points.py` | runs | 0.25 s |
| `code/ch07/fold_zero_point_bias.py` | runs | 0.24 s |
| `code/ch08/qdq_reference.py` | runs | 3.1 s (mostly the torch import) |
| `code/ch08/build_qdq_block.py` | runs fully (onnx present); skip path tested | 0.47 s |
| `code/ch08/propagate_qparams.py` | runs | 0.23 s |

## Environment note

The brief says `onnx` is not installed, but the venv's `python3` has **onnx 1.23.2**. `onnxruntime` is not installed. `build_qdq_block.py` therefore builds the model, passes `onnx.checker.check_model(full_check=True)`, and runs it with `onnx.reference.ReferenceEvaluator` (it uses ONNX Runtime first when that is installed). All 1,024 output codes match the integer path of Listing 7.3 exactly. The skip path was tested with `onnx` hidden: the script prints `skipped: onnx not installed` and exits 0. It also checks the NumPy-simulated QDQ semantics, which need no onnx. The model uses opset 19 / IR 9, because the reference evaluator has no opset-13 `DequantizeLinear`. Listing 7.3's `quantize_bias` returns INT64, and `DequantizeLinear` accepts only INT32, so the caller casts `b_q` to `np.int32` before calling Listing 8.2.

## Book text changes needed

1. **src/ch04_affine_mapping.md:80** (Note on the 3.7 tie). This is a factual error. Listing 4.1 computes `S = (5.1 - (-2.3)) / 255`. That makes the width 7.3999999999999995, so `3.7 / S` is 127.50000000000001 in FP64, not exactly 127.5. The quotient is exactly 127.5 only when S = 7.4/255 is computed from the literal 7.4. With the listing's S, a ties-down quantizer would also give 128, not 206.
   - old: `and it also evaluates to exactly 127.5 in FP64, where round half to even sends it to the even neighbour 128. In FP32 it evaluates to 127.50001, which rounds to 128 under any mode. A quantizer that rounded ties downward would produce code 206 here.`
   - new: `In FP64 it evaluates to exactly 127.5 when \\(S\\) is computed as 7.4/255, and round half to even sends it to the even neighbour 128; a quantizer that rounded ties downward would produce code 206. Computed as (5.1 − (−2.3))/255, as Listing 4.1 does, \\(S\\) differs in its last bit and the quotient becomes 127.50000000000001, which rounds to 128 under any mode, as does the FP32 value 127.50001.`

2. **src/ch07_integer_arithmetic.md:168** (Listing 7.2 docstring). Minor. NumPy's `sum` widens int32 to int64, so the function returns an int64 array. The values always fit INT32.
   - old: `Returns INT32 acc = sum (qx-zx)(qw-zw).`
   - new: `Returns acc = sum (qx-zx)(qw-zw); every value fits INT32.`

No other discrepancies were found. Every number the prose gives in ch01–ch08 that these files cover reproduces. That includes the Ch 1 decode table, the Ch 2 format table, the Ch 3 step table, the Ch 4 tables, the Ch 5 metadata table, the Ch 6 clipping and dot-product tables, and the Ch 7 worked examples. Two values sit exactly on a rounding tie, and the book's printed figure is acceptable for both: 2.1/0.08 = 26.25, printed as "26.3" in Ch 5, and S_acc/2 = 0.0001185, printed as "0.000118" in Ch 7.
