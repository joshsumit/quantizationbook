# Code pass notes: writer b (Chapters 9–11)

C files build with `gcc -std=c11 -Wall -Wextra -O2 <file>.c -lm`. Every file gives zero warnings, also with `-Wpedantic -O0` and with clang 18. `-lm` is needed only by add_int8.c, requantize_per_channel.c and gemm_epilogue.c, and only at -O0, because -O2 inlines `rint`/`nearbyint`. Python files were run with `python3 <file>.py`. Every file exits 0 with all asserts passing.

| File | Status | Runtime |
|---|---|---|
| code/ch09/quantize_multiplier.py | runs | 0.09 s |
| code/ch09/fixed_point_requant.c | compiles, runs | 0.04 s |
| code/ch09/requantize_per_channel.c | compiles, runs | < 0.01 s |
| code/ch09/add_int8.c | compiles, runs | < 0.01 s |
| code/ch10/fold_bn.py | runs (uses torch for the Conv+BN cross-check) | 2.2 s |
| code/ch10/bn_fold_sweep.py | runs (optional companion script from the manifest note) | 0.14 s |
| code/ch10/gemm_epilogue.c | compiles, runs | < 0.01 s |
| code/ch10/fuse_qdq_gemm.py | runs | 0.05 s |
| code/ch11/x86_int8_lanes.py | runs | 0.8 s |
| code/ch11/dot16_vnni.c | compiles, runs (scalar + AVX-VNNI paths; AVX-512 VNNI path compiled, skipped at runtime) | < 0.01 s |
| code/ch11/unpack_int4.c | compiles, runs | < 0.01 s |
| code/ch11/pack_weights_vnni.py | runs | 0.2 s |

## Numbers verified

- Ch 9: all of these reproduce.
  - Multipliers: M = 1,462,313,444 with shift −8; m = 1.7 → (1,825,361,101, 1); the naive multiplier 5,712,162 has relative error 1.9e-8 and the normalised one 2.4e-10.
  - B1 outcomes: 126, 126, 261 → 255 and 32, with errors 0.0029 and 0.5055.
  - SRDHM(47,382, M) = 32,264.
  - Add example: multipliers (1,073,741,824, 0), (1,891,830,833, −1) and (1,503,238,554, −19); intermediates 57,671,680, 55,574,528, 28,835,840, 24,479,257 and 53,315,097; output 71.
  - ReLU6 bound 67.
- Ties (tested in fixed_point_requant.c):
  - SRDHM rounds ±0.5 → 1 / 0 and ±1.5 → 2 / −1, so ties go toward +∞. INT32_MIN² saturates to INT32_MAX.
  - The rounding shift gives 10>>2 = 3 and −10>>2 = −3, so ties go away from zero.
  - Double rounding (13 × 0.2 / 2) gives 2 where single rounding gives 1.
- Ch 10: fold example W′ = [0.95998, −0.55199, 0.26399], b′ = −0.97998, output −1.25597. Codes [127, −73, 35] stay the same while the scale goes 0.0031496 → 0.0075589. Sweep: limit 47,745, disagreement 28.7% (max 1 code), RMS 0.0181 against 0.0274, theory 0.0180 / 0.0274, traces 47,382 → 120/120 and 47,303 → 119/120. fold_bn also agrees with `torch.nn.utils.fusion.fuse_conv_bn_eval`.
- Ch 11: Listing 11.1 gives (32767, 64770), (32258, 32258), (−32768, −65280) and 129540. 0xB3 decodes to (3, −5). The packed shape is (1, 2, 16, 4). The packed dot product, the Z_x fold and the +128 signed-input compensation all check exactly.

## Implementation notes

- dot16_vnni.c: this machine has AVX-VNNI but no AVX-512 VNNI. The Listing 11.2 function compiles through `__attribute__((target("avx512f,avx512vnni")))`, so no `-m` flags are needed, and runs only if `__builtin_cpu_supports("avx512vnni")` reports the feature. Here it is compiled (objdump shows `vpdpbusd zmm`) but not executed. A 256-bit AVX-VNNI version of the same loop, which uses the same packed layout, runs here and matches the scalar reference bit for bit. AVX-VNNI is detected with cpuid because clang 18's `__builtin_cpu_supports` does not accept "avxvnni".
- The C files repeat the Listing 9.2 helpers (srdhm, rounding_divide_by_pot, multiply_by_quantized_multiplier) so that each file builds on its own, as the brief requires. add_int8.c and gemm_epilogue.c also contain Listing 9.1 written in C, rounded half to even with `nearbyint` so the result matches Python's `round`.
- Listing 10.3 behaviour, no change needed: when one DQ output feeds two Gemms and both fuse, the shared DQ stays in the list with no consumer. The illustrative pass does not remove dead nodes.

## Book text changes

Required: none. Every listing compiles or runs as printed, and every number the prose attributes to the listings and worked examples reproduces.

Optional clarity edits:

1. src/ch10_operator_fusion.md:83 (Listing 10.2 comment)
   old: `from Listing 9.2. bias_fold already contains Z_x * sum(W) (Chapter 7). */`
   new: `from Listing 9.2. bias_fold = b_q - Z_x * sum(W) (Chapter 7). */`
   Why: the old wording leaves out the sign and b_q. Listing 11.2's comment already says "holds b_q - Z_x * w_sum", and this change makes the two consistent.
2. src/ch11_hardware_execution_constraints.md:102 (Listing 11.3)
   old: `int8_t hi = (int8_t)byte >> 4;                 /* arithmetic shift: high nibble */`
   new: `int8_t hi = (int8_t)byte >> 4;                 /* arithmetic shift (GCC/Clang): high nibble */`
   Why: before C23, right-shifting a negative value is implementation-defined in C. The full file states this caveat.
