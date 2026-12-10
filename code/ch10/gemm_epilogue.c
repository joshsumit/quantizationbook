/* Chapter 10, Listing 10.2: the fused requantization epilogue of an INT8 GEMM tile.
 *
 * Build and run:  gcc -std=c11 -Wall -Wextra -O2 gemm_epilogue.c -o gemm_epilogue -lm && ./gemm_epilogue
 *
 * The self-test runs a small UINT8 x INT8 GEMM (Y = X W^T, X [4, K], W [32, K], per-channel
 * weight scales) as two 4x16 tiles. The main loop accumulates raw codes in INT32; the epilogue
 * adds the folded bias, requantizes per channel, adds the output zero-point, applies ReLU as
 * clamp bounds and stores UINT8. Results are checked against the float reference
 * quantize(ReLU(S_x (x - Z_x) . S_w w + b)): within one code everywhere, and exact almost
 * everywhere. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* ---- Fixed-point rescale, copied from Listing 9.2 (code/ch09/fixed_point_requant.c) so that
        this file builds on its own. Relies on arithmetic >> of negative values (GCC/Clang). */
static inline int32_t srdhm(int32_t a, int32_t b) {
    if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
    int64_t ab = (int64_t)a * (int64_t)b;
    int64_t nudge = ab >= 0 ? (1LL << 30) : (1 - (1LL << 30));
    return (int32_t)((ab + nudge) / (1LL << 31));
}

static inline int32_t rounding_divide_by_pot(int32_t x, int exponent) {
    int32_t mask = (int32_t)((1LL << exponent) - 1);
    int32_t remainder = x & mask;
    int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

static inline int32_t multiply_by_quantized_multiplier(int32_t x, int32_t M, int shift) {
    int left = shift > 0 ? shift : 0;
    int right = shift > 0 ? 0 : -shift;
    return rounding_divide_by_pot(srdhm(x * (1 << left), M), right);
}

/* Offline: Listing 9.1 in C. real ~= M * 2^(shift - 31), M in [2^30, 2^31). */
static void quantize_multiplier(double real, int32_t *M, int *shift) {
    int e;
    double m0 = frexp(real, &e);
    int64_t q = (int64_t)nearbyint(m0 * 2147483648.0);
    if (q == (1LL << 31)) { q /= 2; ++e; }
    if (e < -31) { q = 0; e = 0; }
    *M = (int32_t)q;
    *shift = e;
}

/* ---- Listing 10.2 ---- */

/* Epilogue of an INT8 GEMM tile: runs once per output element while the INT32
   accumulator is still in registers. Uses multiply_by_quantized_multiplier
   from Listing 9.2. bias_fold already contains Z_x * sum(W) (Chapter 7). */
#define MT 4
#define NT 16
void gemm_tile_epilogue(int32_t acc[MT][NT], int n0,
                        const int32_t *bias_fold, const int32_t *M, const int *shift,
                        int32_t z_out, int32_t act_min, int32_t act_max,
                        uint8_t *Y, int ldy, int m0) {
    for (int i = 0; i < MT; ++i) {
        for (int j = 0; j < NT; ++j) {
            int n = n0 + j;                                  /* output channel */
            int32_t v = acc[i][j] + bias_fold[n];            /* 1. bias */
            v = multiply_by_quantized_multiplier(v, M[n], shift[n]); /* 2. rescale */
            v += z_out;                                      /* 3. zero-point */
            v = v < act_min ? act_min : (v > act_max ? act_max : v); /* 4. ReLU + clamp */
            Y[(m0 + i) * ldy + n] = (uint8_t)v;              /* 5. one INT8 store */
        }
    }
}

/* ---- Self-test ---- */

#define T 4          /* tokens (rows of X): one tile row */
#define N 32         /* output channels: two tiles of NT */
#define K 64         /* reduction length */

static const double S_X = 0.0290196;   /* running block input: UINT8, Z_x = 79 */
static const int32_t Z_X = 79;
static const double S_H = 0.0891;      /* hidden activation h: UINT8, Z = 0, ReLU fused */
static const int32_t Z_H = 0;

/* Small deterministic generator, so the test needs no external seed handling. */
static uint32_t rng_state = 12345u;
static uint32_t next_u32(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}
static double uniform(double lo, double hi) { return lo + (hi - lo) * (next_u32() / 16777216.0); }

int main(void) {
    static uint8_t X[T][K];
    static int8_t W[N][K];
    double S_w[N], bias[N];
    int32_t bias_fold[N], M[N];
    int shift[N];

    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) X[t][k] = (uint8_t)(next_u32() % 256);

    /* Offline compile step: weights, scales, folded bias and per-channel multipliers. */
    for (int n = 0; n < N; ++n) {
        S_w[n] = uniform(0.004, 0.012);
        bias[n] = uniform(-1.0, 1.0);
        int32_t w_sum = 0;
        for (int k = 0; k < K; ++k) {
            W[n][k] = (int8_t)((int)(next_u32() % 255) - 127);   /* symmetric [-127, 127] */
            w_sum += W[n][k];
        }
        int32_t b_q = (int32_t)nearbyint(bias[n] / (S_X * S_w[n]));  /* INT32 bias at S_acc */
        bias_fold[n] = b_q - Z_X * w_sum;                             /* Chapter 7 folding */
        quantize_multiplier(S_X * S_w[n] / S_H, &M[n], &shift[n]);
    }

    /* Main loop (raw codes) then the fused epilogue, one 4x16 tile at a time. */
    uint8_t Y[T][N];
    for (int n0 = 0; n0 < N; n0 += NT) {
        int32_t acc[MT][NT];
        for (int i = 0; i < MT; ++i)
            for (int j = 0; j < NT; ++j) {
                int32_t s = 0;
                for (int k = 0; k < K; ++k) s += (int32_t)X[i][k] * W[n0 + j][k];
                acc[i][j] = s;
            }
        gemm_tile_epilogue(acc, n0, bias_fold, M, shift, Z_H, Z_H, 255, &Y[0][0], N, 0);
    }

    /* Float reference: dequantize, compute, ReLU, quantize. */
    int n_exact = 0, n_zero = 0, n_sat = 0;
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) {
            double y = bias[n];
            for (int k = 0; k < K; ++k) y += S_X * (X[t][k] - Z_X) * S_w[n] * W[n][k];
            y = y > 0.0 ? y : 0.0;
            double q = rint(y / S_H) + Z_H;
            q = q > 255 ? 255 : q;
            int d = (int)Y[t][n] - (int)q;
            assert(abs(d) <= 1);
            n_exact += d == 0;
            n_zero += Y[t][n] == 0;
            n_sat += Y[t][n] == 255;
        }
    printf("Y[0][0..7] = %d %d %d %d %d %d %d %d\n", Y[0][0], Y[0][1], Y[0][2], Y[0][3],
           Y[0][4], Y[0][5], Y[0][6], Y[0][7]);
    printf("%d outputs: %d equal the float reference, all within one code "
           "(%d clamped at 0 by ReLU, %d at 255)\n", T * N, n_exact, n_zero, n_sat);
    assert(n_exact >= T * N - 2);   /* a one-code difference needs a near-tie; expect none or few */
    printf("all checks passed\n");
    return 0;
}
