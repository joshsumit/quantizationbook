/* Chapter 9, Listing 9.3: per-channel requantization of one INT32 accumulator row to UINT8,
 * with the activation (none, ReLU or ReLU6) fused into the clamp bounds.
 *
 * Build and run:  gcc -std=c11 -Wall -Wextra -O2 requantize_per_channel.c -o rqpc -lm && ./rqpc
 *
 * The self-test uses the hidden activation h of the running block (S_out = 0.0891, Z_out = 0):
 * ReLU gives bounds [0, 255] and ReLU6 gives [0, 67], so accumulator 47,382 on the B1 channel
 * leaves as 126 with ReLU and as 67 with ReLU6. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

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

/* ---- Listing 9.3 ---- */

/* Requantize one row of INT32 accumulators to UINT8 with per-channel M[n], shift[n].
   act_min/act_max encode the fused activation: ReLU -> [Z_out, 255],
   ReLU6 -> [Z_out, Z_out + round(6 / S_out)], none -> [0, 255]. */
void requantize_row_u8(const int32_t *acc, const int32_t *M, const int *shift,
                       int32_t z_out, int32_t act_min, int32_t act_max,
                       uint8_t *out, int N) {
    for (int n = 0; n < N; ++n) {
        int32_t v = multiply_by_quantized_multiplier(acc[n], M[n], shift[n]);
        v += z_out;
        v = v < act_min ? act_min : v;
        v = v > act_max ? act_max : v;
        out[n] = (uint8_t)v;
    }
}

/* ---- Self-test ---- */

#define N_CH 3
static const double S_OUT = 0.0891;
static const int32_t Z_OUT = 0;
/* Per-channel accumulator scales S_x * S_w[n]; channel 0 is boundary B1 of the running
   block. M and shift are Listing 9.1 applied to S_acc[n] / S_out. */
static const double S_ACC[N_CH] = {0.000237, 0.000311, 0.000158};
static const int32_t M[N_CH] = {1462313444, 1918900765, 1949751259};
static const int SHIFT[N_CH] = {-8, -8, -9};

static void check_row(const int32_t *acc, int32_t lo, int32_t hi, const uint8_t *expected,
                      const char *label) {
    uint8_t out[N_CH];
    requantize_row_u8(acc, M, SHIFT, Z_OUT, lo, hi, out, N_CH);
    printf("%-6s [%3d, %3d]: acc {%6d, %6d, %6d} -> {%3d, %3d, %3d}\n", label, lo, hi,
           acc[0], acc[1], acc[2], out[0], out[1], out[2]);
    for (int n = 0; n < N_CH; ++n) {
        assert(out[n] == expected[n]);
        /* Agrees with the real-valued formula clamp(round(m_n * A) + Z, lo, hi). */
        double r = rint(S_ACC[n] / S_OUT * acc[n]) + Z_OUT;
        r = r < lo ? lo : (r > hi ? hi : r);
        assert((int)r == out[n]);
    }
}

int main(void) {
    /* Activation bounds for the UINT8 output (q_min = 0, q_max = 255). */
    const int32_t none_lo = 0, none_hi = 255;
    const int32_t relu_lo = Z_OUT > 0 ? Z_OUT : 0, relu_hi = 255;
    const int32_t relu6_lo = relu_lo;
    int32_t relu6_hi = Z_OUT + (int32_t)rint(6.0 / S_OUT);
    if (relu6_hi > 255) relu6_hi = 255;
    assert(relu6_hi == 67);                          /* round(6 / 0.0891) = 67 */
    assert(relu_lo == none_lo && relu_hi == none_hi); /* with Z_out = 0, ReLU is free */

    const int32_t row_a[N_CH] = {47382, 47382, 47382};
    const int32_t row_b[N_CH] = {98000, 20000, -5000};
    const uint8_t a_relu[N_CH] = {126, 165, 84}, a_relu6[N_CH] = {67, 67, 67};
    const uint8_t b_relu[N_CH] = {255, 70, 0}, b_relu6[N_CH] = {67, 67, 0};

    check_row(row_a, relu_lo, relu_hi, a_relu, "ReLU");
    check_row(row_a, relu6_lo, relu6_hi, a_relu6, "ReLU6");
    check_row(row_b, relu_lo, relu_hi, b_relu, "ReLU");
    check_row(row_b, relu6_lo, relu6_hi, b_relu6, "ReLU6");
    printf("ReLU6 upper bound 67 represents %.4f\n", 67 * S_OUT);
    printf("all checks passed\n");
    return 0;
}
