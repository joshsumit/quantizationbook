/*
 * Chapter 7, Listing 7.1 -- reference UINT8 x INT8 GEMM with INT32 accumulation.
 *
 * The kernel starts each accumulator from a folded INT32 bias (Listing 7.3) and
 * adds raw code products widened to INT32. main() is a self-test: it checks the
 * kernel against an INT64 reference on random Linear1-sized data (K = 512),
 * replays the worked example of Chapter 7 (acc = 12106), and verifies the
 * bit-growth numbers the chapter quotes.
 *
 * Build: gcc -std=c11 -Wall -Wextra -O2 qgemm_u8s8_s32.c -o qgemm -lm
 */
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Y[t][n] = sum_k X[t][k] * W[n][k] + bias_fold[n], all in INT32.
   X: UINT8 activations [T][K], W: INT8 weights [N][K] (row = output channel). */
void qgemm_u8s8_s32(const uint8_t *X, const int8_t *W, const int32_t *bias_fold,
                    int32_t *Y, int T, int N, int K) {
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = bias_fold[n];          /* bias and Z_x * sum(W) folded */
            for (int k = 0; k < K; ++k) {
                /* u8 x s8 product fits in 16 bits: [-32640, 32385] */
                acc += (int32_t)X[t * K + k] * (int32_t)W[n * K + k];
            }
            Y[t * N + n] = acc;                  /* scale S_x * S_w[n], zero-point 0 */
        }
    }
}

/* Reference: the same sum in INT64, which cannot overflow for these sizes. */
static void qgemm_ref_s64(const uint8_t *X, const int8_t *W, const int32_t *bias_fold,
                          int64_t *Y, int T, int N, int K) {
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) {
            int64_t acc = bias_fold[n];
            for (int k = 0; k < K; ++k)
                acc += (int64_t)X[t * K + k] * (int64_t)W[n * K + k];
            Y[t * N + n] = acc;
        }
}

/* Small deterministic generator (xorshift32) so the test needs no libc seed. */
static uint32_t rng_state = 2463534242u;
static uint32_t next_u32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static int failures = 0;
static void check(int ok, const char *what) {
    printf("%-60s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) failures++;
}

/* Worst-case and random GEMMs agree with the INT64 reference. */
static void test_against_reference(void) {
    enum { T = 4, N = 64, K = 512 };
    static uint8_t X[T * K];
    static int8_t W[N * K];
    static int32_t bias[N], Y[T * N];
    static int64_t R[T * N];

    for (int i = 0; i < T * K; ++i) X[i] = (uint8_t)(next_u32() & 0xFF);
    for (int i = 0; i < N * K; ++i) W[i] = (int8_t)((int)(next_u32() % 255) - 127);
    for (int n = 0; n < N; ++n) bias[n] = (int32_t)(next_u32() % 20001) - 10000;
    /* Row 0 is the worst case for this K: every product is 255 * (-128). */
    for (int k = 0; k < K; ++k) { X[k] = 255; W[k] = -128; }

    qgemm_u8s8_s32(X, W, bias, Y, T, N, K);
    qgemm_ref_s64(X, W, bias, R, T, N, K);
    int same = 1;
    for (int i = 0; i < T * N; ++i) same &= (Y[i] == R[i]);
    check(same, "random + worst-case K=512 GEMM matches INT64 reference");
    check(R[0] == bias[0] - (int64_t)512 * 32640,
          "worst-case row equals bias - 512 * 32640");
}

/* Chapter 7 worked example: one channel of Linear1, four inputs. */
static void test_worked_example(void) {
    const uint8_t qx[4] = {120, 53, 186, 93};
    const int8_t qw[4] = {64, -127, 31, 99};
    const int32_t b_fold[1] = {1477 - 79 * 67};   /* b_q - Z_x * sum(q_w) = -3816 */
    int32_t acc[1];
    qgemm_u8s8_s32(qx, qw, b_fold, acc, 1, 1, 4);
    printf("worked example: b_fold = %" PRId32 ", acc = %" PRId32
           ", real = %.4f\n", b_fold[0], acc[0], acc[0] * 0.000237);
    check(b_fold[0] == -3816 && acc[0] == 12106, "worked example acc = 12106");
    check(fabs(acc[0] * 0.000237 - 2.8691) < 5e-5, "accumulator represents 2.8691");
}

/* Bit growth and INT32 headroom, as stated in Chapter 7. */
static void test_bit_growth(void) {
    const int64_t p_u8s8 = 255 * 128;            /* |product| bound, UINT8 x INT8 */
    const int64_t a_max = 512 * p_u8s8;
    const int bits = 1 + (int)ceil(log2((double)(a_max + 1)));
    printf("Linear1: A_max = %" PRId64 ", signed accumulator bits = %d\n", a_max, bits);
    check(a_max == 16711680 && a_max < (1 << 24) && bits == 25, "K=512 needs 25 signed bits");
    check(INT32_MAX / p_u8s8 == 65793, "INT32 holds 65,793 worst-case u8 x s8 terms");
    check(INT32_MAX / (127 * 127) == 133144, "INT32 holds 133,144 restricted s8 x s8 terms");
    /* Pairs of products against INT16. */
    check(2 * 127 * 127 <= INT16_MAX, "two restricted INT8 products fit INT16");
    check(2 * (-128) * (-128) == INT16_MAX + 1, "two (-128)^2 products overflow INT16 by 1");
    check(2 * 255 * (-128) < INT16_MIN, "two u8 x s8 products overflow INT16");
    /* Two's-complement wraparound of 40,000 in a 16-bit register. */
    const uint16_t raw = (uint16_t)40000u;
    const int32_t wrapped = raw >= 0x8000u ? (int32_t)raw - 65536 : (int32_t)raw;
    check(wrapped == -25536, "40,000 wraps to -25,536 in INT16");
}

int main(void) {
    test_against_reference();
    test_worked_example();
    test_bit_growth();
    if (failures) {
        printf("%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    printf("All checks passed.\n");
    return EXIT_SUCCESS;
}
