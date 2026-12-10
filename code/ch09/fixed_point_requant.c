/* Chapter 9, Listing 9.2: SRDHM, the rounding right shift and the combined fixed-point
 * rescale (the gemmlowp / TFLite "double rounding" pipeline).
 *
 * Build and run:  gcc -std=c11 -Wall -Wextra -O2 fixed_point_requant.c -o fpr && ./fpr
 *
 * The self-test checks the boundary-B1 numbers of Chapter 9 (M = 1462313444, shift = -8),
 * the tie behavior of each rounding step, the one saturating SRDHM case, a case where
 * double rounding differs from single rounding, and agreement with an exact reference.
 * Note: `x >> n` on a negative int32_t is implementation-defined before C23; GCC and Clang
 * shift arithmetically, which rounding_divide_by_pot relies on (as gemmlowp does). */
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* round((a * b) / 2^31), ties toward +infinity (as SQRDMULH); saturates the one overflow case */
static inline int32_t srdhm(int32_t a, int32_t b) {
    if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
    int64_t ab = (int64_t)a * (int64_t)b;
    int64_t nudge = ab >= 0 ? (1LL << 30) : (1 - (1LL << 30));
    return (int32_t)((ab + nudge) / (1LL << 31));   /* C division truncates toward 0 */
}

/* round(x / 2^exponent), ties away from zero */
static inline int32_t rounding_divide_by_pot(int32_t x, int exponent) {
    int32_t mask = (int32_t)((1LL << exponent) - 1);
    int32_t remainder = x & mask;
    int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

static int32_t saturating_left_shift(int32_t x, int shift) {
    assert(shift >= 0 && shift <= 30);
    int64_t value = (int64_t)x * (1LL << shift);
    if (value > INT32_MAX) return INT32_MAX;
    if (value < INT32_MIN) return INT32_MIN;
    return (int32_t)value;
}

/* x * M * 2^(shift - 31), the TFLite/gemmlowp "double rounding" pipeline */
static inline int32_t multiply_by_quantized_multiplier(int32_t x, int32_t M, int shift) {
    assert(shift >= -31 && shift <= 30);
    int left = shift > 0 ? shift : 0;
    int right = shift > 0 ? 0 : -shift;
    return rounding_divide_by_pot(srdhm(saturating_left_shift(x, left), M), right);
}

/* TFLite's single-rounding variant, for comparison: round the full 64-bit product once,
   ties toward +infinity. Valid for shift <= 0 (a right shift of 31 - shift bits). */
static int32_t multiply_single_round(int32_t x, int32_t M, int shift) {
    int total = 31 - shift;
    int64_t prod = (int64_t)x * M;
    return (int32_t)((prod + (1LL << (total - 1))) >> total);
}

/* Exact rational reference: x * M / 2^(31 - shift), rounded half away from zero.
   Used only to bound the error of the integer pipeline. */
static int32_t exact_reference(int32_t x, int32_t M, int shift) {
    long double v = (long double)x * M / (long double)(1LL << (31 - shift));
    return (int32_t)(v >= 0 ? v + 0.5L : v - 0.5L);
}

static void test_boundary_b1(void) {
    const int32_t M = 1462313444;   /* Listing 9.1 for m = 0.000237 / 0.0891 */
    const int shift = -8;

    assert(srdhm(47382, M) == 32264);   /* exact quotient 32,264.43 */
    const int32_t acc[] = {47382, 47490, 98000, -47382, 12106};
    const int32_t expected[] = {126, 126, 261, -126, 32};   /* 261 is before the clamp */
    for (int i = 0; i < 5; ++i) {
        int32_t v = multiply_by_quantized_multiplier(acc[i], M, shift);
        printf("A = %6d -> SRDHM %6d -> %4d\n", acc[i], srdhm(acc[i], M), v);
        assert(v == expected[i]);
    }
}

static void test_ties(void) {
    const int32_t half = 1 << 30;   /* Q31 value 0.5: srdhm(a, half) = round(a / 2) */

    /* SRDHM: ties toward +infinity, for both signs. */
    assert(srdhm(1, half) == 1);    /*  0.5 ->  1 */
    assert(srdhm(-1, half) == 0);   /* -0.5 ->  0 */
    assert(srdhm(3, half) == 2);    /*  1.5 ->  2 */
    assert(srdhm(-3, half) == -1);  /* -1.5 -> -1 */
    assert(srdhm(INT32_MIN, INT32_MIN) == INT32_MAX);   /* the one overflow case saturates */
    assert(saturating_left_shift(INT32_MAX, 1) == INT32_MAX);
    assert(saturating_left_shift(INT32_MIN, 1) == INT32_MIN);
    assert(multiply_by_quantized_multiplier(1, 1825361101, 1) == 2);

    /* Rounding right shift: ties away from zero (the 10 >> 2 = 2.5 example). */
    assert(rounding_divide_by_pot(10, 2) == 3);
    assert(rounding_divide_by_pot(-10, 2) == -3);
    assert(rounding_divide_by_pot(6, 2) == 2);    /*  1.5 ->  2 */
    assert(rounding_divide_by_pot(-6, 2) == -2);  /* -1.5 -> -2 */
    assert(rounding_divide_by_pot(9, 2) == 2);    /* 2.25: not a tie */
    assert(rounding_divide_by_pot(-11, 2) == -3); /* -2.75: not a tie */
    printf("ties: SRDHM toward +inf, rounding shift away from zero: ok\n");

    /* Double rounding: 13 * 0.2 = 2.6 rounds to 3 in SRDHM, then 3 / 2 = 1.5 rounds to 2.
       The exact value 13 * 0.2 / 2 = 1.3 rounds to 1 in a single step. */
    const int32_t M_02 = 429496730;   /* round(0.2 * 2^31) */
    int32_t twice = multiply_by_quantized_multiplier(13, M_02, -1);
    int32_t once = multiply_single_round(13, M_02, -1);
    printf("double rounding gives %d, single rounding gives %d (exact 1.3)\n", twice, once);
    assert(twice == 2 && once == 1);
}

/* Over many accumulators, both pipelines stay within one code of the exact result. */
static void test_against_reference(void) {
    const int32_t M = 1462313444;
    const int shift = -8;
    int n_double_off = 0, n_single_off = 0;
    srand(0);
    for (int i = 0; i < 1000000; ++i) {
        int32_t x = (int32_t)(rand() % 2000001) - 1000000;
        int32_t ref = exact_reference(x, M, shift);
        int d2 = multiply_by_quantized_multiplier(x, M, shift) - ref;
        int d1 = multiply_single_round(x, M, shift) - ref;
        assert(abs(d2) <= 1 && abs(d1) <= 1);
        n_double_off += d2 != 0;
        n_single_off += d1 != 0;
    }
    printf("1e6 random accumulators: double rounding off by one at %d, single at %d\n",
           n_double_off, n_single_off);
}

int main(void) {
    test_boundary_b1();
    test_ties();
    test_against_reference();
    printf("all checks passed\n");
    return 0;
}
