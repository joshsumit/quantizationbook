/* Chapter 9, Listing 9.4: TFLite-style INT8 addition of two tensors with different scales,
 * using a 20-bit left shift and three Q31 multipliers.
 *
 * Build and run:  gcc -std=c11 -Wall -Wextra -O2 add_int8.c -o add_int8 -lm && ./add_int8
 *
 * The self-test computes the three multipliers offline (Listing 9.1 in C) and reproduces the
 * residual example of Chapter 9: q1 = 60 at (0.042, 5) plus q2 = 50 at (0.037, -3), output at
 * (0.06, 0), gives code 71. It then checks the integer add against the real-valued formula
 * over every pair of INT8 inputs. */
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

/* ---- Offline: Listing 9.1 in C. real ~= M * 2^(shift - 31), M in [2^30, 2^31). ---- */
static void quantize_multiplier(double real, int32_t *M, int *shift) {
    if (real == 0.0) { *M = 0; *shift = 0; return; }
    int e;
    double m0 = frexp(real, &e);                      /* real = m0 * 2^e, m0 in [0.5, 1) */
    int64_t q = (int64_t)nearbyint(m0 * 2147483648.0); /* round half to even, like Python */
    if (q == (1LL << 31)) { q /= 2; ++e; }            /* m0 rounded up to 1.0: renormalise */
    if (e < -31) { q = 0; e = 0; }                    /* too small: flush to zero */
    *M = (int32_t)q;
    *shift = e;
}

/* ---- Listing 9.4 ---- */

/* TFLite-style INT8 add: out = q(S1*(q1-Z1) + S2*(q2-Z2)) at (S_out, Z_out).
   Precomputed offline: left_shift = 20, twice_max = 2*max(S1, S2),
   (M1,sh1) <- S1/twice_max, (M2,sh2) <- S2/twice_max,
   (Mo,sho) <- twice_max / (2^20 * S_out). */
int8_t add_int8(int8_t q1, int8_t q2,
                int32_t z1, int32_t M1, int sh1,
                int32_t z2, int32_t M2, int sh2,
                int32_t z_out, int32_t Mo, int sho) {
    const int left_shift = 20;
    int32_t x1 = (q1 - z1) * (1 << left_shift);   /* 9-bit value -> 29 bits */
    int32_t x2 = (q2 - z2) * (1 << left_shift);
    int32_t s1 = multiply_by_quantized_multiplier(x1, M1, sh1);  /* common scale */
    int32_t s2 = multiply_by_quantized_multiplier(x2, M2, sh2);
    int32_t v = multiply_by_quantized_multiplier(s1 + s2, Mo, sho) + z_out;
    v = v < -128 ? -128 : v;
    v = v > 127 ? 127 : v;
    return (int8_t)v;
}

/* ---- Self-test ---- */

typedef struct {
    double s1, s2, s_out;
    int32_t z1, z2, z_out;
    int32_t M1, M2, Mo;
    int sh1, sh2, sho;
} AddParams;

static AddParams prepare_add(double s1, int32_t z1, double s2, int32_t z2,
                             double s_out, int32_t z_out) {
    AddParams p = {s1, s2, s_out, z1, z2, z_out, 0, 0, 0, 0, 0, 0};
    double twice_max = 2.0 * (s1 > s2 ? s1 : s2);
    quantize_multiplier(s1 / twice_max, &p.M1, &p.sh1);
    quantize_multiplier(s2 / twice_max, &p.M2, &p.sh2);
    quantize_multiplier(twice_max / ((double)(1 << 20) * s_out), &p.Mo, &p.sho);
    return p;
}

static int8_t run_add(const AddParams *p, int8_t q1, int8_t q2) {
    return add_int8(q1, q2, p->z1, p->M1, p->sh1, p->z2, p->M2, p->sh2,
                    p->z_out, p->Mo, p->sho);
}

static void test_residual_example(void) {
    AddParams p = prepare_add(0.042, 5, 0.037, -3, 0.06, 0);
    printf("multipliers: (%d, %d) (%d, %d) (%d, %d)\n",
           p.M1, p.sh1, p.M2, p.sh2, p.Mo, p.sho);
    assert(p.M1 == 1073741824 && p.sh1 == 0);
    assert(p.M2 == 1891830833 && p.sh2 == -1);
    assert(p.Mo == 1503238554 && p.sho == -19);

    /* Intermediate values of steps 2 and 3. */
    int32_t x1 = (60 - 5) * (1 << 20), x2 = (50 + 3) * (1 << 20);
    int32_t s1 = multiply_by_quantized_multiplier(x1, p.M1, p.sh1);
    int32_t s2 = multiply_by_quantized_multiplier(x2, p.M2, p.sh2);
    printf("shifted %d %d, rescaled %d %d, sum %d\n", x1, x2, s1, s2, s1 + s2);
    assert(x1 == 57671680 && x2 == 55574528);
    assert(s1 == 28835840 && s2 == 24479257 && s1 + s2 == 53315097);

    int8_t out = run_add(&p, 60, 50);
    double exact = 0.042 * (60 - 5) + 0.037 * (50 + 3);
    printf("q_out = %d (represents %.2f); exact sum %.3f = %.2f output steps\n",
           out, out * 0.06, exact, exact / 0.06);
    assert(out == 71 && rint(exact / 0.06) == 71);
}

/* Every (q1, q2) pair: the integer add is within one code of the real-valued result. */
static void test_all_pairs(void) {
    AddParams p = prepare_add(0.042, 5, 0.037, -3, 0.06, 0);
    int n_off = 0;
    for (int a = -128; a <= 127; ++a) {
        for (int b = -128; b <= 127; ++b) {
            double r = p.s1 * (a - p.z1) + p.s2 * (b - p.z2);
            double ref = rint(r / p.s_out) + p.z_out;
            ref = ref < -128 ? -128 : (ref > 127 ? 127 : ref);
            int d = run_add(&p, (int8_t)a, (int8_t)b) - (int)ref;
            assert(abs(d) <= 1);
            n_off += d != 0;
        }
    }
    printf("all 65,536 input pairs within one code; off by one at %d (%.3f%%)\n",
           n_off, 100.0 * n_off / 65536);
}

int main(void) {
    test_residual_example();
    test_all_pairs();
    printf("all checks passed\n");
    return 0;
}
