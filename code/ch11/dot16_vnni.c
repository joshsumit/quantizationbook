/* Chapter 11, Listing 11.2: a VNNI inner loop computing 16 output channels for one token.
 *
 * Build and run:  gcc -std=c11 -Wall -Wextra -O2 dot16_vnni.c -o dot16_vnni && ./dot16_vnni
 *
 * No -m flags are needed. The scalar function dot16_reference is the portable path and always
 * runs. On x86-64 with GCC or Clang, the listing's AVX-512 VNNI kernel (and a 256-bit AVX-VNNI
 * variant of the same loop) are compiled with per-function target attributes and are called
 * only if cpuid reports the extension, so the program runs, and exits 0, on any CPU. Each
 * available SIMD path is checked bit for bit against the scalar reference. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#define HAVE_X86_VNNI_PATHS 1
#include <cpuid.h>
#include <immintrin.h>

/* AVX-VNNI is CPUID leaf 7, subleaf 1, EAX bit 4. Checking avx2 through the builtin also
   confirms that the OS saves YMM state. (Not every compiler's __builtin_cpu_supports knows
   the "avxvnni" string, so it is read from cpuid directly.) */
static int cpu_has_avxvnni(void) {
    unsigned eax, ebx, ecx, edx;
    if (!__builtin_cpu_supports("avx2")) return 0;
    if (!__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) return 0;
    return (eax >> 4) & 1u;
}
#endif

/* Portable reference: the same computation, one lane and one product at a time.
   Wp has the packed layout [K/4][16][4]: element (k, n) sits at (k/4)*64 + n*4 + k%4. */
static void dot16_reference(const uint8_t *x, const int8_t *Wp, const int32_t *bias_fold,
                            int32_t *y, int K) {
    for (int n = 0; n < 16; ++n) {
        int32_t acc = bias_fold[n];
        for (int k = 0; k < K; ++k)
            acc += (int32_t)x[k] * (int32_t)Wp[(k / 4) * 64 + n * 4 + k % 4];
        y[n] = acc;
    }
}

#ifdef HAVE_X86_VNNI_PATHS
/* ---- Listing 11.2 (the target attribute replaces -mavx512f -mavx512vnni) ---- */

/* 16 output channels of y = x . W^T for one token, AVX-512 VNNI.
   x: UINT8 [K], Wp: packed INT8 [K/4][16][4] (Listing 11.4), K % 4 == 0.
   bias_fold[16] holds b_q - Z_x * w_sum (Chapter 7). */
__attribute__((target("avx512f,avx512vnni")))
void dot16_vnni(const uint8_t *x, const int8_t *Wp, const int32_t *bias_fold,
                int32_t *y, int K) {
    __m512i acc = _mm512_loadu_si512(bias_fold);
    for (int k = 0; k < K; k += 4) {
        int32_t x4;
        memcpy(&x4, x + k, 4);                          /* 4 activations, one dword */
        __m512i a = _mm512_set1_epi32(x4);             /* broadcast to 16 lanes */
        __m512i b = _mm512_loadu_si512(Wp + k * 16);   /* 16 channels x 4 weights */
        acc = _mm512_dpbusd_epi32(acc, a, b);          /* acc += sum of 4 u8*s8 */
    }
    _mm512_storeu_si512(y, acc);
}

/* The same loop with 256-bit AVX-VNNI (vpdpbusd on 8 lanes): the 64 packed bytes per
   k-group split into channels 0-7 and 8-15, so the packed layout is unchanged. */
__attribute__((target("avx2,avxvnni")))
static void dot16_avxvnni(const uint8_t *x, const int8_t *Wp, const int32_t *bias_fold,
                          int32_t *y, int K) {
    __m256i acc_lo = _mm256_loadu_si256((const __m256i *)bias_fold);
    __m256i acc_hi = _mm256_loadu_si256((const __m256i *)(bias_fold + 8));
    for (int k = 0; k < K; k += 4) {
        int32_t x4;
        memcpy(&x4, x + k, 4);
        __m256i a = _mm256_set1_epi32(x4);
        __m256i b_lo = _mm256_loadu_si256((const __m256i *)(Wp + k * 16));
        __m256i b_hi = _mm256_loadu_si256((const __m256i *)(Wp + k * 16 + 32));
        acc_lo = _mm256_dpbusd_avx_epi32(acc_lo, a, b_lo);
        acc_hi = _mm256_dpbusd_avx_epi32(acc_hi, a, b_hi);
    }
    _mm256_storeu_si256((__m256i *)y, acc_lo);
    _mm256_storeu_si256((__m256i *)(y + 8), acc_hi);
}
#endif

/* ---- Self-test ---- */

#define K_MAX 256

/* Pack W [16][K] (row = output channel) into [K/4][16][4], as Listing 11.4 does. */
static void pack16(int8_t W[16][K_MAX], int K, int8_t *Wp) {
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < 16; ++n) Wp[(k / 4) * 64 + n * 4 + k % 4] = W[n][k];
}

static uint32_t rng_state = 2024u;
static uint32_t next_u32(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}

typedef void (*dot16_fn)(const uint8_t *, const int8_t *, const int32_t *, int32_t *, int);

static void check_path(const char *name, dot16_fn fn, const uint8_t *x, const int8_t *Wp,
                       const int32_t *bias_fold, const int32_t *y_ref, int K) {
    int32_t y[16];
    fn(x, Wp, bias_fold, y, K);
    assert(memcmp(y, y_ref, sizeof y) == 0);
    printf("  %-24s matches the reference\n", name);
}

int main(void) {
    static int8_t W[16][K_MAX];
    static int8_t Wp[K_MAX * 16];
    uint8_t x[K_MAX];
    int32_t bias_fold[16], y_ref[16];
    const int32_t Z_x = 79;
    const int K = 256;

    for (int k = 0; k < K; ++k) x[k] = (uint8_t)(next_u32() % 256);
    for (int n = 0; n < 16; ++n) {
        int32_t w_sum = 0;
        for (int k = 0; k < K; ++k) {
            W[n][k] = (int8_t)((int)(next_u32() % 256) - 128);
            w_sum += W[n][k];
        }
        bias_fold[n] = (int32_t)(next_u32() % 20001) - 10000 - Z_x * w_sum;
    }
    /* Worst case for vpmaddubsw: every product 255 * 127. VNNI must stay exact. */
    for (int k = 0; k < 8; ++k) { x[k] = 255; W[0][k] = 127; }
    pack16(W, K, Wp);

    dot16_reference(x, Wp, bias_fold, y_ref, K);
    /* The reference itself against the unpacked [16][K] formula. */
    for (int n = 0; n < 16; ++n) {
        int64_t s = bias_fold[n];
        for (int k = 0; k < K; ++k) s += (int64_t)x[k] * W[n][k];
        assert(s == y_ref[n]);
    }
    printf("scalar reference: y[0..3] = %d %d %d %d\n", y_ref[0], y_ref[1], y_ref[2], y_ref[3]);

    int ran_simd = 0;
#ifdef HAVE_X86_VNNI_PATHS
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512vnni")) {
        check_path("AVX-512 VNNI (Listing)", dot16_vnni, x, Wp, bias_fold, y_ref, K);
        ran_simd = 1;
    } else {
        printf("  AVX-512 VNNI not available: Listing 11.2 path skipped\n");
    }
    if (cpu_has_avxvnni()) {
        check_path("AVX-VNNI (256-bit)", dot16_avxvnni, x, Wp, bias_fold, y_ref, K);
        ran_simd = 1;
    } else {
        printf("  AVX-VNNI not available: 256-bit path skipped\n");
    }
#endif
    if (!ran_simd) printf("  no VNNI path available on this CPU: scalar reference only\n");
    printf("all checks passed\n");
    return 0;
}
