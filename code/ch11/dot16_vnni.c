/* Chapter 11, Listings 11.2 and 11.5: portable and blocked VNNI examples.
 *
 * Build and run:
 * gcc -std=c11 -Wall -Wextra -O2 dot16_vnni.c -o dot16_vnni \
 *     && ./dot16_vnni
 *
 * No -m flags are needed. Scalar references always run. On x86-64 with GCC
 * or Clang, AVX-512 VNNI and 256-bit AVX-VNNI functions use per-function
 * target attributes and run only after feature checks. Each available SIMD
 * path is checked bit for bit against its scalar reference. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define K_MAX 256

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#define HAVE_X86_VNNI_PATHS 1
#include <cpuid.h>
#include <immintrin.h>

/* AVX-VNNI is CPUID leaf 7, subleaf 1, EAX bit 4. Checking AVX2 through
   the builtin also confirms that the OS saves YMM state. Not every
   compiler recognizes "avxvnni" in __builtin_cpu_supports, so read it
   from CPUID directly. */
static int cpu_has_avxvnni(void) {
    unsigned eax, ebx, ecx, edx;
    if (!__builtin_cpu_supports("avx2")) return 0;
    if (!__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) return 0;
    return (eax >> 4) & 1u;
}
#endif

/* Portable reference: one lane and one product at a time.
   Wp uses [K/4][16][4]; element (k,n) is at (k/4)*64 + n*4 + k%4. */
static void dot16_reference(
    const uint8_t *x, const int8_t *Wp, const int32_t *bias_fold,
    int32_t *y, int K) {
    for (int n = 0; n < 16; ++n) {
        int32_t acc = bias_fold[n];
        for (int k = 0; k < K; ++k)
            acc += (int32_t)x[k] * (int32_t)Wp[(k / 4) * 64 + n * 4 + k % 4];
        y[n] = acc;
    }
}

#ifdef HAVE_X86_VNNI_PATHS
/* ---- Listing 11.2; target attribute replaces -mavx512f -mavx512vnni. ---- */

/* 16 output channels of y = x . W^T for one token, AVX-512 VNNI.
   x: UINT8 [K], Wp: packed INT8 [K/4][16][4] (Listing 11.4), K % 4 == 0.
   bias_fold[16] holds b_q - Z_x * w_sum (Chapter 7). */
__attribute__((target("avx512f,avx512vnni")))
void dot16_vnni(const uint8_t *x, const int8_t *Wp, const int32_t *bias_fold,
                int32_t *y, int K) {
    __m512i acc = _mm512_loadu_si512(bias_fold);
    for (int k = 0; k < K; k += 4) {
        int32_t x4;
        memcpy(&x4, x + k, 4);                 /* four activations, one dword */
        __m512i a = _mm512_set1_epi32(x4);    /* broadcast to 16 lanes */
        __m512i b = _mm512_loadu_si512(Wp + k * 16);
        acc = _mm512_dpbusd_epi32(acc, a, b); /* four u8*s8 products per lane */
    }
    _mm512_storeu_si512(y, acc);
}

/* Four rows reuse each 64-byte packed weight vector across four activations.
   The sixteen INT32 accumulators are held in vector registers. */
__attribute__((target("avx512f,avx512vnni")))
static void dot4x64_vnni(const uint8_t x[4][K_MAX], const int8_t *Wp,
                         const int32_t bias[4][64], int32_t y[4][64],
                         int K) {
    __m512i acc[4][4];
    for (int row = 0; row < 4; ++row)
        for (int group = 0; group < 4; ++group)
            acc[row][group] =
                _mm512_loadu_si512(bias[row] + group * 16);

    for (int k = 0; k < K; k += 4) {
        for (int group = 0; group < 4; ++group) {
            const int8_t *weights = Wp + (k / 4) * 256 + group * 64;
            __m512i w = _mm512_loadu_si512(weights);
            for (int row = 0; row < 4; ++row) {
                int32_t x4;
                memcpy(&x4, x[row] + k, sizeof x4);
                __m512i a = _mm512_set1_epi32(x4);
                acc[row][group] =
                    _mm512_dpbusd_epi32(acc[row][group], a, w);
            }
        }
    }

    for (int row = 0; row < 4; ++row)
        for (int group = 0; group < 4; ++group)
            _mm512_storeu_si512(y[row] + group * 16, acc[row][group]);
}

/* The same loop with 256-bit AVX-VNNI (vpdpbusd on 8 lanes): each 64-byte
   k-group splits into channels 0-7 and 8-15, preserving the packed layout. */
__attribute__((target("avx2,avxvnni")))
static void dot16_avxvnni(
    const uint8_t *x, const int8_t *Wp, const int32_t *bias_fold,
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

/* Pack W [16][K] (rows are output channels) into [K/4][16][4]. */
static void pack16(int8_t W[16][K_MAX], int K, int8_t *Wp) {
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < 16; ++n) Wp[(k / 4) * 64 + n * 4 + k % 4] = W[n][k];
}

/* Pack 64 output channels into [K/4][64][4] for the 4x64 kernel. */
static void pack64(int8_t W[64][K_MAX], int K, int8_t *Wp) {
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < 64; ++n)
            Wp[(k / 4) * 256 + n * 4 + k % 4] = W[n][k];
}

static void dot4x64_reference(const uint8_t x[4][K_MAX], const int8_t *Wp,
                              const int32_t bias[4][64], int32_t y[4][64],
                              int K) {
    for (int row = 0; row < 4; ++row) {
        for (int n = 0; n < 64; ++n) {
            int32_t acc = bias[row][n];
            for (int k = 0; k < K; ++k)
                acc += (int32_t)x[row][k] *
                       Wp[(k / 4) * 256 + n * 4 + k % 4];
            y[row][n] = acc;
        }
    }
}

static uint32_t rng_state = 2024u;
static uint32_t next_u32(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}

typedef void (*dot16_fn)(
    const uint8_t *, const int8_t *, const int32_t *, int32_t *, int);

static void check_path(
    const char *name, dot16_fn fn, const uint8_t *x, const int8_t *Wp,
    const int32_t *bias_fold, const int32_t *y_ref, int K) {
    int32_t y[16];
    fn(x, Wp, bias_fold, y, K);
    assert(memcmp(y, y_ref, sizeof y) == 0);
    printf("  %-24s matches the reference\n", name);
}

int main(void) {
    static int8_t W[16][K_MAX];
    static int8_t Wp[K_MAX * 16];
    static int8_t W64[64][K_MAX];
    static int8_t Wp64[K_MAX * 64];
    uint8_t x[K_MAX];
    uint8_t x64[4][K_MAX];
    int32_t bias_fold[16], y_ref[16];
    int32_t bias64[4][64], y64_ref[4][64], y64[4][64];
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
    /* Worst case for vpmaddubsw: each product is 255 * 127. */
    for (int k = 0; k < 8; ++k) { x[k] = 255; W[0][k] = 127; }
    pack16(W, K, Wp);

    dot16_reference(x, Wp, bias_fold, y_ref, K);
    /* The reference itself against the unpacked [16][K] formula. */
    for (int n = 0; n < 16; ++n) {
        int64_t s = bias_fold[n];
        for (int k = 0; k < K; ++k) s += (int64_t)x[k] * W[n][k];
        assert(s == y_ref[n]);
    }
    printf("scalar reference: y[0..3] = %d %d %d %d\n",
           y_ref[0], y_ref[1], y_ref[2], y_ref[3]);

    int ran_simd = 0;
#ifdef HAVE_X86_VNNI_PATHS
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vnni")) {
        check_path(
            "AVX-512 VNNI (Listing)", dot16_vnni, x, Wp,
            bias_fold, y_ref, K);
        ran_simd = 1;
    } else {
        printf("  AVX-512 VNNI not available: Listing 11.2 path skipped\n");
    }
    if (cpu_has_avxvnni()) {
        check_path(
            "AVX-VNNI (256-bit)", dot16_avxvnni, x, Wp,
            bias_fold, y_ref, K);
        ran_simd = 1;
    } else {
        printf("  AVX-VNNI not available: 256-bit path skipped\n");
    }
#endif
    if (!ran_simd) {
        printf("  no VNNI path available on this CPU: scalar reference only\n");
    }

    const int K64 = 64;
    for (int row = 0; row < 4; ++row) {
        for (int k = 0; k < K64; ++k)
            x64[row][k] = (uint8_t)(row * 29 + k * 7);
        for (int n = 0; n < 64; ++n)
            bias64[row][n] = row * 11 - n * 3;
    }
    for (int n = 0; n < 64; ++n)
        for (int k = 0; k < K64; ++k)
            W64[n][k] = (int8_t)((n * 13 + k * 5) % 255 - 127);
    pack64(W64, K64, Wp64);
    dot4x64_reference(x64, Wp64, bias64, y64_ref, K64);

#ifdef HAVE_X86_VNNI_PATHS
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vnni")) {
        dot4x64_vnni(x64, Wp64, bias64, y64, K64);
        assert(memcmp(y64, y64_ref, sizeof y64) == 0);
        printf("4x64 AVX-512 VNNI: matches the scalar reference\n");
    } else {
        printf("4x64 AVX-512 VNNI not available: path skipped\n");
    }
#else
    printf("4x64 AVX-512 VNNI not available: scalar reference only\n");
#endif

    const double one_byte_per_mac = 64.0 / 64.0;
    const double blocked_bytes_per_mac = 256.0 / 1024.0;
    printf("weight bytes/MAC: 1x16 %.2f, 4x64 %.2f\n",
           one_byte_per_mac, blocked_bytes_per_mac);
    assert(one_byte_per_mac == 4.0 * blocked_bytes_per_mac);
    printf("all checks passed\n");
    return 0;
}
