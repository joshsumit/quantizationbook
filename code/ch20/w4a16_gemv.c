/* Chapter 20, Listing 20.2: fused W4A16 matrix-vector product with the group scale factored
 * out of the inner loop.
 *
 * w4a16_gemv reads packed INT4 weights (two's-complement nibbles, even column in the low
 * nibble, as in Listing 20.1) and one FP16 scale per group of g input columns, accumulates each
 * group's integer-weighted partial sum in FP32 and applies the scale once per group.
 *
 * The self-test quantizes a random 64 x 512 matrix (g = 128), runs the kernel, and compares it
 * with a dequantize-then-multiply reference in double precision. It also reproduces the
 * chapter's roofline and fused-versus-unfused arithmetic for the 4096 x 4096 q_proj at batch 1.
 *
 * Build: gcc -std=c11 -Wall -Wextra -O2 w4a16_gemv.c -lm && ./a.out
 * `half` is _Float16 where the compiler provides it, otherwise float.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __FLT16_MAX__
typedef _Float16 half;
#else
typedef float half;
#endif

/*
 * y[n] = sum_k x[k] * w[n][k];
 * w is packed INT4 with one FP16 scale per group.
 */
void w4a16_gemv(const uint8_t *wq, const half *scales, const half *x,
                half *y, int N, int K, int g) {
    for (int n = 0; n < N; n++) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < K; k0 += g) {
            float s = (float)scales[n * (K / g) + k0 / g];
            float part = 0.0f;
            for (int k = k0; k < k0 + g; k += 2) {
                uint8_t b = wq[(n * K + k) / 2];
                int lo = (int)(b & 0xF);  lo = lo > 7 ? lo - 16 : lo;
                int hi = (int)(b >> 4);   hi = hi > 7 ? hi - 16 : hi;
                part += lo * (float)x[k] + hi * (float)x[k + 1];
            }
            acc += s * part;          /* scale applied once per group */
        }
        y[n] = (half)acc;
    }
}

/* Symmetric group-wise INT4 (S = absmax / 7, codes in [-7, 7]) and nibble packing. */
static void quantize_pack_int4(const float *w, uint8_t *wq, half *scales, int N, int K, int g) {
    for (int n = 0; n < N; n++) {
        for (int k0 = 0; k0 < K; k0 += g) {
            float amax = 0.0f;
            for (int k = k0; k < k0 + g; k++)
                amax = fmaxf(amax, fabsf(w[n * K + k]));
            float s = amax > 0.0f ? amax / 7.0f : 1.0f;
            scales[n * (K / g) + k0 / g] = (half)s;
            for (int k = k0; k < k0 + g; k += 2) {
                int q0 = (int)fminf(fmaxf(nearbyintf(w[n * K + k] / s), -7.0f), 7.0f);
                int q1 = (int)fminf(fmaxf(nearbyintf(w[n * K + k + 1] / s), -7.0f), 7.0f);
                wq[(n * K + k) / 2] = (uint8_t)(((q1 & 0xF) << 4) | (q0 & 0xF));
            }
        }
    }
}

/* Reference: unpack every code, multiply by its scale, dot product in double. */
static double reference_row(const uint8_t *wq, const half *scales, const half *x, int n, int K, int g) {
    double acc = 0.0;
    for (int k = 0; k < K; k++) {
        uint8_t b = wq[(n * K + k) / 2];
        int q = (k % 2 == 0) ? (b & 0xF) : (b >> 4);
        q = q > 7 ? q - 16 : q;
        acc += (double)q * (double)(float)scales[n * (K / g) + k / g] * (double)(float)x[k];
    }
    return acc;
}

static uint32_t lcg_state = 12345u;
static float uniform_pm1(void) {                 /* deterministic uniform in [-1, 1) */
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / 8388608.0f - 1.0f;
}

static int failures = 0;
static void check(int ok, const char *what) {
    if (!ok) { printf("FAILED: %s\n", what); failures++; }
}

static void test_kernel(void) {
    enum { N = 64, K = 512, G = 128 };
    static float w[N * K];
    static uint8_t wq[N * K / 2];
    static half scales[N * (K / G)], x[K], y[N];
    for (int i = 0; i < N * K; i++) w[i] = 0.02f * uniform_pm1();
    w[5 * K + 300] = 0.15f;                       /* one large weight widens its group */
    for (int k = 0; k < K; k++) x[k] = (half)uniform_pm1();

    quantize_pack_int4(w, wq, scales, N, K, G);
    w4a16_gemv(wq, scales, x, y, N, K, G);

    double max_rel = 0.0, max_q = 0.0;
    for (int n = 0; n < N; n++) {
        double ref = reference_row(wq, scales, x, n, K, G);
        double exact = 0.0, bound = 0.0;          /* float weights, and the S/2 error bound */
        for (int k = 0; k < K; k++) {
            exact += (double)w[n * K + k] * (double)(float)x[k];
            bound += 0.5 * (double)(float)scales[n * (K / G) + k / G] * fabs((double)(float)x[k]);
        }
        max_rel = fmax(max_rel, fabs((double)(float)y[n] - ref) / (fabs(ref) + 1e-3));
        max_q = fmax(max_q, fabs(ref - exact) / bound);
    }
    printf("W4A16 GEMV %d x %d, g = %d: max |kernel - reference| / |reference| = %.2e\n", N, K, G, max_rel);
    printf("  weight-quantization error / worst-case bound sum S/2 |x| <= %.3f\n", max_q);
    check(max_rel < 2e-3, "kernel matches dequantize-then-multiply reference");
    check(max_q <= 1.0, "quantization error within the S/2 bound");
}

static void worked_example(void) {
    const double bw = 3.35e12, vec_ops = 40e12, tc = 990e12;
    const double n = 4096.0 * 4096.0;
    const double fp16_bytes = 2 * n, int4_bytes = n / 2, scale_bytes = n / 128 * 2;
    const double fused_bytes = int4_bytes + scale_bytes;
    const double t_fp16 = fp16_bytes / bw * 1e6, t_fused = fused_bytes / bw * 1e6;
    const double t_dequant = 4 * n / vec_ops * 1e6;
    const double unfused_bytes = fused_bytes + 2 * fp16_bytes;   /* read packed, write + read FP16 */
    const double t_unfused = unfused_bytes / bw * 1e6;
    printf("ridge %.0f FLOP/byte: FP16 compute-bound at T = %.0f, W4A16 at T = %.0f\n",
           tc / bw, tc / bw, tc / bw / 4);
    printf("FP16: %.0f bytes, %.1f us; tensor-core time %.2f us\n", fp16_bytes, t_fp16, 2 * n / tc * 1e6);
    printf("fused W4A16: %.0f bytes, %.2f us memory, %.2f us dequant (overlapped) -> %.1fx faster\n",
           fused_bytes, t_fused, t_dequant, t_fp16 / t_fused);
    printf("unfused: %.1f MB, %.1f us -> %.1fx slower than FP16\n", unfused_bytes / 1e6, t_unfused, t_unfused / t_fp16);
    check(fabs(tc / bw - 295) < 1 && fabs(tc / bw / 4 - 74) < 0.5, "ridge points 295 and 74");
    check(fabs(16 / 4.125 - 3.9) < 0.05, "bytes ratio including scales about 3.9");
    check(fp16_bytes == 33554432 && fused_bytes == 8650752 && scale_bytes == 262144, "byte counts");
    check(fabs(t_fp16 - 10.0) < 0.05 && fabs(t_fused - 2.58) < 0.005, "10.0 us and 2.58 us");
    check(fabs(4 * n / 1e6 - 67.1) < 0.05 && fabs(t_dequant - 1.68) < 0.005, "67.1 M ops, 1.68 us");
    check(fabs(2 * n / 1e6 - 33.6) < 0.05 && fabs(2 * n / tc * 1e6 - 0.03) < 0.005, "33.6 MFLOP in 0.03 us");
    check(fabs(t_fp16 / t_fused - 3.9) < 0.05, "fused 3.9x faster");
    check(fabs(unfused_bytes / 1e6 - 75.8) < 0.05 && fabs(t_unfused - 22.6) < 0.05, "75.8 MB, 22.6 us");
    check(fabs(t_unfused / t_fp16 - 2.3) < 0.05, "unfused 2.3x slower");
}

int main(void) {
    test_kernel();
    worked_example();
    if (failures) return 1;
    printf("all checks passed\n");
    return 0;
}
