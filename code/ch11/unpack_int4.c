/* Chapter 11, Listing 11.3: unpacking signed INT4 weights (two per byte, low nibble first)
 * and dequantizing them with one scale per group of 128 (Chapter 5).
 *
 * Build and run:  gcc -std=c11 -Wall -Wextra -O2 unpack_int4.c -o unpack_int4 && ./unpack_int4
 *
 * The self-test checks the chapter's byte 0xB3 -> (3, -5), every one of the 256 byte values,
 * and a pack/unpack round trip over two groups with different scales.
 * Note: `(int8_t)byte >> 4` relies on two things that are implementation-defined before C23,
 * the conversion of 0x80..0xFF to int8_t and the right shift of a negative value; GCC and
 * Clang wrap and shift arithmetically. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

/* ---- Listing 11.3 ---- */

/* Unpack 2*n signed INT4 weights (two per byte, low nibble first) and dequantize
   with one scale per group of 128. Each weight costs a shift or mask, a sign
   extension, a convert and a multiply before any FMA can use it. */
void unpack_int4_dequant(const uint8_t *packed, const float *group_scale,
                         float *w, int n) {
    for (int i = 0; i < n; ++i) {
        uint8_t byte = packed[i];
        int8_t lo = (int8_t)(byte << 4) >> 4;          /* sign-extend low nibble */
        int8_t hi = (int8_t)byte >> 4;                 /* arithmetic shift: high nibble */
        float s = group_scale[(2 * i) / 128];
        w[2 * i]     = s * (float)lo;
        w[2 * i + 1] = s * (float)hi;
    }
}

/* ---- Self-test ---- */

/* Pack two INT4 values in [-8, 7]: low nibble first. */
static uint8_t pack_pair(int lo, int hi) {
    return (uint8_t)((lo & 0x0F) | ((hi & 0x0F) << 4));
}

/* Portable decoding of one nibble, without implementation-defined behaviour. */
static int nibble_to_int(unsigned v) { return v >= 8 ? (int)v - 16 : (int)v; }

#define N_WEIGHTS 256            /* two groups of 128 */

int main(void) {
    /* The chapter's example: 0xB3 holds 3 (low) and 0xB = -5 (high). */
    const uint8_t b3 = 0xB3;
    const float one = 1.0f;
    float pair[2];
    unpack_int4_dequant(&b3, &one, pair, 1);
    printf("0xB3 -> (%g, %g)\n", pair[0], pair[1]);
    assert(pair[0] == 3.0f && pair[1] == -5.0f);

    /* Every byte value against the portable decoding. */
    for (int v = 0; v < 256; ++v) {
        uint8_t byte = (uint8_t)v;
        unpack_int4_dequant(&byte, &one, pair, 1);
        assert(pair[0] == (float)nibble_to_int(v & 0x0F));
        assert(pair[1] == (float)nibble_to_int(v >> 4));
    }
    printf("all 256 byte values decode correctly\n");

    /* Round trip with per-group scales: weights 0..127 use scale[0], 128..255 scale[1]. */
    int q[N_WEIGHTS];
    uint8_t packed[N_WEIGHTS / 2];
    const float group_scale[2] = {0.02f, 0.5f};
    float w[N_WEIGHTS];
    for (int i = 0; i < N_WEIGHTS; ++i) q[i] = (i * 7 + 3) % 16 - 8;   /* covers [-8, 7] */
    for (int i = 0; i < N_WEIGHTS / 2; ++i) packed[i] = pack_pair(q[2 * i], q[2 * i + 1]);
    unpack_int4_dequant(packed, group_scale, w, N_WEIGHTS / 2);
    for (int i = 0; i < N_WEIGHTS; ++i)
        assert(w[i] == group_scale[i / 128] * (float)q[i]);
    printf("w[126..129] = %g %g | %g %g (group boundary at 128)\n", w[126], w[127], w[128], w[129]);
    printf("all checks passed\n");
    return 0;
}
