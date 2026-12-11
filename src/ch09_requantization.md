# Chapter 9: Requantization

Chapter 8 located every boundary in the running block. After Linear1, an exact INT32 accumulator at scale \\(S_{\text{acc}} = 0.000237\\) must become a UINT8 code at scale 0.0891 before Linear2 can read it. The same conversion happens at every GEMM output in every quantized model, and at every point where two branches with different scales meet. This conversion is requantization, and it is the main source of arithmetic error in integer inference after the initial rounding of weights and activations.

An integer kernel encodes that ratio as a normalized Q31 multiplier and
exponent, then applies a rounding high multiply and a power-of-two shift.
Worked examples derive the multiplier and rounding choices, then trace an
INT8 residual add; a new section shows how nonlinear operators can remain
in integer arithmetic.

## The Requantization Operation

The accumulator \\(A\\) represents the real value \\(S_{\text{acc}} A\\) (Chapter 7). The output domain has scale \\(S_{\text{out}}\\) and zero-point \\(Z_{\text{out}}\\). Quantizing the real value into the output domain with the mapping of Chapter 4 gives

\\[
q_{\text{out}} = \mathrm{clamp}\left(\mathrm{round}\left(\frac{S_{\text{acc}}}{S_{\text{out}}} A\right) + Z_{\text{out}},\; q_{\min},\; q_{\max}\right).
\\]

This is **requantization**. It has three steps. The rescale multiplies by the real factor \\(m = S_{\text{acc}}/S_{\text{out}}\\). The round produces an integer. The output zero-point is added, and the clamp restricts the result to the output type. For a GEMM output, \\(m = S_x S_{w,n} / S_{\text{out}}\\), which is usually far below 1, because the accumulator scale is the product of two small scales.

Requantization adds two kinds of error, the two kinds Chapter 6 defined. Rounding adds at most half an output step, \\(S_{\text{out}}/2\\), when the value is in range. Clamping adds an error as large as the excess beyond the range when it is not. The clamp also gives the output zero-point a role: \\(Z_{\text{out}}\\) is added before the clamp, so the clamp bounds apply to stored codes.

### Worked Example: Boundary B1

The running block's boundary B1 converts Linear1's accumulator to the hidden activation \\(h\\), UINT8 with \\(S_h = 0.0891\\) and \\(Z_h = 0\\). Take the output channel from Chapter 7 with \\(S_{\text{acc}} = 0.000237\\), rounded as in that chapter. The rescale factor is

\\[
m = \frac{0.000237}{0.0891} = 0.00265993 .
\\]

Three accumulator values show the three outcomes of requantization.

- **In range.** \\(A = 47{,}382\\) represents \\(47{,}382 \times 0.000237 = 11.229534\\). Rescaling gives \\(0.00265993 \times 47{,}382 = 126.0329\\), which rounds to 126. Code 126 represents \\(126 \times 0.0891 = 11.2266\\), an error of 0.0029, well inside the bound \\(S_h/2 = 0.0446\\).
- **Collision.** \\(A = 47{,}490\\) represents 11.25513 and rescales to 126.3202, which also rounds to 126. Two accumulator values that differ by 0.0256 in real terms leave the boundary as the same code. This many-to-one mapping (Chapter 4) is the information requantization discards.
- **Clipping.** \\(A = 98{,}000\\) represents 23.226 and rescales to 260.67, which rounds to 261 and clamps to 255. Code 255 represents 22.7205, an error of 0.5055, more than eleven times the rounding bound.

The four-input channel worked in Chapter 7 produced \\(A = 12{,}106\\), which rescales to 32.20 and leaves B1 as code 32. In each case the arithmetic is the same; the only difference is where the rescaled value lands relative to the grid and its ends. Rounding error is bounded and small, and clipping error is unbounded, which is why calibration (Chapter 12) spends its effort on choosing \\(S_{\text{out}}\\).

## From a Real Multiplier to Integers

An integer datapath has no floating-point multiplier, so the compiler
converts \\(m\\) into integers before the model runs. The representation is a
**fixed-point multiplier**: an integer \\(M\\) and an exponent \\(e\\) with

\\[
m \approx M \cdot 2^{e - 31} .
\\]

The multiplier uses the signed INT32 encoding of a positive fraction; \\(M\\)
lies in \\([2^{30}, 2^{31})\\). The exponent \\(e\\) stores the remaining
power-of-two factor. For example, an exponent of \\(-8\\) means that the
high-multiply result is rounded right by eight more bits.

A first attempt fixes a 31-bit fractional field and sets
\\(M = \mathrm{round}(m \cdot 2^{31})\\). For B1 this gives
\\(M = \mathrm{round}(0.00265993 \times 2^{31}) = 5{,}712{,}162\\), and
\\(M/2^{31}\\) differs from \\(m\\) by a relative error of
\\(1.9 \times 10^{-8}\\). That is already accurate, but \\(M\\) is below
\\(2^{23}\\), so eight of the 31 available bits hold leading zeros. Smaller
multipliers lose more bits.

Production kernels normalize the multiplier so it always uses the full 31
bits. Write \\(m\\) as a mantissa and a power of two, the same decomposition a
floating-point number uses (Chapter 2):

\\[
m = m_0 \cdot 2^{e}, \qquad m_0 \in [0.5, 1) .
\\]

The C library function `frexp` computes exactly this pair. The integer multiplier is then the Q31 representation of the mantissa, a 32-bit integer whose value is read as a fraction with 31 bits after the binary point:

\\[
M = \mathrm{round}\left(m_0 \cdot 2^{31}\right) \in [2^{30}, 2^{31}), \qquad m \approx M \cdot 2^{e - 31} .
\\]

For B1, \\(m = 0.680943 \times 2^{-8}\\), so \\(e = -8\\) and \\(M = \mathrm{round}(0.680943 \times 2^{31}) = 1{,}462{,}313{,}444\\). The total right shift is \\(31 + 8 = 39\\) bits. The relative error of \\(M \cdot 2^{-39}\\) against \\(m\\) is \\(2.4 \times 10^{-10}\\), about eighty times smaller than with the unnormalized 31-bit multiplier. Because \\(M \geq 2^{30}\\), rounding it to an integer bounds the relative error by \\(2^{-31} \approx 4.7 \times 10^{-10}\\) for any \\(m\\). For an output near code 126, a relative error of \\(2.4 \times 10^{-10}\\) shifts the rescaled value by about \\(3 \times 10^{-8}\\) of a step, so the multiplier approximation changes an output code only when the exact rescaled value lies within that distance of a rounding threshold.

When \\(m \geq 1\\), the exponent \\(e\\) is positive, and the kernel shifts
the input left by \\(e\\) bits before the multiply. For example,
\\(m = 1.7 = 0.85 \times 2^{1}\\) gives \\(M = 1{,}825{,}361{,}101\\) and a
left shift of 1. That shift is safe only when
\\(\mathrm{INT32}_{\min} \leq A \cdot 2^e \leq \mathrm{INT32}_{\max}\\);
the kernel must prove the bound or use a saturating shift. The C companion
uses saturation to avoid signed-overflow behavior. When rounding
\\(m_0 \cdot 2^{31}\\) produces exactly \\(2^{31}\\), which does not fit in
INT32, the compiler halves \\(M\\) and increments \\(e\\). If
\\(e < -31\\), the reference helper flushes the multiplier to zero because
its right-shift field cannot represent that exponent; this drops the
corresponding tiny rescale factor to zero.

Backend scale, granularity, and shift limits are part of the target's
numerical contract, not universal properties of NPUs. A backend may restrict
multipliers to per-tensor granularity or a bounded exponent interval; check
the target's supported formats before calibration. HAWQ-V3 is one published
power-of-two (dyadic) scaling design that uses integer multiplication,
addition, and shifts without floating-point operations or integer division.
If a target specifically
requires a scale rounded to a power of two, the nearest choice differs by at
most a factor of \\(\\sqrt{2}\\). For inputs that remain in range, rounding
the step up by that factor can double the uniform-noise variance and cost up
to 3.01 dB of SQNR; rounding down can clip values beyond the new grid. The
target's exact scale and exponent constraints must be checked before
calibration.

```python
import math

def quantize_multiplier(real):
    """Represent a positive real value with a normalized Q31 multiplier."""
    if real == 0.0:
        return 0, 0
    m0, shift = math.frexp(real)
    M = round(m0 * (1 << 31))
    if M == (1 << 31):
        M //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return M, shift

S_acc, S_out = 0.000237, 0.0891
M, shift = quantize_multiplier(S_acc / S_out)
print(M, shift, M * 2.0 ** (shift - 31))  # 1462313444 -8 0.0026599326...
print(quantize_multiplier(1.7))          # (1825361101, 1)
```

*Listing 9.1 — Computing the Q31 multiplier and shift from a real rescale factor. Full code: `code/ch09/quantize_multiplier.py`.*

## SRDHM and the Rounding Right Shift

The kernel applies \\(M \cdot 2^{e-31}\\) in two integer steps, as in the
gemmlowp and TFLite reference pipelines. The first step is the **saturating
rounding doubling high multiply (SRDHM)**. It computes the 64-bit product
\\(A \cdot M\\), rounds it by \\(2^{31}\\), and keeps the high 32 bits. This
equals \\(\mathrm{round}(A \cdot M / 2^{31})\\), with ties rounded toward
positive infinity. Doubling the product and keeping its high 32 bits is the
hardware view of that division. The general instruction saturates the one
overflow pair \\(A = M = -2^{31}\\), but this multiplier encoding always has
positive \\(M\\), so the pair cannot occur here. Arm NEON provides SRDHM as a
single instruction, `SQRDMULH`; on x86 it takes a sequence of 64-bit
multiplies and shifts.

The split keeps the multiply's intermediate in the high 32 bits of the
product, so SIMD kernels can apply it in 32-bit lanes with a high-multiply
instruction. The remaining exponent is handled by a separate shift. A
single-rounding alternative forms the full 64-bit product and rounds once
after the combined shift; it requires a wider intermediate and can round
differently.

The second step is a **rounding right shift** by the remaining \\(-e\\) bits,
which divides by a power of two and rounds to nearest. A plain arithmetic
shift would bias negative values, so the kernel adds a rounding offset first.
For B1, SRDHM(47,382, 1,462,313,444) = 32,264, because the exact quotient is
32,264.43. Shifting right by 8 with rounding gives
\\(32{,}264/256 = 126.03 \to 126\\), the same code as the real-valued
calculation.

The two steps can differ from one rounding of the exact product. With
\\(A = 13\\), multiplier \\(m = 0.2\\), and exponent \\(e=-1\\), SRDHM first
rounds \\(13 \times 0.2 = 2.6\\) to 3. The next step rounds \\(3/2 = 1.5\\)
to 2. One rounding of the exact value \\(13 \times 0.2 / 2 = 1.3\\) gives 1.
The two-step result is therefore one code larger; Listing 9.2 checks both
pipelines.

```c
#include <assert.h>
#include <limits.h>
#include <stdint.h>

/* round(a * b / 2^31), ties toward +infinity; saturate the overflow case */
static inline int32_t srdhm(int32_t a, int32_t b) {
    if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
    int64_t ab = (int64_t)a * (int64_t)b;
    int64_t nudge = ab >= 0 ? (1LL << 30) : (1 - (1LL << 30));
    return (int32_t)((ab + nudge) / (1LL << 31));
}

/* Round x / 2^exponent, with ties away from zero. */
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

/* Apply x * M * 2^(shift - 31) with the two-rounding pipeline. */
static inline int32_t multiply_by_quantized_multiplier(
    int32_t x, int32_t M, int shift) {
    assert(shift >= -31 && shift <= 30);
    int left = shift > 0 ? shift : 0;
    int right = shift > 0 ? 0 : -shift;
    int32_t value = saturating_left_shift(x, left);
    return rounding_divide_by_pot(srdhm(value, M), right);
}
```

*Listing 9.2 — SRDHM, rounding right shift and the combined fixed-point rescale. Full code: `code/ch09/fixed_point_requant.c`.*

## Rounding Modes and Bit-Exactness

This book's convention is round-half-to-even (Appendix C), the IEEE 754 default, and it is what ONNX `QuantizeLinear` specifies. Requantization pipelines in deployed runtimes use other rules, and they differ only on ties and near-ties, which is exactly where two implementations produce different codes. Chapter 2 introduced the modes; here is where they meet.

The gemmlowp pipeline in Listing 9.2 rounds twice. SRDHM sends ties toward positive infinity, matching the NEON `SQRDMULH` instruction, and the rounding shift sends ties away from zero. TFLite also offers a single-rounding variant that rounds the full 64-bit product once, with ties toward positive infinity. ONNX Runtime's CPU kernels convert the accumulator to FP32, multiply by a float scale and round half to even. The TOSA `RESCALE` operator selects between the one-step and two-step behaviors with an attribute: a Boolean `double_round` in earlier versions of the specification, and a `rounding_mode` enumeration from TOSA 1.0. Accelerator toolchains define their own pipelines and publish reference implementations for them.

Ties are rare in random data but common in tests. The accumulator value 10 shifted right by 2 is exactly 2.5. Round-half-away-from-zero gives 3, round-half-to-even gives 2, and for -10 the results are -3 and -2. Double rounding adds a second source of disagreement: the first rounding can move a value that was just below a half onto the half, and the second rounding then rounds it up. Both effects change outputs by exactly one code and only at isolated positions.

Within one runtime on one target, integer inference should match that
runtime's reference kernel bit for bit. Across runtimes, or between a
simulated graph and an integer kernel, expect occasional one-code differences
at ties and near-ties. GPU kernels whose output epilogue uses floating-point
scaling also depend on its precision and the selected kernel. A bit-exact
comparison must match the multiplier derivation, each rounding step, and the
order of zero-point addition and clamping.

## Per-Channel Requantization

With per-channel weights, the accumulator scale differs for each output channel, \\(S_{\text{acc},n} = S_x S_{w,n}\\), so the rescale factor differs too: \\(m_n = S_x S_{w,n} / S_{\text{out}}\\). The compiler stores a vector of multipliers \\(M_n\\) and shifts \\(e_n\\), one pair per output channel, next to the folded bias. The kernel indexes all three by output channel. Storage is about eight bytes per channel, and the arithmetic per output is unchanged. Per-channel requantization is the integer side of the per-channel weight quantization that Chapter 5 recommended for weights.

The output scale stays per tensor. All channels of \\(h\\) share \\(S_h = 0.0891\\), because Linear2 reads them as one input vector and the next dot product needs one activation scale. Per-channel weight scales are therefore absorbed entirely at the boundary: they enter \\(m_n\\) and leave the graph.

## Fused Activations as Clamp Bounds

The clamp at the end of requantization is free, and it can implement any activation that is a clamp in real terms. ReLU becomes a lower bound at the code for real zero, and ReLU6 adds an upper bound at the code for 6.0:

\\[
\text{ReLU: } [\max(q_{\min}, Z_{\text{out}}),\; q_{\max}], \qquad
\text{ReLU6: } [\max(q_{\min}, Z_{\text{out}}),\; \min(q_{\max}, Z_{\text{out}} + \mathrm{round}(6/S_{\text{out}}))].
\\]

For the hidden activation \\(h\\), ReLU gives the bounds [0, 255], the full UINT8 range, which is why Chapter 8 found that ReLU costs nothing. ReLU6 gives [0, 67], because \\(\mathrm{round}(6/0.0891) = 67\\); its upper bound represents \\(67 \times 0.0891 = 5.97\\), the nearest grid point to 6.0. With a signed INT8 output in a symmetric domain (\\(Z_{\text{out}} = 0\\)), the ReLU bound becomes [0, 127], and half the codes go unused, which is the waste Chapter 4 described for symmetric activations.

Listing 9.3 requantizes one row of accumulators with per-channel multipliers
and activation bounds. It uses the rescale function from Listing 9.2.

```c
/* Requantize one INT32 row to UINT8 with per-channel multipliers.
   The activation is encoded by the act_min and act_max bounds. */
void requantize_row_u8(const int32_t *acc, const int32_t *M,
                       const int *shift, int32_t z_out,
                       int32_t act_min, int32_t act_max,
                       uint8_t *out, int N) {
    for (int n = 0; n < N; ++n) {
        int32_t v = multiply_by_quantized_multiplier(acc[n], M[n], shift[n]);
        v += z_out;
        v = v < act_min ? act_min : v;
        v = v > act_max ? act_max : v;
        out[n] = (uint8_t)v;
    }
}
```

*Listing 9.3 — Per-channel requantization with a fused activation clamp. Full code: `code/ch09/requantize_per_channel.c`.*

## Integer Addition with Different Scales

An elementwise addition computes \\(r = S_1(q_1 - Z_1) + S_2(q_2 - Z_2)\\). Integer codes from two domains cannot be added directly, for the reason Chapter 8 gave: the same code means different values. The output must also land in a third domain \\((S_{\text{out}}, Z_{\text{out}})\\). An integer add therefore requantizes both inputs to a common intermediate scale, adds, and requantizes the sum.

The TFLite INT8 `ADD` kernel chooses a common scale of
\\(2\max(S_1,S_2)\\). Each input factor
\\(S_i/(2\max(S_1,S_2))\\) is at most 0.5, so neither input multiplier needs
a positive exponent. The 20-bit pre-shifted inputs fit in signed 29-bit
values; after rescaling, their sum fits in a signed 30-bit intermediate,
with headroom in INT32. Before rescaling, the kernel
shifts each zero-point-adjusted input left by 20 bits. Since
\\(q_i-Z_i\in[-255,255]\\), the largest magnitude is
\\(255 \times 2^{20}=267{,}386{,}880\\), which fits in INT32; the 20 low-order
bits preserve fractional information for the later rescale. The output
factor \\(2\max(S_1,S_2)/(2^{20}S_{\text{out}})\\) undoes that shift and
converts to the output scale. All three factors become Q31 multipliers by
Listing 9.1.

A residual connection supplies a worked example. The main branch has \\(S_1 = 0.042\\), \\(Z_1 = 5\\), and the skip branch has \\(S_2 = 0.037\\), \\(Z_2 = -3\\). The output domain is \\(S_{\text{out}} = 0.06\\), \\(Z_{\text{out}} = 0\\). The inputs are \\(q_1 = 60\\), representing 2.31, and \\(q_2 = 50\\), representing 1.961.

1. Common scale \\(2 \times 0.042 = 0.084\\). Input factors \\(0.5\\) and \\(0.440476\\) become \\((M, e) = (1{,}073{,}741{,}824, 0)\\) and \\((1{,}891{,}830{,}833, -1)\\). The output factor \\(0.084 / (2^{20} \times 0.06) = 1.33514 \times 10^{-6}\\) becomes \\((1{,}503{,}238{,}554, -19)\\).
2. Shift: \\(x_1 = 55 \cdot 2^{20} = 57{,}671{,}680\\) and \\(x_2 = 53 \cdot 2^{20} = 55{,}574{,}528\\).
3. Rescale: 28,835,840 and 24,479,257. Their sum is 53,315,097.
4. Output rescale: 71, then add \\(Z_{\text{out}} = 0\\) and clamp. Code 71 represents 4.26.

The exact sum is \\(2.31 + 1.961 = 4.271\\), which is \\(71.18\\) output
steps and rounds to the same code 71. Listing 9.4 implements these stages;
its exhaustive test checks all 65,536 pairs of INT8 codes.

```c
/* TFLite-style INT8 add with different input and output scales.
   Precompute left_shift = 20, twice_max = 2*max(S1, S2), then the
   three Q31 multiplier and shift pairs for the rescale factors. */
int8_t add_int8(int8_t q1, int8_t q2,
                int32_t z1, int32_t M1, int sh1,
                int32_t z2, int32_t M2, int sh2,
                int32_t z_out, int32_t Mo, int sho) {
    const int left_shift = 20;
    int32_t x1 = (q1 - z1) * (1 << left_shift);
    int32_t x2 = (q2 - z2) * (1 << left_shift);
    int32_t s1 = multiply_by_quantized_multiplier(x1, M1, sh1);
    int32_t s2 = multiply_by_quantized_multiplier(x2, M2, sh2);
    int32_t v = multiply_by_quantized_multiplier(s1 + s2, Mo, sho) + z_out;
    v = v < -128 ? -128 : v;
    v = v > 127 ? 127 : v;
    return (int8_t)v;
}
```

*Listing 9.4 — Integer addition of two INT8 tensors with different scales. Full code: `code/ch09/add_int8.c`.*

The exhaustive test finds that every pair is within one code of the
real-valued formula, with 388 of 65,536 pairs (0.59%) off by one. The add
costs three fixed-point rescales per element. Elementwise operations read
two tensors and write one while doing little arithmetic, so they are
memory-bound, and the rescales are hidden behind the memory traffic. Their
accuracy cost is one rounding per input at the intermediate scale, which the
20-bit shift makes negligible, plus the usual output rounding.

## Concatenation and Scale Unification

Concatenation copies codes. When all inputs and the output share one domain, it is a memory copy with no arithmetic, and a compiler can often eliminate it by having each producer write directly into its slice of the output buffer. When the domains differ, each mismatched input needs a requantization first. TFLite's INT8 specification requires concatenation inputs and output to share their parameters, so its converter must make them agree.

Compilers make them agree by **scale unification**: they assign the output's domain to every input, and each producer requantizes into that domain in its own output stage, where requantization already happens. The cost is resolution. The output range must cover the widest input, so narrower inputs get a coarser step than they would on their own. Suppose branch A has range [0, 4] and branch B has [0, 12], both UINT8. Separately, A's step would be \\(4/255 = 0.0157\\) and B's \\(12/255 = 0.0471\\). Unified, both use 0.0471, so A's step is three times coarser and A loses \\(\log_2 3 = 1.58\\) bits of resolution. A value of 3.137 that A would store as code 200 becomes code 67 in the unified domain, representing 3.153, an error of 0.0159 where A's own grid had at most 0.0078.

The alternative keeps each branch's own scale and inserts explicit rescales at the concatenation. That preserves resolution in the producers and adds one rounding and one pass over memory per mismatched input. The choice depends on how different the ranges are: with similar ranges, unification is nearly free; with ranges that differ by an order of magnitude, the narrow branch loses more than three bits.

## Residual Merges and Scale Alignment

A residual connection adds a block's input to its output: \\(y = x + F(x)\\). The two branches reach the addition through different sequences of operators, so each arrives with its own quantization error and, if calibrated independently, its own domain. The integer add of the previous section handles any pair of domains. At each residual merge, therefore, the errors of both branches combine, and a domain mismatch adds requantization work at the add. In a deep residual network this happens once per block.

**Scale alignment** gives both inputs of the add one shared domain, so the add combines codes without rescaling its inputs. The rescales move into the producers' output stages, where they cost nothing extra. With a shared input domain \\((S, Z)\\), the add computes \\((q_1 - Z) + (q_2 - Z)\\) exactly in integers and applies a single output rescale. If the output also uses \\((S, Z)\\), the add reduces to \\(q_{\text{out}} = \mathrm{clamp}(q_1 + q_2 - Z, q_{\min}, q_{\max})\\), at the cost of clipping sums that exceed the input range. The producers still round once each; alignment removes the extra rounding at the merge.

The opposite approach aligns one branch to the other's domain after the fact. Re-encoding the skip value from the previous example, code 50 in \\((0.037, -3)\\), into the main branch's domain \\((0.042, 5)\\) gives \\(\mathrm{round}(1.961/0.042) + 5 = \mathrm{round}(46.69) + 5 = 52\\). Code 52 represents \\(0.042 \times 47 = 1.974\\), an added error of 0.013 on top of the skip branch's existing error. That extra rounding is what alignment at the producer avoids.

Alignment has the same price as concatenation unification: the shared range
must cover both branches, so the branch with the narrower range loses
resolution. The decision belongs in the quantization configuration before
calibration. The observer, the calibration component that records tensor
ranges, at the add (Chapter 12) must see both branches' values and choose one
range for them. If each branch is calibrated alone, the compiler finds two
domains at the add and has to insert rescales. Chapter 16 names this
mechanism Merge Scale Mismatch and gives its diagnostic.

## 16-Bit Activations

Some activations need more resolution than eight bits provide, because their
range is wide and the values that matter are small. The common remedy keeps
INT8 weights and stores those activations in 16 bits, and runtimes differ in
how they encode them. TFLite's 16×8 mode uses symmetric **INT16** with
zero-point 0, which keeps the activation zero-point term of Chapter 7 out of
the kernels. Qualcomm NPU toolchains use asymmetric **UINT16** codes with an
offset, so a one-sided tensor can use the full code range; Chapter 25 describes
their encodings. Applied to the running block's hidden activation, with range
[0, 22.72], a symmetric INT16 step is
\\(22.7205/32{,}767 = 0.000693\\), 128.5 times finer than the UINT8 step of
0.0891, about seven more bits of resolution. An asymmetric UINT16 grid spends
all 65,536 codes on the one-sided range, a step of
\\(22.7205/65{,}535 = 0.000347\\), 257 times finer than UINT8 and a full eight
more bits.

The accumulator pays for those bits. One INT16 × INT8 product can reach \\(32{,}767 \times 127 = 4{,}161{,}409\\), so an INT32 accumulator holds only 516 worst-case terms, fewer than many layers need; a UINT16 code reaches 65,535, which halves the count to 258. TFLite's 16×8 kernels therefore accumulate in INT64 and store the bias as INT64, and the requantization multiplier operates on a 64-bit input. Activations also occupy twice the memory and bandwidth. Hardware support is uneven: many NPUs and DSPs run 16-bit activations natively, while CPU kernels widen them and run more slowly. 16-bit activations are therefore applied to the layers that need them, which is a form of the mixed precision that Chapter 15 develops.

## Compounding Across Depth

Every requantization boundary rounds once, so a network with \\(L\\) layers
rounds about \\(L\\) times. Chapter 6 modeled each rounding as independent
noise with variance \\(S^2/12\\) and described how such errors propagate. An
error introduced at one boundary enters the next layer as part of its input,
and that layer scales it by its weights, so the error at the output depends
on all the layers that follow the boundary.

A four-layer chain with scalar gains makes the effect visible. Each layer
multiplies its input by a gain \\(m_\ell\\) and then adds its own
requantization error \\(\varepsilon_\ell\\). The gains are 1.5, 2.0, 1.8
and 2.5, the errors are 0.004, 0.003, 0.005 and 0.004, and the input is 1.0.
These are illustrative numbers; Table 9.1 traces each error to the output.

| Layer | Gain | Local error | Quantized output | Exact output | Accumulated error |
|---|---|---|---|---|---|
| 1 | 1.5 | 0.004 | 1.504 | 1.5 | 0.004 |
| 2 | 2.0 | 0.003 | 3.011 | 3.0 | 0.011 |
| 3 | 1.8 | 0.005 | 5.4248 | 5.4 | 0.0248 |
| 4 | 2.5 | 0.004 | 13.566 | 13.5 | 0.066 |
*Table 9.1 — Illustrative error growth through four scalar layers.*

Every local error in Table 9.1 is below 0.006, yet the final error is 0.066.
The layer-1 error passes through the gains of layers 2, 3 and 4, so it
reaches the output multiplied by \\(2.0 \times 1.8 \times 2.5 = 9.0\\) and
contributes 0.036, more than half the total. Layer 2's error contributes
\\(0.003 \times 4.5 = 0.0135\\), layer 3's contributes
\\(0.005 \times 2.5 = 0.0125\\), and layer 4's contributes its own 0.004.
An error at boundary \\(k\\) reaches the output scaled by the product of the
downstream gains, so early boundaries matter most when those gains exceed 1.

Real layers are matrices, and the scalar gain becomes the effect of the downstream weights on the error vector. Random rounding errors partly cancel in dot products, as Chapter 6 showed, and normalization layers rescale activations and limit growth. The direction of the conclusion still holds. The fixed-point multiplier error derived earlier in this chapter, around \\(10^{-10}\\) relative, contributes nothing visible next to rounding errors of up to half a step. The levers that reduce compounding are fewer boundaries (Chapter 10), finer output steps at the boundaries that feed high-gain layers, and avoiding clipping, whose errors can exceed a rounding error by orders of magnitude.

## Integer Nonlinear Operators

Linear operators can move a scale through a sum or product. A nonlinear
operator changes that relationship, so the integer code alone cannot be
transformed by the same linear rule. A finite input code space offers one
direct solution: precompute each possible output and store the results in a
lookup table (LUT).

### INT8 Lookup Tables

An INT8 input has 256 possible codes. For an input domain
\\((S_{\text{in}}, Z_{\text{in}})\\) and output domain
\\((S_{\text{out}}, Z_{\text{out}})\\), a table stores
\\(T[q-q_{\min,\text{in}}] =
\mathrm{clamp}(\mathrm{round}(f(S_{\text{in}}(q-Z_{\text{in}}))/
S_{\text{out}})+Z_{\text{out}},q_{\min,\text{out}},q_{\max,\text{out}})\\)
for each valid input code. The function,
dequantization, output rescale, rounding, and clamp are folded into those
entries; runtime execution needs an indexed read per element. A one-byte
table takes 256 bytes, small enough for many kernels to keep in cache.

Listing 9.5 builds a sigmoid table on the running example's UINT8 domain,
with \\(S_{\text{in}}=7.4/255\\), \\(Z_{\text{in}}=79\\), and output scale
\\(1/256\\). Input code 79 represents zero, so its entry is 128, the
quantized sigmoid value 0.5. Across all 256 inputs the table has 172
distinct output codes; for this domain its maximum error against sigmoid is
half an output step. The table exactly implements the stated quantize-after-
function mapping for every code; it does not recover information lost when
the input was quantized.

```python
def build_lut(fn, s_in, z_in, s_out, z_out, q_min=0, q_max=255):
    q = np.arange(q_min, q_max + 1)
    real = fn(s_in * (q - z_in))
    codes = np.rint(real / s_out) + z_out
    return np.clip(codes, q_min, q_max).astype(np.int32)

table = build_lut(sigmoid, 7.4 / 255, 79, 1 / 256, 0)
assert table[79] == 128
```

*Listing 9.5 — Building a 256-entry INT8 unary-function table. Full code:
`code/ch09/lut_int8.py`.*

### Interpolated INT16 Tables

A full INT16-to-INT16 table needs 65,536 entries, or 128 KiB. The TFLite
INT16 reference table uses 513 knots (1,026 bytes): 512 intervals of 128
input codes each plus the final endpoint needed by interpolation. The upper input bits select
neighboring knots, and the low seven bits give the interpolation fraction.
For sigmoid on the input grid \\(S_{\text{in}}=8/32768\\), the real interval
between knots is \\(h_{\mathrm{LUT}}=128S_{\text{in}}=1/32\\). Linear
interpolation has error at most
\\(h_{\mathrm{LUT}}^2\max|f''|/8\\); sigmoid's maximum second derivative
magnitude is about 0.0962, giving \\(1.17\times10^{-5}\\), or 0.38 output
steps at \\(S_{\text{out}}=1/32768\\). The second derivative measures the
function's local curvature and determines this interpolation bound.

The mathematical bound excludes rounding the knots and interpolation
arithmetic. Listing 9.6 checks every INT16 code: the interpolated result is
at most one code from the exactly rounded table result, differs at 21.6% of
inputs, and has 1.26 steps maximum error against the real sigmoid. Its
root-mean-square (RMS) error is 0.39 steps, compared with 0.29 steps from
final rounding alone.

```python
index = 256 + (q >> 7)
fraction = q & 0x7F
base, next_value = table[index], table[index + 1]
result = base + (((next_value - base) * fraction + 64) >> 7)
```

*Listing 9.6 — Selecting and interpolating INT16 table knots. Full code:
`code/ch09/lut_int16.py`.*

### Integer Softmax, GELU, and LayerNorm

LUTs suit elementwise operators with compact input domains. Softmax
normalizes a row of scores into probabilities that sum to one; each output
depends on the full row's denominator. Layer normalization (LayerNorm)
depends on row statistics. I-BERT, an integer-only BERT quantization method,
computes these operators with widened integer arithmetic. Its nonlinear
approximations use INT32 intermediates, then requantize the results for the
following INT8 operator.

Softmax first subtracts the row maximum, making every exponent input
non-positive. Write each logit (an unnormalized score) as
\\(x=-z\ln 2+p\\), where \\(z\\) is a nonnegative integer and
\\(-\ln2 < p \leq 0\\). Here \\(\ln\\) denotes the natural logarithm. Then
\\(\exp(x)=2^{-z}\exp(p)\\); a second-order polynomial approximates the
bounded part:
\\(\exp(p)\approx0.3585(p+1.353)^2+0.344\\). Integer fixed-point products
evaluate the polynomial, a right shift applies \\(2^{-z}\\), and integer
normalization divides each term by their row sum. The output grid in Listing
9.7 has scale \\(1/256\\). Its Q30 intermediates are integers with 30
fractional bits, retaining the polynomial precision until normalization.

The worked row uses logits \\([2,1,0.09375,-1.5]\\), represented by codes
\\([128,64,6,-96]\\) at scale \\(1/64\\). Listing 9.7 returns
\\([166,61,25,5]\\), matching round-half-to-even of the 32-bit
floating-point (FP32) softmax on all four entries. In the first draft, the
range-reduction constant was truncated
to input-code units and polynomial coefficients were floored at that scale;
the error accumulated across the right shifts. Q30 range reduction and
coefficients correct that source of the mismatch. On 20 seeded rows of
width 4,096, the corrected integer path has a worst error of 0.503 output
steps against FP32 and differs from exact output rounding at five of 81,920
positions.

```python
def exp_q30(x_q30):
    z = (-x_q30) // LN2_Q30
    p = x_q30 + z * LN2_Q30
    t = p + B_Q30
    t_squared = round_div_even(t * t, ONE)
    value = round_div_even(A_Q30 * t_squared, ONE) + C_Q30
    return 0 if z >= 31 else round_div_even(value, 1 << z)
```

*Listing 9.7 — Fixed-point exponential used by integer softmax. Full code:
`code/ch09/int_softmax.py`.*

The Gaussian error linear unit (GELU) is
\\(x[1+\mathrm{erf}(x/\sqrt{2})]/2\\), where \\(\mathrm{erf}\\) is the
Gaussian error function. I-BERT approximates that term with a clipped,
signed second-order polynomial; its reported maximum absolute GELU error is
0.018 over \\([-4,4]\\). With
\\(x=1\\), the integer companion returns 0.837172, compared with the
reference value 0.841345. The companion's measured maximum error is 0.01815.
This polynomial costs a few fixed-point multiplications and clamps, whereas
a table trades that arithmetic for memory reads.

LayerNorm computes a row mean, subtracts it, finds the variance, and divides
by its square root. Integer implementations accumulate the sum and squared
deviations in widened integers, then use an integer square root and
fixed-point division. Newton iteration, an iterative approximation, updates
\\(u_{\text{next}}=\lfloor(u+\lfloor v/u\rfloor)/2\rfloor\\) to find
\\(\lfloor\sqrt{v}\rfloor\\); a small epsilon is added to the variance in the
same fixed-point scale. The learned scale and offset use additional
fixed-point multiply and add operations. For the row \\([1,2,4,5]\\), the
mean is 3, variance is 2.5, and normalized values are
\\([-1.2649,-0.6325,0.6325,1.2649]\\). The companion reproduces these
values using Q30 inputs and integer sums, square root, and division.

LayerNorm requires dynamic row statistics and a square-root or reciprocal-
square-root operation. A deployment can keep the norm in FP16 when its
target lacks an efficient integer reduction path, or when the FP16 statistics
meet the model's accuracy target. The resulting INT8 → FP16 → INT8 precision
boundary converts the quantized producer's output to FP16, runs the norm,
and quantizes its result for the next integer operator, adding FP16 and
quantization rounding. This mixed path has different accuracy and memory
traffic from an integer-only norm. Listing 9.8 contains the integer
polynomial and normalization reference.

```python
scaled = multiply_q30(x_q30, INV_SQRT2_Q30)
if scaled == 0:
    erf = 0
else:
    offset = min(abs(scaled), GELU_LIMIT_Q30) + GELU_B_Q30
    square = multiply_q30(offset, offset)
    magnitude = ONE + multiply_q30(GELU_A_Q30, square)
    erf = magnitude if scaled > 0 else -magnitude
gelu = round_div_even(multiply_q30(x_q30, ONE + erf), 2)

count = len(row_q30)
mean = round_div_even(sum(row_q30), count)
centered = [value - mean for value in row_q30]
variance = round_div_even(sum(v * v for v in centered), count)
stddev = integer_sqrt_round_even(variance)
normalized = [round_div_even(v * ONE, stddev) for v in centered]
```

*Listing 9.8 — Integer GELU and LayerNorm reference arithmetic. Full code:
`code/ch09/int_nonlinearities.py`.*

## Summary

Requantization converts a value between domains by rescaling with
\\(m = S_{\text{acc}}/S_{\text{out}}\\), rounding, adding the output
zero-point, and clamping. In the running block, accumulator 47,382 leaves
boundary B1 as code 126 with error 0.0029; nearby accumulators collide on
the same code, and accumulator 98,000 clips with error 0.51. Integer kernels
approximate \\(m\\) by a Q31 multiplier and exponent, then apply a rounding
high multiply followed by a shift. Runtimes differ in their tie rules and
whether they round once or twice, so bit-exact tests must match one runtime's
pipeline.

Per-channel weight scales become per-channel multipliers, and ReLU and ReLU6
become clamp bounds. TFLite INT8 addition uses an intermediate scale twice
the larger input scale and differs from exact rounding by one code for 0.59%
of all tested input pairs. INT8 unary functions can use 256-entry tables;
INT16 table kernels interpolate between 513 knots. I-BERT-style softmax,
GELU, and LayerNorm use widened integer arithmetic, while an FP16 norm
creates a conversion and rounding boundary. Concatenation and residual
merges work best when their inputs share a domain, and errors at early
boundaries are scaled by the layers that follow.

Each boundary costs a rounding and a pass over the tensor; adjacent
operators can often be fused to remove it. Chapter 10 shows how compilers
rewrite graphs and fuse operators.

## Further Reading

- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- Kim, S., Gholami, A., Yao, Z., Mahoney, M.W., Keutzer, K. (2021). *I-BERT: Integer-only BERT Quantization*. Proceedings of the 38th International Conference on Machine Learning, PMLR 139:5506–5518.
- Yao, Z., Dong, Z., Zheng, Z., Gholami, A., Yu, J., Tan, E., Wang, L., Huang, Q., Wang, Y., Mahoney, M., Keutzer, K. (2021). *HAWQ-V3: Dyadic Neural Network Quantization*. Proceedings of the 38th International Conference on Machine Learning, PMLR 139:11875–11886.
- TensorFlow. (2024). *TensorFlow Lite 8-bit quantization specification*. Documentation.
- TensorFlow. (2024). *Post-training integer quantization with int16 activations*. Documentation.
- TensorFlow. (2022). *TensorFlow Lite table operator reference tests*. Source code.
- Arm. (2025). *TOSA Specification, version 1.0.1*. Documentation.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
