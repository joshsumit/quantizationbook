# Chapter 9: Requantization

Chapter 8 located every boundary in the running block. After Linear1, an exact INT32 accumulator at scale \\(S_{\text{acc}} = 0.000237\\) must become a UINT8 code at scale 0.0891 before Linear2 can read it. The same conversion happens at every GEMM output in every quantized model, and at every point where two branches with different scales meet. This conversion is requantization, and it is the main source of arithmetic error in integer inference after the initial rounding of weights and activations.

This chapter derives requantization from the affine mapping, works the running example through it, and then builds the integer implementation that real kernels use: a 32-bit fixed-point multiplier, a rounding high multiply and a rounding shift. It covers rounding modes and why runtimes disagree by one code, per-channel multipliers, activations fused as clamp bounds, the integer addition scheme for inputs with different scales, concatenation, residual merges, 16-bit activations, and how the errors from many boundaries compound with depth. Afterwards you can compute a kernel's multiplier and shift by hand and predict where two runtimes will produce different outputs.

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

An integer datapath has no floating-point multiplier, so the compiler converts \\(m\\) into integers before the model runs. The representation is a **fixed-point multiplier**: an integer \\(M\\) and a shift \\(n\\) with

\\[
m \approx M \cdot 2^{-n} .
\\]

The kernel then computes \\(A \cdot M\\) in 64-bit integer arithmetic and shifts right by \\(n\\) with rounding. The quality of the approximation depends on how many significant bits \\(M\\) has.

A first attempt fixes \\(n = 31\\) and sets \\(M = \mathrm{round}(m \cdot 2^{31})\\). For B1 this gives \\(M = \mathrm{round}(0.00265993 \times 2^{31}) = 5{,}712{,}162\\), and \\(M/2^{31}\\) differs from \\(m\\) by a relative error of \\(1.9 \times 10^{-8}\\). That is already accurate, but \\(M\\) is below \\(2^{23}\\), so eight of the 31 available bits hold leading zeros. Smaller multipliers lose more bits.

Production kernels normalise the multiplier so it always uses the full 31 bits. Write \\(m\\) as a mantissa and a power of two, the same decomposition a floating-point number uses (Chapter 2):

\\[
m = m_0 \cdot 2^{e}, \qquad m_0 \in [0.5, 1) .
\\]

The C library function `frexp` computes exactly this pair. The integer multiplier is then the Q31 representation of the mantissa, a 32-bit integer whose value is read as a fraction with 31 bits after the binary point:

\\[
M = \mathrm{round}\left(m_0 \cdot 2^{31}\right) \in [2^{30}, 2^{31}), \qquad m \approx M \cdot 2^{e - 31} .
\\]

For B1, \\(m = 0.680943 \times 2^{-8}\\), so \\(e = -8\\) and \\(M = \mathrm{round}(0.680943 \times 2^{31}) = 1{,}462{,}313{,}444\\). The total right shift is \\(31 + 8 = 39\\) bits. The relative error of \\(M \cdot 2^{-39}\\) against \\(m\\) is \\(2.4 \times 10^{-10}\\), about eighty times smaller than with \\(n = 31\\). Because \\(M \geq 2^{30}\\), rounding it to an integer bounds the relative error by \\(2^{-31} \approx 4.7 \times 10^{-10}\\) for any \\(m\\). For an output near code 126, a relative error of \\(2.4 \times 10^{-10}\\) shifts the rescaled value by about \\(3 \times 10^{-8}\\) of a step, so the multiplier approximation changes an output code only when the exact rescaled value lies within that distance of a rounding threshold.

Two edge cases complete the derivation. When \\(m \geq 1\\), the exponent \\(e\\) is positive, and the kernel shifts the input left by \\(e\\) bits before the multiply. For example, \\(m = 1.7 = 0.85 \times 2^{1}\\) gives \\(M = 1{,}825{,}361{,}101\\) and a left shift of 1. Factors above 1 occur in elementwise operations later in this chapter. When rounding \\(m_0 \cdot 2^{31}\\) produces exactly \\(2^{31}\\), which does not fit in INT32, the compiler halves \\(M\\) and increments \\(e\\).

```python
import math

def quantize_multiplier(real):
    """Represent real > 0 as M * 2**(shift - 31), with M a Q31 integer in [2**30, 2**31)."""
    if real == 0.0:
        return 0, 0
    m0, shift = math.frexp(real)          # real = m0 * 2**shift, m0 in [0.5, 1)
    M = round(m0 * (1 << 31))             # Q31 mantissa
    if M == (1 << 31):                    # m0 rounded up to 1.0: renormalise
        M //= 2
        shift += 1
    if shift < -31:                       # too small to represent: flush to zero
        return 0, 0
    return M, shift                       # shift > 0 means left shift (real >= 1)

S_acc, S_out = 0.000237, 0.0891
M, shift = quantize_multiplier(S_acc / S_out)
print(M, shift, M * 2.0 ** (shift - 31))  # 1462313444 -8 0.0026599326...
print(quantize_multiplier(1.7))          # (1825361101, 1)
```

*Listing 9.1 — Computing the Q31 multiplier and shift from a real rescale factor. Full code: `code/ch09/quantize_multiplier.py`.*

## SRDHM and the Rounding Right Shift

The kernel applies \\(M \cdot 2^{e-31}\\) in two integer steps, in the form introduced by Google's gemmlowp library and used by the TFLite reference kernels. The first step is the **saturating rounding doubling high multiply (SRDHM)**. It computes the 64-bit product \\(A \cdot M\\), adds a rounding offset of \\(2^{30}\\), half of \\(2^{31}\\), and keeps the high bits, which equals \\(\mathrm{round}(A \cdot M / 2^{31})\\) with ties rounded toward positive infinity. The name describes the hardware view: doubling the 64-bit product and keeping the high 32 bits is a division by \\(2^{31}\\). The only input pair whose result overflows INT32 is \\(A = M = -2^{31}\\), and the operation saturates that case to the INT32 maximum. Arm NEON provides SRDHM as a single instruction, `SQRDMULH`; on x86 it takes a short sequence of 64-bit multiplies and shifts.

The second step is a **rounding right shift** by the remaining \\(-e\\) bits, which divides by a power of two and rounds to nearest. A plain arithmetic shift would truncate toward negative infinity and bias every output downward by half a step on average, so the kernel adds a rounding offset first. For B1, SRDHM(47,382, 1,462,313,444) = 32,264, because the exact quotient is 32,264.43. Shifting right by 8 with rounding gives \\(32{,}264/256 = 126.03 \to 126\\), the same code as the real-valued calculation.

```c
#include <stdint.h>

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

/* x * M * 2^(shift - 31), the TFLite/gemmlowp "double rounding" pipeline */
static inline int32_t multiply_by_quantized_multiplier(int32_t x, int32_t M, int shift) {
    int left = shift > 0 ? shift : 0;
    int right = shift > 0 ? 0 : -shift;
    return rounding_divide_by_pot(srdhm(x * (1 << left), M), right);
}
```

*Listing 9.2 — SRDHM, rounding right shift and the combined fixed-point rescale. Full code: `code/ch09/fixed_point_requant.c`.*

## Rounding Modes and Bit-Exactness

This book's convention is round-half-to-even (Appendix C), the IEEE 754 default, and it is what ONNX `QuantizeLinear` specifies. Requantization pipelines in deployed runtimes use other rules, and they differ only on ties and near-ties, which is exactly where two implementations produce different codes. Chapter 2 introduced the modes; here is where they meet.

The gemmlowp pipeline in Listing 9.2 rounds twice. SRDHM sends ties toward positive infinity, matching the NEON `SQRDMULH` instruction, and the rounding shift sends ties away from zero. TFLite also offers a single-rounding variant that rounds the full 64-bit product once, with ties toward positive infinity. ONNX Runtime's CPU kernels convert the accumulator to FP32, multiply by a float scale and round half to even. The TOSA `RESCALE` operator selects between the one-step and two-step behaviours with an attribute: a Boolean `double_round` in earlier versions of the specification, and a `rounding_mode` enumeration from TOSA 1.0. Accelerator toolchains define their own pipelines and publish reference implementations for them.

Ties are rare in random data but common in tests. The accumulator value 10 shifted right by 2 is exactly 2.5. Round-half-away-from-zero gives 3, round-half-to-even gives 2, and for -10 the results are -3 and -2. Double rounding adds a second source of disagreement: the first rounding can move a value that was just below a half onto the half, and the second rounding then rounds it up. Both effects change outputs by exactly one code and only at isolated positions.

The practical rule follows. Within one runtime on one target, integer inference is deterministic and should match the runtime's own reference kernel bit for bit. Across runtimes, or between a simulated graph and an integer kernel, expect agreement to within one code at a small fraction of positions, and set test tolerances to one code. When a test requires bit-exact agreement across implementations, the multiplier derivation, the rounding of each step and the order of zero-point addition and clamping must all match.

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

The listing requantizes one row of accumulators with per-channel multipliers and activation bounds. It uses the rescale function from Listing 9.2.

```c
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
```

*Listing 9.3 — Per-channel requantization with a fused activation clamp. Full code: `code/ch09/requantize_per_channel.c`.*

## Integer Addition with Different Scales

An elementwise addition computes \\(r = S_1(q_1 - Z_1) + S_2(q_2 - Z_2)\\). Integer codes from two domains cannot be added directly, for the reason Chapter 8 gave: the same code means different values. The output must also land in a third domain \\((S_{\text{out}}, Z_{\text{out}})\\). An integer add therefore requantizes both inputs to a common intermediate scale, adds, and requantizes the sum.

TFLite's INT8 `ADD` kernel shows how to do this without losing precision. The compiler picks a common scale of \\(2 \max(S_1, S_2)\\), so each input's factor \\(S_i / (2\max(S_1,S_2))\\) is at most 0.5. Before rescaling, the kernel shifts each zero-point-adjusted input left by 20 bits. The zero-point-adjusted input fits in 9 signed bits, so the shifted value fits in 29 bits including the sign, and the 20 extra low-order bits keep the fractional part that the rescale would otherwise round away. The output factor \\(2\max(S_1,S_2) / (2^{20} S_{\text{out}})\\) undoes the shift and converts to the output scale. All three factors become Q31 multipliers by Listing 9.1.

A residual connection supplies a worked example. The main branch has \\(S_1 = 0.042\\), \\(Z_1 = 5\\), and the skip branch has \\(S_2 = 0.037\\), \\(Z_2 = -3\\). The output domain is \\(S_{\text{out}} = 0.06\\), \\(Z_{\text{out}} = 0\\). The inputs are \\(q_1 = 60\\), representing 2.31, and \\(q_2 = 50\\), representing 1.961.

1. Common scale \\(2 \times 0.042 = 0.084\\). Input factors \\(0.5\\) and \\(0.440476\\) become \\((M, e) = (1{,}073{,}741{,}824, 0)\\) and \\((1{,}891{,}830{,}833, -1)\\). The output factor \\(0.084 / (2^{20} \times 0.06) = 1.33514 \times 10^{-6}\\) becomes \\((1{,}503{,}238{,}554, -19)\\).
2. Shift: \\(x_1 = 55 \cdot 2^{20} = 57{,}671{,}680\\) and \\(x_2 = 53 \cdot 2^{20} = 55{,}574{,}528\\).
3. Rescale: 28,835,840 and 24,479,257. Their sum is 53,315,097.
4. Output rescale: 71, then add \\(Z_{\text{out}} = 0\\) and clamp. Code 71 represents 4.26.

The exact sum is \\(2.31 + 1.961 = 4.271\\), which is \\(71.18\\) output steps and rounds to the same code 71. The integer pipeline matches the real computation to the final rounding.

```c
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
```

*Listing 9.4 — Integer addition of two INT8 tensors with different scales. Full code: `code/ch09/add_int8.c`.*

The add costs three fixed-point rescales per element. Elementwise operations read two tensors and write one while doing almost no arithmetic, so they are memory-bound, and the rescales are hidden behind the memory traffic. Their accuracy cost is one rounding per input at the intermediate scale, which the 20-bit shift makes negligible, plus the usual output rounding.

## Concatenation and Scale Unification

Concatenation copies codes. When all inputs and the output share one domain, it is a memory copy with no arithmetic, and a compiler can often eliminate it by having each producer write directly into its slice of the output buffer. When the domains differ, each mismatched input needs a requantization first. TFLite's INT8 specification requires concatenation inputs and output to share their parameters, so its converter must make them agree.

Compilers make them agree by **scale unification**: they assign the output's domain to every input, and each producer requantizes into that domain in its own output stage, where requantization already happens. The cost is resolution. The output range must cover the widest input, so narrower inputs get a coarser step than they would on their own. Suppose branch A has range [0, 4] and branch B has [0, 12], both UINT8. Separately, A's step would be \\(4/255 = 0.0157\\) and B's \\(12/255 = 0.0471\\). Unified, both use 0.0471, so A's step is three times coarser and A loses \\(\log_2 3 = 1.58\\) bits of resolution. A value of 3.137 that A would store as code 200 becomes code 67 in the unified domain, representing 3.153, an error of 0.0159 where A's own grid had at most 0.0078.

The alternative keeps each branch's own scale and inserts explicit rescales at the concatenation. That preserves resolution in the producers and adds one rounding and one pass over memory per mismatched input. The choice depends on how different the ranges are: with similar ranges, unification is nearly free; with ranges that differ by an order of magnitude, the narrow branch loses more than three bits.

## Residual Merges and Scale Alignment

A residual connection adds a block's input to its output: \\(y = x + F(x)\\). The two branches reach the addition through different sequences of operators, so each arrives with its own quantization error and, if calibrated independently, its own domain. The integer add of the previous section handles any pair of domains. At each residual merge, therefore, the errors of both branches combine, and a domain mismatch adds requantization work at the add. In a deep residual network this happens once per block.

**Scale alignment** gives both inputs of the add one shared domain, so the add combines codes without rescaling its inputs. The rescales move into the producers' output stages, where they cost nothing extra. With a shared input domain \\((S, Z)\\), the add computes \\((q_1 - Z) + (q_2 - Z)\\) exactly in integers and applies a single output rescale. If the output also uses \\((S, Z)\\), the add reduces to \\(q_{\text{out}} = \mathrm{clamp}(q_1 + q_2 - Z, q_{\min}, q_{\max})\\), at the cost of clipping sums that exceed the input range. The producers still round once each; alignment removes the extra rounding at the merge.

The opposite approach aligns one branch to the other's domain after the fact. Re-encoding the skip value from the previous example, code 50 in \\((0.037, -3)\\), into the main branch's domain \\((0.042, 5)\\) gives \\(\mathrm{round}(1.961/0.042) + 5 = \mathrm{round}(46.69) + 5 = 52\\). Code 52 represents \\(0.042 \times 47 = 1.974\\), an added error of 0.013 on top of the skip branch's existing error. That extra rounding is what alignment at the producer avoids.

Alignment has the same price as concatenation unification: the shared range must cover both branches, so the branch with the narrower range loses resolution. The decision belongs in the quantization configuration before calibration. The observer at the add (Chapter 12) must see both branches' values and choose one range for them. If each branch is calibrated alone, the compiler finds two domains at the add and has to insert rescales. Chapter 16 names this mechanism Merge Scale Mismatch and gives its diagnostic.

## 16-Bit Activations

Some activations need more resolution than eight bits provide, because their range is wide and the values that matter are small. The common remedy keeps INT8 weights and stores those activations in 16 bits, and runtimes differ in how they encode them. TFLite's 16×8 mode uses symmetric **INT16** with zero-point 0, which keeps the activation zero-point term of Chapter 7 out of the kernels. Qualcomm's QNN toolchain, which names the combination A16W8 (W8A16 in AIMET and AI Hub), keeps the asymmetric scheme of its 8-bit activations by default and stores **UINT16** codes with an offset, so a one-sided tensor uses the whole code range; Chapter 25 shows its encodings. Applied to the running block's hidden activation, with range [0, 22.72], a symmetric INT16 step is \\(22.7205/32{,}767 = 0.000693\\), 128.5 times finer than the UINT8 step of 0.0891, about seven more bits of resolution. An asymmetric UINT16 grid spends all 65,536 codes on the one-sided range, a step of \\(22.7205/65{,}535 = 0.000347\\), 257 times finer than UINT8 and a full eight more bits.

The accumulator pays for those bits. One INT16 × INT8 product can reach \\(32{,}767 \times 127 = 4{,}161{,}409\\), so an INT32 accumulator holds only 516 worst-case terms, fewer than many layers need; a UINT16 code reaches 65,535, which halves the count to 258. TFLite's 16×8 kernels therefore accumulate in INT64 and store the bias as INT64, and the requantization multiplier operates on a 64-bit input. Activations also occupy twice the memory and bandwidth. Hardware support is uneven: many NPUs and DSPs run 16-bit activations natively, while CPU kernels widen them and run more slowly. 16-bit activations are therefore applied to the layers that need them, which is a form of the mixed precision that Chapter 15 develops.

## Compounding Across Depth

Every requantization boundary rounds once, so a network with \\(L\\) layers rounds about \\(L\\) times. Chapter 6 modelled each rounding as independent noise with variance \\(S^2/12\\) and introduced how such errors propagate. This section quantifies the propagation. An error introduced at one boundary enters the next layer as part of its input, and that layer scales it by its weights, so the error at the output depends on all the layers that follow the boundary.

A four-layer chain with scalar gains makes the effect visible. Each layer multiplies its input by a gain \\(m_\ell\\) and then adds its own requantization error \\(\varepsilon_\ell\\). The gains are 1.5, 2.0, 1.8 and 2.5, the errors are 0.004, 0.003, 0.005 and 0.004, and the input is 1.0. These are illustrative numbers.

| Layer | Gain | Local error | Quantized output | Exact output | Accumulated error |
|---|---|---|---|---|---|
| 1 | 1.5 | 0.004 | 1.504 | 1.5 | 0.004 |
| 2 | 2.0 | 0.003 | 3.011 | 3.0 | 0.011 |
| 3 | 1.8 | 0.005 | 5.4248 | 5.4 | 0.0248 |
| 4 | 2.5 | 0.004 | 13.566 | 13.5 | 0.066 |

Every local error is below 0.006, yet the final error is 0.066. The layer-1 error passes through the gains of layers 2, 3 and 4, so it reaches the output multiplied by \\(2.0 \times 1.8 \times 2.5 = 9.0\\) and contributes 0.036, more than half the total. Layer 2's error contributes \\(0.003 \times 4.5 = 0.0135\\), layer 3's contributes \\(0.005 \times 2.5 = 0.0125\\), and layer 4's contributes its own 0.004. The table shows the general rule: an error at boundary \\(k\\) reaches the output scaled by the product of the downstream gains, so early boundaries matter most when the downstream gains exceed 1.

Real layers are matrices, and the scalar gain becomes the effect of the downstream weights on the error vector. Random rounding errors partly cancel in dot products, as Chapter 6 showed, and normalisation layers rescale activations and limit growth. The direction of the conclusion still holds. The fixed-point multiplier error derived earlier in this chapter, around \\(10^{-10}\\) relative, contributes nothing visible next to rounding errors of up to half a step. The levers that reduce compounding are fewer boundaries (Chapter 10), finer output steps at the boundaries that feed high-gain layers, and avoiding clipping, whose errors can exceed a rounding error by orders of magnitude.

## Summary

Requantization converts a value between domains by rescaling with \\(m = S_{\text{acc}}/S_{\text{out}}\\), rounding, adding the output zero-point and clamping. In the running block, accumulator 47,382 leaves boundary B1 as code 126 with an error of 0.0029; nearby accumulators collide on the same code, and accumulator 98,000 clips with an error of 0.51. Integer kernels approximate \\(m\\) by a Q31 multiplier and a shift computed with `frexp`, which gives about \\(10^{-10}\\) relative error, and apply it with a saturating rounding doubling high multiply followed by a rounding right shift. Runtimes differ in how they round ties and whether they round once or twice, so they agree to within one code, and bit-exact tests must match one runtime's pipeline.

Per-channel weight scales become per-channel multipliers at the boundary, and ReLU and ReLU6 become free clamp bounds. Elementwise addition of tensors in different domains uses a common intermediate scale with a 20-bit left shift and three fixed-point rescales. Concatenation and residual merges work best when their inputs share a domain, which costs resolution in the narrower branch and must be decided before calibration. 16-bit activations, symmetric INT16 in TFLite and asymmetric UINT16 by default on Qualcomm's NPU stack, buy seven to eight bits of resolution at the cost of wider accumulation (64-bit in TFLite's kernels) and twice the activation traffic. Errors from successive boundaries compound, and each one reaches the output scaled by the gains of the layers that follow it.

Each boundary costs one rounding and one pass of the tensor through memory. Many of them exist only because adjacent operators were executed separately. Chapter 10 shows how compilers rewrite graphs and fuse operators to remove them.

## Further Reading

- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR. (Section 2.2 introduces the normalised fixed-point multiplier.)
- Google. *gemmlowp*. Documentation and `fixedpoint.h`. (SaturatingRoundingDoublingHighMul, RoundingDivideByPOT.)
- TensorFlow Lite. *TensorFlow Lite 8-bit Quantization Specification*. TensorFlow Lite documentation, including the 16×8 quantization mode.
- TOSA. *TOSA Specification*. `RESCALE` operator.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
