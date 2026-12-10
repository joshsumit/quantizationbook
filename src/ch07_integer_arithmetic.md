# Chapter 7: Integer Arithmetic and Accumulators

Part I built the vocabulary for representing one tensor. Chapter 4 mapped real values to integer codes with a scale \\(S\\) and a zero-point \\(Z\\), Chapter 5 decided how many tensors share one scale, and Chapter 6 measured the rounding and clipping error that the mapping introduces. All of that describes storage. A quantized model earns its speed only when the hardware computes directly on the codes, multiplying INT8 by INT8 and adding the products in an integer register.

This chapter follows the codes into the arithmetic. It defines multiply-accumulate and matrix products, lowers convolution to the same GEMM form, bounds accumulator widths, derives the zero-point corrections, and shows how a compiler folds constant corrections into an INT32 bias. By the end, you can trace a linear or convolution layer's exact integer accumulator, including narrow INT16 bounds and the A2Q constraint. Chapter 9 then converts that accumulator back to eight bits.

## The Running Example for Part II

Every chapter in Part II uses the same two-layer block, so the numbers carry from chapter to chapter. The block is `Linear1 → ReLU → Linear2`, the core of a multilayer perceptron. Linear1 maps 512 input features to 256 hidden features, and Linear2 maps 256 hidden features to 64 outputs. Following the convention in Appendix C, each layer computes \\(Y = XW^\top + b\\) with \\(W\\) stored as [out, in], so one row of \\(W\\) belongs to one output channel.

The input activation is the Part I tensor with observed range [-2.3, 5.1], quantized to UINT8 with \\(S_x = 7.4/255 = 0.0290196\\) and \\(Z_x = 79\\) (Chapter 4). The weights of both layers are INT8, symmetric, per output channel, with the restricted range [-127, 127] from Chapter 4, so every weight zero-point is 0. The hidden activation after ReLU is UINT8 with \\(S_h = 0.0891\\) and \\(Z_h = 0\\), which covers [0, 22.72]. The block output is INT8 with \\(S_y = 0.05\\) and \\(Z_y = -4\\), which covers [-6.2, 6.55]. Calibration (Chapter 12) is the process that chooses these activation ranges; here they are given.

| Tensor | Shape | Type | Scale | Zero-point |
|---|---|---|---|---|
| \\(x\\) (input) | [T, 512] | UINT8 | 0.0290196 | 79 |
| \\(W_1\\) | [256, 512] | INT8 | one \\(S_{w_1,n}\\) per row | 0 |
| \\(h\\) (after ReLU) | [T, 256] | UINT8 | 0.0891 | 0 |
| \\(W_2\\) | [64, 256] | INT8 | one \\(S_{w_2,n}\\) per row | 0 |
| \\(y\\) (output) | [T, 64] | INT8 | 0.05 | -4 |

*Table 7.1 — Quantization domains in the Part II running example.*

Table 7.1 fixes the contract for every tensor in the block. Two choices
matter here: the input activation has a nonzero zero-point, and every weight
zero-point is zero. This is the common deployment pattern described in
Chapter 4, and it shapes the arithmetic in this chapter.

Figure 7.1 traces the two layers from the UINT8 input through their INT32
accumulators to the output domain.

```text
 x   UINT8 [T, 512]    S = 0.0290196, Z = 79
 |
 v
 Linear1   W1: INT8 [256, 512], one scale per row, Z = 0
 |         INT32 accumulator [T, 256]
 v
 convert to 8 bits (Chapter 9), ReLU
 |
 h   UINT8 [T, 256]    S = 0.0891, Z = 0
 |
 v
 Linear2   W2: INT8 [64, 256], one scale per row, Z = 0
 |         INT32 accumulator [T, 64]
 v
 convert to 8 bits (Chapter 9)
 |
 y   INT8 [T, 64]      S = 0.05, Z = -4
```

*Figure 7.1 — The Part II running example. Each linear layer reads 8-bit codes and produces an INT32 accumulator; Chapter 9 explains how each accumulator returns to 8 bits.*

## Multiply-Accumulate, Dot Products, GEMM and GEMV

The unit of work in a linear layer is the **multiply-accumulate (MAC)**: multiply two numbers and add the product to a running sum, \\(a \leftarrow a + x \cdot w\\). One MAC counts as two operations (Appendix C), so a chip quoted at 100 TOPS performs 50 trillion MACs per second. A **dot product** of length \\(K\\) is a chain of \\(K\\) MACs that starts from zero, or from a bias.

A linear layer applied to a batch of \\(T\\) rows is a **GEMM** (general matrix-matrix multiply): \\(Y = XW^\top\\) with \\(X\\) of shape [T, K] and \\(W\\) of shape [N, K] computes \\(T \cdot N\\) dot products of length \\(K\\), for \\(T \cdot N \cdot K\\) MACs. When \\(T = 1\\), the same computation is a **GEMV** (matrix-vector multiply). The distinction matters for performance. A GEMM reuses each weight across \\(T\\) rows, while a GEMV reads every weight once for a single row, which makes it memory-bound in the sense of Chapter 1. For the running example, Linear1 costs \\(256 \times 512 = 131{,}072\\) MACs per row and Linear2 costs \\(64 \times 256 = 16{,}384\\).

In a quantized layer, each MAC multiplies two integer codes and adds the product into an integer **accumulator**, the register that holds the running sum. The rest of this chapter answers two questions about that register: how many bits it needs, and what real value it holds when the loop finishes.

## Convolution as a Matrix Product

A convolution computes a dot product between each output filter and each
input patch. For an input with \\(C_{\mathrm{in}}\\) channels and a
\\(k_H \times k_W\\) filter, flattening one patch gives a reduction length
\\(K = C_{\mathrm{in}} k_H k_W\\). Flattening the output positions into rows
turns the operation into a GEMM with \\(M = B H_{\mathrm{out}} W_{\mathrm{out}}\\)
rows and \\(C_{\mathrm{out}}\\) output columns. **im2col** materializes those
rows as a matrix; **implicit GEMM** computes the same patch addresses while
loading tiles, avoiding the temporary matrix and its memory traffic. Both use
the dot-product arithmetic derived in this chapter, with one weight scale per
output channel.

The zero code in a padded integer tensor does not generally represent real
zero. The padding value must be \\(Z_x\\), so its centered activation
\\(q_x-Z_x\\) is zero. For a 3×3 filter at an image corner, five of the nine
positions lie outside the image. With 64 input channels, that is 320 padded
values. If \\(Z_x=10\\) and all corresponding weight codes are 1, writing
code 0 instead of code 10 changes the corrected accumulator by
\\(-320 \times 10=-3{,}200\\). Listing 7.4 checks the correct padding against
a dequantized reference and triggers this wrong-padding error deliberately.

**Grouped convolution** divides the input channels into groups; each output
channel reads only the channels in its group, so its reduction length is
\\((C_{\mathrm{in}}/G) k_H k_W\\) for \\(G\\) groups. **Depthwise convolution**
is the special case \\(G=C_{\mathrm{in}}\\), with one spatial filter per input
channel (or a small channel multiplier). Its reduction length is only
\\(k_H k_W\\), and the many independent short reductions usually provide less
weight reuse than a dense convolution. Per-output-channel weight scales keep
each filter's range independent; depthwise filters make this especially
useful because each channel has a separate filter and range.

Winograd algorithms reduce the number of multiplications for small spatial
filters by transforming input tiles and filters before multiplying them.
Those transforms change value ranges and add rounding points: published
F(2×2, 3×3) and F(4×4, 3×3) input transforms can grow magnitudes by up to
4× and 100×, respectively. A conventional INT8 path may therefore use direct
convolution or im2col, while a Winograd path needs calibrated transformed
domains or wider intermediates. LoWino demonstrates that quantizing in the
Winograd domain can preserve accuracy while retaining the reduced
multiplication count; the transform and quantizer must be designed together.

The companion implementation below uses explicit im2col for clarity. It
tests both the padding code and grouped/depthwise cases.

```python
q, real = qconv2d_im2col(x_q, w_q, s_x, s_w, z_x, groups=1)
wrong, _ = qconv2d_im2col(
    x_q, w_q, s_x, s_w, z_x, groups=1, pad_code=0)
assert np.array_equal(real, float_conv2d(x_q, w_q, s_x, s_w, z_x))
assert not np.array_equal(q, wrong)
```

*Listing 7.4 — Integer convolution through im2col, including the padding
pitfall. Full code: `code/ch07/qconv2d_im2col.py`.*

## Bit Growth and Accumulator Width

Multiplying two \\(b\\)-bit integers produces a result of up to \\(2b\\) bits, and adding \\(K\\) such products adds up to \\(\lceil \log_2 K \rceil\\) more bits. This **bit growth** sets the accumulator width. The product ranges depend on the signedness of the operands:

| Operands | Product range | Fits in INT16? |
|---|---|---|
| INT8 × INT8, restricted [-127, 127] | [-16,129, 16,129] | yes |
| INT8 × INT8, full range, corner \\((-128)(-128)\\) | up to 16,384 | yes |
| UINT8 × INT8 | [-32,640, 32,385] | yes |
| sum of two UINT8 × INT8 products | [-65,280, 64,770] | no |

*Table 7.2 — Product ranges and the limits of 16-bit pairwise sums.*

Table 7.2 shows why a product that fits in INT16 does not imply a safe
pairwise sum. Every single 8-bit product fits in 16 bits. Sums of two products can exceed
that range. Two restricted INT8 products sum to at most 32,258, which still
fits in INT16. Two full-range products of \\(-128 \times -128\\) sum to
32,768, one past the INT16 maximum of 32,767. That corner case is one reason
Chapter 4's restricted range exists: some SIMD instructions form pairwise
16-bit partial sums so one instruction handles several products in parallel;
the range restriction prevents the packed sum from saturating. Two UINT8 ×
INT8 products already overflow INT16, which matters for one x86 instruction
in Chapter 11.

For a dot product of length \\(K\\) whose products are bounded by
\\(P_{\max}\\) in magnitude, the accumulator must hold
\\(A_{\max}=K \cdot P_{\max}\\), and a signed accumulator needs

\\[
\text{bits}\_{\text{acc}} = 1 + \left\lceil \log_2 (A_{\max} + 1) \right\rceil .
\\]

For Linear1, \\(K=512\\) and UINT8 × INT8 products are bounded by
\\(255 \times 128=32{,}640\\), so
\\(A_{\max}=512 \times 32{,}640=16{,}711{,}680\\). This is just below
\\(2^{24}=16{,}777{,}216\\), so 25 signed bits suffice. INT32 is the standard
accumulator because it leaves wide headroom. It holds
\\(\lfloor(2^{31}-1)/32{,}640\rfloor=65{,}793\\) worst-case UINT8 × INT8
terms, or 133,144 worst-case restricted INT8 × INT8 terms. Linear layers in
current networks have \\(K\\) in the hundreds to tens of thousands, so INT32
accumulation of 8-bit operands is exact in practice. The headroom shrinks
for 16-bit activations, which Chapter 9 covers.

Chapter 2 introduced two overflow behaviors of integer arithmetic. When the
accumulator is too narrow, two's-complement addition **wraps around**: the
result is the true sum modulo \\(2^{\text{bits}}\\), so 40,000 in an INT16
register reads back as \\(40{,}000-65{,}536=-25{,}536\\). Some instructions
**saturate**, clamping the result to the largest or smallest representable
value. Chapter 3 used saturation for clipping a real value to the ends of
the quantization grid; here it means arithmetic overflow handling inside a
register. Both overflow behaviors are silent: hardware raises no exception,
integer arithmetic has no NaN or infinity to signal the problem, and the
output is a plausible-looking wrong number. A saturated result is closer to
the truth than a wrapped one and is still wrong. Accumulator width is
therefore a correctness property that a kernel must guarantee by
construction. Chapter 16 names this failure class Numerical Overflow and
shows how to detect it.

The scalar kernel in Listing 7.1 makes the standard widths explicit. Each
product is widened to INT32 before it is added, and the loop starts from a
precomputed INT32 bias, which the last sections of this chapter derive.

```c
#include <stdint.h>

/* Y[t][n] = sum_k X[t][k] * W[n][k] + bias_fold[n], all in INT32.
   X: UINT8 activations [T][K], W: INT8 weights [N][K]
   (row = output channel). */
void qgemm_u8s8_s32(const uint8_t *X, const int8_t *W, const int32_t *bias_fold,
                    int32_t *Y, int T, int N, int K) {
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = bias_fold[n];          /* folded bias */
            for (int k = 0; k < K; ++k) {
                /* u8 x s8 product fits in 16 bits: [-32640, 32385] */
                acc += (int32_t)X[t * K + k] * (int32_t)W[n * K + k];
            }
            Y[t * N + n] = acc;                  /* scale S_x * S_w[n], Z = 0 */
        }
    }
}
```

*Listing 7.1 — Reference UINT8 × INT8 GEMM with INT32 accumulation. Full code: `code/ch07/qgemm_u8s8_s32.c`.*

INT16 can serve as the accumulator only when both the product range and
reduction length fit its signed range. Table 7.3 counts worst-case terms,
assuming no bias and using the largest absolute product for the full storage
range.

| Products | Largest absolute product | INT16 worst-case terms |
|---|---:|---:|
| INT4 × INT4, full range | 64 | 511 |
| INT4 × INT8, full range | 1,024 | 31 |

*Table 7.3 — Worst-case INT16 accumulation limits for low-bit products.*

The positive bound is \\(\lfloor 32{,}767/P_{\max}\rfloor\\), where
\\(P_{\max}\\) is the largest product magnitude. A bias consumes part of
that headroom. On a symmetric path with \\(Z_x=Z_w=0\\), accumulator-aware
quantization (A2Q) instead constrains each output row's weight-code
\\(L_1\\) norm. If activation codes satisfy
\\(\lvert q_x\rvert \le X_{\max}\\), then

\\[
\sum_k \lvert q_{w,k}\rvert
\le \left\lfloor
\frac{2^{P_{\mathrm{acc}}-1}-1-\lvert b_q\rvert}{X_{\max}}
\right\rfloor
\\]

guarantees that the dot product plus its accumulator-domain bias \\(b_q\\)
stays inside a signed \\(P_{\mathrm{acc}}\\)-bit accumulator. The bound
reserves space for the bias; setting \\(b_q=0\\) gives the dot-product-only
form. For \\(P_{\mathrm{acc}}=16\\), \\(X_{\max}=127\\), and zero bias, the
row norm may be at most \\(\lfloor 32{,}767/127\rfloor=258\\). A row with
36 INT4 codes equal to 7 and six equal to 1 has norm 258 and worst-case sum
32,766; adding one more code equal to 1 raises the bound to 32,893 and
requires a different quantizer or a wider accumulator. A2Q trains weights
under this constraint and can use sparsity to satisfy it. Asymmetric inputs
or nonzero weight zero-points require a separate bound for the raw-code
partial sums and their correction terms. Listing 7.5 checks the capacity
arithmetic and this row-norm example. FP8 tensor-core
operations are a separate case: Hopper supports FP8 inputs with FP16 or FP32
accumulators, so their accumulation precision depends on the selected
instruction path (Chapter 19).

The following listing checks the INT16 limits and A2Q row-bound example.

```python
limit = (2**15 - 1) // 127
weights = np.array([7] * 36 + [1] * 6, dtype=np.int8)
assert limit == 258 and np.abs(weights).sum() == limit
assert 127 * np.abs(weights).sum() == 32766
assert 127 * (np.abs(weights).sum() + 1) > 32767
```

*Listing 7.5 — INT16 accumulator capacity and an A2Q row-bound example. Full code: `code/ch07/narrow_accum_a2q.py`.*

## The Accumulator Scale

The accumulator holds integers, and every integer in a quantized graph needs a scale to mean something. Dequantization (Chapter 4) gives \\(\hat x_k = S_x (q_{x,k} - Z_x)\\) and \\(\hat w_{n,k} = S_{w,n} (q_{w,n,k} - Z_{w,n})\\). The dot product of the dequantized values is

\\[
\sum_{k=1}^{K} \hat x_k \hat w_{n,k}
= S_x S_{w,n} \sum_{k=1}^{K} (q_{x,k} - Z_x)(q_{w,n,k} - Z_{w,n}).
\\]

The sum on the right is an integer. Call it \\(A_n\\). The real value it represents is \\(S_x S_{w,n} A_n\\), so the accumulator is itself a quantized tensor with

\\[
S_{\text{acc},n} = S_x S_{w,n}, \qquad Z_{\text{acc}} = 0 .
\\]

This is the **accumulator domain**. Its scale is the product of the two input scales, and its zero-point is always zero because the zero-points have already been subtracted inside the sum. With per-channel weights, each output channel has its own accumulator scale. In the running example, one channel of Linear1 has weight absmax 1.0372, so \\(S_{w,n} = 1.0372/127 = 0.0081669\\) and \\(S_{\text{acc},n} = 0.0290196 \times 0.0081669 = 0.00023700\\). The worked examples in this chapter and in Chapter 9 use the rounded value 0.000237, which changes no code they compute.

The integer accumulation itself adds no error. Every product and every sum is exact as long as the accumulator does not overflow. All the error in an integer linear layer comes from three places: rounding the inputs and weights to codes (Chapter 6), quantizing the bias (later in this chapter), and converting the accumulator back to eight bits (Chapter 9).

## Zero-Points in the Dot Product

Hardware multiplies raw codes \\(q_x\\) and \\(q_w\\). It has no instruction
that subtracts zero-points inside the multiply. Expanding the centered
product separates what the hardware computes from what the zero-points add.
Writing \\(q_{x,k}\\) and \\(q_{w,k}\\) for one output channel and dropping
the channel index,

\\[
(q_{x,k} - Z_x)(q_{w,k} - Z_w) = q_{x,k} q_{w,k} - Z_x q_{w,k} - Z_w q_{x,k} + Z_x Z_w ,
\\]

and summing over \\(k\\) gives the four-term expansion

\\[
A = \underbrace{\sum_{k} q_{x,k} q_{w,k}}\_{\text{Term 1}}
\; - \; \underbrace{Z_x \sum_{k} q_{w,k}}\_{\text{Term 2}}
\; - \; \underbrace{Z_w \sum_{k} q_{x,k}}\_{\text{Term 3}}
\; + \; \underbrace{K Z_x Z_w}\_{\text{Term 4}} .
\\]

Term 1 is the integer dot product that MAC hardware accelerates. Term 2 depends only on the weights and the activation zero-point. Term 3 depends on the activations, so it changes with every input. Term 4 is a constant. Every quantized linear and convolution kernel computes some arrangement of these four terms.

A small example shows that the corrections change the answer substantially. Take \\(K = 3\\), weight codes \\(q_w = [8, -6, 3]\\) with \\(Z_w = 2\\), and activation codes \\(q_x = [4, 7, -5]\\) with \\(Z_x = 1\\). These are illustrative codes chosen to exercise every term.

- Term 1: \\(8 \cdot 4 + (-6) \cdot 7 + 3 \cdot (-5) = 32 - 42 - 15 = -25\\).
- Term 2: \\(-Z_x \sum q_w = -1 \times (8 - 6 + 3) = -5\\).
- Term 3: \\(-Z_w \sum q_x = -2 \times (4 + 7 - 5) = -12\\).
- Term 4: \\(K Z_x Z_w = 3 \times 1 \times 2 = 6\\).
- Total: \\(-25 - 5 - 12 + 6 = -36\\).

The centered sum \\((8-2)(4-1)+(-6-2)(7-1)+(3-2)(-5-1)=-36\\) confirms the
result. A kernel that returned only Term 1 would report -25, an error of 11
accumulator units or 31% of the true value. Zero-points are part of the
arithmetic, and dropping them is a correctness bug.

### What the Correction Terms Cost

The cost of each term depends on what it varies with, and most of the work disappears once that is clear. Consider a GEMM with \\(T\\) rows, \\(N\\) output channels and reduction length \\(K\\). Term 1 costs \\(T \cdot N \cdot K\\) MACs, the full work of the layer. Term 2 needs \\(\sum_k q_{w,n,k}\\), one sum per output channel, which depends only on the weights. The compiler computes it once when the model is prepared. Term 4 is a constant per output channel. Neither adds any work at inference time.

Term 3 needs \\(\sum_k q_{x,t,k}\\), one sum per input row. That sum is shared by all \\(N\\) output channels of the row, so the runtime cost is \\(K\\) additions per row plus one multiply-add per output. For a 4,096 × 4,096 layer, that is about 8,192 operations per row against 16.8 million MACs, an overhead of 0.05%. The correction terms are cheap in arithmetic. Term 3 costs more in kernel structure than in operations, because the kernel needs a separate reduction over each activation row and a per-channel multiply in its output stage.

When the weights are symmetric (\\(Z_w = 0\\)), Terms 3 and 4 vanish:

\\[
A = \sum_{k} q_{x,k} q_{w,k} - Z_x \sum_{k} q_{w,k} .
\\]

Only Term 1 and a precomputed constant remain. This is why the running
example and most 8-bit deployments quantize weights symmetrically and keep
asymmetric activations: the activation zero-point costs nothing at runtime,
and the weight zero-point would cost a per-row reduction. Nonzero weight
zero-points occur when a quantizer uses an affine weight grid, including the
asymmetric group-wise INT4 convention in Chapter 20. The full expansion
applies to both cases.

Listing 7.2 computes the expansion for a full GEMM and checks it against the
centered product. The shapes in its comments show where each sum lives.

```python
import numpy as np

def int_gemm_zp(qx, zx, qw, zw):
    """qx: [T, K], qw: [N, K]; return sum (qx-zx)(qw-zw)."""
    qx = qx.astype(np.int32); qw = qw.astype(np.int32)
    K = qx.shape[1]
    term1 = qx @ qw.T                          # integer GEMM, [T, N]
    w_sum = qw.sum(axis=1)                     # [N], weight-only precompute
    x_sum = qx.sum(axis=1, keepdims=True)      # [T, 1], shared by all N
    return term1 - zx * w_sum - zw * x_sum + K * zx * zw

rng = np.random.default_rng(0)
qx = rng.integers(0, 256, size=(4, 512), dtype=np.uint8)     # UINT8 activations
qw = rng.integers(-127, 128, size=(256, 512), dtype=np.int8)  # INT8 weights
ref = (qx.astype(np.int64) - 79) @ (qw.astype(np.int64)).T
assert np.array_equal(int_gemm_zp(qx, 79, qw, 0), ref)
```

*Listing 7.2 — Integer GEMM with zero-point correction terms. Full code: `code/ch07/int_gemm_zero_points.py`.*

## Bias in the Accumulator Domain

A linear layer adds a bias after the dot product. The bias must join the accumulator, and an integer addition is meaningful only when both operands share a scale. The bias is therefore quantized to the accumulator domain:

\\[
b_{q,n} = \mathrm{round}\left(\frac{b_n}{S_x S_{w,n}}\right), \qquad Z_b = 0 ,
\\]

stored as INT32. With per-channel weights, the bias scale is per channel as well, one value of \\(S_x S_{w,n}\\) for each output.

The bias needs 32 bits because the accumulator scale is tiny. In the running example's channel, \\(S_{\text{acc},n} = 0.000237\\). An INT8 bias at that scale could represent at most \\(127 \times 0.000237 = 0.030\\), while a bias of 0.35 needs the code \\(\mathrm{round}(0.35/0.000237) = 1{,}477\\). An INT8 bias with a larger scale would fit the value but could not be added to the accumulator without first rescaling it. At INT32, the bias rounding error is at most \\(S_{\text{acc},n}/2 = 0.000118\\), far below the input rounding error. INT32 storage costs four bytes per output channel, a small fraction of a weight matrix with hundreds of inputs per channel.

## Folding Zero-Point Corrections into the Bias

The bias and the input-independent correction terms are all constants per output channel, so a compiler adds them together once. The **folded bias** is

\\[
b^{\prime}\_n = b_{q,n} - Z_x \sum_{k} q_{w,n,k} + K Z_x Z_{w,n} ,
\\]

and the kernel computes

\\[
A_n = b^{\prime}\_n + \sum_{k} q_{x,k} q_{w,n,k} - Z_{w,n} \sum_{k} q_{x,k} .
\\]

With symmetric weights the last term is zero, and the kernel is exactly Listing 7.1: initialise the accumulator with \\(b^{\prime}\_n\\) and run the raw integer dot product. The zero-point handling has moved entirely into a constant that the compiler computes when it prepares the weights. Runtimes perform this fold when they reorder weights into the layout the hardware expects (Chapter 11), and the compiler must check that \\(b^{\prime}\_n\\) still fits in INT32, which it does by a wide margin for 8-bit operands.

The worked example below traces one output channel of Linear1 through the folded path. It uses four inputs so every number is visible; a real channel has 512. The input values are \\(x = [1.20, -0.75, 3.10, 0.40]\\), the weight row is \\(w = [0.52, -1.0372, 0.25, 0.81]\\), and the bias is \\(b = 0.35\\).

1. Quantize the inputs with \\(S_x = 0.0290196\\), \\(Z_x = 79\\).
   For the first input, \\(1.20/0.0290196=41.35\\), which rounds to 41;
   adding 79 gives code 120. The other inputs give 53, 186 and 93:
   \\(q_x=[120,53,186,93]\\).
2. Quantize the weights with \\(S_w=1.0372/127=0.0081669\\), \\(Z_w=0\\).
   For the first weight, \\(0.52/0.0081669=63.67\\), which rounds to 64.
   The full row becomes \\(q_w=[64,-127,31,99]\\).
3. Quantize the bias at \\(S_{\text{acc}}=0.000237\\):
   \\(0.35/0.000237=1{,}476.79\\), which rounds to
   \\(b_q=1{,}477\\).
4. Fold offline: \\(\sum q_w = 67\\), so \\(b^{\prime} = 1{,}477 - 79 \times 67 = 1{,}477 - 5{,}293 = -3{,}816\\).
5. At runtime, compute Term 1: \\(120 \cdot 64 + 53 \cdot (-127) + 186 \cdot 31 + 93 \cdot 99 = 15{,}922\\).
6. Accumulate: \\(A = -3{,}816 + 15{,}922 = 12{,}106\\).

The accumulator represents \\(12{,}106 \times 0.000237 = 2.8691\\). The
float computation \\(w \cdot x+b\\) gives 2.8509. The 0.0182 difference is
dominated by rounding the inputs and weights to codes. INT32 bias
quantization contributes about 0.000051, and using the rounded accumulator
scale contributes about 0.000013 to the displayed value. The integer
arithmetic reproduces the dequantized dot product exactly; Chapter 9 converts
this accumulator to the UINT8 hidden activation.

Listing 7.3 performs steps 3 and 4 for a whole layer and runs the runtime
part of the example.

```python
import numpy as np

def quantize_bias(b, s_x, s_w):
    """Quantize [N] float bias to INT32 at per-channel scale S_x*S_w."""
    return np.round(b / (s_x * s_w)).astype(np.int64)

def fold_zero_point(b_q, qw, zx, zw=0):
    """Move every input-independent correction term into the bias."""
    K = qw.shape[1]
    b_fold = b_q - zx * qw.astype(np.int64).sum(axis=1) + K * zx * zw
    assert np.all(np.abs(b_fold) < 2**31), "folded bias overflows INT32"
    return b_fold.astype(np.int32)

# Running example, one output channel of Linear1 (Chapter 7)
s_x, z_x = 7.4 / 255, 79
s_w = np.array([1.0372 / 127])
qw = np.array([[64, -127, 31, 99]], dtype=np.int8)
b_fold = fold_zero_point(quantize_bias(np.array([0.35]), s_x, s_w), qw, z_x)
qx = np.array([120, 53, 186, 93], dtype=np.uint8)
acc = qw.astype(np.int32) @ qx.astype(np.int32) + b_fold   # one dot + one add
print(b_fold, acc, acc * s_x * s_w)        # [-3816] [12106] [2.869]
```

*Listing 7.3 — Bias quantization and zero-point folding. Full code: `code/ch07/fold_zero_point_bias.py`.*

> **Compiler note:** Model formats store the unfolded quantities. An ONNX `QLinearMatMul` node or a TFLite fully connected operator carries the activation zero-point, the weight codes and the INT32 bias separately. The fold happens inside the backend when it prepares the weights, so two backends that fold at different points still compute the same integer result.

## Summary

An integer linear layer or convolution reduces products of integer codes into an accumulator. Single 8-bit products fit in 16 bits, but sums grow with the reduction length; INT32 handles ordinary INT8 and UINT8 workloads, while INT16 requires a proven bound. im2col and implicit GEMM expose convolution as the same dot products, provided padding uses the input zero-point. Grouped and depthwise convolutions shorten each reduction, and Winograd trades fewer multiplications for transformed ranges and extra rounding.

The accumulator is a quantized tensor with scale \\(S_x S_{w,n}\\) and zero-point 0. Expanding the zero-points produces four terms: the raw integer dot product, a weight-sum term, an activation-sum term and a constant. Only the activation-sum term depends on the input, and it disappears when weights are symmetric. INT16 accumulator guarantees can be derived from product bounds or enforced with A2Q's row-norm constraint. The bias is quantized to INT32 at the accumulator scale, and the compiler folds input-independent corrections into it.

The accumulator holds an exact INT32 value at a scale near \\(10^{-4}\\). The next layer expects 8-bit codes at a different scale. Before that conversion can be written down, the graph must record which domain every tensor lives in and where the domains change, which is the subject of Chapter 8.

## Further Reading

- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Colbert, I., Pappalardo, A., Petri-Koenig, J. (2023). *A2Q: Accumulator-Aware Quantization with Guaranteed Overflow Avoidance*. ICCV.
- Li, G., Jia, Z., Feng, X., Wang, Y. (2021). *LoWino: Towards Efficient Low-Precision Winograd Convolutions on Modern CPUs*. ICPP.
- Khudia, D., et al. (2021). *FBGEMM: Enabling High-Performance Low-Precision Deep Learning Inference*. arXiv:2101.05615.
- NVIDIA. (2026). *API Card: Hopper Pipeline (wgmma)*. cuBLASDx documentation.
