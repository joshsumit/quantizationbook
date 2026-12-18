# Chapter 7: Integer Arithmetic and Accumulators

Part I built the vocabulary for representing a tensor with integer codes. Chapter 4 explained how real values are mapped to integer codes using a scale \\(S\\) and a zero-point \\(Z\\). Chapter 5 examined how tensors can share quantization parameters, and Chapter 6 measured the rounding and clipping errors introduced by this mapping. Together, these chapters established how quantized values are represented and stored.

However, representing a model with integer codes is only the first step toward efficient inference. To obtain the performance benefits of quantization, hardware must also perform the computations directly on these codes, rather than repeatedly converting them back to floating point. In a typical 8-bit inference path, the hardware multiplies INT8 or UINT8 values, then adds the products for each output into a wider integer accumulator, usually INT32. The products are not truncated to 8 bits. After the full dot product and any bias are complete, the result is converted to the output's 8-bit format.

This chapter follows the integer codes from storage into computation. It introduces multiply-accumulate operations and matrix products, explains how convolution can be expressed using the same dot-product arithmetic, and derives the accumulator widths required to avoid overflow. It then develops the role of zero-points in integer arithmetic and shows how compilers combine constant correction terms with the bias before inference begins.

By the end of the chapter, you should be able to trace the integer computation performed by a linear or convolution layer, determine whether its accumulator has sufficient width, and understand how zero-point corrections and bias contribute to the final accumulator value. We will also examine narrower INT16 accumulators and the accumulator-aware quantization (A2Q) constraint. Chapter 9 builds on this foundation to explain how the INT32 accumulator is converted back into an 8-bit representation.

## The Running Example for Part II

Throughout Part II, we will use the same two-layer network block as a running example. Reusing one example makes it possible to follow the quantization parameters and integer computations across several chapters without introducing a new set of numbers each time.

The block consists of two linear layers separated by a ReLU activation:

\\[
X
\xrightarrow{W_1,b_1}
\text{Linear1}
\xrightarrow{\text{ReLU}}
\xrightarrow{W_2,b_2}
\text{Linear2}
\xrightarrow{}
Y
\\]

Each linear layer has its own weight matrix and bias vector, while ReLU has no learned parameters. Linear1 uses \\(W_1\\) and \\(b_1\\) to transform 512 input features into 256 hidden features. ReLU then replaces negative values with zero without changing the shape of the intermediate representation. Linear2 uses its own weight matrix \\(W_2\\) and bias vector \\(b_2\\) to transform the 256 hidden features into 64 output features.

If the input contains \\(T\\) input vectors, each with 512 features, the input tensor has shape \\([T,512]\\). For a transformer, each vector can represent one token and its 512-dimensional features. Linear1 produces an intermediate representation of shape \\([T,256]\\), ReLU preserves this shape, and Linear2 produces the final output of shape \\([T,64]\\).

Following the convention established in Appendix C, each linear layer computes

\\[
Y = XW^\top + b
\\]

where \\(X\\) contains the input feature vectors, \\(W\\) contains the weights, and \\(b\\) is the bias. The weight matrix is stored with shape [out, in], where `in` is the number of input features and `out` is the number of output features. Each row of \\(W\\) therefore contains the weights used to compute one output feature. Computing that feature requires taking a dot product between an input row and the corresponding weight row. The output retains the same number of input vectors (or tokens), but each vector now has `out` features.

For the running example, \\(W_1\\) has shape \\([256,512]\\), with a corresponding bias vector \\(b_1\\) containing 256 elements. Similarly, \\(W_2\\) has shape \\([64,256]\\), with a bias vector \\(b_2\\) containing 64 elements.

The activation ranges used below are assumed to have been determined through calibration, which is discussed in Chapter 12. The scales and zero-points are given so that we can focus on the arithmetic performed after quantization.

For the first layer, the input activation tensor \\(x\\) is quantized using the same parameters introduced in Part I. Its observed real-value range is [-2.3, 5.1], and it is represented using UINT8 with scale \\(S_x = 7.4/255 = 0.0290196\\) and zero-point \\(Z_x = 79\\) (Chapter 4). Here, “input activation” means the tensor entering a layer: \\(h\\), calculated by the first layer and ReLU, is the input activation to the second layer.

Both layers use symmetric, per-output-channel INT8 weight quantization with the restricted integer range [-127, 127]. Symmetric quantization places real zero (\\(0.0\\)) at integer code zero, so every weight zero-point is \\(Z_w=0\\). Each row of the weight matrix corresponds to one output feature (or output channel) and has its own weight scale. Thus, each row of the weight matrix has its own weight scale, while the zero-point remains zero for every row.

The hidden activation produced after ReLU is represented using UINT8 with scale \\(S_h = 0.0891\\) and zero-point \\(Z_h = 0\\), covering the real-value range [0, 22.72]. Finally, the block output is represented using INT8 with scale \\(S_y = 0.05\\) and zero-point \\(Z_y = -4\\), covering [-6.2, 6.55].

The tensors in Table 7.1 are shown in their quantized representations,
not in their original floating-point formats. Before quantization,
the input activations and weights are typically stored as FP32 or
FP16 values. Quantization converts them into integer codes using
the corresponding scales and zero-points. The table therefore
shows the integer data types used during inference, along with
the parameters needed to interpret those codes as real values.

| Tensor | Shape | Type | Scale | Zero-point | Reason for Type |
|---|---|---|---|---|---|
| \\(x\\) (input) | [T, 512] | UINT8 | 0.0290196 | 79 | Activations use an asymmetric unsigned representation. |
| \\(W_1\\) | [256, 512] | INT8 | one \\(S_{w_1,n}\\) per row | 0 | Weights contain positive and negative values and use symmetric quantization. |
| \\(h\\) (after ReLU) | [T, 256] | UINT8 | 0.0891 | 0 | ReLU produces nonnegative values, making unsigned representation suitable. |
| \\(W_2\\) | [64, 256] | INT8 | one \\(S_{w_2,n}\\) per row | 0 | Weights contain positive and negative values and use symmetric quantization. |
| \\(y\\) (output) | [T, 64] | INT8 | 0.05 | -4 | Output values can be both positive and negative. |

*Table 7.1 — Quantization domains and integer representations in the Part II running example.*

Table 7.1 establishes the quantization parameters used throughout the example. Two properties are particularly important for the integer arithmetic developed in this chapter.

* First, **the input activation tensor is quantized asymmetrically**, with a zero-point of 79. This means that real zero is represented by integer code 79 rather than 0. Asymmetric quantization is useful when the activation range is not centered around zero because it allows the available integer codes to cover that range more efficiently. In this example, the activation range is [-2.3, 5.1], which is not symmetric around zero.

* Second, **the weights use symmetric quantization**, with a zero-point of zero. Weight values commonly contain both positive and negative values, and symmetric quantization represents them around zero using a scale determined by the maximum absolute value. This also simplifies integer arithmetic because the hardware does not need to account for a nonzero weight zero-point.

Using asymmetric activations and symmetric weights is a common choice in 8-bit inference, but it is not mandatory. Other quantization schemes may use symmetric quantization for both activations and weights, or asymmetric quantization for both. The choice depends on the value distributions, accuracy requirements, and hardware support. In our running example, symmetric weights eliminate some of the zero-point correction terms, while the nonzero activation zero-point still requires a correction.

Figure 7.1 follows the data through the two layers. Each linear layer accepts 8-bit integer codes, performs its dot products using integer arithmetic, and produces an INT32 accumulator. The accumulator is not yet the final 8-bit output: it represents the computed result at a different scale. The conversion back to the activation's quantized representation is the subject of Chapter 9.

<img src="diagrams/ch07_fig_1.svg" alt="Two-layer quantized network showing UINT8 inputs, INT8 weights, INT32 accumulators, and output domains." style="width:100%; height:auto; display:block;" />

*Figure 7.1 — The Part II running example. Each linear layer reads 8-bit codes and produces an INT32 accumulator; Chapter 9 explains how each accumulator returns to 8 bits.*

## Multiply-Accumulate, Dot Products, GEMM and GEMV

The basic operation in a linear layer is the **multiply-accumulate (MAC)**. A MAC multiplies two values and adds their product to a running sum:

\\[
a \leftarrow a + x \cdot w
\\]

Here, \\(x\\) is an input value, \\(w\\) is its corresponding weight, and \\(a\\) is the accumulator holding the running sum. For example, if the accumulator initially contains 2, and the input and weight are 3 and 4, respectively, one MAC updates it to \\(2 + 3 \times 4 = 14\\). A MAC therefore combines one multiplication and one addition. Under the counting convention used in this book (Appendix C), it counts as two operations. A chip rated at 100 TOPS can consequently perform up to 50 trillion MACs per second, assuming the quoted throughput refers to two operations per MAC.

A **dot product** applies this operation repeatedly to pairs of corresponding elements from two vectors. For two vectors of length \\(K\\), it multiplies each pair and adds all \\(K\\) products together:

\\[
a = \sum_{k=1}^{K} x_k w_k
\\]

For example, the dot product of \\(x=[2,3,4]\\) and \\(w=[5,6,7]\\) is

\\[
a = 2 \times 5 + 3 \times 6 + 4 \times 7
  = 10 + 18 + 28 = 56.
\\]

The computation consists of three MACs, starting from an accumulator value of zero. If a bias is present, the accumulator can instead start from that bias, giving \\(a=b+\sum_{k=1}^{K}x_kw_k\\).

A linear layer uses dot products to compute its output features. Recall that its input matrix \\(X\\) has shape \\([T,K]\\), and its weight matrix \\(W\\) has shape \\([N,K]\\), where \\(T\\) is the number of input rows, \\(K\\) is the number of input features, and \\(N\\) is the number of output features. Since \\(W\\) is stored with shape \\([N,K]\\), the matrix multiplication is \\(Y=XW^\top\\): transposing \\(W\\) gives it shape \\([K,N]\\), which is compatible with \\(X\\)'s shape \\([T,K]\\). Each output element is the dot product of one input row and one weight row:

$$
Y\_{t,n} = \sum_{k=1}^{K} X\_{t,k}(W^\top)\_{k,n} = \sum_{k=1}^{K} X\_{t,k}W\_{n,k}.
$$

These terms refer to the same weight: transposing \\(W\\) swaps its row and column indices. The entry in row \\(k\\), column \\(n\\) of \\(W^\top\\) is the entry in row \\(n\\), column \\(k\\) of \\(W\\):

$$
(W^\top)\_{k,n} = W\_{n,k}
$$

The result is a matrix \\(Y\\) of shape \\([T,N]\\). Each input row produces \\(N\\) output features, and each output feature requires one dot product of length \\(K\\).

When a linear layer processes multiple input rows together, the computation is called **GEMM** (general matrix-matrix multiplication):

\\[
Y = XW^\top
\\]

It computes \\(T \times N\\) dot products, each containing \\(K\\) MACs. The total work is therefore

\\[
\text{MACs} = T \times N \times K.
\\]

For the running example, Linear1 maps 512 input features to 256 output features. It therefore performs \\(256 \times 512 = 131{,}072\\) MACs per input row. Linear2 maps 256 hidden features to 64 output features and performs \\(64 \times 256 = 16{,}384\\) MACs per input row. If the input contains \\(T\\) rows, these counts are multiplied by \\(T\\).

When \\(T=1\\), the computation becomes **GEMV** (general matrix-vector multiplication): one input vector is multiplied by the weight matrix to produce one output vector. GEMV performs \\(N \times K\\) MACs, just like one row of GEMM. The difference is how much data can be reused. In GEMM, the same weight matrix is reused across multiple input rows, whereas in GEMV each weight is typically read only once for the single input vector. This gives GEMM more opportunities to reuse data and amortize memory traffic. GEMV, by contrast, often becomes memory-bound: its performance is limited more by how quickly weights can be read from memory than by the processor's ability to perform multiplications.

In a quantized linear layer, the same computation is performed using integer codes rather than floating-point values. Each MAC multiplies an activation code by a weight code and adds the integer product to an **accumulator**, usually a 32-bit signed integer (INT32). The accumulator is the register that holds the running sum of products. A bias, after being quantized to the accumulator's scale, can be added to its initial value.

This integer accumulation is the central operation studied in this chapter. The following sections examine two questions: how many bits the accumulator needs to hold the result safely, and what real value the accumulated integer represents given the scales and zero-points of the input tensors.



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

A quantized linear layer performs many integer multiplications and additions. Although the input values and weights may each occupy only 8 bits, their products and the sum of those products need more bits. The accumulator must be wide enough to hold the final result without overflow.

Multiplying two \\(b\\)-bit integers can require up to \\(2b\\) bits to represent the product. Adding multiple products requires additional bits because the magnitude of the running sum increases as more products are accumulated. For a sum of \\(K\\) similarly bounded terms, the additional bit requirement grows approximately with \\(\lceil \log_2 K \rceil\\). This increase in the number of required bits is called **bit growth**.

The exact product range depends on the signedness and range of the operands. Each range below lists the minimum and maximum possible result for the operation in that row. For full-range INT8 × INT8, the operands range from -128 to 127: the minimum product is \\((-128)\\times127=-16{,}256\\), and the maximum is \\((-128)\\times(-128)=16{,}384\\). Consider the following combinations:

| Operands | Range (minimum, maximum) | Fits in INT16? |
|---|---|---|
| INT8 × INT8, restricted [-127, 127] | [-16,129, 16,129] | Yes |
| INT8 × INT8, full range | [-16,256, 16,384] | Yes |
| UINT8 × INT8 | [-32,640, 32,385] | Yes |
| Sum of two UINT8 × INT8 products | [-65,280, 64,770] | No |

*Table 7.2 — Product ranges and the limits of 16-bit pairwise sums.*

Table 7.2 illustrates an important distinction: a product fitting in INT16 does not mean that the sum of multiple products will also fit. INT16 is a signed 16-bit integer with a representable range of [-32,768, 32,767]. Every individual 8-bit product in the table fits within this range, but adding products can exceed it.

For example, two restricted INT8 × INT8 products can sum to at most \\(2 \times 16{,}129 = 32{,}258\\), which still fits in INT16. However, two full-range INT8 products can each produce \\( (-128)\times(-128)=16{,}384\\). Their sum is 32,768, which exceeds the INT16 maximum of 32,767 by one.

This corner case is one reason Chapter 4 introduced the restricted weight range [-127, 127]. Some SIMD instructions perform pairwise multiplication and addition, producing intermediate 16-bit sums. Restricting the weight range prevents this particular pairwise sum from exceeding the INT16 limit. In contrast, two UINT8 × INT8 products can already exceed INT16, which matters for an x86 instruction discussed in Chapter 11.

### Determining the Accumulator Width
A linear layer does not stop after multiplying two values. It accumulates the products of all corresponding input and weight elements. The number of products is determined by the reduction length \\(K\\), which is the number of input features contributing to one output feature.

Suppose each product has a maximum absolute value of \\(P_{\max}\\). In the worst case, all \\(K\\) products have the same sign and maximum magnitude. The maximum absolute value of their sum is therefore bounded by

\\[
A_{\max}=K \cdot P_{\max}.
\\]

The accumulator must represent both positive and negative values up to this magnitude. A sufficient signed accumulator width is

\\[
\text{bits}\_{\text{acc}} = 1+\left\lceil \log_2(A_{\max}+1)\right\rceil
\\]


The leading \\(1\\) reserves one bit for the sign. The \\(+1\\) inside the logarithm counts zero, because fitting \\(0\\) through \\(A_{\max}\\) takes \\(A_{\max} + 1\\) distinct values. For an \\(n\\)-bit two's-complement signed integer—which spans \\(-2^{n-1}\\) to \\(2^{n-1}-1\\)—sizing for \\(+A_{\max}\\) also covers \\(-A_{\max}\\) whenever \\(A_{\max} \le 2^{n-1}-1\\) (since \\(2^{n-1} > A_{\max}\\)). If your negative bound is more extreme than that, check \\(A_{\min}\\) explicitly.

For example, INT8 represents values from \\(-128\\) to \\(127\\). If \\(A_{\max}=127\\), the symmetric bound requires values from \\(-127\\) to \\(+127\\). Substituting into the formula gives:

$$
\text{bits}_{\text{acc}} = 1+\left\lceil\log_2(128)\right\rceil = 1+7 = 8
$$

Thus, an 8-bit signed accumulator is sufficient for \\(A_{\max}=127\\), and because \\(2^{7} = 128 > 127\\), \\(-127\\) fits as well.

Consider Linear1 in our running example. Its reduction length is \\(K=512\\), because each output feature is computed from 512 input features. The input activations use UINT8, with values between 0 and 255, while the weights use INT8, with values between -127 and 127.

The largest UINT8 activation is 255. Although these weights are restricted to \\([-127,127]\\), we use 128 as a conservative bound for their absolute value because the full INT8 storage range includes \\(-128\\). The largest possible absolute product is therefore

\\[
P_{\max}=255\times128=32{,}640.
\\]

The maximum absolute sum is

\\[
A_{\max}=512\times32{,}640
=16{,}711{,}680.
\\]

Since

\\[
2^{24}=16{,}777{,}216,
\\]

the maximum sum fits within a signed 25-bit accumulator. An INT32 accumulator is therefore more than sufficient for this layer.

INT32 is commonly used for INT8 and UINT8 accumulation because it provides substantial headroom beyond the minimum required width. Its positive maximum is \\(2^{31}-1=2{,}147{,}483{,}647\\). At the worst-case UINT8 × INT8 product magnitude of 32,640, it can hold

\\[
\left\lfloor
\frac{2^{31}-1}{32{,}640}
\right\rfloor
=65{,}793
\\]

terms before reaching its positive limit. For restricted INT8 × INT8 products, whose maximum absolute product is \\(127\times127=16{,}129\\), it can hold

\\[
\left\lfloor
\frac{2^{31}-1}{16{,}129}
\right\rfloor
=133{,}144
\\]

terms.

These bounds explain why INT32 is suitable for most conventional 8-bit linear and convolution layers, whose reduction lengths typically range from hundreds to tens of thousands. The same headroom does not necessarily apply to 16-bit activations, where individual products are much larger. Chapter 9 discusses this limitation.

The calculations above consider the dot product without a bias. When a bias is added, its magnitude must also be included in the accumulator bound. The bias consumes some of the available headroom, so a kernel must account for both the accumulated products and the bias.

### What Happens When the Accumulator Overflows?

Chapter 2 introduced two possible behaviors when an integer result exceeds the range of its data type: **wraparound** and **saturation**.

With two's-complement wraparound, the result is interpreted modulo \\(2^{\text{bits}}\\). For example, an INT16 register cannot represent 40,000. If that value wraps around, the stored bit pattern is interpreted as

\\[
40{,}000-65{,}536=-25{,}536.
\\]

The result is now negative even though the actual sum was positive.

Some instructions instead use **saturation**, which clamps an out-of-range result to the largest or smallest representable value. For INT16, a positive overflow is clamped to 32,767, while a negative overflow is clamped to -32,768.

Chapter 3 also used saturation when clipping real values to the ends of a quantization grid. Here, saturation refers specifically to the handling of arithmetic overflow inside an integer operation.

Neither behavior preserves the correct result. Wraparound can produce a completely different value, while saturation discards the amount by which the result exceeded the limit. Both can silently introduce errors: **integer arithmetic does not produce NaN or infinity to signal that an accumulator has overflowed.**

Accumulator width is therefore a correctness requirement, not merely a performance choice. A kernel must guarantee that its intermediate and final sums fit within the selected accumulator type. Chapter 16 discusses this failure class under Numerical Overflow and shows how to detect it.

### A Reference INT32 Accumulation Kernel

The following scalar kernel makes the standard integer widths explicit. It computes a UINT8 × INT8 dot product for each input row and output feature, using an INT32 accumulator.

Each input code is converted to INT32 before multiplication. The resulting product is then added to the INT32 accumulator. This ensures that the accumulation takes place at the wider integer width rather than using a narrow intermediate sum.

The accumulator starts from a precomputed INT32 bias. The following sections explain how this bias is quantized and how the zero-point corrections are incorporated into it.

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
            Y[t * N + n] = acc;                  /* scale S_x * S_w[n], Z_acc = 0 */
        }
    }
}
```
Listing 7.1 — Reference UINT8 × INT8 GEMM with INT32 accumulation. Full code: code/ch07/qgemm_u8s8_s32.c.

The example uses INT32 for the accumulator even though each individual product fits in INT16. This is important because the accumulator holds the sum of potentially hundreds or thousands of products, not just one multiplication. The kernel also assumes that the complete sum, including the folded bias, fits in INT32.

### When Can INT16 Be Used?

INT32 is a convenient default, but it is not always necessary. Some hardware and low-bit inference methods use narrower accumulators to reduce storage requirements or improve execution efficiency. INT16 can be used safely only when the maximum product magnitude, the reduction length, and any added bias are all bounded so that the result fits in its signed range.

For low-bit operands, individual products are smaller, allowing more terms to be accumulated in INT16. Table 7.3 shows the worst-case number of products that can be accumulated without exceeding the positive INT16 limit. These calculations assume no bias and use the full storage ranges of the operands.

| Products | Largest absolute product | INT16 worst-case terms |
|---|---:|---:|
| INT4 × INT4, full range | 64 | 511 |
| INT4 × INT8, full range | 1,024 | 31 |

*Table 7.3 — Worst-case INT16 accumulation limits for low-bit products.*

For example, the largest absolute INT4 × INT4 product is \\(8\times8=64\\), because the full signed INT4 range is [-8, 7]. The positive INT16 limit is 32,767, so the maximum number of such products that can be accumulated safely is

\\[
\left\lfloor\frac{32{,}767}{64}\right\rfloor=511.
\\]

For INT4 × INT8, the largest absolute product is \\(8\times128=1{,}024\\). Therefore,

\\[
\left\lfloor\frac{32{,}767}{1{,}024}\right\rfloor=31.
\\]

These limits assume that every product reaches its maximum possible magnitude and has the same sign. Actual workloads may produce smaller sums, but a kernel cannot rely on that unless it has a mathematical guarantee.

A bias also consumes part of the available accumulator range. For example, if the dot product can reach 30,000 and the bias is 5,000, the combined result can exceed the INT16 maximum even though each component fits individually.

### Accumulator-Aware Quantization (A2Q)

A conventional accumulator-width analysis starts with the largest possible product and multiplies it by the reduction length. This can be unnecessarily restrictive when the weights are low-bit quantized or contain many zeros. Accumulator-aware quantization (A2Q) takes a different approach: it constrains the weights during training so that their accumulated contribution is guaranteed to fit within the chosen accumulator width.

Consider a symmetric quantization path with \\(Z_x=Z_w=0\\). Let the activation codes satisfy

\\[
|q_{x,k}|\le X_{\max}.
\\]

For one output feature, the integer dot product is

\\[
A=\sum_k q_{x,k}q_{w,k}.
\\]

Using the triangle inequality, its absolute value is bounded by

\\[
|A|
\le \sum_k |q_{x,k}||q_{w,k}|
\le X_{\max}\sum_k |q_{w,k}|.
\\]

This means that we can guarantee a safe accumulator by constraining the sum of the absolute weight codes, also called their \\(L_1\\) norm.

Including an accumulator-domain bias \\(b_q\\), a sufficient condition for a signed \\(P_{\mathrm{acc}}\\)-bit accumulator is

\\[
\sum_k |q_{w,k}|
\le
\left\lfloor
\frac{2^{P_{\mathrm{acc}}-1}-1-|b_q|}
{X_{\max}}
\right\rfloor .
\\]

The subtraction of \\(|b_q|\\) reserves enough accumulator capacity for the bias as well as the dot product. Setting \\(b_q=0\\) gives the dot-product-only constraint.

Consider a 16-bit accumulator with activation codes bounded by \\(X_{\max}=127\\) and a zero bias. The maximum permitted weight-code \\(L_1\\) norm is

\\[
\left\lfloor\frac{32{,}767}{127}\right\rfloor=258.
\\]

A weight row containing 36 INT4 codes equal to 7 and six codes equal to 1 has an \\(L_1\\) norm of

\\[
36\times7+6\times1=258.
\\]

Its worst-case accumulated magnitude is therefore

\\[
127\times258=32{,}766,
\\]

which fits in INT16. Adding one more weight code equal to 1 increases the norm to 259:

\\[
127\times259=32{,}893.
\\]

This exceeds the INT16 maximum. The quantizer must therefore produce a different weight row satisfying the constraint, or the implementation must use a wider accumulator.

A2Q incorporates this constraint into the weight quantization and training process. Sparsity can help because zero-valued weight codes do not contribute to the \\(L_1\\) norm. By controlling the weight codes, A2Q can provide a mathematical guarantee that the chosen narrow accumulator will not overflow.

The bound above applies to symmetric activation and weight codes. Asymmetric inputs or nonzero weight zero-points require additional analysis because the raw-code dot product and its zero-point correction terms must also fit in the available accumulator range.

Listing 7.5 checks the INT16 capacity calculation and the A2Q row-norm example.

```python
limit = (2**15 - 1) // 127
weights = np.array([7] * 36 + [1] * 6, dtype=np.int8)

assert limit == 258 and np.abs(weights).sum() == limit
assert 127 * np.abs(weights).sum() == 32766
assert 127 * (np.abs(weights).sum() + 1) > 32767
```
Listing 7.5 — INT16 accumulator capacity and an A2Q row-bound example. Full code: code/ch07/narrow_accum_a2q.py.

FP8 tensor-core operations provide a separate example of how accumulator precision depends on the hardware instruction. Hopper supports FP8 inputs with FP16 or FP32 accumulators, so the accumulation precision depends on the selected instruction path (Chapter 19).


## The Accumulator Scale

The accumulator stores the sum of integer products, but these integers still represent real values. To understand what an accumulator represents, we need to determine the scale associated with each product.

From Chapter 4, the real values represented by the quantized input and weight codes are

\\[
\hat x_k = S_x (q_{x,k} - Z_x)
\\]

and

\\[
\hat w_{n,k} = S_{w,n} (q_{w,n,k} - Z_{w,n}).
\\]

Here, \\(S_x\\) and \\(Z_x\\) are the input activation scale and zero-point, while \\(S_{w,n}\\) and \\(Z_{w,n}\\) are the weight scale and zero-point for output channel \\(n\\).

A linear layer computes a dot product between the input and one row of the weight matrix. In real-valued arithmetic, this dot product is

\\[
\sum_{k=1}^{K} \hat x_k \hat w_{n,k}.
\\]

Substituting the dequantization equations gives

\\[
\sum_{k=1}^{K} \hat x_k \hat w_{n,k}
=
S_x S_{w,n}
\sum_{k=1}^{K}
(q_{x,k} - Z_x)(q_{w,n,k} - Z_{w,n}).
\\]

Notice that both scales are constant across the reduction, so their product can be taken outside the summation. What remains is a sum of integer products, which is also an integer.

We call this integer sum the **accumulator value**, denoted by \\(A_n\\):

\\[
A_n =
\sum_{k=1}^{K}
(q_{x,k} - Z_x)(q_{w,n,k} - Z_{w,n}).
\\]

The corresponding real-valued result is therefore

\\[
\hat y_n = S_x S_{w,n} A_n.
\\]

This tells us that the accumulator has its own quantization scale:

\\[
S_{\text{acc},n} = S_x S_{w,n},
\qquad
Z_{\text{acc}} = 0.
\\]

This representation is called the **accumulator domain**. It describes the integer values produced by the dot product and the real-valued scale associated with those integers.

The accumulator zero-point is zero because the input and weight zero-points have already been subtracted inside the integer products. Consequently, an accumulator value of zero represents real zero.

With per-output-channel weight quantization, each output channel has its own weight scale. Therefore, each output channel also has its own accumulator scale, even though all channels use the same input activation scale.

For example, consider one output channel of Linear1 in the running example. Its weight absolute maximum is 1.0372, giving the weight scale

\\[
S_{w,n} = \frac{1.0372}{127} = 0.0081669.
\\]

The input activation scale is \\(S_x=0.0290196\\). Therefore, the accumulator scale for this output channel is

\\[
S_{\text{acc},n}
=
0.0290196 \times 0.0081669
=
0.00023700.
\\]

This means that an accumulator value of 1 represents approximately 0.000237 in real-valued units, while an accumulator value of 12,106 represents approximately 2.8691.

The worked examples in this chapter and Chapter 9 use the rounded accumulator scale 0.000237. This rounding is only for displaying the scale; it does not change the integer codes computed by the accumulator.

### Does Integer Accumulation Introduce Quantization Error?

The integer accumulation itself introduces no rounding error. Integer multiplication and addition produce exact results as long as the accumulator does not overflow. The accumulator therefore represents the dot product of the quantized input and weight values exactly.

However, the result can still differ from the original floating-point computation. This difference comes from three sources:

1. **Input and weight quantization:** Rounding the original floating-point values to integer codes introduces error (Chapter 6).
2. **Bias quantization:** The floating-point bias must be converted to the accumulator scale, which introduces a small rounding error (discussed later in this chapter).
3. **Output requantization:** The INT32 accumulator must eventually be converted to the output tensor's 8-bit quantization domain, which introduces another rounding step (Chapter 9).

The important distinction is that integer arithmetic does not add further approximation when the accumulator has sufficient width. The approximation comes from converting values between floating-point and quantized representations.

## Zero-Points in the Dot Product

In the previous section, we saw that the accumulator represents the sum of products of centered integer codes. For one output channel, this sum is

\\[
A = \sum_{k=1}^{K}
(q_{x,k}-Z_x)(q_{w,k}-Z_w).
\\]

The subtraction of zero-points is necessary because the integer codes do not necessarily represent real values around zero. For example, in the running example, an input code of 79 represents real zero, not integer code 0.

However, hardware instructions for integer matrix multiplication generally multiply the stored integer codes directly. They do not automatically subtract the activation and weight zero-points inside every multiplication. The kernel must therefore account for these zero-points through additional arithmetic.

We can understand how this works by expanding the centered product. For one output channel, temporarily dropping the output-channel index from the weight codes and their zero-point,

\\[
(q_{x,k} - Z_x)(q_{w,k} - Z_w)
=
q_{x,k}q_{w,k}
-Z_xq_{w,k}
-Z_wq_{x,k}
+Z_xZ_w.
\\]

Summing over all \\(K\\) elements gives

\\[
A =
\underbrace{\sum_k q_{x,k}q_{w,k}}_{\text{Term 1}}
-
\underbrace{Z_x\sum_k q_{w,k}}_{\text{Term 2}}
-
\underbrace{Z_w\sum_k q_{x,k}}_{\text{Term 3}}
+
\underbrace{KZ_xZ_w}_{\text{Term 4}}.
\\]

This expansion separates the computation into four terms:

- **Term 1 — Raw integer dot product:** Multiplies the stored activation and weight codes directly. This is the main computation accelerated by integer MAC hardware.
- **Term 2 — Weight-sum correction:** Subtracts the activation zero-point multiplied by the sum of the weight codes. It depends only on the weights and zero-point, so it can be precomputed.
- **Term 3 — Activation-sum correction:** Subtracts the weight zero-point multiplied by the sum of the activation codes. It depends on the current input and must be calculated at runtime.
- **Term 4 — Constant correction:** Adds the product of the reduction length and both zero-points. It is constant for a given output channel and can also be precomputed.

Together, these four terms produce exactly the same integer result as multiplying the centered codes directly. The advantage of the expansion is that it allows the hardware to perform the main dot product using raw integer codes while handling the zero-point corrections separately.

### A Numerical Example

Consider a dot product with \\(K=3\\), using the following illustrative codes:

\\[
q_x=[4,7,-5], \qquad Z_x=1
\\]

\\[
q_w=[8,-6,3], \qquad Z_w=2.
\\]

We calculate each of the four terms separately.

**Term 1 — Raw integer dot product**

\\[
\begin{aligned}
\sum_k q_{x,k}q_{w,k}
&= 4(8)+7(-6)+(-5)(3)\\
&=32-42-15\\
&=-25.
\end{aligned}
\\]

**Term 2 — Weight-sum correction**

\\[
\begin{aligned}
-Z_x\sum_k q_{w,k}
&=-1(8-6+3)\\
&=-5.
\end{aligned}
\\]

**Term 3 — Activation-sum correction**

\\[
\begin{aligned}
-Z_w\sum_k q_{x,k}
&=-2(4+7-5)\\
&=-12.
\end{aligned}
\\]

**Term 4 — Constant correction**

\\[
KZ_xZ_w=3\times1\times2=6.
\\]

Adding the four terms gives

\\[
A=-25-5-12+6=-36.
\\]

We can verify the result by directly subtracting the zero-points before multiplying:

\\[
\begin{aligned}
A
&=(8-2)(4-1)+(-6-2)(7-1)\\
&\quad +(3-2)(-5-1)\\
&=6(3)+(-8)(6)+1(-6)\\
&=18-48-6\\
&=-36.
\end{aligned}
\\]

Both approaches produce the same accumulator value.

A kernel that computes only Term 1 would return -25 instead of -36. The difference of 11 accumulator units is caused entirely by ignoring the zero-point corrections. This illustrates why zero-points are part of the arithmetic, not merely metadata describing how values are stored.

### What the Correction Terms Cost

The four-term expansion is useful not only because it explains the arithmetic, but also because it shows which calculations need to happen at runtime and which can be prepared in advance.

Consider a GEMM with \\(T\\) input rows, \\(N\\) output channels and a reduction length of \\(K\\). Its four terms have different computational requirements.

**Term 1: The main matrix multiplication**

The raw integer dot product performs

\\[
T\times N\times K
\\]

multiply-accumulate operations. This is the main computational cost of the layer.

**Term 2: The weight-sum correction**

For each output channel \\(n\\), the kernel needs

\\[
\sum_k q_{w,n,k}.
\\]

This sum depends only on the weights, which remain unchanged during inference. The compiler or runtime can calculate it once when preparing the model and store it alongside the weights.

**Term 3: The activation-sum correction**

For each input row \\(t\\), the kernel needs

\\[
\sum_k q_{x,t,k}.
\\]

Unlike the weight sum, this value changes with every input. However, the same activation row is used by all \\(N\\) output channels, so its sum needs to be calculated only once per row and can then be reused.

The runtime cost is approximately \\(K\\) additions per input row, followed by one multiplication for each output channel.

For a \\(4096\times4096\\) linear layer, this correction requires approximately 4,096 additions and 4,096 multiplications per input row, compared with

\\[
4096\times4096=16{,}777{,}216
\\]

MACs for the main matrix multiplication. This is a small arithmetic overhead relative to the main computation.

However, the correction still affects kernel implementation. The activation sum requires a separate reduction over the input row, and its result must be applied to each output channel.

**Term 4: The constant correction**

The value

\\[
KZ_xZ_w
\\]

depends only on the reduction length and the zero-points. It can therefore be calculated in advance, just like the weight-sum correction.

The important distinction is that only Term 3 depends on the current input. Terms 2 and 4 can be prepared before inference begins.

### Why Symmetric Weights Simplify the Computation

The running example uses symmetric weight quantization, which means

\\[
Z_w=0.
\\]

Substituting this into the four-term expansion makes both Term 3 and Term 4 zero:

\\[
A =
\sum_k q_{x,k}q_{w,k}
-
Z_x\sum_k q_{w,k}.
\\]

Only the raw integer dot product and the weight-sum correction remain.

The weight-sum correction can be precomputed because the weights do not change during inference. Consequently, no activation-dependent zero-point correction is required at runtime.

This is one of the main reasons symmetric weight quantization is common in 8-bit inference. Activations can still use asymmetric quantization, which often provides a better representation of their value ranges, while symmetric weights simplify the integer computation.

This combination is common, but it is not mandatory. Both activations and weights can use symmetric quantization, or both can use asymmetric quantization. Asymmetric weight quantization is also used in some low-bit methods, including the group-wise INT4 convention discussed in Chapter 20. In those cases, the full four-term expansion applies.

Listing 7.2 implements the expansion for a complete GEMM and checks that it produces the same result as directly subtracting the zero-points before multiplication. The array shapes in the comments also show how the weight sums and activation sums are shared across output channels and input rows.

```python
import numpy as np

def int_gemm_zp(qx, zx, qw, zw):
    """qx: [T, K], qw: [N, K]; return sum (qx-zx)(qw-zw)."""
    qx = qx.astype(np.int32)
    qw = qw.astype(np.int32)

    K = qx.shape[1]

    term1 = qx @ qw.T                         # integer GEMM, [T, N]
    w_sum = qw.sum(axis=1)                    # [N], weight-only precompute
    x_sum = qx.sum(axis=1, keepdims=True)     # [T, 1], shared by all N

    return term1 - zx * w_sum - zw * x_sum + K * zx * zw


rng = np.random.default_rng(0)

qx = rng.integers(0, 256, size=(4, 512), dtype=np.uint8)
qw = rng.integers(-127, 128, size=(256, 512), dtype=np.int8)

ref = (qx.astype(np.int64) - 79) @ (qw.astype(np.int64)).T

assert np.array_equal(int_gemm_zp(qx, 79, qw, 0), ref)
```
Listing 7.2 — Integer GEMM with zero-point correction terms. Full code: code/ch07/int_gemm_zero_points.py

## Bias in the Accumulator Domain

A linear layer adds a bias to the result of its dot product:

\\[
y_n = \sum_{k=1}^{K} x_k w_{n,k} + b_n.
\\]

The dot product is computed using integer arithmetic in the accumulator domain. The bias must therefore be converted into the same domain before it can be added to the accumulator.

This is necessary because an integer code has meaning only in relation to its scale. For example, an accumulator value of 1 represents \\(S_x S_{w,n}\\) in real-valued units. Adding an integer bias code that uses a different scale would combine two integers representing different real-value increments. The resulting sum would not represent the intended mathematical addition.

We therefore quantize the floating-point bias using the accumulator scale:

\\[
b_{q,n} =
\mathrm{round}\left(
\frac{b_n}{S_x S_{w,n}}
\right),
\qquad Z_b=0.
\\]

The bias is stored as INT32. Its zero-point is zero because the accumulator domain is also zero-centered. The real value represented by the quantized bias is

\\[
\hat b_n = b_{q,n} S_x S_{w,n}.
\\]

The integer kernel can now add the bias directly to the dot-product accumulator:

\\[
A_n =
\sum_{k=1}^{K}
(q_{x,k}-Z_x)(q_{w,n,k}-Z_{w,n})
+b_{q,n}.
\\]

The resulting accumulator represents the dot product plus the bias in real-valued units.

### Why Is the Bias Stored as INT32?

The accumulator scale is usually very small because it is the product of the activation and weight scales. Consequently, representing an ordinary bias value may require an integer code much larger than the INT8 range.

Consider the running example's output channel, where

\\[
S_{\text{acc},n}=0.000237.
\\]

Suppose its floating-point bias is \\(b_n=0.35\\). Quantizing it to the accumulator domain gives

\\[
b_{q,n}
=
\mathrm{round}\left(\frac{0.35}{0.000237}\right)
=
1{,}477.
\\]

An INT8 value has a maximum positive code of 127. At this accumulator scale, the largest positive bias it could represent would be

\\[
127\times0.000237=0.0301.
\\]

This is far smaller than the required bias of 0.35. INT8 is therefore insufficient for this example.

One might consider using a larger scale to make the bias fit in INT8. However, this would give the bias a different scale from the accumulator. It could no longer be added directly to the dot-product result; an additional rescaling operation would be necessary.

INT32 provides sufficient range to represent typical biases at the accumulator scale while allowing the bias to be added directly to the accumulator.

### How Much Error Does Bias Quantization Introduce?

Quantizing the bias requires rounding its real-valued representation to the nearest integer code. With round-to-nearest, the maximum rounding error in real-valued units is half the accumulator scale:

\\[
|\hat b_n-b_n|
\le
\frac{S_{\text{acc},n}}{2}.
\\]

For the running example,

\\[
|\hat b_n-b_n|
\le
\frac{0.000237}{2}
=
0.0001185.
\\]

This is a very small error. It is generally much smaller than the error introduced when the original activations and weights are quantized to INT8.

INT32 bias storage also has a small memory cost. Each output channel requires only four bytes for its bias, compared with hundreds or thousands of bytes for its corresponding weight row. For this reason, INT32 is the standard bias representation in many 8-bit inference implementations.

The next section uses this accumulator-domain bias to simplify the zero-point corrections derived earlier. Because the bias and the input-independent correction terms are constants for each output channel, a compiler can combine them into a single value before inference begins.

## Folding Zero-Point Corrections into the Bias

The previous section showed that zero-point correction introduces additional terms into the integer dot product. Some of these terms depend only on the weights and quantization parameters, while others depend on the input activations.

Recall the four-term expansion:

\\[
A_n =
\sum_k q_{x,k}q_{w,n,k}
-Z_x\sum_k q_{w,n,k}
-Z_{w,n}\sum_k q_{x,k}
+KZ_xZ_{w,n}.
\\]

The second and fourth terms depend only on the weights, zero-points, and reduction length. They do not change when a new input arrives. The bias is also constant for each output channel. A compiler can therefore calculate these terms once, when preparing the model, and combine them with the quantized bias.

This process is called **bias folding**. Instead of computing the bias and zero-point corrections separately for every input, the compiler combines all input-independent terms into a single INT32 value called the *folded bias*:

\\[
b^{\prime}_n =
b_{q,n}
-Z_x\sum_k q_{w,n,k}
+KZ_xZ_{w,n}.
\\]

The runtime kernel then computes:

\\[
A_n =
b^{\prime}_n
+\sum_k q_{x,k}q_{w,n,k}
-Z_{w,n}\sum_k q_{x,k}.
\\]

This expression is simpler because the weight-dependent correction has already been included in the folded bias. The only correction that may still need to be calculated at runtime is the activation-dependent term.

For symmetric weights, \\(Z_{w,n}=0\\). The remaining activation-dependent term also disappears, leaving:

\\[
A_n =
b^{\prime}_n+\sum_k q_{x,k}q_{w,n,k}.
\\]

This is exactly the computation performed by Listing 7.1: initialize the accumulator with the folded bias and add the raw integer products. The kernel no longer needs to subtract the activation zero-point inside the dot-product loop.

In practice, runtimes perform this folding when they prepare or reorder weights into the layout expected by the hardware (Chapter 11). The compiler must also check that the resulting folded bias fits in INT32.

### Worked Example: Folding the Zero-Point Correction

The following example traces one output feature of Linear1 through the folded computation. It uses four inputs so that every intermediate value can be inspected; a real output feature in the running example uses 512 inputs.

The input values are \\(x = [1.20, -0.75, 3.10, 0.40]\\), the corresponding weight row is \\(w = [0.52, -1.0372, 0.25, 0.81]\\), and the bias is \\(b = 0.35\\).

1. **Quantize the inputs.**

   Use \\(S_x = 0.0290196\\) and \\(Z_x = 79\\).

   For the first input:

   \\[
   \frac{1.20}{0.0290196}=41.35
   \\]

   Rounding gives 41. Adding the zero-point gives the integer code 120.

   Applying the same procedure to the other inputs gives:

   \\[
   q_x=[120,53,186,93].
   \\]

2. **Quantize the weights.**

   Use \\(S_w=1.0372/127=0.0081669\\) and \\(Z_w=0\\).

   For the first weight:

   \\[
   \frac{0.52}{0.0081669}=63.67
   \\]

   Rounding gives 64. The complete weight row becomes:

   \\[
   q_w=[64,-127,31,99].
   \\]

3. **Quantize the bias.**

   The accumulator scale is \\(S_{\text{acc}}=0.000237\\). The bias must use this same scale so that it can be added directly to the accumulator.

   \\[
   \frac{0.35}{0.000237}=1{,}476.79
   \\]

   Rounding gives:

   \\[
   b_q=1{,}477.
   \\]

4. **Calculate the folded bias offline.**

   First, calculate the sum of the weight codes:

   \\[
   \sum_k q_{w,k}=64-127+31+99=67.
   \\]

   Since the weights are symmetric, \\(Z_w=0\\), and the folded bias becomes:

   \\[
   \begin{aligned}
   b' &= b_q-Z_x\sum_k q_{w,k}\\
      &=1{,}477-79\times67\\
      &=1{,}477-5{,}293\\
      &=-3{,}816.
   \end{aligned}
   \\]

   This value is calculated once during model preparation, not for every input.

5. **Compute the dot product at runtime.**

   The kernel multiplies the raw activation and weight codes and adds their products:

   \\[
   \begin{aligned}
   \sum_k q_{x,k}q_{w,k}
   &=120(64)+53(-127)\\
   &\quad+186(31)+93(99)\\
   &=15{,}922.
   \end{aligned}
   \\]

6. **Add the folded bias.**

   \\[
   A=-3{,}816+15{,}922=12{,}106.
   \\]

The final accumulator represents:

\\[
12{,}106\times0.000237=2.8691.
\\]

For comparison, the original floating-point computation \\(w\cdot x+b\\) gives 2.8509. The difference of approximately 0.0182 is dominated by rounding the inputs and weights to integer codes. INT32 bias quantization contributes about 0.000051, while using the rounded accumulator scale contributes approximately 0.000013 to the displayed value.

The important point is that the integer computation reproduces the dot product of the quantized values exactly, provided the accumulator does not overflow. Chapter 9 explains how this INT32 accumulator is converted into the UINT8 hidden activation.

The following listing implements bias quantization and zero-point folding for an entire layer, then executes the runtime portion of the example.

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
acc = qw.astype(np.int32) @ qx.astype(np.int32) + b_fold
print(b_fold, acc, acc * s_x * s_w)  # [-3816] [12106] [2.869]
```

*Listing 7.3 — Bias quantization and zero-point folding. Full code: `code/ch07/fold_zero_point_bias.py`.*

> **Compiler note:** Model formats store the unfolded quantities. An ONNX `QLinearMatMul` node or a TFLite fully connected operator carries the activation zero-point, weight codes, and INT32 bias separately. The fold happens inside the backend when it prepares the weights. Different backends may perform this transformation at different stages, but they must preserve the same integer result.

## Summary

## Summary

- **Integer computation:** A quantized linear layer or convolution multiplies integer codes and accumulates their products. Each 8-bit product fits in INT16, but summing multiple products requires a wider accumulator. INT32 is the standard choice for ordinary INT8 and UINT8 workloads.

- **Accumulator width:** The required width depends on the maximum product magnitude and the reduction length \\(K\\). INT16 accumulation is possible only when a proven bound guarantees that neither the dot product nor the bias causes overflow.

- **Convolution as GEMM:** im2col and implicit GEMM express convolution as matrix multiplication using the same dot-product arithmetic. Padding must use the input zero-point \\(Z_x\\), so padded elements represent real zero. Grouped and depthwise convolutions reduce the number of products per output, while Winograd reduces multiplication counts at the cost of transformed value ranges and additional rounding.

- **Accumulator scale:** The integer accumulator represents a real value using the scale \\(S_x S_{w,n}\\) and zero-point zero. With per-output-channel weight quantization, each output channel has its own accumulator scale.

- **Zero-point corrections:** Expanding the centered integer product produces four terms: the raw integer dot product, a weight-sum correction, an activation-sum correction, and a constant. Symmetric weights (\\(Z_w=0\\)) eliminate the activation-sum and constant terms, simplifying runtime computation.

- **Narrow accumulators and A2Q:** INT16 accumulator capacity can be established using worst-case product bounds or enforced through accumulator-aware quantization (A2Q), which constrains the \\(L_1\\) norm of each weight row to prevent overflow.

- **Bias quantization and folding:** The bias is quantized to INT32 using the accumulator scale so it can be added directly to the dot product. Input-independent zero-point corrections are folded into the bias during model preparation, reducing the work required at runtime.

- **Exact integer accumulation:** Integer multiplication and addition introduce no rounding error as long as the accumulator does not overflow. Quantization error instead comes from representing inputs, weights, and bias as integer codes, and from converting the accumulator back to a lower-bit representation.

The accumulator now contains an INT32 value in its own quantization domain, with a scale typically much smaller thakn the scale of the surrounding 8-bit tensors. Before converting this value back to an 8-bit representation, the computation graph must identify the quantization domain of each tensor and specify where conversions between domains occur. This is the subject of Chapter 8.
## Further Reading

- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Colbert, I., Pappalardo, A., Petri-Koenig, J. (2023). *A2Q: Accumulator-Aware Quantization with Guaranteed Overflow Avoidance*. ICCV.
- Li, G., Jia, Z., Feng, X., Wang, Y. (2021). *LoWino: Towards Efficient Low-Precision Winograd Convolutions on Modern CPUs*. ICPP.
- Khudia, D., et al. (2021). *FBGEMM: Enabling High-Performance Low-Precision Deep Learning Inference*. arXiv:2101.05615.
- NVIDIA. (2026). *API Card: Hopper Pipeline (wgmma)*. cuBLASDx documentation.
