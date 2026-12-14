# Chapter 5: Quantization Granularity

Chapter 4 introduced the affine mapping for quantizing a tensor using a single scale and zero-point. This approach is simple, but it exposes a limitation highlighted by Chapter 3's range–resolution trade-off: the scale must accommodate the largest value in the entire tensor. As a result, even elements with much smaller magnitudes are quantized using a step size determined by the largest value.

Real tensors are rarely so uniform. Different rows of a weight matrix can have very different maximum magnitudes, some tokens in a sequence can produce much larger activations than others, and a small number of elements can dominate the range of an entire tensor.

This chapter examines how different quantization granularities address this problem. It also derives an important rule for integer matrix multiplication: scales must remain constant along the dimension over which a dot product is computed. Through worked examples, we examine the resulting trade-offs in accuracy, metadata storage, and kernel implementation, including per-token and per-channel quantization.

## What Granularity Means

A granule is a group of tensor elements that share the same scale and, in asymmetric quantization schemes, the same zero-point. The granularity of a quantized tensor describes how its elements are divided into these groups.

Finer granularity allows each group to use a scale that better matches its local value range. This reduces the quantization step size for many elements and can improve accuracy. The trade-off is that smaller groups require more scales and zero-points to be stored and applied.

The examples in this chapter follow the matrix conventions defined in Appendix C. A linear layer computes \\(Y = XW^\top\\), where the activation matrix \\(X\\) has shape [tokens, in], the weight matrix \\(W\\) has shape [out, in], and the output matrix \\(Y\\) has shape [tokens, out].

Each output element is a dot product over the shared in dimension, also called the reduction dimension:

\\[ y_{t,o} = \sum_{k=1}^{K} x_{t,k} w_{o,k}, \\]

Here, \\(t\\) indexes tokens, \\(o\\) indexes output channels, and \\(k\\) indexes input channels. The value \\(K\\) is the number of input channels, or the reduction length. Each row of \\(W\\) contains the weights for one output channel, while each row of \\(X\\) contains the activations for one token.

Many symmetric quantization schemes use the absmax rule to calculate their scales. Other methods, particularly some weight-only quantization algorithms, use calibration or optimization to determine scales and clipping ranges. Absmax rule finds the largest absolute value in a granule and maps it to the largest available integer code:

\\[ S = \frac{\max_{i \in \text{granule}} \lvert r_i \rvert}{q_{\max}}, \\]

where \\(q_{\max} = 127\\) for INT8 and 7 for INT4 under the restricted ranges defined in Chapter 4.

Absmax is the symmetric scale calculation from Chapter 4, applied independently to each granule. It requires one reduction to find the maximum magnitude in each group and does not require a zero-point. This makes it inexpensive enough to compute at run time.

Figure 5.1 illustrates the granules used by the standard quantization schemes.
<img src="diagrams/ch05_fig_1.svg" alt="Per-tensor, per-channel, per-token, per-group, and per-block scale granularities for weights and activations." style="width:100%; height:auto; display:block;" />
*Figure 5.1 — Standard granularities. Per-channel weight scales vary along the output dimension; per-token activation scales vary along the token dimension; per-group and per-block scales also vary along the input (reduction) dimension.*

## The Cost of One Scale per Tensor

Consider a small weight matrix with four output channels. Suppose the largest weight magnitudes in these channels are 0.12, 0.45, 0.08, and 2.1, respectively. These are illustrative values, but differences of this kind occur in depthwise convolutions, where each input channel has its own spatial filter, and in transformer linear layers.

With per-tensor INT8 quantization, a single scale must accommodate the largest magnitude across all four channels. The scale is therefore determined by 2.1:

\\[ S_{\text{tensor}} = \frac{2.1}{127} \approx 0.016535. \\]

This scale works for the entire matrix, but it is unnecessarily large for the channels with smaller weights.

For example, row 0 spans only \\(0.12 / 0.016535 \approx 7.3\\) quantization steps on either side of zero. Its weights therefore use codes from −7 to 7, just 15 of the 255 available codes. Row 2 uses an even narrower range, from −5 to 5. Only the row containing the largest weights makes full use of the available quantization range.

Per-channel quantization addresses this problem by assigning a separate absmax scale to each output channel. The resulting scales are 0.000945, 0.003543, 0.000630, and 0.016535.

Compared with the shared per-tensor scale, the step size for row 0 is now 17.5 times smaller. For row 1, it is 4.7 times smaller, and for row 2, it is 26.25 times smaller. Row 3 is unchanged because it already contains the largest weights.

As Chapter 6 demonstrates, typical rounding error scales with the quantization step size. Reducing the step therefore reduces the reconstruction error for the smaller rows by the same factors. The improvement requires storing only three additional floating-point scale values, since the first scale is no longer shared across all four channels.

This is why per-tensor weight quantization can perform poorly in depthwise layers. Each channel has its own filter, and the filters can have substantially different value ranges. A single scale must accommodate all of them, even when most channels contain much smaller weights.

Batch normalization folding can increase this variation further. When a normalization layer is folded into the preceding weights (Chapter 10), its per-channel scaling factors multiply the corresponding output channels by different amounts. This can widen the range differences between channels, making per-channel quantization particularly useful.

## The Axis Rule

A linear layer transforms its input values using a matrix of learned weights. To understand how quantization scales affect this operation, let us first look at how the layer computes its output.

Consider a sequence containing three tokens. Each token is represented by a set of numerical values called features. For example, if each token has four features, the input can be represented as a matrix with three rows and four columns:

\\[ X_{3 \times 4} = \begin{bmatrix} x_{1,1} & x_{1,2} & x_{1,3} & x_{1,4} \\\\ x_{2,1} & x_{2,2} & x_{2,3} & x_{2,4} \\\\ x_{3,1} & x_{3,2} & x_{3,3} & x_{3,4} \end{bmatrix}. \\]

Each row represents one token, and each column represents one input feature. The index \\(t\\) identifies the token, while \\(k\\) identifies its input feature. These numerical values are the activations supplied to the linear layer.

The layer also has a matrix of learned values called weights. Suppose it takes four input features and produces two output features. Its weight matrix has four columns and two rows:

\\[ W_{2 \times 4} = \begin{bmatrix} w_{1,1} & w_{1,2} & w_{1,3} & w_{1,4} \\\\ w_{2,1} & w_{2,2} & w_{2,3} & w_{2,4} \end{bmatrix}. \\]

Each row contains the weights used to calculate one output feature. The same weight matrix is applied to every token in the input sequence.

The linear layer computes the output as:

\\[ Y = XW^\top. \\]

The resulting matrix has three rows and two columns. Each row corresponds to an input token, and each column corresponds to an output feature.

The operation can be visualized as follows:

\\[ \underbrace{[3 \times 4]}{\text{Input }X} \quad \times \quad \underbrace{[4 \times 2]}{\text{Transposed weights }W^\top} \quad = \quad \underbrace{[3 \times 2]}_{\text{Output }Y}. \\]

In this example, the layer transforms each token from four input features into two output features. It performs the same transformation independently for every token, using the same weights.

How is one output value calculated?

Consider the first token and the first output feature. The layer multiplies the four input activations of that token by the four corresponding weights in the first row of \\(W\\), then adds the products together:

\\[ y_{1,1} = x_{1,1}w_{1,1} +x_{1,2}w_{1,2} +x_{1,3}w_{1,3} +x_{1,4}w_{1,4}. \\]

This operation is called a dot product. Every output value is calculated in the same way: take the activations of one token, multiply them by the corresponding weights for one output feature, and sum the products.

In general, an output element is given by:

\\[ y_{t,o} = \sum_{k=1}^{K} x_{t,k} w_{o,k}. \\]

Here, \\(t\\) identifies the input token, \\(o\\) identifies the output feature, and \\(k\\) identifies an input feature. The value \\(K\\) is the total number of input features.

The summation runs over all input features. Since their individual multiplication results are added together to produce one output value, this dimension is called the reduction dimension.

Now consider what happens when we quantize the activations and weights using symmetric quantization. Each floating-point value is represented by an integer code multiplied by a scale. In this example, we use one scale for all input features belonging to the same token and one scale for all weights belonging to the same output feature. The quantized representations are therefore:

\\[ x_{t,k} \approx S_x[t]q_x[t,k], \qquad w_{o,k} \approx S_w[o]q_w[o,k]. \\]

Here, \\(q_x[t,k]\\) and \\(q_w[o,k]\\) are the integer codes representing the original activation and weight values. The corresponding scales, \\(S_x[t]\\) and \\(S_w[o]\\), are shared across all input features of a token and all weights of an output feature, respectively. In other words, the activation scale depends on the token index \\(t\\), and the weight scale depends on the output feature index \\(o\\). Neither scale changes with the input feature index \\(k\\).

We can also represent these quantized values using matrices. For the activations, all input features belonging to the same token share one scale. This means the same scale appears across the corresponding row of the scale matrix:

\\[ X \approx S_X \odot Q_X \\]

\\[ \underbrace{ \begin{bmatrix} x_{1,1} & x_{1,2} & x_{1,3} & x_{1,4} \\\\ x_{2,1} & x_{2,2} & x_{2,3} & x_{2,4} \\\\ x_{3,1} & x_{3,2} & x_{3,3} & x_{3,4} \end{bmatrix} }{X} \approx \underbrace{ \begin{bmatrix} S_x[1] & S_x[1] & S_x[1] & S_x[1] \\\\ S_x[2] & S_x[2] & S_x[2] & S_x[2] \\\\ S_x[3] & S_x[3] & S_x[3] & S_x[3] \end{bmatrix} }{S_X} \odot \underbrace{ \begin{bmatrix} q_x[1,1] & q_x[1,2] & q_x[1,3] & q_x[1,4] \\\\ q_x[2,1] & q_x[2,2] & q_x[2,3] & q_x[2,4] \\\\ q_x[3,1] & q_x[3,2] & q_x[3,3] & q_x[3,4] \end{bmatrix} }_{Q_X}. \\]

The same applies to the weight matrix. Each output feature has one scale, shared across all its input-feature weights:

\\[ W \approx S_W \odot Q_W \\]

\\[ \underbrace{ \begin{bmatrix} w_{1,1} & w_{1,2} & w_{1,3} & w_{1,4} \\\\ w_{2,1} & w_{2,2} & w_{2,3} & w_{2,4} \end{bmatrix} }{W} \approx \underbrace{ \begin{bmatrix} S_w[1] & S_w[1] & S_w[1] & S_w[1] \\\\ S_w[2] & S_w[2] & S_w[2] & S_w[2] \end{bmatrix} }{S_W} \odot \underbrace{ \begin{bmatrix} q_w[1,1] & q_w[1,2] & q_w[1,3] & q_w[1,4] \\\\ q_w[2,1] & q_w[2,2] & q_w[2,3] & q_w[2,4] \end{bmatrix} }_{Q_W}. \\]

Here, \\(\odot\\) denotes element-wise multiplication. The expanded scale matrices make it easier to see which elements share a scale. In practice, implementations store only the individual scale values, rather than repeating them across every row or column.

Substituting the quantized representations into the original dot product gives:

\\[ \begin{aligned} y_{t,o} &\approx \sum_{k=1}^{K} S_x[t]q_x[t,k] \cdot S_w[o]q_w[o,k] \\\\ &= S_x[t]S_w[o] \sum_{k=1}^{K}q_x[t,k]q_w[o,k]. \end{aligned} \\]

Notice that both scales have moved outside the summation. This is possible because each scale remains the same across all \\(K\\) input features involved in the calculation.

The remaining summation contains only integer codes. The kernel can multiply these codes and accumulate their products using an integer dot product. Once the integer result is available, it is multiplied by the activation and weight scales to obtain the approximate floating-point output.

This is an important advantage: instead of applying the scales to every multiplication, the kernel applies their product just once to the final result.

What happens if the scale changes across the input features?

Suppose each input feature has its own weight scale, written as \\(S_w[k]\\). The dot product now becomes:

\\[ y_{t,o} \approx S_x[t]\sum_{k=1}^{K} S_w[k]q_x[t,k]q_w[o,k]. \\]

The weight scale is now different for each input feature. It can no longer be moved outside the summation because each multiplication has a different scale.

The kernel must therefore account for these scales while computing the dot product. It can no longer perform one integer dot product and apply a single scale to the result. One approach is to divide the input features into groups, compute a separate integer partial sum for each group, and apply the corresponding scale before adding the results together. We will examine this approach in the section on per-group quantization.

This leads to the axis rule:

For an integer GEMM, quantization scales must remain constant along the input dimension over which the dot product is computed. They may vary across output features for weights and across tokens for activations.

The rule determines how per-channel quantization should be applied to weights. Consider the weight matrix \\(W\\) stored with shape [out, in], as defined earlier. Each output feature has its own set of weights, covering all input features. We therefore assign one scale to each output feature, rather than assigning different scales to individual input features. In this layout, the output-feature dimension is axis 0.

The same principle applies to convolution weights with shape [out, in, kH, kW]. Each output channel receives one scale along axis 0. The dot product now also reduces over the input channels and spatial kernel dimensions, so the scale must remain constant across all of them.

The actual tensor layout matters. If a weight matrix is transposed and stored as [in, out], the output-feature dimension moves to axis 1. The quantization axis must therefore be adjusted to match the new layout. Choosing the wrong axis can cause scales to vary along the reduction dimension, preventing them from being factored out of the dot product. Intermediate representations record the quantization axis explicitly (Chapter 8).

For activations, the same rule permits one scale per token. All input features belonging to that token share the same scale, allowing it to be applied after the dot product. However, assigning a separate scale to each input feature would make the scale vary along the reduction dimension and break this factorization.

## Per-Tensor and Per-Channel Quantization

Per-tensor quantization uses one scale and zero-point for the entire tensor. Every element is quantized using the same parameters, regardless of its position or magnitude.

This is the simplest form of quantization. It requires very little metadata and allows the kernel to apply the same scale throughout the tensor. It is also the only activation granularity supported by many integer accelerators for statically quantized models.

Per-tensor quantization works well when values are distributed reasonably evenly across the available range. However, if a few values have much larger magnitudes than the rest, the scale must accommodate those values, leaving less resolution for the smaller ones. This is the range–resolution trade-off discussed in Chapter 3.

Per-channel quantization addresses this problem by assigning a separate scale to each output channel of a weight tensor. Each channel can therefore use a scale that better matches its own range, rather than sharing a scale with the entire tensor.

This approach follows the axis rule established earlier: in a weight matrix stored as [out, in], each row represents one output channel, and its scale remains constant across the input dimension. It requires only one floating-point scale per output channel, making the additional metadata relatively small.

Per-channel quantization is the standard choice for INT8 weights and is the default for convolution weights in most toolchains. Weight quantization is also almost always symmetric, which avoids the additional weight zero-point terms in the integer computation (Chapter 4).

There is one consequence of using different scales for different output channels. The INT32 accumulator (the register holding the integer dot-product result, developed in Chapter 7) for output channel \\(o\\) has a corresponding scale of \\(S_x S_w[o]\\). Since the weight scale differs across channels, the accumulator scale differs as well. The bias and the subsequent conversion back to 8-bit values must account for these channel-specific scales (Chapters 7 and 9).

Chapter 22 also uses the term per-channel for cached attention keys that are scaled along their reduction axis. This is a different arrangement: because those scales vary along the dimension summed by the dot product, they cannot be factored out in the usual way.

## Per-Token Quantization

Per-token quantization assigns a separate scale to each row of an activation matrix. In a transformer, each row represents one token, so every token gets its own scale.

This is useful because activation magnitudes can vary considerably between tokens. For example, one token may produce relatively small activation values, while another may produce much larger values. With a single scale for the entire activation tensor, the larger values can determine the quantization range for every token. Per-token quantization allows each token to use a scale suited to its own range.

The approach also follows the axis rule. Each token has its own scale, but that scale remains constant across all input features used in the dot products for that token.

Unlike weights, activations are generally not known ahead of time. Their scales must therefore be calculated at run time. A common approach is to use absmax: the kernel finds the largest absolute activation value in each row of \\(X\\), calculates the corresponding scale, and then quantizes that row.

Because the scales are calculated from the current activations, per-token quantization is a form of dynamic quantization (Chapter 15). GPU kernels often combine the reduction and quantization steps with the operation that produces the activations, avoiding separate processing passes.

When combined with per-channel weight quantization, the arrangement is particularly convenient. Each token has one activation scale, and each output channel has one weight scale. Their product can be applied after the integer dot product, as demonstrated in the previous section. This is a standard arrangement for 8-bit LLM inference with quantized activations.

## Per-Group Quantization

Per-group (also called group-wise) quantization divides each row of a weight matrix into smaller, consecutive groups along the input dimension. Each group contains \\(g\\) elements and receives its own scale and, optionally, its own zero-point. Common group sizes are 32, 64, and 128.

For example, a weight row containing 4,096 elements divided into groups of 128 has:

\\[ \frac{4096}{128} = 32 \\]

groups, each with an independent scale.

The advantage becomes particularly important at low bit widths. With fewer available integer codes, a single large weight can consume much of the available range and leave insufficient resolution for the other weights. Group-wise quantization limits the effect of such outliers to the group containing them.

Consider a row of 4,096 weights in which one weight has a magnitude of 0.9, while all the others have magnitudes no greater than 0.05.

With per-channel INT4 quantization using absmax, the scale must accommodate the largest weight:

\\[ S = \frac{0.9}{7} \approx 0.129. \\]

A typical weight of magnitude 0.05 therefore occupies only:

\\[ \frac{0.05}{0.129} \approx 0.39 \\]

quantization steps from zero. It rounds to code 0. Most of the smaller weights suffer the same fate, so the row loses much of its useful information.

Per-channel INT8 provides more resolution:

\\[ S = \frac{0.9}{127} \approx 0.0071. \\]

However, the typical weights still occupy only a relatively small portion of the available integer range, using approximately codes −7 to 7.

Now divide the row into groups of 128 and quantize each group using INT4. Only the group containing the outlier needs to accommodate the magnitude of 0.9. The other 31 groups have maximum magnitudes of 0.05 and can use a much smaller scale:

\\[ S = \frac{0.05}{7} \approx 0.0071. \\]

This is the same scale achieved by per-channel INT8, but using only four bits per weight in those groups. The smaller groups therefore preserve considerably more information without requiring the entire row to use a scale determined by one outlier.

There is, however, an important implementation cost. Per-group scales vary along the reduction dimension, so they cannot be factored out of the complete dot product using the approach described in the axis rule.

One solution is to divide the dot product into groups. The kernel computes an integer partial dot product for each group, multiplies each partial result by its corresponding scale, and then adds the scaled partial results together.

The kernel computes approximately \\(K/g\\) floating-point-scaled partial sums per output, where each partial sum requires a scale multiplication and accumulation. \\(K\\) is the reduction length and \\(g\\) is the group size.

There are also hardware considerations. The reduction must be divided at group boundaries, which can interrupt the tensor-core K-loop. Efficient implementations therefore need group sizes that align with the matrix-multiplication tiles, and the partial sums must be held in FP32 registers.

W4A8 kernels use two-level scale schemes to reduce this overhead (Chapter 20). Another approach, used in weight-only quantization, converts each group to FP16 as it is loaded and performs the multiplication in floating point. During memory-bound decoding, this conversion can overlap with memory traffic.

Chapter 20 develops weight-only packing and per-group zero-points. Listing 5.2 demonstrates the partial-sum approach.

There is also a useful statistical reason why group sizes such as 128 work well. For Gaussian weights, seeded sampling gives a median group absmax of \\(2.79\sigma\\) at \\(g=128\\), with a mean INT4 SQNR of 18.8 dB. By comparison, a complete 4,096-element channel has a median absmax of \\(3.77\sigma\\) and an SQNR of 16.1 dB.

Chapter 6 shows that the searched INT4 clipping optimum is \\(2.47\sigma\\), producing 18.9 dB SQNR. Groups of 128 therefore achieve results close to this optimum without requiring a separate range search. The smaller granules reduce the influence of extreme values on the quantization scale.

## Per-Block Quantization

Per-block quantization assigns one scale to a tile, or block, of tensor values. Unlike per-channel and per-token quantization, which typically use one-dimensional granules, per-block schemes can use two-dimensional tiles.

For example, some FP8 quantization recipes divide a weight matrix into tiles of 128 × 128 elements and assign one scale to each tile. Activations may use tiles of 1 × 128, with one scale for each group of 128 values in a token.

Consider a 128 × 128 weight tile. Its matrix multiplication can be divided into 128-wide reduction blocks. The kernel computes the partial result for each block, applies the corresponding scale, and accumulates the scaled results in FP32.

The principle is similar to per-group quantization: scales vary across portions of the reduction dimension, so the partial results must be rescaled before they are combined. The difference is that per-block quantization applies scales to multidimensional tiles rather than only to consecutive groups in individual rows.

Microscaling (MX) is a family of low-precision formats defined by the Open Compute Project. These formats combine small floating-point values with compact shared scales.

MXFP4 stores 32 four-bit E2M1 values per 8-bit unsigned exponent-only E8M0 scale. Since E8M0 represents powers of two, scaling can be implemented efficiently. In OCP 1.1, this scale is also referred to as UE8M0.

NVFP4 uses a different arrangement. It stores 16 E2M1 values per unsigned UE4M3 block scale, together with one global FP32 tensor scale. The global scale extends the range available to the block scales.

Supported matrix hardware can incorporate these scales directly into its dot-product computation. This makes block scaling more efficient than implementing all the partial-sum operations separately. Chapter 19 develops both formats.

The following listings compare per-tensor and per-channel quantization and demonstrate how group-wise scales can be handled during matrix multiplication.

The full Listing 5.1 script runs the per-token × per-channel GEMM and compares INT8 weight SQNR for per-tensor and per-channel scales on the same seeded weight sample.

```python
import numpy as np

rng = np.random.default_rng(0)
W = rng.normal(0, 0.02, (4096, 4096))
sample = W[:128, :256]
qmax = 127
scale_t = np.max(np.abs(sample)) / qmax
scale_c = np.max(np.abs(sample), axis=1, keepdims=True) / qmax
q_t = np.clip(np.rint(sample / scale_t), -qmax, qmax) * scale_t
q_c = np.clip(np.rint(sample / scale_c), -qmax, qmax) * scale_c
def sqnr(x, q):
    return 10 * np.log10(np.sum(x**2) / np.sum((x - q)**2))
print("per-tensor", f"{sqnr(sample, q_t):.1f} dB")
print("per-channel", f"{sqnr(sample, q_c):.1f} dB")
```

Listing 5.1 — INT8 per-tensor and per-channel weight-SQNR comparison. Full code, including the per-token by per-channel integer GEMM: code/ch05/granularity_scales.py.

For the seeded 128 × 256 weight sample, Listing 5.1 prints 40.9 dB for per-tensor and 43.2 dB for per-channel INT8. Each output row's scale better fits its local range, reducing weight reconstruction error. The full script's W8A8 GEMM has 1.21% relative output error.

When scales vary along the reduction dimension, rescaling moves inside the sum. Listing 5.2 forms one partial sum per weight group and applies that group's scale before adding the results together.

```python
def groupwise_matvec(x, qW, s_group, g):
    """Multiply W [out, in] by x using per-group scales."""
    out, n = qW.shape
    blocks = qW.reshape(out, n // g, g) * x.reshape(1, n // g, g)
    partial = blocks.sum(axis=-1)
    return (partial * s_group).sum(axis=-1)
```

Listing 5.2 — Group-wise matrix-vector product with one scaled partial dot product per group. Full code: code/ch05/groupwise_matvec.py.

For the seeded W4A16 example, Listing 5.2 reports 12.2% relative output error. This corresponds to about 18.3 dB when expressed as a signal-to-error power ratio; Chapter 6 defines SQNR and its assumptions.

## The Cost of Metadata

Quantization does not store only the quantized values. It must also store the information needed to interpret those values, primarily the scale and, in asymmetric quantization, the zero-point. This additional information is called *quantization metadata*. Its storage cost depends on two factors: how many values share the same metadata and how many bits are required to represent that metadata.

### Granularity and Metadata Storage

The *granularity* of a quantization scheme determines how many values share a scale and zero-point. At one extreme, per-tensor quantization uses a single scale for the entire tensor. Per-channel quantization assigns a separate scale to each channel, while per-group quantization assigns one scale to a fixed-size group of consecutive values.

The number of metadata values therefore depends on the tensor dimensions and the chosen granularity. For example, consider a tensor containing 4,096 values:

- **Per-tensor:** One scale is shared by all 4,096 values.
- **Per-channel:** If each channel contains 4,096 values, one scale is stored per channel. The total number of scales depends on the number of channels.
- **Per-group, \\(g=128\\):** One scale is shared by every 128 values, requiring 32 scales for 4,096 values.
- **Per-group, \\(g=32\\):** One scale is shared by every 32 values, requiring 128 scales for the same tensor.

The scale representation also determines its storage cost. An FP32 scale occupies 32 bits, while an FP16 scale occupies 16 bits. Asymmetric quantization requires an additional zero-point, which must also be stored. Some microscaled formats use specialized representations, such as UE8M0 or UE4M3, rather than conventional floating-point scales.

To compare schemes with different group sizes and metadata representations, we express metadata storage as *extra bits per quantized element*. This is calculated by dividing the total metadata size by the number of quantized elements:

\\[
\\text{Metadata overhead (bits per element)} =
\\frac{\\text{Number of metadata values}
\\times
\\text{Bits per metadata value}}
{\\text{Number of quantized elements}}
\\]

For a group of 128 elements with one FP16 scale, for example:

\\[
\\frac{16}{128}=0.125
\\text{ bits per element}
\\]

If the same group also stores a 4-bit zero-point, the overhead becomes:

\\[
\\frac{16+4}{128}=0.15625
\\text{ bits per element}
\\]

This calculation makes it possible to compare metadata overhead independently of the quantized data representation.

### Comparing Metadata Overhead

Table 5.1 applies this calculation to representative quantization schemes. The granule column specifies the number of elements sharing the associated metadata. The granule sizes shown are representative assumptions for comparison, not universal requirements of each quantization scheme.

For the per-channel example, 4,096 represents the assumed number of elements in each channel. For per-block scaling, a block of \\(128 \\times 128\\) contains 16,384 elements. For group-wise formats, \\(g\\) explicitly specifies the number of elements sharing one scale. The metadata representations shown correspond to the formats being compared.

| Scheme | Granule | Scale metadata | Extra bits per element |
|---|---:|---|---:|
| Per-tensor | Whole tensor | FP32 | negligible |
| Per-channel | 4,096 | FP32 | 0.008 |
| Per-block | 128 × 128 | FP32 | 0.002 |
| Per-group, \\(g=128\\) | 128 | FP16 | 0.125 |
| Asymmetric per-group, \\(g=128\\) | 128 | FP16 + 4-bit zero-point | 0.156 |
| Per-group, \\(g=32\\) | 32 | FP16 | 0.5 |
| MXFP4 | 32 | UE8M0 (E8M0) | 0.25 |
| NVFP4 | 16 | UE4M3 + FP32/tensor | \\(0.5 + 32/n\\) |

*Table 5.1 — Storage overhead of representative scale granularities.*

The table highlights how metadata overhead increases as the number of elements sharing a scale decreases. For instance, using FP16 scales for groups of 128 elements adds 0.125 bits per element. Reducing the group size to 32 increases this overhead to 0.5 bits per element.

At 4-bit quantization, these differences affect the effective storage requirement. With one FP16 scale per 128-element group, each weight requires an average of 4.125 bits, increasing the storage requirement of the 7B model introduced in Chapter 1 from approximately 3.5 GB to 3.61 GB. With groups of 32, the requirement increases to 4.5 bits per weight.

MXFP4 uses 4.25 bits per element, including its UE8M0 (E8M0) scale. NVFP4 uses 4.5 bits per element, plus \\(32/n\\) amortized bits for the FP32 tensor-level scale, where \\(n\\) is the number of tensor elements sharing that scale.

The per-channel example provides another useful reference point. Assuming 16 MiB of INT8 weights and 4,096 weights per channel, the tensor contains 4,096 channels. Each channel requires one FP32 scale, resulting in 16 KiB of scale metadata. This is a relatively small storage overhead compared with the weight data.

### Runtime Cost of Metadata

Metadata also affects computation, not just storage. Every scale and zero-point must be loaded by the kernel and applied at the appropriate stage of the computation.

Per-tensor and per-channel scales are relatively inexpensive because they can be applied once to each output element after the integer GEMM operation. Per-token scaling introduces an additional reduction over each activation row to determine its scale.

Per-group scaling requires more work. The kernel must either apply the corresponding scale within the inner computation loop or convert the weights to floating point before computation. It must also load the associated scales alongside the quantized codes.

The resulting trade-off is straightforward: finer granularity allows scales to adapt more closely to local value distributions, potentially improving quantization accuracy. However, it also increases metadata storage, memory traffic, and kernel complexity. Choosing a granularity therefore involves balancing quantization accuracy against both storage and runtime costs.

## Which Granularity Where

The choice of quantization granularity depends on the tensor being quantized, the workload, and the capabilities of the target hardware. Different tensors have different statistical properties and play different roles in computation. Consequently, a granularity that works well for weights may not be suitable for activations or the KV cache.

For weights, the quantization parameters are usually computed once during model conversion or quantization. This makes finer-grained scaling practical because the metadata can be stored alongside the weights and reused across multiple inference requests. Per-channel scaling is common for INT8 weights, while group-wise scaling is widely used for low-bit LLM weights because it allows the scale to adapt to local variations in weight distributions.

Activations present a different challenge. Their values depend on the current input and intermediate computation, so their scales may need to be determined dynamically. Per-tensor scaling is relatively inexpensive, while per-token scaling provides finer adaptation by assigning separate scales to individual activation rows. The choice depends partly on whether the runtime and hardware can efficiently perform and fuse the required reductions.

Table 5.2 summarizes typical granularity choices across common tensor types and deployment contexts. These are representative practices rather than fixed requirements; the actual choice depends on the quantization scheme and the kernels supported by the target runtime.

| Tensor | Typical granularity | Example use |
|---|---|---|
| CNN weights, INT8 | Per-channel, symmetric | TensorFlow Lite, PyTorch, ONNX Runtime |
| CNN activations, INT8 | Per-tensor, static | Integer NPUs and DSPs |
| LLM INT8 weights | Per-channel, symmetric | GPU INT8 and FP8 GEMM |
| LLM INT8 activations | Per-token, dynamic | vLLM, TensorRT-LLM |
| LLM INT4 weights | Per-group, \\(g\\) = 32–128 | GPTQ, AWQ and K-quants |
| FP8 weights and activations | Per-tensor, per-row or 2-D blocks | Chapter 19 |
| MXFP8, MXFP4, NVFP4 | Blocks of 32 or 16 | Chapter 19 |
| KV cache | Per-tensor, per-head or per-channel | Chapter 22 |

*Table 5.2 — Typical tensor granularities and deployment contexts.*

Several patterns are worth noting.

**CNN weights and activations.** Per-channel symmetric quantization is widely used for INT8 convolutional weights because different output channels can have substantially different value ranges. Assigning each channel its own scale reduces quantization error without introducing excessive metadata. Activations, by contrast, commonly use per-tensor static quantization. This simplifies execution and allows integer NPUs and DSPs to perform efficient inference without repeatedly calculating scales.

**LLM weights and activations.** Per-channel scaling is common for INT8 weights, while per-token dynamic scaling is useful for activations whose distributions vary across input tokens. For INT4 weights, per-group quantization provides finer control over local weight distributions. Group sizes of 32–128 are common, although the supported sizes depend on the quantization format and kernel implementation.

**FP8 and microscaled formats.** FP8 implementations can use different scaling granularities depending on the hardware, numerical format, and GEMM implementation. Common approaches include per-tensor scaling, where one scale is shared across the tensor, and finer-grained per-row or two-dimensional block scaling. The appropriate choice depends on the numerical range of the data and the scaling support provided by the hardware.

Microscaled formats such as MXFP8, MXFP4, and NVFP4 use more explicitly defined block-level scaling schemes. MXFP formats commonly use blocks of 32 elements, whereas NVFP4 uses blocks of 16 elements together with additional tensor-level scaling metadata. These formats use specialized scale representations rather than conventional FP32 or FP16 scales for every block. Chapter 19 examines these formats and their hardware implications in detail.

**KV cache.** The KV cache has its own granularity requirements because keys and values are stored across sequence, head, and feature dimensions. Depending on the format and implementation, quantization can use per-tensor, per-head, or per-channel scales. The choice must also account for the memory layout and the operations used to read and update the cache. Chapter 22 discusses these layouts in detail.

Some implementations use more elaborate metadata structures than a single scale per group. For example, llama.cpp K-quants organize weights into 256-element super-blocks. Within each super-block, smaller groups of weights use sub-block scaling, with the scale and minimum representations depending on the particular K-quant variant. Some variants use 6-bit sub-block scale metadata, while others use different representations. This hierarchical arrangement reduces metadata overhead while retaining finer-grained control over quantization (Appendix A).

The appropriate granularity ultimately depends on the balance between quantization accuracy and execution efficiency. For 8-bit weights, per-channel scaling is a common default. For activations, per-token scaling is useful when the runtime can efficiently fuse the scale calculation and associated reduction. Group-wise and block-wise scaling require kernels that can handle scales varying along the reduction dimension. Without such kernel support, the additional metadata and scaling operations can outweigh the accuracy benefits.

## Channel-Local and Token-Dynamic Activations

Transformer activations exhibit variation along two different dimensions: the token dimension and the hidden (channel) dimension. These two forms of variation have different implications for quantization.

Along the token dimension, some tokens produce much larger activation values than others. The magnitude distribution can also change from one input sequence to another. This variation is **token-dynamic**. Per-token quantization addresses it by assigning a separate scale to each token (or activation row), allowing the quantization range to adapt to the values produced by that token.

A different form of variation occurs along the hidden dimension. A small number of input channels can consistently produce activation values that are much larger than those of other channels, often across many tokens and different input sequences. These persistent, high-magnitude channels are called **channel-local outliers**. Unlike token-dynamic variation, which changes across tokens, channel-local variation is associated with particular feature dimensions of the model.

The distinction matters because these channels lie along the reduction dimension of the next linear layer. For a linear operation,

\\[
Y = XW
\\]

the hidden dimension of the activation matrix \\(X\\) is the reduction dimension over which the multiplication accumulates. Assigning a different activation scale to every input channel would therefore introduce scale variation inside the reduction. This complicates the integer GEMM computation because the scales can no longer be applied as a single factor outside the reduction.

Per-token quantization does not solve this problem. Its scale is shared across all channels of a token and is therefore influenced by the largest channel outliers. When a few channels have much larger magnitudes than the rest, the scale must accommodate those values, leaving fewer quantization levels available for representing the smaller values accurately. As a result, most channels lose effective quantization resolution even though they do not contain outliers themselves.

Chapter 17 examines this channel-local outlier structure in real models. Two approaches address the problem without requiring independent runtime activation scales along the reduction dimension.

**SmoothQuant** transfers part of the quantization difficulty from activations to weights. It divides each activation channel by a corresponding per-channel scaling factor and multiplies the matching weight column by the same factor. The transformation preserves the original matrix multiplication:

\\[
XW^\top = (XS^{-1})(SW^\top)
\\]

where \\(S\\) is a diagonal matrix containing the channel-wise scaling factors. The transformed activations have a more balanced range, while the corresponding weight columns absorb the inverse transformation. Because this transformation is performed before inference, it does not require additional per-channel activation scales inside the runtime GEMM (Chapter 18).

**Rotation methods** take a different approach. Instead of transferring the outlier magnitude from activations to weights, they apply a transformation that redistributes the activation values across channels. This spreads the influence of large outlier channels over multiple dimensions, reducing the concentration of extreme values and making the resulting activations easier to quantize. The corresponding weight transformation preserves the model's computation, subject to the assumptions of the rotation method (Chapter 18).

Both approaches address channel-local outliers while retaining efficient quantized matrix multiplication. SmoothQuant redistributes quantization difficulty between activations and weights, whereas rotation methods redistribute the activation values across channels.

## Summary

## Summary

- **Granularity determines scale sharing.** Quantization can use one scale for an entire tensor (per-tensor), each output channel (per-channel), each token (per-token), groups of \\(g\\) elements (per-group), or multidimensional tiles (per-block). Finer granularity allows scales to adapt to local value ranges, potentially improving quantization accuracy at the cost of additional metadata and computation.

- **Absmax determines the scale within a granule.** For symmetric quantization, the scale is commonly calculated from the largest absolute value in each granule. Applying this independently to smaller groups reduces the influence of outliers on the quantization range.

- **The axis rule governs efficient integer GEMM.** Scales can vary across output channels for weights and across tokens for activations because they remain constant along the reduction dimension. Their product can therefore be applied after the integer dot product. Scales that vary along the reduction dimension require partial sums, floating-point conversion, or hardware-supported block scaling.

- **Per-channel and per-token quantization address different variations.** Per-channel quantization accommodates differences in weight ranges across output channels. Per-token quantization adapts activation scales to differences between tokens. Both preserve efficient scale factorization in integer GEMM.

- **Per-group and per-block quantization provide finer control.** These approaches reduce the influence of local outliers by assigning independent scales to smaller groups or tiles. However, scales that vary along the reduction dimension introduce additional computation and require appropriate kernel support.

- **Metadata introduces a storage and bandwidth trade-off.** For example, FP16 scales add 0.125 bits per element for groups of 128 and 0.5 bits for groups of 32. Microscaled formats use compact block-scale representations, such as UE8M0 in MXFP4 and UE4M3 in NVFP4, together with tensor-level scaling where required.

- **Transformer activations exhibit two distinct forms of variation.** Token-dynamic variation occurs across tokens and can be handled using per-token scales. Channel-local outliers occur along the hidden dimension and cannot be addressed by per-token scaling alone. SmoothQuant transfers part of the quantization difficulty to weights, while rotation methods redistribute activation values across channels.

The central principle is that quantization granularity must balance local numerical accuracy against metadata overhead and the computational capabilities of the target kernel. Chapter 6 examines how these choices affect quantization error and reconstruction quality.

## Further Reading

- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Yao, Z., et al. (2022). *ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers*. NeurIPS.
- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS.
- Xiao, G., et al. (2023). *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*. ICML.
- Rouhani, B. D., et al. (2023). *Microscaling Data Formats for Deep Learning*. arXiv:2310.10537.
- Open Compute Project. (2026). *MicroXcaling (MX) Specification, Version 1.1*. Specification.
- NVIDIA, et al. (2025). *Pretraining Large Language Models with NVFP4*.
  arXiv:2509.25149.
- DeepSeek-AI (2024). *DeepSeek-V3 Technical Report*. arXiv:2412.19437. (Block-wise FP8 scaling.)
