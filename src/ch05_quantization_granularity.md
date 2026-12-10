# Chapter 5: Quantization Granularity

Chapter 4 defined the affine mapping for one tensor with one scale and one zero-point. That arrangement is simple, and it is exactly what Chapter 3's range–resolution trade-off punishes: the scale must cover the largest value anywhere in the tensor, so every other value is quantized with a step sized for the extreme. Real tensors are heterogeneous. The largest weights of different rows of a weight matrix can differ by an order of magnitude or more, some tokens of a sequence produce much larger activations than others, and a few positions inside a tensor can dominate its range.

This chapter compares granularity choices and derives the axis rule for
integer matrix multiplication: scales must be constant along the dimension
summed by a dot product. Worked examples quantify accuracy, metadata and
kernel trade-offs, including per-token and per-channel schemes.

## What Granularity Means

A **granule** is a set of tensor elements that share one scale (and, for asymmetric schemes, one zero-point). The granularity of a quantized tensor is the shape of its granules. Finer granules fit the local range of the data more closely and shrink the step for most elements; they also require more parameters to be stored and applied.

The examples in this chapter use the matrix conventions of Appendix C. A linear layer computes \\(Y = XW^\top\\), with activations \\(X\\) of shape [tokens, in], weights \\(W\\) of shape [out, in], and output \\(Y\\) of shape [tokens, out]. Each output element is a dot product over the shared **in** dimension, also called the reduction dimension:

\\[
y_{t,o} = \sum_{k=1}^{K} x_{t,k} w_{o,k},
\\]

where \\(t\\) indexes tokens, \\(o\\) output channels, \\(k\\) input channels and \\(K\\) is the number of input channels, the reduction length. A row of \\(W\\) holds the weights of one output channel; a row of \\(X\\) holds one token.

Most granular schemes are symmetric and compute each scale with the **absmax** rule: take the largest magnitude in the granule and map it to the largest code,

\\[
S = \frac{\max_{i \in \text{granule}} \lvert r_i \rvert}{q_{\max}},
\\]

with \\(q_{\max} = 127\\) for INT8 and 7 for INT4 under the restricted ranges of Chapter 4. Absmax is the symmetric parameter computation of Chapter 4 applied to each granule separately. It needs one reduction per granule and no zero-point, which makes it cheap enough to compute at run time. Figure 5.1 shows the granules of the standard schemes.

```text
 weights W [out, in]                       activations X [tokens, in]

 per-tensor       per-channel (axis 0)     per-tensor        per-token (axis 0)
 +-----------+    +-----------+  S_0       +-----------+     +-----------+  S_0
 |           |    |-----------|  S_1       |           |     |-----------|  S_1
 |     S     |    |-----------|  S_2       |     S     |     |-----------|  S_2
 |           |    |-----------|  ...       |           |     |-----------|  ...
 +-----------+    +-----------+            +-----------+     +-----------+

 per-group, g columns per group            per-block, b x b tiles
 +---+---+---+---+                          +------+------+
 |S00|S01|S02|S03|  each row split along    | S_00 | S_01 |
 |S10|S11|S12|S13|  "in" into groups of g   +------+------+
 |S20|S21|S22|S23|                          | S_10 | S_11 |
 +---+---+---+---+                          +------+------+
```

*Figure 5.1 — Standard granularities. Per-channel weight scales vary along the output dimension; per-token activation scales vary along the token dimension; per-group and per-block scales also vary along the input (reduction) dimension.*

## The Cost of One Scale per Tensor

A small weight matrix shows why one scale is often too coarse. Suppose a layer has four output channels whose largest weight magnitudes are
0.12, 0.45, 0.08 and 2.1 (illustrative values; this spread occurs in
depthwise convolutions, which use a separate spatial filter per input channel,
and in transformer linear layers). A single per-tensor INT8 scale must cover
2.1:

\\[
S_{\text{tensor}} = \frac{2.1}{127} \approx 0.016535.
\\]

Row 0 spans only \\(0.12 / 0.016535 \approx 7.3\\) steps on each side of
zero, so its weights use codes −7 to 7, 15 of the 255 available. Row 2 uses
codes −5 to 5. Only the row with the large weights uses the full grid.

With one scale per output channel, each row gets its own absmax scale:
0.000945, 0.003543, 0.000630 and 0.016535. Row 0's step shrinks by 17.5×,
row 1's by 4.7× and row 2's by 26.25×; row 3 is unchanged. Chapter 6 shows
that typical rounding error is proportional to the step, so the error on the
small rows falls by the same factors. The improvement costs three extra
floating-point numbers.

This pattern explains why per-tensor weight quantization can lose accuracy in
depthwise layers: each channel's filter can have a different range. Batch
normalization folding merges a normalization layer's per-channel scaling into
the preceding weights (Chapter 10), multiplying each output channel by a
different factor and widening the spread.

## The Axis Rule

The integer matrix multiplication at the heart of quantized inference places a hard constraint on granularity. Substitute quantized operands into the dot product with a weight scale \\(S_w\\) and an activation scale \\(S_x\\), both symmetric for clarity. If the weight scale depends only on the output channel \\(o\\) and the activation scale only on the token \\(t\\), both factor out of the sum:

\\[
y_{t,o} \approx \sum_{k} S_x[t] q_{x}[t,k] \cdot S_w[o] q_{w}[o,k] = S_x[t] S_w[o] \sum_{k} q_{x}[t,k] q_{w}[o,k].
\\]

The sum on the right is a pure integer dot product, and the matrix of sums is
an ordinary integer GEMM (general matrix multiplication, whose integer form
Chapter 7 examines). The scales are applied afterwards as one multiplication
per output, by the outer product of the token-scale column and channel-scale
row; this outer-product rescale is rank one. Per-tensor, per-channel and
per-token scales therefore fit standard integer GEMM.

A scale that varies along the reduction index \\(k\\) cannot leave the sum. With a per-input-channel weight scale \\(S_w[k]\\) or a per-input-channel activation scale \\(S_x[k]\\), each term of the sum is multiplied by a different factor, and the integer dot product no longer equals the scaled result. The **axis rule** follows: *for an integer GEMM, scales may vary along the output dimension of the weights and the token dimension of the activations, and must be constant along the reduction dimension*. Granularities that break the rule, such as per-group, need either a different kernel structure or conversion to floating point before the multiplication, as later sections describe.

For weights, the rule picks the axis of per-channel quantization: one scale
per **output** channel, a row of \\(W\\) in [out, in] layout, axis 0. A
convolution weight of shape [out, in, kH, kW] likewise takes one scale per
output channel along axis 0, since the reduction runs over input channels
and the kernel window. Quantizing along the wrong axis, as can happen with a
transposed [in, out] weight, produces scales that cannot be factored out of
the GEMM. Intermediate representations record the quantization axis
explicitly (Chapter 8).

For activations, the rule permits a scale per token and forbids a scale per
input channel.

## Per-Tensor and Per-Channel Quantization

**Per-tensor** quantization uses one scale and zero-point for the whole tensor. It has the least metadata and the simplest kernels, and it is the only activation granularity that many integer accelerators support for statically quantized models. It works well for tensors whose values spread evenly across their range, with no isolated extremes.

**Per-channel** quantization gives each output channel of a weight tensor its own scale. It is the standard choice for INT8 weights, and the default for convolution weights in most toolchains, because it follows the axis rule, costs one floating-point number per output channel, and removes the largest source of weight-range mismatch. Per-channel weights are almost always symmetric, which keeps the integer kernel free of weight zero-point terms (Chapter 4). The INT32 output accumulator (the register holding the integer dot product;
Chapter 7 develops it) for channel \\(o\\) has scale \\(S_x S_w[o]\\), which
differs by channel. The bias and later conversion back to 8 bits therefore
use per-channel factors too (Chapters 7 and 9).

Chapter 22 uses **per-channel** for cached attention keys scaled along their
reduction axis, where the scales cannot factor out of the dot product.

## Per-Token Quantization

**Per-token** quantization gives each row of an activation matrix, one token or one sample, its own scale. It also follows the axis rule and suits tensors whose overall magnitude varies from token to token, as transformer activations do. Because activations are not known ahead of time, per-token scales are usually computed at run time with absmax: one reduction over each row of \\(X\\), then a quantization of the row with the resulting scale. That makes per-token quantization a form of dynamic quantization (Chapter 15), and GPU kernels fuse the reduction and the quantization into the operation that produces the activation. A per-token scale per row of \\(X\\) combines with a per-channel scale per row of \\(W\\) into the rank-one rescale shown in the previous section, the standard arrangement for 8-bit LLM inference with quantized activations.

## Per-Group Quantization

**Per-group** (or group-wise) quantization splits each row of a weight matrix along the input dimension into consecutive **groups** of \\(g\\) elements, typically 32, 64 or 128, and gives each group its own scale and optionally its own zero-point. A 4096-wide row with \\(g = 128\\) has 32 groups. The finer granules matter most at low bit widths, where one large weight can destroy the resolution of an entire row.

An illustrative row shows the effect. Suppose a row of 4,096 weights has one weight of 0.9 and all others with magnitude at most 0.05. Per-channel INT4 with absmax gives \\(S = 0.9 / 7 \approx 0.129\\). A weight of 0.05 is then 0.39 steps from zero and rounds to code 0, as does every other typical weight in the row: the whole row collapses to zero except for the outlier. Per-channel INT8 fares better, with \\(S = 0.9/127 \approx 0.0071\\), but typical weights still use only codes −7 to 7. With INT4 groups of 128, only the group containing the outlier pays for it; the other 31 groups get \\(S = 0.05/7 \approx 0.0071\\), the same step that per-channel INT8 achieved, from half the bits.

Per-group scales vary along the reduction dimension, so they violate the axis
rule. One kernel option computes an integer partial dot product in each group,
multiplies each partial by its scale, then adds the scaled results. This adds
one floating-point multiply-accumulate per group per output (about \\(K/g\\)
extra operations); the reduction also leaves the tensor-core K-loop at every
group boundary, requiring \\(g\\) to align with the matrix-multiply tile and
partial sums to occupy FP32 registers. W4A8 kernels use two-level scale
schemes to reduce this cost (Chapter 20). A weight-only kernel can instead
convert each group to FP16 while loading it, then multiply in floating point;
during memory-bound decoding the conversion can overlap memory traffic.
Chapter 20 develops weight-only packing and per-group zero-points. Listing 5.2
shows the partial-sum approach.

For Gaussian weights, seeded sampling gives a median group absmax of
2.79\\(\\sigma\\) at \\(g=128\\) and a mean INT4 SQNR of 18.8 dB. A 4096-element
channel has median absmax 3.77\\(\\sigma\\) and 16.1 dB. Chapter 6's searched
INT4 clipping optimum is 2.47\\(\\sigma\\) at 18.9 dB, so groups of 128 land
near that optimum without a range search; a whole-channel absmax is wider.

## Per-Block Quantization

**Per-block** quantization applies one scale to a tile of values. FP8 recipes
use two-dimensional weight tiles, such as 128 × 128 with one scale per tile,
and 1 × 128 activation tiles. A dot product over a 128 × 128 weight tile is
split into 128-wide reduction blocks: the kernel scales each block's partial
result, then accumulates the partials in FP32. This is the per-group method
applied at tile granularity.

**Microscaling** (MX) is the Open Compute Project family: MXFP4 stores 32
four-bit E2M1 values per 8-bit unsigned exponent-only E8M0 scale, a power of
two (UE8M0 in OCP 1.1). **NVFP4** stores 16 E2M1 values per unsigned UE4M3
block scale, plus
one global FP32 tensor scale that extends the block-scale range. Supported
matrix hardware incorporates these scales into its dot product; Chapter 19
develops both formats.

the full Listing 5.1 script runs the per-token × per-channel GEMM and compares
INT8 weight SQNR for per-tensor and per-channel scales on the same seeded
weight sample.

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

*Listing 5.1 — INT8 per-tensor and per-channel weight-SQNR comparison.
Full code, including the per-token by per-channel integer GEMM:
`code/ch05/granularity_scales.py`.*

For the seeded 128 × 256 weight sample, Listing 5.1 prints 40.9 dB for
per-tensor and 43.2 dB for per-channel INT8. Each output row's scale better
fits its local range, reducing weight reconstruction error. The full script's
W8A8 GEMM has 1.21% relative output error.

When scales vary along the reduction dimension, rescaling moves inside the
sum. Listing 5.2 forms one partial sum per weight group and applies that
group's scale before adding the result.

```python
def groupwise_matvec(x, qW, s_group, g):
    """Multiply W [out, in] by x using per-group scales."""
    out, n = qW.shape
    blocks = qW.reshape(out, n // g, g) * x.reshape(1, n // g, g)
    partial = blocks.sum(axis=-1)
    return (partial * s_group).sum(axis=-1)
```

*Listing 5.2 — Group-wise matrix-vector product with one scaled partial
dot product per group. Full code: `code/ch05/groupwise_matvec.py`.*

For the seeded W4A16 example, Listing 5.2 reports 12.2% relative output
error. This corresponds to about 18.3 dB when expressed as a signal-to-error
power ratio; Chapter 6 defines SQNR and its assumptions.

## The Cost of Metadata

Every scale and zero-point is stored alongside the codes and read by the kernel, so finer granularity raises both the model's size and the kernel's work. The storage overhead is easiest to compare in extra bits per element.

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

Table 5.1 shows that per-channel and per-block scales add little storage,
while group-wise and block-microscaled formats add more. At 4 bits, FP16
scales per 128-element group raise storage to 4.125 bits per weight, so the
7B model of Chapter 1 needs about 3.61 GB instead of 3.5 GB. Groups of 32
raise this to 4.5 bits per weight. MXFP4 uses 4.25 bits per element including
its UE8M0 (E8M0) scale; NVFP4 uses 4.5 bits plus \\(32/n\\) amortized bits per element
for one FP32 scale over \\(n\\) tensor values. The per-channel row represents
16 KiB of FP32 scales for 16 MiB of INT8 weights. Group size trades accuracy
against storage and bandwidth.

The run-time cost follows the same ordering. Per-tensor and per-channel scales are applied once per output element after the integer GEMM. Per-token scales add a reduction over each activation row. Per-group scales add one multiplication per group inside the inner loop, or a conversion of every weight to floating point, and require loading the scales alongside the codes.

## Which Granularity Where

Granularity is chosen per tensor type, within the options implemented by its
target kernels and hardware.

| Tensor | Typical granularity | Example use |
|---|---|---|
| CNN weights, INT8 | Per-channel, symmetric | TensorFlow Lite, PyTorch, ONNX Runtime |
| CNN activations, INT8 | Per-tensor, static | Integer NPUs and DSPs |
| LLM INT8 weights | Per-channel, symmetric | GPU INT8 and FP8 GEMM |
| LLM INT8 activations | Per-token, dynamic | vLLM, TensorRT-LLM |
| LLM INT4 weights | Per-group, \\(g\\) = 32–128 | GPTQ, AWQ and K-quants |
| FP8 weights and activations | Per-row or 2-D blocks | Chapter 19 |
| MXFP8, MXFP4, NVFP4 | Blocks of 32 or 16 | Chapter 19 |
| KV cache | Per-tensor, per-head or per-channel | Chapter 22 |
*Table 5.2 — Typical tensor granularities and deployment contexts.*

llama.cpp K-quants store 256-element super-blocks with 6-bit sub-block scales
over groups of 16 or 32 elements (Appendix A). KV-cache key and value axes
differ by format; Chapter 22 defines those layouts.

For 8-bit weights, per-channel is the common default; use per-token
activation scales when the runtime can fuse the reduction. Group and block
scales require kernels that handle scales varying along the reduction
dimension.

## Channel-Local and Token-Dynamic Activations

Transformer activations vary along two axes. Along the token dimension, some
tokens produce much larger activations than others, and the magnitudes change
from input to input; this variation is **token-dynamic**, which per-token
scales absorb. Along the hidden dimension (the `in` dimension of the next
linear layer), a few fixed input channels carry values tens of times larger
than the rest for nearly every token; this variation is **channel-local**.

Channel-local outliers sit on the reduction axis of the next linear layer, so
the axis rule forbids per-input-channel activation scales. A per-token scale
is set by its outlier channels, leaving the other channels with coarser
resolution. Chapter 17 measures this structure in real models. SmoothQuant
divides each activation channel by a per-channel factor and multiplies the
matching weight column by the same factor before inference. Their product
stays unchanged without a runtime scale along the reduction axis (Chapter
18). Rotation methods spread each outlier across channels before quantization
(Chapter 18).

## Summary

Granularity decides which elements share a scale: the whole tensor, each
output channel of the weights, each token of the activations, each group of
\\(g\\) weights along the input dimension, or each block of a tile. Absmax
computes a symmetric scale from each granule's largest magnitude. The
four-channel example showed steps up to 26.25 times finer with per-channel
scales.

Integer GEMM lets scales vary along output channels of the weights and
tokens of the activations; these scales factor out as a rank-one rescale.
Scales along the reduction dimension require partial sums, floating-point
conversion or native block scaling. Per-channel scales cost under 0.01 bits
per weight; per-group scales cost 0.125 to 0.5 bits. MXFP4 uses 4.25 bits per
element including UE8M0 (E8M0), while NVFP4 uses 4.5 bits plus an amortized
per-tensor FP32 scale.

Per-channel INT8 weights and per-tensor static activations are common in
convolutional deployments; per-token dynamic activations and per-group 4-bit
weights are common in language models. Transformer activations combine
token-dynamic magnitudes with channel-local outliers on the reduction axis.
Chapter 6 quantifies the resulting representation error.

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
