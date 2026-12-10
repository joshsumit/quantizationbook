# Chapter 5: Quantization Granularity

Chapter 4 defined the affine mapping for one tensor with one scale and one zero-point. That arrangement is simple, and it is exactly what Chapter 3's range–resolution trade-off punishes: the scale must cover the largest value anywhere in the tensor, so every other value is quantized with a step sized for the extreme. Real tensors are heterogeneous. The largest weights of different rows of a weight matrix can differ by an order of magnitude or more, some tokens of a sequence produce much larger activations than others, and a few positions inside a tensor can dominate its range.

This chapter introduces **granularity**, the choice of which elements of a tensor share a scale. It defines the standard granularities (per-tensor, per-channel, per-token, per-group and per-block), names the absmax rule that computes a symmetric scale for each, and derives the rule that decides which granularities integer matrix multiplication can use: a scale must be constant along the dimension that a dot product sums over. It then counts the metadata each choice costs, maps granularities to the tensor types and hardware that support them, and previews the structure of transformer activations that makes granularity central in Part IV. Afterwards you will be able to choose a granularity for a weight or activation tensor, compute its scales, and explain why per-channel weight scales cost almost nothing while a standard integer matrix multiplication (GEMM) cannot apply a separate scale to each input channel of the activations.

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

A small weight matrix shows why one scale is often too coarse. Suppose a layer has four output channels whose largest weight magnitudes are 0.12, 0.45, 0.08 and 2.1 (illustrative values, though spreads of this size are common in depthwise convolutions and in the projection layers of transformers). A single per-tensor INT8 scale must cover 2.1:

\\[
S_{\text{tensor}} = \frac{2.1}{127} \approx 0.016535.
\\]

Row 0 then spans only \\(0.12 / 0.016535 \approx 7.3\\) steps on each side of zero, so its weights use codes −7 to 7, 15 of the 255 available. Row 2 uses codes −5 to 5. Only the row with the large weights uses the full grid.

With one scale per output channel, each row gets its own absmax scale: 0.000945, 0.003543, 0.000630 and 0.016535. Row 0's step shrinks by a factor of 17.5, row 1's by 4.7 and row 2's by 26.3, and row 3 is unchanged. Chapter 6 shows that typical rounding error is proportional to the step, so the error on the small rows falls by the same factors. The improvement costs three extra floating-point numbers.

This pattern explains why per-tensor weight quantization fails on some otherwise well-behaved architectures. Depthwise convolutions, as in MobileNet-family networks, give each channel its own filter, and their per-channel ranges can differ by orders of magnitude; per-tensor INT8 quantization of such layers can lose most of the model's accuracy, while per-channel quantization of the same weights recovers nearly all of it. Batch-norm folding, which merges a normalization layer's per-channel scaling into the preceding weights (Chapter 10), multiplies each output channel by a different factor and widens the spread further.

## The Axis Rule

The integer matrix multiplication at the heart of quantized inference places a hard constraint on granularity. Substitute quantized operands into the dot product with a weight scale \\(S_w\\) and an activation scale \\(S_x\\), both symmetric for clarity. If the weight scale depends only on the output channel \\(o\\) and the activation scale only on the token \\(t\\), both factor out of the sum:

\\[
y_{t,o} \approx \sum_{k} S_x[t] q_{x}[t,k] \cdot S_w[o] q_{w}[o,k] = S_x[t] S_w[o] \sum_{k} q_{x}[t,k] q_{w}[o,k].
\\]

The sum on the right is a pure integer dot product, and the whole matrix of them is an ordinary integer GEMM (general matrix multiplication, whose integer form Chapter 7 examines). The scales are applied afterwards as one multiplication per output element, by the outer product of a column of token scales and a row of channel scales. This is why per-tensor, per-channel and per-token scales all run on standard integer hardware at full speed.

A scale that varies along the reduction index \\(k\\) cannot leave the sum. With a per-input-channel weight scale \\(S_w[k]\\) or a per-input-channel activation scale \\(S_x[k]\\), each term of the sum is multiplied by a different factor, and the integer dot product no longer equals the scaled result. The **axis rule** follows: *for an integer GEMM, scales may vary along the output dimension of the weights and the token dimension of the activations, and must be constant along the reduction dimension*. Granularities that break the rule, such as per-group, need either a different kernel structure or conversion to floating point before the multiplication, as later sections describe.

For weights, the rule picks the axis of per-channel quantization: one scale per **output** channel, a row of \\(W\\) in [out, in] layout, axis 0. A convolution weight of shape [out, in, kH, kW] likewise takes one scale per output channel along axis 0, since the reduction runs over the input channels and the kernel window. Quantizing along the wrong axis, a common bug when a framework stores the transposed weight [in, out], produces scales that cannot be factored out of the GEMM, and a kernel that ignores the mismatch computes wrong results. Intermediate representations therefore record the quantization axis explicitly (Chapter 8).

For activations, the rule permits a scale per token and forbids a scale per input channel. That asymmetry matters more than any other fact in this chapter for large language models, whose activation outliers sit in particular input channels, as the last section of this chapter previews.

## Per-Tensor and Per-Channel Quantization

**Per-tensor** quantization uses one scale and zero-point for the whole tensor. It has the least metadata and the simplest kernels, and it is the only activation granularity that many integer accelerators support for statically quantized models. It works well for tensors whose values spread evenly across their range, with no isolated extremes.

**Per-channel** quantization gives each output channel of a weight tensor its own scale. It is the standard choice for INT8 weights, and the default for convolution weights in most toolchains, because it follows the axis rule, costs one floating-point number per output channel, and removes the largest source of weight-range mismatch. Per-channel weights are almost always symmetric, which keeps the integer kernel free of weight zero-point terms (Chapter 4). One consequence propagates into the rest of the layer: the accumulator of output channel \\(o\\) has scale \\(S_x S_w[o]\\), different for every channel, so the bias and the later conversion back to 8 bits use per-channel factors too (Chapters 7 and 9).

In general, "per-channel" names one axis of a tensor, the channel axis, and gives each index along it one scale shared by every element at that index across all other axes. For weights the channel axis is the output channel, which is the only choice the axis rule permits for an integer GEMM. Chapter 22 applies the same term to cached attention keys, whose channel axis is the head dimension: each key channel gets one scale, shared across the tokens stored in a group. That channel axis is the reduction axis of the query–key product, so such scales cannot be factored out of an integer dot product, and kernels convert the keys to floating point before multiplying, the same approach as for per-group weights later in this chapter.

## Per-Token Quantization

**Per-token** quantization gives each row of an activation matrix, one token or one sample, its own scale. It also follows the axis rule and suits tensors whose overall magnitude varies from token to token, as transformer activations do. Because activations are not known ahead of time, per-token scales are usually computed at run time with absmax: one reduction over each row of \\(X\\), then a quantization of the row with the resulting scale. That makes per-token quantization a form of dynamic quantization (Chapter 15), and GPU kernels fuse the reduction and the quantization into the operation that produces the activation. A per-token scale per row of \\(X\\) combines with a per-channel scale per row of \\(W\\) into the rank-one rescale shown in the previous section, the standard arrangement for 8-bit LLM inference with quantized activations.

## Per-Group Quantization

**Per-group** (or group-wise) quantization splits each row of a weight matrix along the input dimension into consecutive **groups** of \\(g\\) elements, typically 32, 64 or 128, and gives each group its own scale and optionally its own zero-point. A 4096-wide row with \\(g = 128\\) has 32 groups. The finer granules matter most at low bit widths, where one large weight can destroy the resolution of an entire row.

An illustrative row shows the effect. Suppose a row of 4,096 weights has one weight of 0.9 and all others with magnitude at most 0.05. Per-channel INT4 with absmax gives \\(S = 0.9 / 7 \approx 0.129\\). A weight of 0.05 is then 0.39 steps from zero and rounds to code 0, as does every other typical weight in the row: the whole row collapses to zero except for the outlier. Per-channel INT8 fares better, with \\(S = 0.9/127 \approx 0.0071\\), but typical weights still use only codes −7 to 7. With INT4 groups of 128, only the group containing the outlier pays for it; the other 31 groups get \\(S = 0.05/7 \approx 0.0071\\), the same step that per-channel INT8 achieved, from half the bits.

Per-group scales vary along the reduction dimension, so they violate the axis rule. Kernels handle them in one of two ways. The first computes an integer partial dot product within each group, multiplies it by the group's scale, and adds the scaled partial sums in floating point or in a wider integer format. The second, standard for weight-only quantization, converts each group of weights to FP16 using its scale while loading them, then multiplies in floating point; in the memory-bound decoding of Chapter 1 the conversion hides behind the memory traffic. Chapter 20 develops group-wise weight-only quantization, including packing and per-group zero-points. Listing 5.2 shows the first approach.

## Per-Block Quantization

**Per-block** quantization generalizes groups to tiles. Two forms are in wide use. FP8 recipes for training and inference of large models use two-dimensional weight blocks, such as 128 × 128 tiles each with one scale, combined with 1 × 128 tiles along the input dimension for activations, so that a single outlier affects one tile only. **Microscaling** (MX) formats, standardized by the Open Compute Project, attach one shared scale to every block of 32 consecutive elements and store that scale as an 8-bit power of two (the E8M0 format), so that applying it is an exponent addition. NVIDIA's NVFP4 uses blocks of 16 with an FP8 scale. Hardware with native support for these formats applies the block scales inside the matrix unit, which removes the kernel cost of breaking the axis rule. Chapter 19 covers block scaling and the MX and NVFP4 formats.

Listing 5.1 computes absmax scales for the main granularities with one function by choosing the reduction axis, and then runs the per-token × per-channel integer GEMM of the axis rule.

```python
import numpy as np

def absmax_scale(t, axis=None, q_max=127):
    """Symmetric absmax scale; reduce over `axis` (None = whole tensor)."""
    amax = np.max(np.abs(t), axis=axis, keepdims=axis is not None)
    return np.maximum(amax, 1e-12) / q_max

rng = np.random.default_rng(0)
W = rng.normal(0, 0.02, (4096, 4096))          # [out, in]
X = rng.normal(0, 1.0, (16, 4096))             # [tokens, in]

s_tensor  = absmax_scale(W)                    # scalar
s_channel = absmax_scale(W, axis=1)            # [out, 1]: reduce over in
s_token   = absmax_scale(X, axis=1)            # [tokens, 1]
g = 128                                        # group size along in
s_group   = absmax_scale(W.reshape(4096, -1, g), axis=2, q_max=7)  # [out, in/g, 1]

qW = np.clip(np.rint(W / s_channel), -127, 127)        # per-channel codes
qX = np.clip(np.rint(X / s_token), -127, 127)          # per-token codes
Y = (qX @ qW.T) * s_token * s_channel.T        # integer GEMM, then rank-1 rescale
```

*Listing 5.1 — Absmax scales at per-tensor, per-channel, per-token and per-group granularity, and the integer GEMM with a rank-one rescale that per-token and per-channel scales permit. Full code: `code/ch05/granularity_scales.py`.*

When scales vary along the reduction dimension, the rescale moves inside the sum. Listing 5.2 computes a matrix-vector product with group-wise weight scales by forming one partial sum per group and scaling each before adding.

```python
def groupwise_matvec(x, qW, s_group, g):
    """y = W x with W stored as codes qW [out, in] and scales s_group [out, in/g]."""
    out, n = qW.shape
    partial = (qW.reshape(out, n // g, g) * x.reshape(1, n // g, g)).sum(axis=-1)
    return (partial * s_group).sum(axis=-1)    # scale each group, then add groups
```

*Listing 5.2 — A group-wise matrix-vector product: one partial dot product per group, scaled by that group's scale. Full code: `code/ch05/groupwise_matvec.py`.*

## The Cost of Metadata

Every scale and zero-point is stored alongside the codes and read by the kernel, so finer granularity raises both the model's size and the kernel's work. The storage overhead is easiest to compare in extra bits per element.

| Scheme | Granule | Scale (and zero-point) format | Extra bits per element |
|---|---|---|---|
| Per-tensor | Whole tensor | FP32 | negligible |
| Per-channel, 4096 × 4096 weight | 4,096 elements | FP32 | 0.008 (16 KiB of scales for 16 MiB of INT8 weights) |
| Per-block, 128 × 128 | 16,384 elements | FP32 | 0.002 |
| Per-group, \\(g = 128\\) | 128 elements | FP16 scale | 0.125 |
| Per-group, \\(g = 128\\), asymmetric | 128 elements | FP16 scale + 4-bit zero-point | 0.156 |
| Per-group, \\(g = 32\\) | 32 elements | FP16 scale | 0.5 |
| MXFP4 | 32 elements | 8-bit E8M0 scale | 0.25 (4.25 bits per element in total) |
| NVFP4 | 16 elements | 8-bit E4M3 scale | 0.5 (4.5 bits per element in total) |

The table shows that per-channel and per-block scales are essentially free in storage, while group-wise and block-microscaled formats add a noticeable fraction of a bit to every element. At 4 bits that fraction is material: INT4 weights with FP16 scales per 128-element group occupy 4.125 bits per weight, so the 7B model of Chapter 1 needs about 3.61 GB where pure 4-bit codes would need 3.5 GB, and groups of 32 raise the total to 4.5 bits. Group size is therefore a tuning knob that trades accuracy against size and bandwidth.

The run-time cost follows the same ordering. Per-tensor and per-channel scales are applied once per output element after the integer GEMM. Per-token scales add a reduction over each activation row. Per-group scales add one multiplication per group inside the inner loop, or a conversion of every weight to floating point, and require loading the scales alongside the codes.

## Which Granularity Where

Granularity is chosen per tensor type, and the options are limited by what the target kernels and hardware implement. The table summarizes typical support as of this writing.

| Tensor | Typical granularity | Where it is used |
|---|---|---|
| CNN weights, INT8 | Per-channel, symmetric | TensorFlow Lite, PyTorch, ONNX Runtime, TensorRT, Qualcomm QNN |
| CNN activations, INT8 | Per-tensor, static | Nearly all integer NPUs and DSPs; the only option on many |
| LLM weights, 8-bit weights and activations | Per-channel, symmetric | GPU INT8 and FP8 GEMM kernels |
| LLM activations, 8-bit weights and activations | Per-token, dynamic | GPU kernels in vLLM, TensorRT-LLM and similar runtimes |
| LLM weights, 4-bit weight-only | Per-group, \\(g\\) = 32 to 128 | GPTQ and AWQ kernels (Chapters 20, 21), llama.cpp blocks of 32 |
| FP8 weights and activations | Per-tensor, per-row, or 128 × 128 and 1 × 128 blocks | Chapter 19 |
| MXFP8, MXFP4, NVFP4 | Blocks of 32 or 16 | Hardware with native microscaling support (Chapter 19) |
| KV cache | Per-tensor or per-head for FP8; per-channel keys (one scale per key channel, shared across a group of tokens) and per-token values at 4 bits and below | Chapter 22 |

The pattern in the table follows from the axis rule and from the bit width. Weights at 8 bits need only per-channel scales. Activations get per-tensor scales where hardware requires static quantization and per-token scales where kernels can afford a run-time reduction. Weights at 4 bits need groups, and the newest formats move block scales into the hardware itself.

## Channel-Local and Token-Dynamic Activations

Transformer activations have a structure that the granularities above handle only partly, and it shapes Part IV. Their ranges vary in two directions at once. Along the token dimension, some tokens produce activations far larger than others, and the magnitudes change from input to input; this variation is **token-dynamic**, and per-token scales computed at run time absorb it. Along the hidden dimension, a small number of fixed input channels carry values tens of times larger than the rest, for nearly every token; this variation is **channel-local**.

Channel-local outliers sit on the reduction axis of the next linear layer, so the axis rule forbids the per-input-channel activation scales that would isolate them. With a per-token scale, every token's scale is set by its outlier channels, and the remaining channels of that token receive the coarse resolution that row 0 of the four-channel example received under a per-tensor scale. Chapter 17 measures this structure in real models, and Chapter 18 presents the methods that work around the axis rule: SmoothQuant divides each input channel of the activations by a per-channel factor, largest for the outlier channels, and multiplies the matching column of the weights by the same factor ahead of time, which leaves the product unchanged and needs no run-time scale along the reduction axis, and rotation methods spread each outlier across all channels before quantization.

## Summary

Granularity decides which elements share a scale: the whole tensor, each output channel of the weights, each token of the activations, each group of \\(g\\) weights along the input dimension, or each block of a tiled tensor. Absmax computes a symmetric scale for each granule from its largest magnitude. Finer granules fit local ranges and shrink the step for most elements, as the four-channel example showed with steps up to 26 times finer.

Integer matrix multiplication allows a scale to vary along the output dimension of the weights and the token dimension of the activations, because those scales factor out of the dot product and become a rank-one rescale after the integer GEMM. Scales along the reduction dimension, as in per-group and per-block schemes, require per-group partial sums, conversion to floating point, or hardware with native block scaling. Per-channel weight scales cost under 0.01 bits per weight; per-group scales cost 0.125 to 0.5 bits; MXFP4 and NVFP4 total 4.25 and 4.5 bits per element.

Per-channel INT8 weights and per-tensor static activations dominate convolutional deployments; per-token dynamic activations and per-group 4-bit weights dominate language models. Transformer activations combine token-dynamic magnitudes, which per-token scales handle, with channel-local outliers on the reduction axis, which they cannot. Whatever the granularity, each quantized value carries an error, and Chapter 6 analyses where that error comes from, how large it is, and how to measure it.

## Further Reading

- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Yao, Z., et al. (2022). *ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers*. NeurIPS.
- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS.
- Xiao, G., et al. (2023). *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*. ICML.
- Rouhani, B. D., et al. (2023). *Microscaling Data Formats for Deep Learning*. arXiv:2310.10537.
- DeepSeek-AI (2024). *DeepSeek-V3 Technical Report*. arXiv:2412.19437. (Block-wise FP8 scaling.)
