# Chapter 7: Requantization and Scale Conversion

This chapter explains how int32 accumulator outputs return to int8 activation domains at graph boundaries.

## Boundary Scale Conversion

Each linear layer and convolution in a quantized graph accumulates in int32 and emits int8 for the next operator. This int32-to-int8 conversion is *requantization*.

Requantization appears whenever an int32 accumulator feeds an int8 operator in a different quantized domain. The producer epilogue often fuses this conversion. Domain matching and fusion reduce intermediate conversions and their error sources.

---

## The Requantization Operation

The int32 accumulator holds a value \\(x_{\text{acc}}\\) that represents a real number under the accumulator's scale \\(S_{\text{acc}}\\). The next operator expects int8 inputs under a different scale \\(S_{\text{out}}\\) with zero-point \\(z_{\text{out}}\\). Requantization converts from one domain to the other:

$$q_{\text{out}} = \text{clamp}\!\left(\left\lfloor \frac{S_{\text{acc}}}{S_{\text{out}}} \cdot x_{\text{acc}} \right\rceil + z_{\text{out}},\; q_{\min},\; q_{\max}\right)$$

Requantization performs three steps:

1. **Rescale**: multiply the int32 value by \\(S_{\text{acc}} / S_{\text{out}}\\).
2. **Round**: round the rescaled value to the nearest integer.
3. **Clamp**: clip to the int8 range \\([q_{\min}, q_{\max}]\\).

The graph then passes the resulting int8 value to the next operator.

---

## Requantization Example

Continue the three-layer model from Chapter 6: Linear1 -> ReLU -> Linear2.

At Boundary 1 (after Linear1, before ReLU), suppose:
- The int32 accumulator holds the value \\(x_{\text{acc}} = 47{,}382\\)
- The accumulator scale is \\(S_{\text{acc}} = 0.000237\\) (product of input scale and weight scale)
- This accumulator value represents the real number: \\(47{,}382 \times 0.000237 = 11.23\\)
- The output domain expects signed int8 [-128, 127] with scale \\(S_{\text{out}} = 0.0891\\) and \\(z_{\text{out}} = 0\\)

The scale ratio is:

$$\frac{S_{\text{acc}}}{S_{\text{out}}} = \frac{0.000237}{0.0891} = 0.002661$$

Applying the rescale:

$$0.002661 \times 47{,}382 = 126.09$$

Rounding: \\(\lfloor 126.09 \rceil = 126\\)

Clamping preserves 126 because it lies within [-128, 127].

The int8 output is 126, representing real value: \\(0.0891 \times 126 = 11.23\\).

*Accuracy pattern: Cumulative Rounding Noise - repeated boundary conversions add rounding error.*

For an accumulator of \\(x_{\text{acc}} = 47{,}490\\):

$$0.002661 \times 47{,}490 = 126.37$$

The result rounds to 126 again. The original real value is \\(47{,}490 \\times 0.000237 = 11.26\\), while the dequantized output remains 11.23. Accumulator values 47,382 and 47,490 therefore map to the same int8 code, losing a difference of 0.03.

Now consider a value that exceeds the range. If \\(x_{\text{acc}} = 50{,}200\\):

$$0.002661 \times 50{,}200 = 133.58$$

The result rounds to 134 and clamps to the int8 maximum, 127. Code 127 represents \\(0.0891 \\times 127 = 11.32\\), while the true value is \\(50{,}200 \\times 0.000237 = 11.90\\). The clipping error is therefore \\(11.90 - 11.32 = 0.58\\), larger than the rounding error.

*Accuracy pattern: Tail Clipping - when the rescaled value exceeds the int8 range, the clamp destroys information.*


## Hardware Approximates the Scale Ratio

The rescale step uses \\(S_{\text{acc}} / S_{\text{out}}\\). The equation uses floating-point division, while the integer datapath uses a fixed-point approximation.

The compiler precomputes the ratio and decomposes it into a multiplier \\(M\\) and right-shift \\(n\\). The rescale becomes:

$$q_{\text{out}} = \text{clamp}\!\left(\left\lfloor \frac{M \cdot x_{\text{acc}}}{2^n} \right\rceil + z_{\text{out}}\right)$$

The implementation uses integer multiply and bit shift, which map directly to fixed-function silicon (Chapter 4).

\\(M\\) is typically a 32-bit integer. The compiler chooses \\(n\\) so that \\(M / 2^n\\) approximates \\(S_{\text{acc}} / S_{\text{out}}\\) with minimal error.

For the example above: the true ratio is 0.002661. With \\(n = 31\\) and \\(M = 5{,}718{,}573\\):

$$\frac{5{,}718{,}573}{2^{31}} = \frac{5{,}718{,}573}{2{,}147{,}483{,}648} = 0.0026628...$$

The approximation error is \\(|0.002661 - 0.002663| = 0.000002\\). This fixed error applies to every value crossing this boundary in static integer-only inference.

**Verifying the approximation.** The true ratio is 0.002661. The hardware computes \\(M / 2^n = 5{,}718{,}573 / 2{,}147{,}483{,}648 = 0.002663\\). The relative error is \\(0.000002 / 0.002661 = 0.075\%\\). For accumulator value 47,382, the true rescaled value is \\(0.002661 \times 47{,}382 = 126.09\\), and hardware computes \\(0.002663 \times 47{,}382 = 126.18\\). Both round to 126. At larger values, the approximation can cross a rounding boundary. At \\(x_{\text{acc}} = 188{,}000\\), the true result is 500.07 and the hardware result is 500.44, a 0.37 difference with potential for different rounding. Across a 4096-wide dot product and many boundaries, the cumulative effect of the \\(M/2^n\\) approximation is usually small.


## Compounding Across Depth

A single requantization step introduces rounding error. A 50-layer model has roughly 50 boundaries, and each boundary forwards its error to later layers.

In the three-layer example, Boundary 1 rounds accumulator value 47,490 to int8 value 126, introducing real-valued error 0.03. Linear2 consumes that int8 value, multiplies by weights, and accumulates into int32, carrying that error with contributions from other inputs.

Boundary 2 then rescales, rounds, and clamps again, adding new error on top of the propagated error from Boundary 1.

Error introduced at layer \\(k\\) propagates through layers \\(k+1, k+2, \ldots, N\\). In deep networks, early requantization error affects every later computation.

### Early-Layer Error Propagation

Layer-1 error passes through every subsequent layer, where weights and Jacobians amplify or attenuate it. Last-layer error affects only final output.

For example, layer-2 weights (\\(\approx \pm0.1\\) to \\(\pm0.5\\)) multiply layer-1 error 0.03, then the 4096-term dot product mixes and sums it with other layer-2 errors before the next boundary rounds again. Repeated mixing and projection transform this signal through depth, so early-layer error can materially affect final output.

Residual connections add a second path for error propagation. The merge point combines both branches, so the sum contains error from each path.


## Residual Connections Merge Independent Errors

In skip-connection architectures, the main branch and residual branch run independently. Each branch passes through its own operators and requantization boundaries, accumulating branch-specific rounding error under branch-specific scales.

At merge, usually elementwise addition, independently quantized values and rounding errors combine. Same-sign errors add, and opposite-sign errors partially cancel.

Every residual addition merges independently accumulated quantization noise. ResNets place one addition in each block; a 50-layer ResNet has roughly 25 merge points, each combining errors from two requantized paths.

### Scale Alignment as a Preventive Fix

*Scale alignment* mitigates residual merge error. Instead of assigning independent branch scales, force both branches to share one \\((S, Z)\\) pair at the addition node.

**Worked example: scale mismatch at a residual addition.** Main path output: scale \\(S_1 = 0.042\\), \\(Z_1 = 5\\). Skip path output: scale \\(S_2 = 0.037\\), \\(Z_2 = -3\\). A skip path int8 value of 50 represents real value \\(0.037 \times (50 - (-3)) = 0.037 \times 53 = 1.961\\). To add this in the main path's domain, we need \\(q_{\text{rescaled}} = \text{round}(1.961 / 0.042) + 5 = \text{round}(46.69) + 5 = 47 + 5 = 52\\). The rescaled int8 value 52 represents \\(0.042 \times (52 - 5) = 1.974\\). The true value was 1.961 - the rescaling introduced an error of 0.013. This error stacks on top of the skip path's existing rounding error. Scale alignment (forcing \\(S_1 = S_2\\) and \\(Z_1 = Z_2\\)) eliminates this rescale step and its error entirely.

A shared scale can reduce resolution for one branch, often the branch with the narrower distribution. In exchange, elementwise addition skips rescale insertion and extra rounding at the merge point.

Scale alignment trades per-branch resolution for removal of a requantization boundary. The trade-off depends on shared-range expansion, so profiling both configurations guides selection.

Decide scale alignment before calibration. The observer at the addition node must observe both branches together and compute one scale that covers both ranges. Independent calibration can produce scale mismatch and trigger compile-time rescale insertion.

*Accuracy pattern: Distribution Mismatch - a shared scale may waste budget on one branch's unused range. Runtime pattern: Fusion Loss - an unfused quantized add triggers float fallback at the merge point, adding latency and an extra conversion boundary.*


## Summary

Integer multiply-accumulate in int32 is exact. Requantization introduces accuracy loss when it converts int32 back to int8 through rounding and clamping at each boundary.

When accuracy degrades, count requantization boundaries and identify boundaries that fusion or scale alignment can remove.

**Diagnostic checklist for requantization-driven accuracy loss:**

1. Count boundaries in the quantized graph (before and after fusion). Each is a noise source.
2. Check clamp frequency at each boundary. Tail Clipping calls for calibration review or a wider range.
3. At residual additions, check whether branches share a scale or require a rescale insertion. Rescale insertions are extra noise sources.
4. For accuracy drops driven mostly by gradual rounding noise, QAT (Chapter 11) can shift weight distributions to be robust to these projections.


