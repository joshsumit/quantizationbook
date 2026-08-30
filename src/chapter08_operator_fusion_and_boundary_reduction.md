# Chapter 8: Operator Fusion and Boundary Reduction

This chapter examines how operator fusion changes the quantization of intermediate activations.

## Fusion Objective

Each requantization boundary adds a rounding and clamping event. *Fusion* merges consecutive operators into one operator and removes intermediate boundaries.

Fusion changes where and how often the graph rounds and clamps values. Fused and unfused versions of the same model therefore produce different finite-precision results, even when both represent the same real-valued computation. This behavior maps to two recurring patterns: Cumulative Rounding Noise, where each removed boundary removes one rounding-and-clamping event, and Fusion Loss, where unsupported fusion leaves extra intermediate boundaries.

---

## Fused Execution

Consider three consecutive operations: Conv -> BatchNorm -> ReLU.

> **INSERT DIAGRAM: Fusion Before and After: Conv-BN-ReLU**
>
> Two side-by-side execution flow diagrams:
>
> ```
> UNFUSED (2 boundaries):                    FUSED (1 boundary):
>
> int8 input                                 int8 input
>   |                                          |
>   v                                          v
> [Conv] -> int32 acc                        +------------------+
>   |                                        | Conv+BN+ReLU     |
>   v  <- Boundary 1 (requant)               | (single kernel)  |
> int8                                       | int32 acc        |
>   |                                        | -> BN (folded)   |
>   v                                        | -> ReLU (fused)  |
> [BN] -> int32 acc                          +---------+--------+
>   |                                                  |
>   v  <- Boundary 2 (requant)                         v  <- Only 1 boundary
> int8                                             int8 output
>   |
>   v
> [ReLU] (clamp only)
>   |
> int8 output
>
> Error: 2 rounding events                   Error: 1 rounding event
> Memory: 3 read/write round-trips           Memory: 1 read/write round-trip
> ```
>
> Annotate: "Fusion eliminates 1 of 2 rounding events and 2 of 3 memory round-trips. The fused path usually stays closer to the floating-point result."

**Unfused execution:**

1. Conv: int8 inputs -> int32 accumulator
2. **Boundary 1**: int32 -> int8 (requantize)
3. BatchNorm: int8 -> int32 accumulator (scale and shift, or BN folded into Conv parameters where applicable)
4. **Boundary 2**: int32 -> int8 (requantize)
5. ReLU: int8 -> int8 (clamp negative values to zero)

The unfused path contains two requantization boundaries and two rounding-and-clamping events.

**Fused execution:**

1. Conv-BN-ReLU (single fused operator): int8 inputs -> int32 accumulator -> batch normalization in int32 -> ReLU in int32
2. **Boundary 1**: int32 -> int8 (requantize)

The fused path has one boundary instead of two. The int32 accumulator retains its precision through convolution, batch normalization, and ReLU.

The fused operator produces the same real-valued result as the unfused sequence in exact arithmetic. Removing intermediate requantization changes the finite-precision result by reducing rounding operations.

---

## Numerical Effects of Fusion

The following example traces one value through both paths.

Suppose the Conv layer produces an int32 accumulator value of 47,382 at one output position. Under unfused execution:

**Boundary 1** (after Conv): \\(47{,}382\\) rescales and rounds to int8 value \\(126\\).

BatchNorm operates on int8 value \\(126\\). Its scale and shift produce an int32 accumulator of \\(8{,}241\\).

**Boundary 2** (after BN): \\(8{,}241\\) rescales and rounds to int8 value \\(93\\).

ReLU preserves the positive value, producing final int8 output \\(93\\).

Under fused execution, Conv produces int32 value \\(47{,}382\\). BN applies its scale and shift directly to this accumulator and produces \\(8{,}247\\), because the path omits the intermediate int8 rounding. ReLU preserves the positive value.

**Single boundary**: \\(8{,}247\\) rescales and rounds to int8 value \\(93\\).

The final outputs match for these values. Other positions can differ by one or two int8 steps. The fused path usually stays closer to the float32 reference because it performs fewer rounding operations, and these differences can accumulate across layers.

---

## Scale Alignment at Elementwise Operations

Fusion eliminates boundaries within supported operator chains. Elementwise operations such as addition, concatenation, and residual merges require all inputs to share the same scale and zero-point.

Consider a residual addition where the main path has output scale \\(S_1 = 0.042\\) and the skip path has output scale \\(S_2 = 0.037\\). Their integer codes represent different real values per step, so addition requires a common quantized domain.

Before addition, one or both paths must rescale to a common domain. This requantization adds rounding and clamping at the merge point.

The scale alignment invariant requires identical \\((S, Z)\\) parameters for all inputs to an integer-only elementwise addition. A mismatch makes the compiler insert a requantization step or select a higher-precision path, adding a conversion boundary. This creates two recurring outcomes: Distribution Mismatch, where a shared scale allocates levels to one branch's unused range, and Silent Fallback, where a backend routes quantized addition through floating-point execution.

ResNets and transformers contain many residual connections. Divergent main-path and skip-path scales add a rescale boundary at each residual merge. Before fusion, a 50-layer ResNet with 25 residual blocks can therefore gain up to 25 additional boundaries.

---

## Fusion and Calibration Boundaries

Operator fusion must precede calibration (Chapter 9) because fusion defines the execution graph.

The unfused graph contains an intermediate int8 tensor between Conv and BatchNorm, where an observer can collect range statistics. The fused graph passes the int32 accumulator directly through BatchNorm and omits that intermediate tensor.

Calibrating the unfused graph produces scales for its boundaries. Reusing those scales in the fused execution graph can assign unobserved or incorrect ranges to the remaining boundaries.

Calibration must use the fused execution graph. Fusion determines which tensors exist, and observer placement must match those tensors.
This dependency defines Calibration Mismatch: calibrating a different graph produces scales for the wrong boundaries.

---

## Hardware Fusion Support

Hardware backends provide *fusion recipes*, specific operator patterns that execute as one fused kernel.

Common supported fusions include:
- Conv -> BatchNorm -> ReLU (as seen above)
- Conv -> ReLU
- Linear -> ReLU
- Conv -> Add (for residual connections, when scales are already aligned)

Unsupported operator sequences remain unfused, retaining their intermediate boundaries and rounding operations.

A fused kernel uses one launch, reads its inputs once, writes its outputs once, and omits intermediate materialization. An unfused sequence writes and rereads intermediate int8 tensors between operations. Each round trip consumes memory bandwidth, the limiting resource described in Chapter 1.

**Concrete memory cost of unfused execution.** For a Conv layer producing a [1, 256, 56, 56] int8 activation tensor (0.8 MB), unfused Conv -> BN -> ReLU performs six 0.8 MB transactions: write after Conv, read and write for BN, read and write for ReLU, and read by the next layer. These transactions move 4.8 MB. Fused Conv-BN-ReLU writes once and the next layer reads once, moving 1.6 MB. The unfused path moves three times more data. At 900 GB/s, the additional 3.2 MB requires approximately \\((4.8 - 1.6) / 900{,}000 \approx 3.6\\) microseconds per layer, or 180 microseconds across 50 layers.

---

## Fusion in the Weight-Only Regime

The preceding sections assume full integer quantization with int8 inputs, int8 weights, int32 accumulators, and int8 outputs. Weight-only quantization (Chapter 16) quantizes weights while retaining floating-point activations, which changes the role of fusion.

In weight-only mode, the model stores weights in int4 or int8 and dequantizes them to float16 inside the matrix-multiplication kernel. The kernel consumes and produces floating-point activations.

This means:

- Accumulation uses float16 or float32 instead of an int32 accumulator domain.
- Floating-point activations remove int32-to-int8 requantization boundaries.
- A weight-only model therefore has zero activation requantization boundaries as defined in Chapters 6-7.

For weight-only models, fusion reduces kernel launches and memory traffic. A fused Linear->ReLU kernel dequantizes weights and applies ReLU in one launch. An unfused sequence writes the float16 matrix-multiplication output, rereads it for ReLU, and writes the result.

Conv-BN-ReLU fusion in full integer mode reduces *requantization error*. In weight-only mode, fusion reduces *memory traffic*. Performance analysis must distinguish these effects.

---

## Summary

Fusion reduces requantization boundaries and their rounding operations. Elementwise operations also require scale alignment; mismatched scales add rescaling boundaries.

Quantized-model evaluation should count the boundaries in the fused graph and identify rescale insertions caused by scale mismatch. These counts define the graph's boundary-related error.

**Fusion checklist for practitioners:**

1. List the fusion recipes supported by the target backend, such as Conv-BN-ReLU, Linear-ReLU, and Conv-Add.
2. Verify scale alignment at elementwise operations and count inserted rescale operations.
3. Place observers on the fused execution graph.
4. Associate many small conversion-separated kernels with Fusion Loss and unexpected floating-point operations with Silent Fallback.

