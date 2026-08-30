# Chapter 6: Quantized Computation Graphs

This chapter defines how activations move across operator domains and graph boundaries in a quantized model.

## Tensor Domains in Quantized Graphs

Quantization maps real values to grid points, adds rounding error, and forwards reconstructed values to later operations. A neural network organizes these operations as a computation graph, where each operator produces inputs for the next operator.

In a quantized graph, each operator uses a scale and zero-point. These parameters define a *domain*: a triplet of scale, zero-point, and precision that maps integer codes to real values at a graph location. When adjacent operators use different domains, the compiler inserts an explicit conversion between them.

---

## Domain Assignment During Compilation

During training, frameworks usually represent the model as a float graph: operators consume and produce float tensors, and the graph omits hardware accumulator and epilogue details. Quantized domains appear during backend lowering.

During lowering, the compiler rewrites each eligible operator into a target kernel contract, typically:

- int8 inputs under a declared input domain
- int8 weights under a declared weight domain
- int32 accumulation domain inside the kernel
- an epilogue that applies scale conversion, rounding, clamp, and optional fused activation

Each declared input or output domain becomes part of the compiled interface between operators. When adjacent operators declare different interfaces, the compiler inserts a conversion node. This inserted conversion defines the boundary analyzed in this chapter.

Lowering emits domains as compile-time contracts, and boundaries mark points where adjacent contracts differ.

---

## Quantization Boundaries

A *quantization boundary* is a graph point where the numeric domain changes, such as when one operator's output scale and zero-point differ from those expected by the next operator.

Consider a two-layer network: Linear_1 followed by Linear_2. In float32, Linear_1 output feeds Linear_2 directly because both operators share one domain. In a quantized graph, each layer can use a different domain.

Linear_1 has output scale \(S_1\) and zero-point \(Z_1\), set by its activation distribution. Linear_2 has input scale \(S_2\) and zero-point \(Z_2\), set by the domain used during calibration. When \(S_1 \neq S_2\) or \(Z_1 \neq Z_2\), Linear_2 requires domain conversion before consumption because identical integer codes represent different real values across the two mappings.

This mismatch creates a boundary where the kernel rescales values, applies rounding, and clamps outputs. Operator *fusion* can move conversion to a fused output, and shared domains can remove intermediate conversions. Chapter 8 covers fusion.

> **INSERT DIAGRAM: Quantization Boundaries in a Two-Layer Network**
>
> A horizontal graph showing two quantized linear layers with their domains:
>
> ```
> Float input --> [Quantize to S0,Z0] --> INT8
>                                        |
>                                 +------+------+
>                                 |   Linear_1  |  Domain_1: (S1, Z1, int8)
>                                 |  int8 x int8|
>                                 |  -> int32   |
>                                 +------+------+
>                                        |
>                              +---------+---------+
>                              |      BOUNDARY     | <- Requantize: int32 -> int8
>                              |      S1 != S2     |    (rounding + clamping)
>                              +---------+---------+
>                                        |
>                                 +------+------+
>                                 |   Linear_2  |  Domain_2: (S2, Z2, int8)
>                                 |  int8 x int8|
>                                 |  -> int32   |
>                                 +------+------+
>                                        |
>                              [Dequantize] --> Float output
> ```
>
> Annotations:
> - Highlight the BOUNDARY box: "Every boundary = one requantization = one rounding + one clamping"
> - Show that Domain_1 and Domain_2 have different scales (e.g., S1=0.020, S2=0.035)
> - Note: "In float32, both layers share one domain"


### Worked Example: A Boundary in Numbers

The following example traces one value through two layers with different scales.

**Setup.** Layer 1 produces an activation value whose true float32 value is $r = 2.13$. Layer 1's output domain is $(S_1 = 0.020, Z_1 = 0)$ (symmetric int8). Layer 2's input domain is $(S_2 = 0.035, Z_2 = 0)$.

**Step 1 - Layer 1 quantizes the output.**

$$q_1 = \text{round}\!\left(\frac{2.13}{0.020}\right) = \text{round}(106.5) = 107 \qquad r_1' = 107 \times 0.020 = 2.140$$

Rounding error: $|2.13 - 2.14| = 0.010$.

**Step 2 - At the boundary, convert from Domain 1 to Domain 2.**

Conceptually, the int8 code 107 in Domain 1 represents a real-world value of $r = 2.140$. To pass this to Layer 2, Domain 2 needs this value re-encoded with its own scale:

$$q_2 = \text{round}\!\left(\frac{2.140}{0.035}\right) = \text{round}(61.14) = 61 \qquad r_2' = 61 \times 0.035 = 2.135$$

Requantization error: $|2.140 - 2.135| = 0.005$.

*Under the hood:* The mathematical view uses float value $2.140$, while hardware executes integer-domain conversion directly. The compiler precomputes an integer-to-integer rescale factor from the two scales:

$$\text{Rescale Factor} = \frac{S_1}{S_2} = \frac{0.020}{0.035} \approx 0.5714$$

Hardware multiplies integer code $107$ by $0.5714$ with fixed-point arithmetic and produces integer code $61$, with the same rounding behavior as the conceptual float path.

**Total error from float to Layer 2 input:** $|2.13 - 2.135| = 0.005$. Here the two rounding terms partially cancel. Across many boundaries, rounding terms can add or cancel case by case, and each boundary contributes one rounding event.

If $S_2 = S_1 = 0.020$, code 107 passes directly to Layer 2. Total error stays at 0.010 from Step 1, with zero additional boundary error. *Scale alignment* (matching scales) and *fusion* (removing boundaries) therefore reduce graph-level error.

---

## Accumulator Domains

Within one operator, quantization introduces a second domain transition.

When two int8 values multiply, the product requires more than 8 bits. The maximum product is $127 \times 127 = 16{,}129$, which exceeds 8-bit range (signed max 127, unsigned max 255). When a dot product accumulates these terms, for example 512 multiplications into one output, the sum can reach:

$$512 \times 127 \times 127 = 8{,}258{,}048$$

This value requires 24 bits.

The bit requirement follows a closed form. For a dot product of $N$ pairs of $b$-bit integers, each in $[0, 2^b - 1]$, the maximum accumulator value is $N \times (2^b - 1)^2$. The required bit width is:

$$\text{bits}_{\text{acc}} = \lceil \log_2(N \times (2^b - 1)^2) \rceil = 2b + \lceil \log_2(N) \rceil$$

For int8 ($b = 8$) with a dot product width of $N = 1024$ (a common hidden dimension):

$$\text{bits}_{\text{acc}} = 2 \times 8 + \lceil \log_2(1024) \rceil = 16 + 10 = 26 \text{ bits}$$

An int16 accumulator (16 bits, max value 65,535) overflows at $N = 4$. An int32 accumulator (32 bits, max value about 2.1 billion) supports dot products up to $N = 65{,}536$ before overflow, above realistic layer widths.

This behavior sets a correctness condition. Mainstream int8 kernels on CPUs, GPUs, and NPUs use int32 accumulation for int8 multiply-accumulate operations. Some edge DSPs use int16 accumulation to reduce power; those designs can overflow on small dot products because a few worst-case signed MACs exceed int16 range. On overflow, wraparound occurs: a true sum of 40,000 becomes $40{,}000 - 65{,}536 = -25{,}536$ in signed int16 arithmetic. The bit-growth formula predicts this failure mode, and Chapter 4 lists the hardware implications.

Each linear layer and convolution therefore operates in two domains: int8 for inputs and int32 for accumulation. Before conversion, operator output resides in int32.

---

## Bias in the Accumulator Domain

Neural network layers typically add a bias term after the matrix multiply: \\(y = Wx + b\\). In the quantized graph, the multiply-accumulate produces an int32 result, and the kernel adds bias in the same int32 domain.

Int8 bias provides 256 levels, while int32 accumulators span values in the millions. This mismatch makes bias resolution too coarse relative to accumulator resolution and can erase or distort the bias contribution.

Implementations therefore quantize bias to int32 to match the accumulator domain. Bias scale is typically \\(S_w \times S_x\\) (weight scale times input scale), per output channel when weights use per-channel quantization. This alignment places bias in the same numeric domain as accumulated products.

**Worked example: why int8 bias fails.** Suppose \\(S_w = 0.02902\\) (from Chapter 3) and \\(S_x = 0.00523\\) (input scale). The accumulator scale is \\(S_{\text{acc}} = S_w \times S_x = 0.0001517\\). A bias value of 0.5 in float maps to int32 as \\(0.5 / 0.0001517 \approx 3{,}296\\), which int32 represents accurately.

If bias used int8 with the same scale, representable values would end at \\(127 \times 0.0001517 = 0.019\\), far below 0.5. With a wider bias scale, for example \\(S_b = 0.004\\) over [-0.5, 0.5], the bias step (0.004) stays 26x coarser than the accumulator step (0.0001517), so bias precision still degrades strongly.

---

## Output-Domain Conversion

The accumulator is int32, but the next operator expects int8 inputs. This is the structural problem that defines quantized inference.

After multiply-accumulate and bias addition, results stay in int32 registers. Requantization converts these values to int8 before the next operator, because the next int8 x int8 kernel consumes int8 inputs.

This conversion goes beyond casting. The int32 value represents a real number under accumulator scale, and the int8 output represents the same value under a new scale. Requantization applies rescaling, rounding, and clamping, and each application adds quantization error.

The domain ledger for a single linear layer:

```
Linear: int8 (Sx, Zx) x int8 (Sw, Zw) -> int32 (Sw*Sx) -> requant -> int8 (Sy, Zy)
```

Every linear layer and convolution follows this pattern: int8 inputs -> int32 accumulation -> int8 for the next layer. Kernel contracts enforce this conversion step.

---

## Structural Boundary Placement

Graph topology fixes the number of conversion points in a model.

Trace data through a three-layer model: Linear_1 -> ReLU -> Linear_2.

- Input \\(x\\) is int8.
- Linear_1: int8 x int8 -> int32 accumulator. The kernel adds bias in int32, and output remains int32.
- **Boundary 1**: the kernel requantizes int32 to int8 for the next consumer. With fused ReLU, the epilogue clamp applies during int32 -> int8 conversion and uses the same boundary. With unfused ReLU, the operation preserves the activation domain for positive values and zero output, so boundary count stays unchanged.
- Linear_2: int8 x int8 -> int32 accumulator. The kernel adds bias in int32, and output remains int32.
- **Boundary 2**: the kernel requantizes int32 to int8 for the model's final output.

Two linear layers produce two boundaries. A 50-layer model produces roughly 50 boundaries (before fusion). A 100-layer model produces roughly 100.

This count is a fixed structural property before optimization. Parameter tuning and calibration-data quality affect error magnitude, while graph rewrites change boundary count. Fusion removes intermediate boundaries (Chapter 8).

---

## Summary

A quantized neural network is a graph of operators where each operator accumulates in int32, and each inter-operator handoff converts int32 back to int8. Graph topology fixes these conversion points, called boundaries.

Boundary count predicts how often one inference pass applies rounding and clamping, and this repetition drives cumulative quantization error.

Profiling tip: when quantized inference runs slower than the floating-point baseline, inspect boundary materialization and fallback first. Count requantization points, then verify fusion coverage.


