# Chapter 6: Quantized Computation Graphs

Quantized activations flow between operators and across graph boundaries. When the numerical representation changes across a boundary, the activation must be converted to the representation expected by the next region.

## Quantization Domains

In a quantized computation graph, each quantized tensor has a numerical representation defined by its integer data type, scale, and zero-point. Together, these determine how stored integer codes represent real values:

\\[
r = S(q - Z)
\\]

This numerical representation is known as a **quantization domain**.

Two connected operators do not necessarily use the same quantization domain. For example, one operator may produce an int8 activation with $S_1=0.020$ and $Z_1=0$, while the next operator expects an int8 activation with $S_2=0.035$ and $Z_2=0$. The integer code $100$ represents $2.0$ in the first domain but $3.5$ in the second. The activation must therefore be converted from the producer's domain to the consumer's domain before it can be interpreted correctly.

---

## Quantization Boundaries

A *quantization boundary* occurs where a tensor must be converted from one quantization domain to another. The conversion changes the tensor's integer representation to match the domain expected by the consumer.

Consider two connected operators, `Linear_1` and `Linear_2`. In an FP32 graph, Linear_1 output can feed Linear_2 directly because both operators use the same floating-point representation, so no quantization-domain conversion is needed between them. 

In a quantized graph, each layer can use a different domain. Suppose `Linear_1` produces an `int8` activation in domain $(S_1, Z_1)$, while `Linear_2` expects its `int8` input in domain $(S_2, Z_2)$. If $S_1 \neq S_2$ or $Z_1 \neq Z_2$, the same integer code represents different real values in the two domains. The activation must therefore be converted to the domain expected by `Linear_2` before the consumer can interpret the integer code correctly.

---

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
> - Highlight the BOUNDARY box: "Every required requantization applies rounding and a range clamp; clamping changes the value only when it falls outside the representable range."
> - Show that Domain_1 and Domain_2 have different scales (e.g., S1=0.020, S2=0.035)
> - Note: "In float32, both layers share one domain"


### Worked Example: A Boundary in Numbers

The following example traces one value through two layers with different scales.

**Setup.** Layer 1 produces an activation value whose true float32 value is $r = 2.13$. Layer 1's output domain is $(S_1 = 0.020, Z_1 = 0)$ (symmetric int8). Layer 2's input domain is $(S_2 = 0.035, Z_2 = 0)$.

For this example, round-half-up for halfway values is assumed; actual kernels may use a different rounding convention.
**Step 1 - Layer 1 quantizes the output.**

$$q_1 = \text{round}\!\left(\frac{2.13}{0.020}\right) = \text{round}(106.5) = 107 \qquad r_1' = 107 \times 0.020 = 2.140$$

Rounding error: $|2.13 - 2.14| = 0.010$.

**Step 2 - At the boundary, convert from Domain 1 to Domain 2.**

Conceptually, the int8 code 107 in Domain 1 represents a real-world value of $r = 2.140$. To pass this to Layer 2, Domain 2 needs this value re-encoded with its own scale:

$$q_2 = \text{round}\!\left(\frac{2.140}{0.035}\right) = \text{round}(61.14) = 61 \qquad r_2' = 61 \times 0.035 = 2.135$$

Requantization error: $|2.140 - 2.135| = 0.005$.

*Under the hood:* The mathematical view uses float value $2.140$, while hardware executes integer-domain conversion directly. The compiler precomputes an integer-to-integer rescale factor from the two scales:

$$\text{Rescale Factor} = \frac{S_1}{S_2} = \frac{0.020}{0.035} \approx 0.5714$

Hardware applies a fixed-point approximation of the rescale factor to integer code 107, producing integer code 61 in this example. Real kernels typically represent the rescale using a quantized multiplier and a shift rather than the exact real-valued factor 0.5714. The multiplier and shift implement the rescaling with integer arithmetic; the exact result depends on the approximation and the kernel's rounding rules. This distinction matters when a compiler lowers the conversion to target-specific instructions and when validating bit-exact results.

**Total error from float to Layer 2 input:** $|2.13 - 2.135| = 0.005$. Here the two rounding terms partially cancel. Across many boundaries, rounding terms can add or cancel depending on the values and rounding rules. Each actual requantization introduces a rounding step.

If $S_2 = S_1 = 0.020$, code 107 passes directly to Layer 2. Total error stays at 0.010 from Step 1, with zero additional boundary error. Scale alignment (matching scales) can avoid an otherwise unnecessary requantization, while fusion can remove intermediate conversion steps. Both can affect graph-level numerical error, although the effect depends on the values and implementation.

---

## Accumulator Domains

Quantized linear and convolution operators perform many integer multiplications and add the products together. Although the inputs and weights may be stored as int8, the intermediate products and their accumulated sum require a wider integer representation.

When two int8 values multiply, the product requires more than 8 bits. For symmetric int8 values in the range $[-127,127]$, the maximum positive product is:

$$
127 \times 127 = 16{,}129
$$

This already exceeds the int8 range. When a dot product accumulates many such products, the required range grows further. For example, if 512 multiplications contribute to one output, the worst-case positive sum can reach:

$$
512 \times 127 \times 127 = 8{,}258{,}048
$$

A signed 24-bit integer can represent values up to:

$$
2^{23}-1 = 8{,}388{,}607
$$

so 24 bits are sufficient for this worst-case positive sum.

The bit requirement follows a closed form. For a dot product of $N$ pairs of symmetric signed $b$-bit integers, each in $\left[-(2^{b-1}-1),\,2^{b-1}-1\right]$, the maximum positive accumulated value is:

$$
A_{\max} = N\left(2^{b-1}-1\right)^2
$$

A signed accumulator must represent both this magnitude and its sign. The required bit width is therefore:

$$
\text{bits}_{\text{acc}} = 1 + \left\lceil \log_2(A_{\max}+1) \right\rceil
$$

Substituting $A_{\max}$:

$$
\text{bits}_{\text{acc}} = 1 + \left\lceil \log_2\left(N\left(2^{b-1}-1\right)^2+1\right) \right\rceil
$$

For int8 operands ($b=8$) with a dot-product width of $N=1024$:

$$
A_{\max} = 1024(2^7-1)^2 = 1024 \times 127^2 = 16{,}516{,}096
$$

Therefore,

$$
\begin{aligned}
\text{bits}_{\text{acc}}
&= 1 + \left\lceil \log_2(16{,}516{,}097) \right\rceil \\
&= 1 + 24 \\
&= 25 \text{ bits}
\end{aligned}
$$

Thus, a **25-bit signed accumulator** is sufficient for this dot product under the stated operand constraints.

Since

$$
2^{23}-1 = 8{,}388{,}607
$$

is too small, while

$$
2^{24}-1 = 16{,}777{,}215
$$

is large enough, a 25-bit signed integer is sufficient to represent the required positive and negative accumulated values.

The same calculation shows why narrow accumulators overflow quickly. A signed int16 accumulator has a maximum value of $32{,}767$. It can hold two worst-case positive int8 products:

$$
2 \times 127^2=32{,}258
$$

but not three:

$$
3 \times 127^2=48{,}387>32{,}767
$$

A signed int32 accumulator has a maximum value of $2{,}147{,}483{,}647$, providing substantially more headroom for int8 dot products. For the same worst-case $127 \times 127$ products, it can accumulate up to:

$$
\left\lfloor
\frac{2{,}147{,}483{,}647}{127^2}
\right\rfloor
=
133{,}144
$$

products before exceeding the positive int32 range.

This behavior makes accumulator width a correctness requirement, not merely a storage choice. If an accumulator does not provide enough range for the intermediate sum, overflow can corrupt the result. For example, under signed 16-bit two's-complement wraparound, a value of $40{,}000$ is represented as:

$$
40{,}000-65{,}536=-25{,}536
$$

The bit-growth calculation therefore determines whether a chosen accumulator width can represent the required intermediate range.

Using a wider accumulator solves the range problem, but the accumulator also has its own numerical representation. If an activation uses scale $S_x$ and zero-point $Z_x$, and a weight uses scale $S_w$ and zero-point $Z_w$, each centered integer product is:

$$
(q_x-Z_x)(q_w-Z_w)
$$

Its corresponding real value is:

$$
S_xS_w(q_x-Z_x)(q_w-Z_w)
$$

For a dot product, the integer accumulator holds:

$$
A=
\sum_{i=1}^{N}
(q_{x_i}-Z_x)(q_{w_i}-Z_w)
$$

and its corresponding real value is:

$$
r_{\text{acc}}=S_xS_wA
$$

The accumulator therefore has scale:

$$
S_{\text{acc}}=S_xS_w
$$

and zero-point $0$. In the common int8-to-int32 implementation, the accumulated integer value is stored as int32 and interpreted under this scale. This representation is the _accumulator domain_.

The accumulated result remains in this domain while operations such as bias addition are performed. It is then converted to the operator's output quantization domain.

## Bias in the Accumulator Domain

Neural network layers typically add a bias term after the matrix multiply: \\(y = Wx + b\\). In a quantized graph, the multiply-accumulate produces an int32 result, and the kernel typically adds bias in the same int32 accumulator domain.

Why not store the bias as int8? The key issue is its representable range. If int8 bias uses the same scale as the accumulator, it has the same quantization step but can represent only a small range of real values. Increasing the bias scale extends that range, but makes the quantization step larger and can reduce precision.

Implementations typically quantize bias to int32 using the accumulator scale, \\(S_b = S_{acc} = S_w \times S_x\\) 
 with a zero-point of 0. When weights use per-channel quantization, the bias scale is also per output channel. This alignment places bias in the same numerical domain as accumulated products, allowing the kernel to add the two integer values directly.

**Worked example: why int8 bias fails.** Suppose \\(S_w = 0.02902\\) (from Chapter 3) and \\(S_x = 0.00523\\) (input scale). The accumulator scale is \\(S_{\text{acc}} = S_w \times S_x = 0.0001517\\). A bias value of 0.5 in float maps to int32 as \\(0.5 / 0.0001517 \approx 3{,}296\\), which int32 represents accurately.

If bias used int8 with the same scale, representable values would end at \\(127 \times 0.0001517 = 0.019\\), far below 0.5. 

With a wider bias scale, for example \\(S_b = 0.004\\), int8 can represent values up to approximately 127 × 0.004 = 0.508
, so a bias of 0.5 becomes representable. However, the bias quantization step is now 0.004, about 26 times larger than the accumulator step of 0.0001517. This can introduce additional bias quantization error. Before the bias can be added to the accumulator, it must be represented in the accumulator's scale; the kernel cannot directly add integer codes that use different scales.

## Output-Domain Conversion

A common quantized inference path uses int32 for accumulation and int8 for the next operator's inputs. The accumulated result must be converted to the output domain required by that operator.

After multiply-accumulate and bias addition, the result remains in the int32 accumulator representation until the required output conversion. Requantization converts it to int8 when the next operator expects int8 inputs.

This conversion goes beyond casting. The int32 value represents a real number under accumulator scale, and the int8 output represents the same value under a new scale. Requantization applies rescaling, rounding, and clamping, and each application adds quantization error.

A typical domain flow for a single int8 linear layer is:

```
Linear: int8 (Sx, Zx) x int8 (Sw, Zw) -> int32 (Sw*Sx) -> requant -> int8 (Sy, Zy)
```

A common execution pattern is int8 inputs → int32 accumulation → requantized int8 output. The required output representation depends on the next operator's input requirements and the model's output contract. Kernel contracts determine how the conversion is implemented.

---

## Domain Assignment During Compilation

A quantized model describes operations and tensor representations at the graph level, but the target hardware executes concrete kernels with specific input, output, and intermediate representations. Compilation bridges these two levels.

As the compiler transforms graph operations into progressively lower-level, target-specific operations—a process called *lowering*—it must preserve the quantization domain of each tensor and satisfy the numerical requirements of the target operations.

For a typical int8 linear or convolution kernel, this may involve:

- int8 activations with an input quantization domain
- int8 weights with a weight quantization domain
- int32 intermediate values used for accumulation
- conversion of the accumulated result to the output quantization domain

These representations form part of the numerical contract between connected operations. If a producer's output domain differs from the domain required by its consumer, the conversion between those domains must be preserved during compilation.

How the conversion is implemented depends on the target. It may remain an explicit operation in the compiled graph or be incorporated into a kernel or fused operation.


## Structural Boundary Placement

Graph topology constrains where conversion points may be required, while quantization domains and compiler optimizations determine which conversions are actually needed.

Trace data through a three-layer model: `Linear_1 -> ReLU -> Linear_2`.

- Input $x$ is int8.
- **Linear\_1:** int8 inputs are multiplied and accumulated into int32. The kernel adds bias in the accumulator domain.
- **Boundary 1:** if the next operation requires an int8 activation, the accumulated result is requantized to the required int8 domain. With fused ReLU, the activation can be applied as part of the kernel's output processing, before or during conversion as supported by the implementation.
- **Linear\_2:** int8 inputs are multiplied and accumulated into int32. The kernel adds bias in the accumulator domain.
- **Boundary 2:** if the model's final output is required in int8, the accumulated result is converted to the output quantization domain. If the required output is int32 or floating point, a different conversion may be used.

Under these assumptions, the example has two requantization points. A 50-layer or 100-layer model may have a similar number when each layer requires an int8 output for the next layer, but the actual count depends on quantization domains, operator requirements, and compiler optimizations.

The graph and its quantization domains establish the initial conversion requirements. Parameter tuning and calibration-data quality affect numerical error, while graph rewrites can change the number or placement of conversions. Fusion can eliminate intermediate requantization operations when the fused implementation preserves the required numerical behavior (Chapter 8).


## Summary

A quantized neural network is a graph of operators, each with defined input, output, and intermediate numerical representations. In a common int8 inference path, linear and convolution operators accumulate in int32, then convert their results to the quantization domain required by the next operator.

These conversions, called requantization boundaries, apply rescaling, rounding, and range clamping. Their placement and implementation depend on quantization domains, operator requirements, and compiler optimizations.

Profiling tip: When quantized inference runs slower than the floating-point baseline, inspect boundary materialization and fallback first. Count actual requantization operations, then verify fusion coverage.


