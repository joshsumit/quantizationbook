
# Chapter 7: Requantization and Scale Conversion

Chapter 6 established where quantization-domain conversions arise in a computation graph and why accumulated results may need to be converted to the representation expected by the next operator. This chapter examines how that conversion works, where numerical error arises, and how scale selection and graph optimization affect that error.

Requantization maps an integer value from one numerical scale to another, typically converting an int32 accumulator into an int8 activation. The operation combines rescaling, rounding, and range clamping. Its implementation must preserve the intended numerical behavior while meeting the execution constraints of the target hardware.

## Boundary Scale Conversion

In a common quantized inference path, a linear or convolution layer accumulates in int32 and produces an int8 output for the next operator. The int32-to-int8 conversion is called _requantization_.

Requantization is required when an accumulated result must be represented in a different quantization domain. The producer's output-processing stage often incorporates this conversion into the kernel, avoiding a separate operation. Matching quantization domains and fusing compatible operations can reduce intermediate conversions and their associated error sources.

---

## The Requantization Operation

Let $x_{\text{acc}}$ be the integer accumulator value, with accumulator scale $S_{\text{acc}}$. The corresponding real value is

$$
r = S_{\text{acc}}x_{\text{acc}}
$$

assuming a zero-point of zero in the accumulator domain.

The output domain uses scale $S_{\text{out}}$ and zero-point $Z_{\text{out}}$. Requantization converts the accumulator value into an integer code in that output domain:

$$
q_{\text{out}} =
\operatorname{clamp}\left(
\operatorname{round}\left(
\frac{S_{\text{acc}}}{S_{\text{out}}}
x_{\text{acc}}
\right)+Z_{\text{out}},
q_{\min},q_{\max}
\right)
$$

Here, $\operatorname{round}$ denotes the rounding rule implemented by the target kernel. Different kernels may use different rounding conventions, so bit-exact agreement requires matching the reference implementation's rule.

Requantization performs three conceptual steps:

1. **Rescale:** multiply the accumulator value by $S_{\text{acc}}/S_{\text{out}}$.
2. **Round:** convert the rescaled value to an integer code according to the kernel's rounding rule.
3. **Clamp:** restrict the resulting code to the output type's representable range.

The output zero-point is added before clamping. The resulting integer code can then be interpreted using the output scale and zero-point.

Clamping changes the result only when the rounded code falls outside the representable range. When the code is already in range, requantization introduces no clipping error, although rounding and fixed-point approximation errors may still occur.

---

## Requantization Example

At Boundary 1, consider the output of Linear_1 in the graph Linear_1 -> ReLU -> Linear_2. For this example, assume Linear_1 produces an int32 accumulator result that is requantized to int8 before ReLU. Some implementations fuse ReLU into the producer's output-processing stage, applying the activation before or during requantization as supported by the kernel. The numerical example below illustrates the requantization step, independently of that fusion choice.

Suppose:

- The int32 accumulator holds the value $x_{\text{acc}}=47{,}382$.
- The accumulator scale is $S_{\text{acc}}=0.000237$, the product of the input and weight scales.
- The accumulator represents the real value

$$
47{,}382 \times 0.000237 = 11.229534
$$

- The output domain expects signed int8 values in $[-128,127]$, with scale $S_{\text{out}}=0.0891$ and zero-point $Z_{\text{out}}=0$.

The scale ratio is

$$
\frac{S_{\text{acc}}}{S_{\text{out}}}
=\frac{0.000237}{0.0891}
\approx 0.00265993
$$

Applying the rescale:

$$
0.00265993 \times 47{,}382
\approx 126.04
$$

Rounding gives $126$. Clamping preserves this value because it lies within $[-128,127]$.

The int8 output is therefore $126$, representing the real value

$$
0.0891 \times 126 = 11.2266
$$

The difference between the accumulator's real value and the dequantized output is approximately $0.00293$. This is the rounding error for this example; no clipping occurs.

**Accuracy pattern: Cumulative Rounding Noise** — repeated boundary conversions introduce additional rounding error, which can propagate through subsequent layers.

For an accumulator value of $x_{\text{acc}}=47{,}490$:

$$
0.00265993 \times 47{,}490 \approx 126.33
$$

The result rounds to $126$ again. The original real value is

$$
47{,}490 \times 0.000237 = 11.25513
$$

while the dequantized output remains $11.2266$. The two accumulator values therefore map to the same int8 code, losing a real-valued difference of approximately $0.0256$.

Now consider a value that exceeds the output range. If $x_{\text{acc}}=50{,}200$:

$$
0.00265993 \times 50{,}200 \approx 133.53
$$

The result rounds to $134$ and clamps to the int8 maximum, $127$. Code $127$ represents

$$
0.0891 \times 127 = 11.3157
$$

while the accumulator represents

$$
50{,}200 \times 0.000237 = 11.8974
$$

The clipping error is therefore approximately

$$
11.8974-11.3157=0.5817
$$

This is much larger than the rounding error in the preceding example.

**Accuracy pattern: Tail Clipping** — when the rescaled value exceeds the int8 range, clamping removes information that the output representation cannot preserve.

## Hardware Approximates the Scale Ratio

The rescale step uses $S_{\text{acc}}/S_{\text{out}}$. The equation above describes the mathematical operation; an integer datapath typically implements it using a fixed-point approximation.

The compiler typically precomputes the scale ratio and encodes it using an integer multiplier $M$ and a shift $n$. A simplified model of this implementation is:

$$
q_{\text{out}} =
\operatorname{clamp}\left(
\operatorname{round}\left(
\frac{M x_{\text{acc}}}{2^n}
\right)+Z_{\text{out}},
q_{\min},q_{\max}
\right)
$$

This equation illustrates the basic multiplier-and-shift approach; it is not a bit-exact specification for every target. Actual kernels may use multiple arithmetic stages, intermediate rounding, saturating operations, or target-specific shift conventions. The exact result depends on the implementation's multiplier representation and rounding rules. Bit-exact validation must therefore use the target kernel's actual arithmetic behavior.

The implementation uses integer multiplication and shifting, which can map efficiently to hardware arithmetic units.

The multiplier is often a 32-bit integer, although its representation and the associated shift depend on the implementation. The compiler chooses $M$ and $n$ so that $M/2^n$ approximates $S_{\text{acc}}/S_{\text{out}}$.

For the example above, the true ratio is approximately $0.00265993$. Consider $n=31$ and $M=5{,}718{,}573$:

$$
\frac{5{,}718{,}573}{2^{31}}
\approx 0.00266283
$$

The absolute approximation error is approximately

$$
|0.00265993-0.00266283|
\approx 0.00000290
$$

This error is small, but its effect depends on the accumulator value. The same scale approximation is used for values crossing this boundary when the quantization parameters remain fixed.

**Verifying the approximation.** The relative error in the multiplier is approximately

$$
\frac{0.00000290}{0.00265993}
\approx 0.109\%
$$

For an accumulator value of $47{,}382$, the exact ratio gives a rescaled value of approximately $126.00$, while the fixed-point approximation gives approximately $126.14$. Both round to $126$.

At larger values, the difference can become more significant. For $x_{\text{acc}}=188{,}000$, the exact ratio gives approximately $500.07$, while the fixed-point approximation gives approximately $500.61$. Both values exceed the int8 output range, so both ultimately clamp to $127$. Before clamping, however, the difference illustrates how scale approximation can affect intermediate results and can change the rounded output when values lie near a rounding threshold.

Across wide dot products and many layers, fixed-point approximation error can contribute to numerical differences. Its actual impact depends on the multiplier precision, accumulator values, rounding implementation, and number of conversions. It should be measured rather than assumed to be negligible.

---

## Compounding Across Depth

A single requantization step can introduce rounding error. A 50-layer model may have roughly 50 requantization boundaries if each layer produces a quantized output for the next layer. The actual count depends on operator requirements, quantization domains, and compiler optimizations.

In the three-layer example, Boundary 1 rounds an accumulator value to int8, introducing a difference between the accumulator's represented real value and the dequantized output. `Linear_2` then consumes that quantized value, multiplies it by weights, and accumulates the results into int32. The earlier error can influence this computation alongside contributions from the other inputs.

Boundary 2 then rescales, rounds, and potentially clamps the new accumulator result. Its error is introduced into a computation that may already reflect error propagated from Boundary 1.

Error introduced at layer $k$ can propagate through layers $k+1,k+2,\ldots,N$. Each subsequent layer can amplify, attenuate, or transform that error, depending on its weights, activation functions, and input values.

### Early-Layer Error Propagation

Error introduced in an early layer passes through more subsequent operations than error introduced in the final layer. Its effect depends on how later layers transform the perturbed activations.

For example, suppose layer-2 weights range approximately from $-0.5$ to $0.5$, and layer-1 quantization introduces an error of $0.03$ in one activation. Layer 2 multiplies this error by the corresponding weights and combines its contribution with those from other inputs in the dot product. The resulting accumulator error depends on the weight values, signs, and number of affected inputs. The next requantization then introduces its own rounding and possible clipping.

Repeated mixing and projection through the network can make early-layer error materially affect the final output, but the effect is model-dependent. An early error does not necessarily grow with depth.

Residual connections add another path for error propagation. At a merge point, the main and residual branches combine their independently computed values, including any errors already present in those values.

## Residual Connections Merge Independent Errors

In skip-connection architectures, the main and residual branches pass through their own sequences of operators. Each branch can introduce quantization error at its requantization boundaries.

At the merge point, usually an elementwise addition, the two branches' values are combined. If both branches contain quantization error, their errors contribute to the merged result. Same-sign errors can reinforce one another, while opposite-sign errors can partially cancel.

The amount of error depends on the branch values, their quantization parameters, and the implementation of the addition. A residual addition does not necessarily increase error, but it can combine errors from both paths.

### Scale Alignment as a Preventive Fix

Scale alignment can simplify residual addition. Both branches can be configured to use the same $(S,Z)$ pair at the addition node, allowing their integer codes to be added directly when the operator supports that representation. This can eliminate a separate rescaling step at the merge, although either branch may still require requantization earlier in the graph.

**Worked example: scale mismatch at a residual addition.**

Suppose the main path uses scale $S_1=0.042$ and zero-point $Z_1=5$. The skip path uses scale $S_2=0.037$ and zero-point $Z_2=-3$.

A skip-path int8 value of $50$ represents the real value

$$
0.037 \times (50-(-3))
=0.037 \times 53
=1.961
$$

To represent this value in the main path's domain, requantize it as

$$
q_{\text{rescaled}}
=\operatorname{round}\left(\frac{1.961}{0.042}\right)+5
$$

$$
=\operatorname{round}(46.69)+5
=47+5
=52
$$

The rescaled int8 value $52$ represents

$$
0.042 \times (52-5)=1.974
$$

The difference between the original and rescaled real values is therefore $1.974-1.961=0.013$. This is the additional error introduced by this conversion, beyond any quantization error already present in the skip-path value.

If both branches produce values in the same quantization domain, the addition can avoid rescaling either input at the merge point. The implementation must still account for the shared zero-point, apply the required output encoding, and handle the output range correctly.

However, scale alignment does not automatically eliminate all conversion error. Each branch may still need to requantize its output to the shared domain, and that conversion can introduce rounding or clipping. The benefit depends on where the conversions occur and how the graph is compiled.

A shared scale can also reduce resolution for one branch, particularly if the branches have different value distributions. In exchange, the addition may avoid an extra rescale operation at the merge.

Scale alignment trades per-branch quantization resolution against the cost of rescaling at the merge point. A shared scale may reduce resolution for one branch, and any earlier requantization can still introduce rounding or clipping error. Profiling both configurations and comparing model accuracy helps determine which choice works best for the target and model.

Decide scale alignment as part of the quantization configuration before calibration. The observer at the addition node should account for both branches when determining a shared output range. Independent calibration can produce different branch scales, requiring conversion or rescaling during compilation.

**Accuracy pattern: Distribution Mismatch** — a shared scale can waste representable levels on one branch's unused range.

**Runtime pattern: Fusion Loss** — if the quantized addition cannot be implemented efficiently on the target, the graph may require separate operations or a floating-point fallback. This can add latency and conversion overhead, depending on the compiler and runtime.

---

## Summary

Integer multiply-accumulate in int32 is exact when the accumulated value remains within range and the operation follows the specified integer arithmetic. Requantization introduces additional numerical differences when it converts the accumulator to a narrower output representation through fixed-point rescaling, rounding, and clamping.

When accuracy degrades, count the requantization boundaries and identify those that can be removed or simplified through fusion or scale alignment. Also check whether the observed error comes from rounding, fixed-point multiplier approximation, or clipping; these mechanisms require different remedies.

**Diagnostic checklist for requantization-driven accuracy loss:**

1. Count boundaries in the quantized graph before and after fusion. Identify where actual conversions occur rather than assuming one boundary per layer.
2. Check the frequency and magnitude of clamping at each boundary. Frequent tail clipping may indicate that calibration ranges or output scales need review.
3. At residual additions, check whether branches share a scale and zero-point or require rescaling. Determine whether alignment can remove a separate conversion without unnecessarily reducing resolution.
4. For accuracy drops driven mainly by rounding and quantization effects, consider quantization-aware training (QAT, Chapter 11). QAT can help the model adapt to quantization, but its effectiveness depends on the source of the error and the training configuration.
