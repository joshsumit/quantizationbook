# Chapter 19: FP8 Formats and Scaling

> **Chapter Horizon**
> FP8 quantization uses a non-uniform floating-point grid that allocates finer resolution to small magnitudes and coarser resolution to large magnitudes, which fits heavy-tailed neural network tensors while keeping 8-bit storage and bandwidth costs.

Quantization still maps high-precision values to a finite low-precision codebook. FP8 is part of that same framework. It is not an unscaled drop-in floating-point type. It is an 8-bit quantized representation designed for higher throughput and lower memory traffic with acceptable accuracy.

INT8 and FP8 spend the same 8-bit budget differently. INT8 uses uniform spacing across a linear range. FP8 uses an exponent and mantissa, so spacing expands with magnitude. This design helps when tensors span several orders of magnitude or contain outliers.

+------------------------------------------------------------------------+
| VISUAL INTUITION: INT8 VS. FP8 GRID SPECTRUM                           |
|                                                                        |
| INT8 Uniform Grid (Fixed Step Size Across Entire Continuum):           |
| [|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|]   |
| 0   0.5  1.0  1.5  2.0  2.5  3.0  3.5  4.0  4.5  5.0  5.5  6.0  6.5 7.0 |
|                                                                        |
| FP8 Non-Uniform Grid (Exponentially Scaled Adaptive Density):         |
| [|||||||||||---|---|---|-------|-------|---------------|-------------] |
| 0         1.0         2.0             4.0                         8.0 |
| (Dense points near zero) -> (Proportionally wider steps)              |
+------------------------------------------------------------------------+

---

## Exponent and Mantissa Encoding

An FP8 word splits one byte into sign, exponent, and mantissa fields:

\[ \text{FP8 Word Layout: } [S] \underbrace{[E_1 \dots E_k]}_{\text{Exponent Field}} \underbrace{[M_1 \dots M_n]}_{\text{Mantissa Field}} \]

* **Sign Bit (1 bit):** Selects positive or negative value.
* **Exponent Field ($k$ bits):** Selects a power-of-two magnitude bucket. Incrementing the exponent doubles the scale.
* **Mantissa Field ($n$ bits):** Places the value inside that bucket with local linear steps.

This split sets the core trade-off: dynamic range versus precision. More exponent bits expand global range. More mantissa bits increase local resolution.

FP8 spacing is not purely logarithmic. It is piecewise: exponential bucket growth from the exponent and near-uniform spacing inside each bucket from the mantissa.

Modern accelerators implement these formats in hardware. NVIDIA Hopper H100 uses `E4M3` (4 exponent, 3 mantissa) for precision-sensitive forward weights and activations, and `E5M2` (5 exponent, 2 mantissa) for wider-range gradients in backward pass.

As exponent buckets widen away from zero and keep a fixed number of mantissa steps, absolute step size grows with magnitude.

---

## INT8 Outlier Sensitivity

Uniform INT8 fails when one tensor combines many small values with rare large outliers. Consider this 16-element activation sample:

\[ X = [0.12, -0.34, 0.08, 0.91, -0.22, 0.45, -0.67, 1.03, 0.15, -0.28, 0.53, -0.11, 0.77, -0.39, 0.62, 60.0] \]

Fifteen values sit in about $[-1.1, 1.1]$, and one outlier sits at $60.0$. Transformers frequently produce this heavy-tailed pattern in attention and MLP blocks.

With asymmetric per-tensor `INT8`, the scale is set by full tensor range:

\[ S = \frac{\text{clip}_{\max} - \text{clip}_{\min}}{2^b - 1} = \frac{60.0 - (-0.67)}{255} = \frac{60.67}{255} \approx 0.238 \]

That forces a uniform step of about $0.238$ for all values:

| Original Value | `INT8` Quantized Code | Dequantized Value | Absolute Quantization Error |
| :--- | :--- | :--- | :--- |
| $0.12$ | 1 | $0.238$ | $0.118$ |
| $0.08$ | 0 | $0.0$ | $0.080$ |
| $0.91$ | 4 | $0.952$ | $0.042$ |
| $0.45$ | 2 | $0.476$ | $0.026$ |
| $-0.34$ | -1 | $-0.238$ | $0.102$ |

Small but meaningful differences collapse. The dense interval $[-1.1, 1.1]$ receives only about 9 of 256 codes, while most codes cover sparse high range to include one outlier.

---

## FP8 Representable-Value Resolution

Now apply an `E4M3`-like FP8 grid to the same distribution.

* **Around 0.1:** Dense points such as $0.0938$, $0.1016$, $0.1094$, $0.1172$ with step about $0.0078$.
* **Around 1.0:** Points such as $0.875$, $0.9375$, $1.0$, $1.0625$, $1.125$ with step about $0.0625$.
* **Around 10.0:** Points such as $9.0$, $10.0$, $11.0$, $12.0$ with step about $1.0$.
* **Around 60.0:** Points such as $56.0$, $60.0$, $64.0$ with step about $4.0$.

Quantizing the same sample illustrates the effect:

| Original Value | `FP8` Nearest Representable Point | Local Step Size at Magnitude | Absolute Quantization Error |
| :--- | :--- | :--- | :--- |
| $0.12$ | $0.1172$ | $0.0078$ | $0.003$ |
| $0.08$ | $0.0781$ | $0.0078$ | $0.002$ |
| $0.91$ | $0.8750$ | $0.0625$ | $0.035$ |
| $60.0$ | $60.0000$ | $4.0000$ | $0.000$ |

FP8 keeps separation where the model is sensitive and uses coarse resolution where relative tolerance is higher.

> **INSERT DIAGRAM: INT8 vs. FP8 Grid Density Comparison**
>
> A comparison diagram showing representable points on an INT8 uniform scale versus an FP8 exponentially scaled grid:
>
> ```
> INT8 Uniform Grid (Range [0, 4], Fixed Step Size):
> |||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||
> 0    0.5    1.0    1.5    2.0    2.5    3.0    3.5    4.0
> [Step size: 0.0157 across the range]
>
> FP8 Non-Uniform Grid (Range [0, 4], Exponential Step Size):
> |||||||||||||||||||||||||||         ||||||||       ||||      |||
> 0    0.5    1.0    1.5    2.0    2.5    3.0    3.5    4.0
> [Dense near 0: step ~0.002] -> [Sparse near 4: step ~0.5]
> ```

### Representation Constraints

All 8-bit formats have exactly $2^8 = 256$ bit patterns. FP8 does not increase this capacity; it redistributes it across magnitude buckets.

In `INT8`, the 256 states map linearly. In standard OCP FP8 profiles, special patterns reserve space for exceptional values such as `NaN`, leaving fewer finite codes (roughly 240) for regular numbers.

### Scaling Requirements

FP8 still needs scaling. The grid shape helps, but scaling places tensor values into the useful part of that grid.

If activations lie in $[0.0, 0.5]$ and the native format reaches hundreds, many high-magnitude buckets remain unused. A scale factor aligns the tensor with the active precision region.

---

## FP8 and INT8 Selection

Format choice depends on tensor statistics, hardware support, and stability needs.

**`INT8` wins when:**
* **Bounded distributions:** Good for tightly bounded activations such as post-`ReLU` maps in many CNN paths.
* **Edge or legacy hardware:** Required where native FP8 units are absent.
* **Integer-only pipelines:** Efficient when compute stack is fixed to integer arithmetic.

**`FP8` wins when:**
* **Heavy-tailed distributions:** Effective for transformer activations, attention logits, and layer-norm-adjacent tensors.
* **Multi-order ranges:** Useful for gradients and other tensors that span many magnitudes.
* **Datacenter accelerators:** Best on platforms with native FP8 tensor engines (for example NVIDIA Hopper/Blackwell and AMD Instinct generations).

### Performance Under High Activation Variance

For a transformer linear layer with about a $50:1$ outlier ratio:

| Quantization Methodology | Effective Grid Points (Normal Channels) | Metadata and Compute Overhead | Operational Risk Profile |
| :--- | :--- | :--- | :--- |
| **`INT8` Per-Tensor** | $\approx 8$ points | Low (single scalar) | High quantization noise in normal channels. |
| **`INT8` Per-Channel** | $\approx 128$ points | High (per-channel scales) | Better accuracy with added memory and kernel overhead. |
| **`FP8` E4M3 Per-Tensor** | $\approx 30$ points | Low (tensor-level alignment scalar) | Strong balance for heavy-tailed activations. |

---

## FP8 and INT8 Encoding Examples

### Numerical Discretization Example

Map value $0.352$ under three configurations.

#### FP8 E4M3 Configuration
1. $0.352$ lies in exponent interval $[2^{-2}, 2^{-1}] = [0.25, 0.5]$.
2. A 3-bit mantissa gives $2^3 = 8$ local points: $0.25$, $0.2812$, $0.3125$, $0.3438$, $0.375$, $0.4062$, $0.4375$, $0.4688$.
3. Nearest representable value is **$0.3438$**.
4. Absolute error is $|0.352 - 0.3438| = 0.0082$.

#### INT8 Narrow-Range Configuration
With no outliers, step size is $2/255 \approx 0.00784$. Nearest point is about $0.3490$, with error about $0.003$.

#### INT8 Outlier-Range Configuration
With one outlier, step size grows to about $0.238$. Value $0.352$ snaps to $0.238$ or $0.476$, with nearest-point error about $0.114$.

This example shows the key behavior: outliers enlarge INT8 error everywhere, while FP8 keeps small-value resolution in lower exponent buckets.

---

## FP8 Scope and Limitations

FP8 expands practical range handling, but production deployment still needs standard mixed-precision safeguards.

### FP8 Capabilities
* **Outlier tolerance:** Preserves low-magnitude structure while representing large activations.
* **Wide-range coverage:** Represents values across multiple orders of magnitude in one format.
* **Calibration robustness:** Tolerates moderate range-shift mismatch better than fixed-step INT8.

### FP8 Limitations
* **Underflow boundaries:** Very small values still collapse at the minimum exponent/subnormal limit when scaling is poor.
* **Accumulation requirements:** Dot products still need wider accumulators to avoid overflow.
* **Reduction precision:** `LayerNormalization` and `Softmax` still require high-precision internal paths.
* **Optimizer state fidelity:** Master weights and optimizer statistics still require higher precision to track tiny long-horizon updates.

---

## E4M3 and E5M2 Formats

OCP defines two FP8 layouts with the same sign bit and different exponent/mantissa balance.

+--------------------------------------------------------+
| OCP FP8 E4M3 Variant Bit Layout                        |
| [S] [E] [E] [E] [E] [M] [M] [M]                        |
| Higher precision (3 mantissa bits), moderate range     |
+--------------------------------------------------------+
| OCP FP8 E5M2 Variant Bit Layout                        |
| [S] [E] [E] [E] [E] [E] [M] [M]                        |
| Lower precision (2 mantissa bits), wider range         |
+--------------------------------------------------------+

### E4M3 Local Precision

`E4M3` uses 4 exponent bits and 3 mantissa bits.
* **Absolute Dynamic Range:** About $\pm 448$.
* **Underflow Limit:** Near-zero step about $2^{-9} \approx 0.00195$.
* **Zone Density:** $2^3 = 8$ local points per exponent zone.
* **Primary Use:** Forward weights and activations where local precision drives quality.

### E5M2 Dynamic Range

`E5M2` uses 5 exponent bits and 2 mantissa bits.
* **Absolute Dynamic Range:** About $\pm 57{,}344$.
* **Underflow Limit:** Near-zero step about $2^{-16} \approx 0.0000153$.
* **Zone Density:** $2^2 = 4$ local points per exponent zone.
* **Primary Use:** Gradients in backward pass where range dominates local precision.

### OCP and NVIDIA FP8 Variants

FP8 naming is shared, but bit-pattern interpretation differs between NVIDIA native FP8 and OCP MX FP8.

Both use `E4M3` and `E5M2` field sizes. They differ in special-value encoding, especially in `E4M3`, which shifts finite maximum value and runtime scaling behavior.

| Structural Trait | NVIDIA Native FP8 (Hopper `E4M3`) | OCP Specification (MX `E4M3`) |
| :--- | :--- | :--- |
| **Sign Bit Budget** | 1 bit | 1 bit |
| **Exponent Bit Budget** | 4 bits (bias = 7) | 4 bits (bias = 7) |
| **Mantissa Bit Budget**| 3 bits | 3 bits |
| **Representation of $\pm\infty$**| Not represented in this profile | Not represented; saturation at finite maximum |
| **Binary Representation of `NaN`**| `0bX1111111` only | Any pattern with exponent `0b1111` and mantissa $\neq 0b000$ |
| **Maximum Representable Value ($V_{\max}$)**| **448.0** (for example `0b01111110`) | **240.0** (for example `0b01110111`) |

#### Maximum Finite-Value Encoding

NVIDIA reclaims finite code space by narrowing special-pattern usage in native `E4M3`. That design raises finite ceiling to about $448.0$.

OCP reserves exponent pattern `0b1111` for `NaN` classes, so the highest finite exponent is lower and the finite ceiling is about $240.0$.

#### Hardware and Compiler Implications

Compilers and runtimes must align to the hardware FP8 definition. A mismatch between assumed $V_{\max}$ and native kernel encoding shifts effective scale and increases quantization error.

### E5M2 Gradient Range

Backward gradients can span extreme ranges in one layer. Example:

\[ G = [[0.0000003, 0.00001, 0.0015, 0.025, 0.8, 12, 450, 6000]] \]

The ratio between minimum nonzero and maximum value is about $2 \times 10^{10}:1$.

INT8 would need a very large step to include 6000, which zeros most smaller entries. `E4M3` saturates at its finite ceiling. `E5M2` accommodates 6000 within native range, and loss scaling (for example $\times 10^4$ before backprop) keeps small gradients in active exponent zones.

| Architectural Parameter | Standard `INT8` | OCP `FP8` E4M3 Variant | OCP `FP8` E5M2 Variant |
| :--- | :--- | :--- | :--- |
| **Grid Alignment** | Linear / Uniform | Exponential Buckets | Exponential Buckets |
| **Dynamic Range Bounds** | $\pm 127$ | $\pm 448$ | $\pm 57{,}344$ |
| **Zero-Proximity Behavior** | Uniform static step | Adaptive fine-grain step | Adaptive subnormal step |
| **Saturation Boundary** | Fixed linear ceiling | Exponent-limited finite ceiling | Extended finite ceiling |
| **Valid Finite Numeric Codes**| 256 | $\approx 240$ (special patterns reserved) | $\approx 240$ (special patterns reserved) |

---

## FP8 Hardware Execution Requirements

INT8 and FP8 arithmetic pipelines interpret bits differently. INT8 units cannot execute FP8 tensors correctly without dedicated FP8 support.

Efficient FP8 therefore requires native hardware data paths and kernel support in matrix engines. This keeps INT8 dominant on edge and legacy hardware that lacks FP8 units.

On supported accelerators (for example NVIDIA H100+, AMD MI300X+, and Intel Gaudi generations), kernels run FP8 multiply with higher-precision accumulation:

\[ \text{FP8 Matrix A} \times \text{FP8 Matrix B} \longrightarrow \text{FP16 / FP32 Accumulation Register} \]

Inputs stay 8-bit for memory efficiency, accumulation stays wide for numeric stability, and outputs recast to FP8 for downstream layers.

---

## Mixed-Format FP8 Training

Using `E4M3` and `E5M2` together can cut memory bandwidth and storage by about $50\%$ versus `FP16` or `BF16` training while preserving convergence with mixed-precision controls.

+--------------------------------------------------------------+
| FORWARD PASS                                                 |
| Activations and weights cast to FP8 E4M3 (higher precision) |
+----------------------------+---------------------------------+
                             |
                             v
+--------------------------------------------------------------+
| BACKWARD PASS                                                |
| Gradients computed and stored in FP8 E5M2 (wider range)     |
+----------------------------+---------------------------------+
                             |
                             v
+--------------------------------------------------------------+
| OPTIMIZER UPDATE                                             |
| Master weights and Adam states retained in FP32             |
+--------------------------------------------------------------+

Format assignment follows computation needs:
1. **The Forward Pass:** Cast activations and weights to **`E4M3`** for better local precision.
2. **The Backward Pass:** Cast gradients to **`E5M2`** for wider dynamic range.
3. **The Optimizer Update:** Keep master weights and optimizer states in **`FP32`** to preserve tiny cumulative updates.

Training stacks such as NVIDIA Transformer Engine combine this with dynamic loss scaling: scale up before backward pass, then descale before optimizer update.

---

## Precision-Format Evolution

Hardware and software trends show a split in deployment strategy:

* **2018-2020:** INT8 tensor core acceleration became common for inference.
* **2020-2023:** INT4 weight-only methods expanded for large-model memory reduction.
* **2023-Present:** Native FP8 hardware scaled in datacenters, with INT formats still central for edge constraints.

Core quantization principles remain unchanged: scaling, clipping boundaries, calibration, and error control. FP8 changes grid geometry, which improves fit for heavy-tailed deep-model tensors.

---

## Quantization Design Space

Production quantization is a multi-axis design choice rather than one global default.

| Architectural Dimension | Available Formats / Strategies | Primary Engineering Trade-Off |
| :--- | :--- | :--- |
| **Format Specification** | `INT8`, `INT4`, `FP8` (`E4M3`/`E5M2`), Mixed-Precision | Precision versus dynamic range versus hardware support |
| **Quantization Granularity** | Per-Tensor, Per-Channel, Per-Group (Block), Per-Token | Accuracy versus metadata overhead versus kernel complexity |
| **Optimization Strategy** | PTQ, QAT, Dynamic Scaling, Weight-Only (GPTQ / AWQ / SmoothQuant) | Upfront compute/data cost versus recovered accuracy |

Typical mapping follows workload and platform: edge systems use INT pipelines, weight-only LLM serving often uses grouped INT4, and cloud training or high-throughput serving uses native FP8 mixed formats.

### Runtime Failure Signals

During FP8 validation and monitoring, track these signals:
* **Outlier pressure:** Rapid perplexity or validation drop on long-context prompts can indicate high-end `E4M3` saturation.
* **Attention-specific regression:** Stable MLP quality with weak attention quality can indicate precision stress in reduction-heavy paths.
* **Training stalls:** Flat or diverging loss can indicate gradient underflow from insufficient loss scaling.

---

## Summary

* **Adaptive Grid Optimization:** `FP8` uses non-uniform spacing that allocates finer resolution to small magnitudes and coarser resolution to large magnitudes.
* **Bit Budget Allocation:** Within 8 bits, `E4M3` favors local precision and `E5M2` favors wider dynamic range.
* **The Standardization Gap:** NVIDIA native and OCP FP8 differ in special-value encoding and finite maximum value, so compiler/runtime alignment is mandatory.
* **Datacenter Scale Requirements:** Efficient FP8 execution requires native hardware support and mixed-precision accumulation paths.
