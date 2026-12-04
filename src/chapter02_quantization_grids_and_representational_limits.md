# Quantization Fundamentals: From Integer Storage to Affine Representation

During deep learning inference, a model uses _weights_, which are learned parameters, and _activations_, which are intermediate values produced as input passes through the network. These values are commonly represented using 32-bit floating-point numbers (FP32). Although FP32 provides a wide dynamic range and good numerical precision, each value requires four bytes of storage. For models containing billions of parameters, this creates substantial memory-capacity and bandwidth requirements and can increase inference energy consumption.

**Quantization** maps floating-point values to a finite set of lower-precision representations, such as 8-bit (`int8`) or 4-bit integers (`int4`). Each integer code represents an approximate real value. By reducing the number of bits used to store model parameters and, where supported, activations, quantization reduces memory requirements and data movement. These savings are important for on-device and specialized hardware accelerator inference and memory-bandwidth-limited workloads.

### Memory Footprint and Bandwidth

A model with 7 billion parameters stored in $\text{FP32}$ (4 bytes per parameter) requires:

$$7 \times 10^9 \times 4 \text{ bytes} = 28 \text{GB}$$

Quantizing the weights to `INT8` (1 byte per parameter), reduces the storage requirement by the factor of four:

$$7 \times 10^9 \times 1 \text{ byte} = 7 \text{GB}$$

The INT8 representation requires 7 GB of idealized weight storage, one-quarter of the FP32 requirement—a 75% reduction. These figures use decimal gigabytes and exclude quantization metadata, padding, activations, intermediate buffers, and other runtime allocations.

### Compute Efficiency

Low-precision arithmetic can improve throughput and energy efficiency when the target hardware provides optimized integer operations. For example, processors and accelerators may execute INT8 multiply-accumulate operations at higher throughput than FP32 operations. However, the gains depend on the architecture, supported instructions, kernel implementation, and workload. Integer arithmetic is not universally more efficient in every implementation, and theoretical peak throughput does not necessarily translate into equivalent end-to-end inference speedups.

## 2. Integer Formats and Discrete Representation

A $b$-bit integer format represents $L = 2^b$ distinct codes. The numerical range of these codes depends on the representation. Unsigned integers use all bit patterns for non-negative values, whereas signed two's-complement integers represent both negative and non-negative values.

### 8-bit Format ($b = 8, L = 256$)

* **`uint8` (Unsigned):** Ranges from $0$ to $255$.
* **`int8` (Signed):** Ranges from $-128$ to $127$.

### 4-bit Format ($b = 4, L = 16$)

* **`uint4` (Unsigned):** Ranges from $0$ to $15$.
* **`int4` (Signed):** Ranges from $-8$ to $7$.

```text
8-bit Integer Ranges (256 distinct codes)
[0] ----------------------------------------------------------> [255]   (uint8)
[-128] -------------------------------------------------------> [127]   (int8)

4-bit Integer Ranges (16 distinct codes)
[0] -----------> [15]                                                   (uint4)
[-8] ----------> [7]                                                    (int4)

```

## 3. Quantization Range and Resolution

Quantization maps continuous real-valued numbers to a finite set of integer codes. Although the selected integer format determines the number of available codes, it does not determine which real-valued interval those codes will represent.

**The real-valued interval must first be selected or estimated before the quantization parameters can be calculated.** This interval is typically determined from the distribution of the values being quantized, using calibration statistics, known value bounds, or other range-selection strategies.

Let the selected real-valued interval be

$$
[r_{\min},r_{\max}]
$$

and let the target integer format provide the allowed integer codes

$$
q\in[q_{\min},q_{\max}].
$$

For example, an 8-bit unsigned integer format provides 256 codes, from 0 to 255. However, those codes could represent the real-valued interval $[-1,1]$, $[-10,10]$, or another selected interval. The bit width alone does not determine the real-valued range.

Once the real-valued interval has been selected, the available integer codes are distributed across it. For uniform quantization, the spacing between adjacent reconstructed values is determined by the scale:

$$
S=\frac{r_{\max}-r_{\min}}{q_{\max}-q_{\min}}.
$$

A wider interval produces a larger scale and coarser resolution, whereas a narrower interval produces a smaller scale and finer resolution. However, a range that is too narrow may exclude some input values, causing them to be clipped to the nearest representable boundary.

This creates a fundamental **range–resolution trade-off**: the selected interval must accommodate the values that matter while providing sufficient precision to represent them accurately.

Selecting an appropriate quantization range is therefore a key part of quantization. For neural network activations, the range is commonly estimated through calibration using representative inputs. Weight ranges may instead be determined directly from the trained weights, with the selection method depending on the quantization scheme.

### The Range–Precision Trade-Off

Quantization requires selecting a real-valued interval $[r_{\min}, r_{\max}]$ to represent using a fixed number of integer codes.

$$
\text{Bit Width } b \text{ is fixed } \implies \text{ Number of integer codes } L = 2^b \text{ is constant}
$$

These fixed integer codes must be distributed across the selected floating-point interval. As the interval becomes wider, the distance between adjacent representable values increases. As the interval becomes narrower, that distance decreases.

* **Wide Interval ($[-10, 10]$):**  
  A wider interval accommodates larger magnitudes within the representable range. However, the same set of integer codes must be spread across a larger span of values, increasing the spacing between adjacent representable levels.

* **Narrow Interval ($[-0.5, 0.5]$):**  
  A narrower interval concentrates the available integer codes over a smaller span of values, reducing the spacing between adjacent representable levels and providing finer numerical resolution within the selected range. However, values outside the interval cannot be represented within the quantization grid.

```
Wide Range [-10, 10]:
Codes:  |    |    |    |    |    |    |    |
        <--------------------------------->  (Coarse resolution, low clipping risk)

Narrow Range [-0.5, 0.5]:
Codes:  ||||||||
        <------->                            (Fine resolution, high clipping risk)

```

The choice of quantization range therefore determines how densely the available integer codes are distributed across the real-valued interval. Wider ranges provide broader coverage of values, while narrower ranges provide finer resolution within the selected range. Selecting an appropriate range is a key aspect of quantization and is typically performed through calibration.

### Comparing Range Choices on an 8-bit Format

Let us analyze three interval choices for an 8-bit tensor ($256$ codes, $255$ steps between boundaries):
These calculations illustrate idealized uniform grids whose endpoints align exactly with the selected interval. In affine quantization, integer zero-point rounding can shift the actual reconstructed endpoints slightly.
1. **Tight Interval ($[-1, 1]$):**
$$\text{Code Spacing} = \frac{1 - (-1)}{255} = \frac{2}{255} \approx 0.007843$$

Fine resolution inside $[-1, 1]$, but clips any value outside $[-1, 1]$.

2. **Wide Interval ($[-10, 10]$):**
$$\text{Code Spacing} = \frac{10 - (-10)}{255} = \frac{20}{255} \approx 0.078431$$

Accommodates large magnitudes up to $\pm 10$, but the spacing between adjacent codes is $10\times$ coarser.

3. **Narrow Interval ($[-0.5, 0.5]$):**

$$\text{Code Spacing} = \frac{0.5 - (-0.5)}{255} = \frac{1}{255} \approx 0.003922$$

Provides extremely fine resolution, but heavily clips values beyond $\pm 0.5$.

### Impact of Low-Bit Quantization (4-bit)

At lower bit widths, range selection becomes critical. A 4-bit format provides only $2^4 = 16$ codes ($15$ steps). Across $[-1, 1]$, the spacing between adjacent codes is:

$$\text{Code Spacing} = \frac{1 - (-1)}{15} = \frac{2}{15} \approx 0.133333$$

Compared to $0.007843$ for `int8`, a 4-bit format has $17\times$ wider gaps between codes.
Under these example ranges, the INT4 step size is approximately 17 times larger than the INT8 step size. This comparison assumes an INT8 grid over [−1,1] and an INT4 grid over the same interval; actual step sizes depend on the quantization scheme and selected range.
### Calibration

**Calibration** is the procedure of running representative sample inputs through a floating-point model to collect tensor statistics (min/max values, percentiles, or histograms). Calibration selects an optimal $[r_{\min}, r_{\max}]$ range that balances rounding and clipping errors for a given layer's activation distribution.

---

## 4. Affine Quantization Formulation: Scale, Zero-Point, and the Quantization Grid

### Uniform and Non-Uniform Quantization

Quantization methods differ in how they divide a continuous number interval into discrete steps and map these steps to integer values.

- **Uniform quantization:** Adjacent quantized values are separated by a constant step size. This regular spacing enables efficient integer arithmetic and hardware execution, making it the standard choice in deep learning deployment.

Adjacent reconstructed values have a constant spacing. This regular structure supports efficient quantization and integer arithmetic and is widely used in deep learning inference.

- **Non-uniform quantization:** Spacing vary across the continuous interval, packing higher precision into regions where data density is highest. Common examples include _Logarithmic quantization_ and _clustered quantization_. While efficient for certain data distributions, it is more complex to implement on standard hardware.

Quantization levels have non-constant spacing, allowing precision to be distributed unevenly across the value range. Logarithmic and codebook-based quantization are examples of approaches that can be useful for particular distributions. Their efficiency depends on the representation, decoding method, and hardware support.


Given a target calibration interval $[r_{\min}, r_{\max}]$ and integer bounds $[q_{\min}, q_{\max}]$:

* **Scale ($S$):** A positive floating-point scalar representing the real-valued distance between two consecutive integer codes. The total real range $r_{\max} - r_{\min}$ is divided evenly across the available integer steps:  OR The scale is the real-valued distance between adjacent reconstructed levels in a uniform affine quantization grid. Given a selected calibration interval and integer bounds, it is commonly calculated as:

   $$
   S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}
   $$

* **Zero-Point ($Z$):** An integer code that corresponds exactly to real zero ($r = 0.0$).

   Setting $r = r_{\min}$ in the unrounded mapping gives
   $q_{\min} \approx \frac{r_{\min}}{S} + Z$.
   Solving for $Z$ and rounding to the nearest integer yields:

   $$
   Z = \operatorname{round}\left( q_{\min} - \frac{r_{\min}}{S} \right)
   $$

   Finally, $Z$ is clamped to ensure it remains a valid integer code inside $[q_{\min}, q_{\max}]$.

```
Real Values (r):      -2.3               0.0                      5.1
                       |                  |                        |
                       v                  v                        v
Integer Codes (q):    [0] ------------> [79] ------------------> [255]
                       |<-- 79 steps -->| |<---- 176 steps ----->|
                       |                  |                        |
                    q_min                 Z                      q_max

```

### The Core Mapping Equations

#### 1. Quantization Equation (Real to Integer)

To transform a continuous real value $r$ into an integer code $q$ within the allowed integer range $[q_{\min}, q_{\max}]$:

$$\boxed{q = \operatorname{clamp}\left( \operatorname{round}\left( \frac{r}{S} \right) + Z, q_{\min}, q_{\max} \right)}$$

Where:

* $\frac{r}{S}$ counts how many scale steps $r$ lies away from real zero.


* $+ Z$ shifts that step count so it centers on the zero-point code.


* $\operatorname{round}(\cdot)$ converts the step count to the nearest whole integer.


* $\operatorname{clamp}(x, q_{\min}, q_{\max})$ clips any out-of-range codes to $[q_{\min}, q_{\max}]$.



#### 2. Dequantization Equation (Integer to Reconstructed Real Value)

When floating-point software or debugging tools need to evaluate the approximate real value represented by an integer code $q$, we perform **dequantization** to obtain a **reconstructed value** $\hat{r}$:

$$\boxed{\hat{r} = S \cdot (q - Z)}$$

* $(q - Z)$ calculates how many integer steps the code lies above or below the zero-point.


* Multiplying by $S$ converts integer steps back into real floating-point units.



#### 3. Quantization Grid

The set of all possible reconstructed real values $\{\hat{r}_0, \hat{r}_1, \dots, \hat{r}_{L-1}\}$ generated by evaluating $\hat{r} = S(q - Z)$ across all valid integer codes $q \in [q_{\min}, q_{\max}]$ is called the **quantization grid**.

---
### Affine vs. Non-Affine Quantization

**Affine quantization** maps real values to integer codes using a scale and a zero-point. Since the scale is constant, adjacent reconstructed values are uniformly spaced. The mapping is defined by:

$$
\hat{r} = S(q-Z)
$$

This mapping enables efficient integer arithmetic, making affine quantization well suited to general-purpose deep learning inference.

**Non-affine quantization** uses a mapping that cannot be represented by a single scale and zero-point. The spacing between quantization levels can vary across the real-valued range, allowing precision to be distributed according to the characteristics of the data. Common examples include logarithmic and other non-uniform quantization schemes. These methods can provide better representations for particular data distributions or large dynamic ranges, but may require more specialized mappings and arithmetic than uniform affine quantization.

Beyond the choice of mapping, quantization schemes also differ in how their quantization levels are arranged relative to zero. This leads to two alignment strategies: symmetric and asymmetric quantization:


### Symmetric vs. Asymmetric Quantization


#### 1. Asymmetric Quantization

Allows the zero-point $Z$ to be any valid integer code. The real-valued grid does not need to be centered on zero.
* **Key Advantage:** Maximizes resolution for offset distributions. For example, activations after a ReLU layer are strictly non-negative ($[0, r_{\max}]$). Setting $Z = 0$ on unsigned `uint8` allocates all 256 codes across the positive region without wasting codes on negative values.

```text

Asymmetric Grid (`uint8`, Offset Zero-Point):

Real Line:     -1.2                   0.0            1.0
                |                      |              |
Codes (uint8): [0] -----------------> [139] --------> [255]

Asymmetric Grid (`int8`, Offset Zero-Point):

Real Line:     -3.0                   0.0            2.0
                |                      |              |
Codes (int8):  [-128] --------------> [26] ---------> [127]

```

#### 2. Symmetric Quantization

Forces the real-valued grid to be symmetric around zero, fixing the zero-point to zero ($Z = 0$). It typically uses signed `int8` storage.


The scale is computed from the maximum absolute magnitude $\alpha = \max(\vert r_{\min}\vert, \vert r_{\max}\vert)$:

$$\boxed{S = \frac{\alpha}{127}, \qquad Z = 0}$$

* **Key Advantage:** Setting $Z = 0$ eliminates zero-point correction arithmetic in matrix multiplication kernels, making it the preferred choice for neural network weights.

```text
Symmetric Grid (`int8`, Zero-Centered):

Real Line:     -5.1                   0.0            5.1
                |                      |              |
Codes (int8):  [-127] --------------> [0] ----------> [127]

Symmetric Grid (`uint8`, Zero-Centered Representation):

Real Line:     -5.1                   0.0            5.1
                |                      |              |
Codes (uint8): [1] -----------------> [128] --------> [255]

(Note: In standard symmetric `int8` conventions, integer codes are restricted to $[-127, 127]$, leaving code $-128$ unused to preserve perfect symmetry around zero.)

```

#### Comparison Table

| Property | Asymmetric Quantization | Symmetric Quantization |
| --- | --- | --- |
| **Zero-Point ($Z$)** | Nonzero integer code ($Z \neq 0$)

 | Fixed to zero ($Z = 0$)

 |
| **Grid Alignment** | Offset relative to zero

 | Centered on zero

 |
| **Range Selection** | Fits asymmetric ranges closely

 | Determined by $\max(\lvert r_{\min}\rvert, \lvert r_{\max}\rvert)$<br> |
| **Integer Storage** | Usually Unsigned (`uint8`)

 | Usually Signed (`int8`)

 |
| **Primary Use Case** | Activations (e.g., post-ReLU)

 | Weights

 |
| **Arithmetic Overhead** | Requires zero-point correction terms

 | Zero-point terms vanish ($Z=0$)

 |


 

### Step-by-Step Worked Examples

#### Example 1: Parameter Calculation & Endpoint Shift

Suppose calibration selects $r_{\min} = -2.3$ and $r_{\max} = 5.1$ for an unsigned 8-bit format (`uint8`, $q_{\min} = 0, q_{\max} = 255$).

1. **Calculate Scale ($S$):**

$$S = \frac{5.1 - (-2.3)}{255 - 0} = \frac{7.4}{255} \approx 0.0290196$$



2. **Calculate Zero-Point ($Z$):**

$$Z = \operatorname{round}\left( 0 - \frac{-2.3}{0.0290196} \right) = \operatorname{round}(79.256) = 79$$



3. **Verify Reconstructed Grid Endpoints ($\hat{r}_{\min}$ and $\hat{r}_{\max}$):**
Because $Z$ was rounded from $79.256$ to $79$, the actual reconstructed boundaries differ slightly from the requested calibration range $[-2.3, 5.1]$:


* For $q = 0$:

$$\hat{r}_{\min} = 0.0290196 \times (0 - 79) \approx -2.29255$$



* For $q = 255$:

$$\hat{r}_{\max} = 0.0290196 \times (255 - 79) \approx 5.10902$$






The effective reconstructed grid covers $[-2.29255, 5.10902]$.

---

#### Example 2: Quantizing In-Range Values, Checking Error Bounds, and Handling Outliers

Consider an asymmetric 8-bit unsigned grid over $[-1.2, 1.0]$ (`uint8`, $q \in [0, 255]$):

$$S = \frac{1.0 - (-1.2)}{255} = \frac{2.2}{255} \approx 0.008627451$$

$$Z = \operatorname{round}\left( 0 - \frac{-1.2}{2.2/255} \right) = \operatorname{round}(139.09) = 139$$

Our mapping functions are:


$$q = \operatorname{clamp}\left( \operatorname{round}\left( \frac{r}{S} \right) + 139, \, 0, \, 255 \right)$$

$$\hat{r} = S \times (q - 139)$$

Let us process three distinct test cases:

##### Case A: Normal In-Range Value ($r = 0.37$)

1. **Quantize:**

$$\frac{r}{S} = \frac{0.37}{0.008627451} \approx 42.886$$



$$q_{\text{raw}} = \operatorname{round}(42.886) + 139 = 43 + 139 = 182$$




Clamping to $[0, 255]$ keeps $q = 182$.


2. **Dequantize:**

$$\hat{r} = 0.008627451 \times (182 - 139) = 0.008627451 \times 43 \approx 0.370980$$



3. **Calculate Error:**

$$\text{Error} = \vert{}r - \hat{r}\vert{} = \vert{}0.37 - 0.370980\vert{} = 0.000980$$




##### Case B: Checking the Theoretical In-Range Rounding Bound

For any in-range value under round-to-nearest quantization, the maximum possible rounding error is half the scale step ($S/2$):

$$\text{Error Bound} = \frac{S}{2} = \frac{0.008627451}{2} \approx 0.004314$$

Our observed error of $0.000980$ in Case A is well within the $0.004314$ bound.

##### Case C: Out-of-Range Outlier ($r = 1.50$)

1. **Quantize:**

$$\frac{r}{S} = \frac{1.50}{0.008627451} \approx 173.862$$



$$q_{\text{raw}} = \operatorname{round}(173.862) + 139 = 174 + 139 = 313$$




Clamping to maximum code $255$:

$$q = \min(255, 313) = 255$$



2. **Dequantize:**

$$\hat{r} = 0.008627451 \times (255 - 139) = 0.008627451 \times 116 \approx 1.000784$$



3. **Calculate Error:**

$$\text{Error} = \vert{}1.50 - 1.000784\vert{} = 0.499216$$




Because $r = 1.50$ was clipped, its error ($0.499216$) is over $115\times$ larger than the maximum in-range rounding bound ($0.004314$).

---

#### Example 3: Two Inputs Mapping to One Code

Consider an endpoint-aligned 8-bit grid over $[-1, 1]$ where $S = \frac{2}{255} \approx 0.00784314$ and $Z = 128$.

Suppose we quantize $r_1 = 0.3021$ and $r_2 = 0.3058$:

* **For $r_1 = 0.3021$:**

$$q_1 = \operatorname{round}\left( \frac{0.3021}{2/255} \right) + 128 = \operatorname{round}(38.51775) + 128 = 39 + 128 = 167$$



$$\hat{r}_1 = \frac{2}{255} \times (167 - 128) \approx 0.305882$$



* **For $r_2 = 0.3058$:**

$$q_2 = \operatorname{round}\left( \frac{0.3058}{2/255} \right) + 128 = \operatorname{round}(38.9895) + 128 = 39 + 128 = 167$$



$$\hat{r}_2 = \frac{2}{255} \times (167 - 128) \approx 0.305882$$




Both distinct floating-point inputs map to code $q = 167$ and reconstruct to $0.305882$. Once quantized, the original difference between $r_1$ and $r_2$ is permanently unrecoverable from the stored code alone.

---



#### Numerical Reconstruction Comparison

Let us compare how Asymmetric ($S_a = \frac{7.4}{255}, Z_a = 79$) and Symmetric ($S_s = \frac{5.1}{127}, Z_s = 0$) grids represent three floating-point values from the interval $[-2.3, 5.1]$:

| Real Value ($r$) | Asymmetric Code ($q_a$) | Asymmetric $\hat{r}$ | Symmetric Code ($q_s$) | Symmetric $\hat{r}$ |
| --- | --- | --- | --- | --- |
| **0.50** | 96 | 0.4933 | 12 | 0.4819 |
| **1.50** | 131 | 1.5090 | 37 | 1.4860 |
| **3.00** | 182 | 2.9890 | 75 | 3.0118 |

For this offset range, asymmetric quantization achieves tighter reconstruction accuracy because its grid does not waste codes covering the unused negative interval $[-5.1, -2.3]$.

---

### Exact Zero as a Quantization Invariant

Real zero ($0.0$) plays a critical structural role in neural networks:

* **Zero-Padding:** Padded tensor borders must not introduce artificial non-zero signals into convolutions or attention maps.
* **ReLU / Activation Functions:** Values at or below zero are hard-capped to zero.

Affine quantization guarantees that real zero maps **exactly** to the zero-point code without rounding bias:

$$r = 0.0 \implies q = \operatorname{round}\left( \frac{0.0}{S} \right) + Z = Z$$

Dequantizing code $Z$ returns real zero exactly:

$$\hat{r} = S \times (Z - Z) = 0.0$$

This property is known as the **Exact-Zero Invariant**:

$$\boxed{r = 0.0 \implies q = Z \implies \hat{r} = 0.0}$$

---

## 5. Why Zero-Point Matters for Integer Matrix Multiplication

In an integer-quantized layer, matrix multiplication replaces floating-point dot products with integer accumulation. Because affine quantization introduces zero-point offsets $Z$, we must examine how those offsets behave during a dot product.

### Deriving the Dot-Product Correction Terms

Consider the dot product of two floating-point vectors $w$ (weights) and $x$ (activations) of length $N$:

$$\text{Dot Product} = \sum_{i=1}^{N} w_i x_i$$

Substituting the dequantization formulas $\hat{w}_i = S_w (q_{w_i} - Z_w)$ and $\hat{x}_i = S_x (q_{x_i} - Z_x)$:

$$\sum_{i=1}^{N} \hat{w}_i \hat{x}_i = \sum_{i=1}^{N} \left[ S_w (q_{w_i} - Z_w) \right] \cdot \left[ S_x (q_{x_i} - Z_x) \right]$$

Factoring out the scales $S_w S_x$:

$$\sum_{i=1}^{N} \hat{w}_i \hat{x}_i = S_w S_x \sum_{i=1}^{N} (q_{w_i} - Z_w)(q_{x_i} - Z_x)$$

Expanding the binomial product $(q_{w_i} - Z_w)(q_{x_i} - Z_x) = q_{w_i} q_{x_i} - Z_x q_{w_i} - Z_w q_{x_i} + Z_w Z_x$ across the summation yields:

$$\boxed{\sum_{i=1}^{N} \hat{w}_i \hat{x}_i = S_w S_x \left[ \underbrace{\sum_{i=1}^{N} q_{w_i} q_{x_i}}_{\text{Term 1}} - \underbrace{Z_x \sum_{i=1}^{N} q_{w_i}}_{\text{Term 2}} - \underbrace{Z_w \sum_{i=1}^{N} q_{x_i}}_{\text{Term 3}} + \underbrace{N Z_w Z_x}_{\text{Term 4}} \right]}$$

### Anatomy of the Four Terms

1. **Term 1 ($\sum q_{w_i} q_{x_i}$): Integer Dot Product.** The core MAC loop executed on hardware integer ALUs.


2. **Term 2 ($- Z_x \sum q_{w_i}$): Weight-Sum Correction.** Compensates for activation zero-point $Z_x$. Because weights $q_w$ are known ahead of time, $\sum q_{w_i}$ can be **pre-computed offline during model load**, imposing zero compute overhead during runtime inference!


3. **Term 3 ($- Z_w \sum q_{x_i}$): Activation-Sum Correction.** Compensates for weight zero-point $Z_w$. Requires summing activation codes at runtime.


4. **Term 4 ($N Z_w Z_x$): Constant Offset.** A scalar offset calculated directly from vector length $N$ and zero-points.



### Why Symmetric Weights ($Z_w = 0$) Are Preferred in Hardware

If weights are quantized symmetrically ($Z_w = 0$), Terms 3 and 4 disappear entirely:

$$\boxed{\sum_{i=1}^{N} \hat{w}_i \hat{x}_i = S_w S_x \left[ \sum_{i=1}^{N} q_{w_i} q_{x_i} - Z_x \sum_{i=1}^{N} q_{w_i} \right]}$$

Because Term 2 ($- Z_x \sum q_{w_i}$) uses offline pre-computed weight sums, the runtime GEMM kernel executes pure integer dot products without any dynamic activation reduction overhead. This is why modern inference engines (TensorRT, ONNX Runtime, vLLM) almost universally enforce **symmetric weights ($Z_w=0$)** combined with **asymmetric activations ($Z_x \neq 0$)**.

---

### Worked Numerical Example: Dot-Product Correction

Let $N = 3$. Given:

* Quantized weights: $q_w = [8, -6, 3]$ with $Z_w = 2$

* Quantized activations: $q_x = [4, 7, -5]$ with $Z_x = 1$


1. **Calculate Term 1 (Uncorrected Integer Dot Product):**

$$\sum q_{w_i} q_{x_i} = (8 \times 4) + ((-6) \times 7) + (3 \times (-5)) = 32 - 42 - 15 = -25$$



2. **Calculate Term 2 (Weight-Sum Correction):**

$$- Z_x \sum q_{w_i} = -1 \times (8 + (-6) + 3) = -1 \times 5 = -5$$



3. **Calculate Term 3 (Activation-Sum Correction):**

$$- Z_w \sum q_{x_i} = -2 \times (4 + 7 + (-5)) = -2 \times 6 = -12$$



4. **Calculate Term 4 (Constant Offset):**

$$N Z_w Z_x = 3 \times 2 \times 1 = 6$$



5. **Combine Terms:**

$$\text{Corrected Integer Accumulating Sum} = -25 - 5 - 12 + 6 = -36$$




If we had naively used the raw uncorrected integer dot product ($-25$), our result would be wrong by $11$ integer accumulation units!

---

## 6. Calibration Observers and Figure Specifications

### Observer Strategies

An **observer** is a calibration component attached to model layers to track tensor value distributions across sample input batches:

* **MinMax Observer:** Sets $r_{\min} = \min(X)$ and $r_{\max} = \max(X)$. Simple, but sensitive to extreme outliers.


* **Histogram / Percentile Observer:** Collects activation distribution histograms and clips the top/bottom $0.01\%$ extreme outliers to optimize overall MSE (Mean Squared Error).
* **Moving Average Observer:** Tracks running averages of min/max values across batches during Quantization-Aware Training (QAT).

---

### Figure: The Range–Precision Trade-Off

Below is the structural specification for visualizing how interval choice affects quantization grids:

```
Panel A: Tight Range [-1, 1]
Activation Distribution:    /-----------\
                         --/             \--
Grid Points:           |||||||||||||||||||||||
Step Size (S):         0.007843 (Fine resolution)
Clipping Risk:         High for outliers > 1.0

Panel B: Wide Range [-10, 10]
Activation Distribution:         |||
                              --/   \--
Grid Points:           |   |   |   |   |   |   |
Step Size (S):         0.078431 (Coarse resolution)
Clipping Risk:         None

Panel C: Narrow Range [-0.5, 0.5]
Activation Distribution:  <---|  /---\  |---> (Tails clipped)
Grid Points:                 |||||||||
Step Size (S):               0.003922 (Ultra-fine resolution)
Clipping Risk:               Severe for values outside [-0.5, 0.5]

```

*Figure Takeaway:* At a fixed bit width, wider ranges increase scale step $S$ and reduce resolution. Narrower ranges improve in-range precision but increase clipping error. Calibration selects the optimal balance point.

---

## 7. Summary Reference Table

| Term | Definition |
| --- | --- |
| **Quantization** | Mapping continuous real numbers to discrete integer codes.

 |
| **Dequantization** | Reconstructing an approximate floating-point value ($\hat{r}$) from an integer code $q$.

 |
| **Scale ($S$)** | The real-valued spacing represented by one integer step.

 |
| **Zero-Point ($Z$)** | The integer code corresponding exactly to real zero ($r=0.0$).

 |
| **Rounding Error** | Approximation error for in-range values bounded by $\le S/2$.

 |
| **Clipping Error** | Error caused by clamping out-of-range values to $[r_{\min}, r_{\max}]$.

 |
| **Quantization Grid** | The full set of representable real values $\{\hat{r}\}$ produced by dequantization.

 |
| **Symmetric Quantization** | Grid centered on zero ($Z=0$), preferred for weights.

 |
| **Asymmetric Quantization** | Grid offset from zero ($Z \neq 0$), preferred for activations.

 |
| **Exact-Zero Invariant** | Guarantees real $0.0$ maps to integer code $Z$ without rounding error.

 |

---