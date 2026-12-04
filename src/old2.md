# Quantization Fundamentals: Grids, Mapping, and Representational Limits

Neural networks operate on numerical values called _weights_ and _activations_. Weights are learned parameters that determine how inputs are transformed, while activations are intermediate values produced as data passes through the network. During floating-point inference, these values can span a wide range of magnitudes and include fractional values.

To reduce memory footprint and boost computational efficiency, these values can be represented using integer codes through quantization. Because subsequent operations or surrounding softwares calculations require floating-point precision these integer codes are converted may be converted to approximate floating-point values, known as reconstructed values.

To reduce memory footprint and improve computational efficiency, these values can be represented using integer codes through quantization. Because a limited set of integer codes cannot represent every possible floating-point value exactly, quantization introduces approximation error. Each integer code represents an approximate real-valued value, called a reconstructed value. These values help us understand how closely quantization preserves the original values, even when inference proceeds entirely using integer arithmetic.

### Uniform and Non-Uniform Quantization

Quantization methods differ in how they distribute the available reconstructed values across a real-valued interval.

- **Uniform quantization:** Adjacent reconstructed values are equally spaced by a constant step size.
- **Non-uniform quantization:** Spacing varies across the interval. _Logarithmic quantization_ and _clustered quantization_ place more reconstructed values in selected regions.

Uniform quantization is widely used in neural network inference because its regular spacing supports efficient arithmetic and hardware implementation. The following sections explain how uniform quantization works before moving on to affine quantization.

## Uniform Quantization Fundamentals

### Integer Codes and Available Values

An integer format determines the integer values that can be represented. A $b$-bit format provides $L=2^b$ possible values. For example, an 8-bit format provides $2^8=256$ possible values, while a 4-bit format provides $2^4=16$.

Common integer formats include unsigned and signed integers.

**Unsigned integers:** An 8-bit `uint8` value ranges from 0 to 255:



$$
q\in[0,255].
$$

**Signed integers:** A two's-complement 8-bit `int8` value ranges from -128 to 127:

$$
q\in[-128,127].
$$

These are two common integer formats used in quantization. The ranges above describe the standard 8-bit types; a quantization scheme does not necessarily use every available integer value.

### Quantization Grid and Reconstructed Values

Quantization assigns an integer code to a real-valued input. Each code corresponds to a particular reconstructed real-valued value. The set of these values is called a **quantization grid**.

The process of converting an integer code back to its corresponding reconstructed value is called **dequantization**. We denote a reconstructed value by $\hat{r}$.

Consider a uniform grid with five reconstructed values:

| Integer code ($q$) | Reconstructed value ($\hat{r}$) |
| --- | --- |
| 0 | $-1.0$ |
| 1 | $-0.5$ |
| 2 | $0.0$ |
| 3 | $+0.5$ |
| 4 | $+1.0$ |

Suppose the input values are $0.42$ and $0.61$. Both are closest to $0.5$, so both are assigned integer code 3:

$$
0.42\longrightarrow q=3\longrightarrow\hat{r}=0.5
$$

$$
0.61\longrightarrow q=3\longrightarrow\hat{r}=0.5
$$

The original values are not preserved exactly. Both inputs produce the same integer code and reconstruct to $0.5$. Their original difference cannot be recovered from the code alone.

In practice, reconstructed values can be calculated when needed rather than stored explicitly as floating-point numbers.

### Quantization Step Size

In a uniform quantization grid, adjacent reconstructed values are separated by a constant distance called the **quantization step size**, denoted by $\Delta$.

For an endpoint-aligned uniform grid, the lowest and highest reconstructed values are $r_{\min}$ and $r_{\max}$, respectively. The total interval width is

$$
R=r_{\max}-r_{\min}.
$$

A grid with $L$ reconstructed values has $L-1$ intervals between adjacent values. Dividing the total interval width by the number of intervals gives the quantization step size:

$$
\boxed{
\Delta=\frac{r_{\max}-r_{\min}}{L-1}
}
$$

Since a $b$-bit format provides $L=2^b$ possible integer codes, the step size can also be expressed as

$$
\boxed{
\Delta=\frac{r_{\max}-r_{\min}}{2^b-1}
}
$$

Consider an 8-bit grid covering the interval $[-1,1]$. It has 256 reconstructed values and 255 intervals, so

$$
\Delta=\frac{1-(-1)}{255}
=\frac{2}{255}
\approx0.00784314.
$$

For a 4-bit grid over the same interval, there are $2^4=16$ reconstructed values and 15 intervals:

$$
\Delta=\frac{2}{15}\approx0.133333.
$$

At a fixed bit width, a wider interval produces a larger step size, while a narrower interval produces a smaller one. Wider intervals provide coarser resolution; narrower intervals provide finer resolution.

### Mapping Real Values to Integer Codes

Let $q_{\min}$ and $q_{\max}$ denote the minimum and maximum permitted integer codes. For an unsigned $b$-bit format,

$$
q_{\min}=0,\qquad q_{\max}=2^b-1.
$$

For an input $r$ within the selected interval, quantization measures its distance from the lower endpoint, divides by the step size, rounds to the nearest integer, and adds $q_{\min}$:

$$
\boxed{
q=q_{\min}
+\operatorname{round}
\left(
\frac{r-r_{\min}}{\Delta}
\right)
}
$$

Here, $\operatorname{round}$ denotes round-to-nearest. The result for an input exactly halfway between two reconstructed values depends on the rounding rule used to resolve ties.

If an input falls outside $[r_{\min},r_{\max}]$, it is clipped to the nearest endpoint. Values below $r_{\min}$ map to $q_{\min}$, while values above $r_{\max}$ map to $q_{\max}$.

Dequantization recovers the reconstructed value associated with the integer code:

$$
\boxed{
\hat{r}=r_{\min}+(q-q_{\min})\Delta
}
$$

### Quantization Error Bound

For an input within the selected interval, round-to-nearest quantization produces a reconstructed value no more than half a step away from the original input:

$$
\boxed{
|r-\hat{r}|\leq\frac{\Delta}{2}
}
$$

This bound applies only to in-range inputs. It does not limit the error caused by clipping an out-of-range input.

### Worked Example: Two Values, One Code

Consider an 8-bit endpoint-aligned grid covering $[-1,1]$.

$$
\Delta=\frac{2}{255}\approx0.00784314.
$$

Suppose two activation values are

$$
r_1=0.3021,\qquad r_2=0.3058.
$$

For the first value,

$$
\begin{aligned}
q_1
&=\operatorname{round}
\left(\frac{0.3021-(-1)}{2/255}\right)\\
&=\operatorname{round}(166.01775)\\
&=166.
\end{aligned}
$$

Its reconstructed value is

$$
\begin{aligned}
\hat{r}_1
&=-1+166\frac{2}{255}\\
&\approx0.301961.
\end{aligned}
$$

The absolute error is approximately

$$
|0.3021-0.301961|\approx0.000139.
$$

For the second value,

$$
\begin{aligned}
q_2
&=\operatorname{round}
\left(\frac{0.3058-(-1)}{2/255}\right)\\
&=\operatorname{round}(166.4895)\\
&=166.
\end{aligned}
$$

It reconstructs to the same value:

$$
\hat{r}_2=-1+166\frac{2}{255}
\approx0.301961.
$$

Both inputs map to code 166 and reconstruct to approximately $0.301961$. This illustrates how different inputs can produce the same quantized result.

### Why Endpoint Alignment Does Not Guarantee Exact Zero

Consider a 4-bit endpoint-aligned uniform grid covering $[-1,1]$. It contains $2^4=16$ reconstructed values and 15 intervals, so the step size is

$$
\Delta=\frac{2}{15}\approx0.133333.
$$

Because the grid has an even number of equally spaced values and symmetric endpoints, zero falls halfway between the two central values rather than on a grid value.

The reconstructed values are

$$
\begin{aligned}
&-1.0000,\;-0.8667,\;-0.7333,\;-0.6000,\\
&-0.4667,\;-0.3333,\;-0.2000,\;-0.0667,\\
&0.0667,\;0.2000,\;0.3333,\;0.4667,\\
&0.6000,\;0.7333,\;0.8667,\;1.0000.
\end{aligned}
$$

The two central values are approximately $-0.0667$ and $0.0667$. Since zero lies halfway between them, it cannot be represented exactly on this grid.

Representing zero exactly matters in neural networks, including for operations such as zero-padding. Affine quantization addresses this by using a **zero-point**, denoted by $z$, which is the integer code assigned to real zero. The mapping is chosen so that dequantizing code $z$ gives exactly zero, provided $z$ is within the permitted integer range.

This limitation applies to the endpoint-aligned grid described here, not to every possible 4-bit quantization scheme.

## The Two Main Sources of Quantization Error

Quantization introduces two main types of error: **rounding error**, when an in-range value is approximated by a reconstructed value, and **clipping error**, when an out-of-range value is clamped to an endpoint.

### Rounding Error

Rounding error occurs when an in-range input falls between two reconstructed values. Under round-to-nearest quantization, its absolute magnitude is at most half the step size:

$$
|r-\hat{r}|\leq\frac{\Delta}{2}.
$$

### Clipping Error

Clipping occurs when an input lies outside the representable interval $[r_{\min},r_{\max}]$. Inputs above $r_{\max}$ are clamped to the upper endpoint, while inputs below $r_{\min}$ are clamped to the lower endpoint.

For a grid covering $[-1,1]$, an input of $r=1.5$ is clipped to $1.0$. The absolute clipping error is therefore

$$
|1.5-1.0|=0.5.
$$

Unlike rounding error, clipping error can exceed half a step size. It increases with the distance between the input and the nearest endpoint.

### The Range–Precision Trade-Off

Range selection affects both types of error:

- A wider interval generally reduces clipping risk but increases the step size at a fixed bit width.
- A narrower interval reduces the step size but increases the risk of clipping out-of-range values.

For an endpoint-aligned grid,

$$
\Delta=\frac{r_{\max}-r_{\min}}{2^b-1}.
$$

### Comparing Range Choices

Consider three 8-bit grids.

**Tight interval:** $[-1,1]$

$$
\Delta=\frac{2}{255}\approx0.007843.
$$

This grid provides relatively fine resolution within $[-1,1]$ but clips values outside this interval.

**Wide interval:** $[-10,10]$

$$
\Delta=\frac{20}{255}\approx0.078431.
$$

The wider interval accommodates larger magnitudes but uses a step size ten times larger than the grid over $[-1,1]$.

**Narrow interval:** $[-0.5,0.5]$

$$
\Delta=\frac{1}{255}\approx0.003922.
$$

The narrower interval provides finer resolution but clips values outside $[-0.5,0.5]$.

### The Impact of Low-Bit Quantization

With only 16 available integer codes, a 4-bit grid has less capacity to represent a wide interval at fine resolution. Across $[-1,1]$, its step size is

$$
\Delta=\frac{2}{15}\approx0.133333.
$$

Adjacent reconstructed values differ by approximately $0.1333$, compared with approximately $0.007843$ for the 8-bit grid over the same interval. Range selection is therefore especially important at low bit widths.

### Aligning the Range with Activation Distributions

Calibration uses representative model data to select quantization intervals. Common approaches use observed minimum and maximum values, histograms, percentiles, or an objective that minimizes a chosen error measure.

**Overly wide interval.** If most activations cluster near zero but a few outliers have large magnitudes, including every outlier can increase the step size unnecessarily. This reduces resolution in the regions containing most values.

**Overly narrow interval.** An interval that excludes important outliers clips those values. The resulting errors can propagate through subsequent layers and affect model accuracy.

The best calibration interval depends on the activation distribution, the error measure being optimized, the model's sensitivity to quantization, and deployment constraints. Minimizing numerical reconstruction error does not necessarily maximize model accuracy.

### From Step Size to Scale

The step size $\Delta$ describes the spacing between adjacent reconstructed values in the endpoint-aligned grid discussed above. In affine quantization, the corresponding spacing is represented by the **scale**, denoted by $S$, while the **zero-point**, denoted by $z$, specifies the integer code assigned to real zero.

Together, scale and zero-point determine how real-valued inputs are converted to integer codes and how those codes are converted back to reconstructed values.

### Key Terms

| Term | Definition |
| --- | --- |
| Quantization | Converting a real-valued input to an integer code that approximates it. |
| Dequantization | Recovering the reconstructed real-valued value associated with an integer code. |
| Reconstructed value | The real-valued approximation associated with a quantized code. |
| Quantization grid | The set of reconstructed values associated with the available integer codes. |
| Uniform quantization | Quantization in which adjacent reconstructed values are equally spaced. |
| Non-uniform quantization | Quantization in which adjacent reconstructed values have unequal spacing. |
| Bit width | Number of bits used to represent a value; determines the number of available bit patterns. |
| Signed integer | An integer format that supports negative and nonnegative values. |
| Unsigned integer | An integer format that supports only nonnegative values. |
| Step size ($\Delta$) | Distance between adjacent reconstructed values in a uniform quantization grid. |
| Rounding error | Difference between an in-range input and its reconstructed value. |
| Clipping error | Error caused by limiting an out-of-range input to the selected interval. |
| Calibration | Selecting quantization intervals or parameters using representative model data. |

## Summary

Quantization converts real-valued weights and activations to integer codes that approximate the original values. Bit width determines how many integer codes are available, while the selected interval and spacing determine the reconstructed values associated with those codes.

For an endpoint-aligned uniform grid, the step size is

$$
\Delta=\frac{r_{\max}-r_{\min}}{2^b-1}.
$$

At a fixed bit width, wider intervals produce coarser resolution, while narrower intervals increase the risk of clipping. Calibration uses representative model data to balance these effects.

For in-range inputs, round-to-nearest quantization limits the rounding error to half a step. Clipping error can be larger and increases with the distance beyond the selected interval. An endpoint-aligned grid also does not necessarily represent zero exactly.

Affine quantization uses scale and zero-point parameters to define a uniform grid in which real zero corresponds to an integer code. Chapter 3 examines this mapping and the differences between symmetric and asymmetric quantization.