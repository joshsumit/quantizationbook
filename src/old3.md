### Quantization Fundamentals and Affine Quantization

Quantization enables neural networks to represent weights and activations using low-precision integer codes instead of their original floating-point values. However, integer codes alone do not specify how real-valued information is represented. A quantization scheme must define the mapping between codes and real values, establish the representable range, and account for the numerical errors introduced by the transformation.

This chapter develops the mathematical foundations of affine quantization, a widely used approach to uniform integer quantization. It introduces two essential parameters: scale, which determines the spacing between adjacent representable real values, and zero-point, which identifies the integer code corresponding to real-valued zero. Together, these parameters define the quantization and reconstruction equations.

The chapter derives these equations, works through numerical examples, and compares symmetric and asymmetric quantization. It then explains how zero-point corrections arise in integer dot products and how rounding and clipping errors affect neural-network computations. The discussion also introduces calibration methods used to select suitable quantization parameters.

By the end of the chapter, readers will understand how affine quantization works, how representation choices affect numerical accuracy and computational cost, and why different configurations are preferred for weights and activations. These foundations prepare readers for more advanced techniques, including per-channel and groupwise quantization, requantization, and low-precision inference optimization.

## Scale and Zero-Point: The Affine Quantization Formulation

Affine quantization describes a uniform grid using two parameters: scale and zero-point.

- **Scale** \\(S\\) determines the real-valued distance represented by one integer-code step.
- **Zero-point** \\(Z\\) identifies the integer code assigned to real-valued zero.

Together, these parameters specify how integer codes correspond to real values.

Let $r$ denote a real-valued input and $q$ its quantized integer code. The permitted integer range is $[q_{\min},q_{\max}]$.


### Deriving the Affine Mapping

The reconstruction equation is

$$
\boxed{\hat r=S(q-Z).}
$$

Why does this equation take this form?

The difference $q-Z$ measures how many integer steps the code lies above or below the code assigned to real zero.

- If $q=Z$, the difference is zero.
- If $q$ is one code above $Z$, the difference is $1$.
- If $q$ is one code below $Z$, the difference is $-1$.

Multiplying this difference by the scale converts the number of integer steps into real-valued units.

For example, if $S=0.1$ and $Z=100$, then code 100 reconstructs to zero, code 101 reconstructs to $0.1$, and code 99 reconstructs to $-0.1$.

To map a real value back to an integer code, we reverse the relationship:

$$
\frac{r}{S}\approx q-Z.
$$

Rearranging gives

$$
q\approx\frac{r}{S}+Z.
$$

Since the stored code must be an integer, we round the result. We must also ensure that the code stays within the permitted integer range.

The quantization equation is therefore

$$
q=\operatorname{clamp}
\left(
\operatorname{round}\left(\frac{r}{S}\right)+Z,\,
q_{\min},q_{\max}
\right).
$$

The clamp operation restricts the rounded code to the allowed interval. It implements clipping when the input falls outside the range the grid can represent.

Together, these equations define affine quantization: the first maps a real value to an integer code, and the second reconstructs the real-valued approximation represented by that code.


### Calculating Scale and Zero-Point

Suppose we want to represent real values in the interval $[-2.3,5.1]$ using unsigned 8-bit codes from 0 to 255.

The selected real-valued range has width

$$
5.1-(-2.3)=7.4.
$$

There are 255 intervals between the 256 integer codes, so the scale is

$$
\begin{aligned}
S
&=\frac{5.1-(-2.3)}{255-0}\\
&=\frac{7.4}{255}\\
&\approx0.0290196.
\end{aligned}
$$
Next, we determine the integer code that represents real zero. The affine quantization mapping is

$$
q=\operatorname{round}(r/S)+Z.
$$

Setting $r=0$ gives $q=Z$, so the zero-point is the integer code assigned to real zero. To align the lower calibration boundary with the lower integer code before rounding, we estimate

$$
Z\approx q_{\min}-\frac{r_{\min}}{S}.
$$

For this example, $q_{\min}=0$, so

$$
\begin{aligned}
Z
&=\operatorname{round}\left(
0-\frac{-2.3}{7.4/255}
\right)\\
&=\operatorname{round}(79.26)\\
&=79.
\end{aligned}
$$

The zero-point is rounded to an integer because the stored representation uses integer codes.


### Why the Reconstructed Endpoints May Differ from the Calibration Range

The calibration range in the preceding example is $[-2.3,5.1]$. However, scale is a real-valued quantity and zero-point must be an integer. Rounding the zero-point means the reconstructed endpoints do not necessarily coincide exactly with the selected boundaries.

For code 0,

$$
\begin{aligned}
\hat r_{\min}
&=S(0-79)\\
&=\frac{7.4}{255}(-79)\\
&\approx-2.29255.
\end{aligned}
$$

For code 255,

$$
\begin{aligned}
\hat r_{\max}
&=S(255-79)\\
&=\frac{7.4}{255}(176)\\
&\approx5.10902.
\end{aligned}
$$

The reconstructed grid covers approximately $[-2.29255,5.10902]$, rather than reproducing both requested calibration boundaries exactly.

This discrepancy is a consequence of aligning a uniform grid to an integer zero-point. The scale is calculated from the selected calibration boundaries, while the zero-point must be an integer. As a result, the reconstructed grid may extend slightly beyond, or fall slightly inside, the original boundaries. The actual representable interval should therefore be distinguished from the calibration interval used to calculate the parameters.

### Understanding Asymmetric Quantization

Affine quantization is called **asymmetric** when the real-valued grid is not required to be centered on zero.

Consider the interval

$$
[-1.2,1.0].
$$

The negative boundary has a magnitude of 1.2, while the positive boundary has a magnitude of 1.0. The interval is therefore not symmetric around zero.

Using unsigned 8-bit codes $[0,255]$, the scale is

$$
\begin{aligned}
S
&=\frac{1.0-(-1.2)}{255}\\
&=\frac{2.2}{255}\\
&\approx0.008627451.
\end{aligned}
$$

The zero-point is

$$
\begin{aligned}
Z
&=\operatorname{round}\left(\frac{1.2}{2.2/255}\right)\\
&=\operatorname{round}(139.09)\\
&=139.
\end{aligned}
$$

The code assigned to real zero is therefore 139.

The zero-point allows unsigned integer codes to represent both negative and positive real values. Here, code 139 represents zero, codes below 139 represent negative values, and codes above 139 represent positive values. For example, code 100 reconstructs to a negative real value, as shown below.

$$
\begin{aligned}
\hat r
&=\frac{2.2}{255}(100-139)\\
&\approx-0.33647.
\end{aligned}
$$

The code is positive, but the represented real value is negative. The interpretation comes from the zero-point and scale.

The actual reconstructed endpoints are

$$
\hat r_{\min}
=\frac{2.2}{255}(0-139)
\approx-1.19922
$$

and

$$
\hat r_{\max}
=\frac{2.2}{255}(255-139)
\approx1.00078.
$$

These values are close to the requested calibration boundaries, but do not coincide with them exactly.

### An Important Application: Nonnegative Activations

Consider an activation produced by the ReLU function,

$$
\operatorname{ReLU}(x)=\max(0,x).
$$

Its output is nonnegative. An unsigned affine grid can represent this range using codes from 0 to 255, with zero-point $Z=0$.

For a range $[0,r_{\max}]$,

$$
S=\frac{r_{\max}}{255}.
$$

The mapping becomes

$$
q=\operatorname{round}\left(\frac{r}{S}\right),
$$

with the result clamped to $[0,255]$.

With 𝑍=0, the unsigned codes map directly to nonnegative real values. This allocates the available codes across the activation's nonnegative range rather than reserving codes for negative values. Unsigned storage can also represent negative real values when the zero-point is nonzero, as demonstrated in the preceding example.

### Worked Example: Quantization and Reconstruction

Return to the range $[-2.3,5.1]$, with

$$
S=\frac{7.4}{255}\approx0.0290196,\qquad Z=79.
$$

For real zero,

$$
q=\operatorname{round}(0/S)+79=79.
$$
Unless otherwise stated, the examples use round-to-nearest with ties-to-even. Actual implementations may use a different rounding convention, so numerical results at exact half-step boundaries can vary.
Reconstruction gives

$$
\hat r=S(79-79)=0.
$$

Real zero is represented exactly.

Now consider a positive activation $r=3.7$:

$$
\begin{aligned}
q
&=\operatorname{round}\left(\frac{3.7}{7.4/255}\right)+79\\
&=\operatorname{round}(127.5)+79.
\end{aligned}
$$

Using round-to-nearest with ties to even, $127.5$ rounds to 128. Therefore,

$$
q=207.
$$

The reconstructed value is

$$
\begin{aligned}
\hat r
&=\frac{7.4}{255}(207-79)\\
&\approx3.71294.
\end{aligned}
$$

The absolute error is

$$
|3.7-3.71294|\approx0.01294.
$$

Half the scale is

$$
\frac{S}{2}\approx0.01451.
$$

The observed error is below half a step, as expected for an in-range value under round-to-nearest quantization.

This example illustrates the central role of scale and zero-point: scale determines the resolution, while zero-point determines where real zero lies on the integer grid.

## Symmetric and Asymmetric Quantization

Affine quantization supports different grid-alignment strategies. In symmetric quantization, the grid is centered on zero, commonly with a zero-point of zero. In asymmetric quantization, the grid can be offset to fit the observed value range more closely. These choices affect both numerical resolution and the cost of integer arithmetic.

### Symmetric Quantization

In **symmetric quantization**, the real-valued grid is centered on zero. A common implementation uses signed integer codes and sets the zero-point to zero.

The grid is selected to cover the maximum absolute magnitude of the values being represented. Define

$$
\alpha=\max(|r_{\min}|,|r_{\max}|).
$$

For a common symmetric int8 convention, the usable code range is

$$
[-127,127].
$$

The scale is

$$
\boxed{S=\frac{\alpha}{127},\qquad Z=0.}
$$

The code $-128$ is available in the underlying signed 8-bit representation but is not used by this particular symmetric mapping. Other implementations may adopt different conventions, so the exact integer range must always be stated.

For the observed range $[-2.3,5.1]$,

$$
\alpha=\max(2.3,5.1)=5.1.
$$

The symmetric real-valued range becomes $[-5.1,5.1]$, with scale

$$
S=\frac{5.1}{127}\approx0.0401575.
$$

The scale is larger than the asymmetric scale of approximately $0.0290196$ used earlier. This happens because the symmetric grid must cover a wider real-valued interval.

Because 𝑍=0, symmetric quantization simplifies zero-point handling in integer arithmetic, which is particularly useful for weights. However, centering the grid on zero can waste resolution when the observed distribution is strongly offset from zero. In those cases, a larger symmetric range may produce a coarser scale than an asymmetric mapping.

### Asymmetric Quantization

Asymmetric quantization allows the grid to be positioned independently of zero. Its zero-point may be nonzero, and the positive and negative extents of the real-valued range need not be equal.

For the range $[-2.3,5.1]$ using unsigned 8-bit codes, the previously calculated parameters are

$$
S_a=\frac{7.4}{255}\approx0.0290196,\qquad Z_a=79.
$$

For symmetric int8 quantization of the same observed range,

$$
S_s=\frac{5.1}{127}\approx0.0401575,\qquad Z_s=0.
$$

Neither approach is universally more accurate. The best choice depends on the value distribution, the importance of clipping and rounding errors, and the arithmetic supported by the target implementation.

### Worked Example: Rounding and Clipping on One Grid

Consider the asymmetric 8-bit unsigned grid covering $[-1.2,1.0]$, with

$$
S=\frac{2.2}{255}\approx0.008627451,\qquad Z=139.
$$

The quantization mapping is

$$
q=\operatorname{clamp}
\left(
\operatorname{round}\left(\frac{r}{S}\right)+139,0,255
\right).
$$

and reconstruction is

$$
\hat r=S(q-139).
$$

This example examines three distinct outcomes: ordinary rounding, the theoretical rounding-error bound, and clipping.

**Outcome 1: In-range rounding**

Suppose the input is

$$
r=0.37.
$$

The raw code is

$$
\begin{aligned}
q_{\text{raw}}
&=\operatorname{round}(0.37/S)+139\\
&=\operatorname{round}(42.89)+139\\
&=43+139\\
&=182.
\end{aligned}
$$

The code lies within $[0,255]$, so no clipping occurs.

The reconstructed value is

$$
\begin{aligned}
\hat r
&=(182-139)\frac{2.2}{255}\\
&\approx0.370980.
\end{aligned}
$$

The absolute error is

$$
|0.37-0.370980|\approx0.000980.
$$

This is ordinary rounding error: the input is represented by the nearest available grid level.

**Outcome 2: The maximum theoretical rounding error**

For a uniform grid with round-to-nearest quantization, the absolute rounding error is at most half a scale step for values within the effective representable interval, provided no clipping occurs. Thus,

$$
|r-\hat r|\leq \frac{S}{2}.
$$

This bound assumes ideal arithmetic and excludes errors introduced by finite-precision computation or other implementation-specific effects.
For the same grid, the half-step bound is

$$
\frac{S}{2}
=\frac{2.2/255}{2}
\approx0.004314.
$$

For an in-range value, round-to-nearest quantization produces an absolute rounding error no greater than this amount, apart from implementation-specific details such as finite-precision arithmetic.

The error in Outcome 1 is approximately $0.000980$, well below the bound.

The bound describes the largest possible in-range rounding error. It does not say that every value experiences an error close to that amount.

**Outcome 3: Out-of-range clipping**

Now consider

$$
r=1.5.
$$

This value lies above the requested upper calibration boundary of $1.0$.

The raw code is

$$
\begin{aligned}
q_{\text{raw}}
&=\operatorname{round}(1.5/S)+139\\
&=\operatorname{round}(173.86)+139\\
&=174+139\\
&=313.
\end{aligned}
$$

The code exceeds the maximum permitted value of 255, so clamping gives

$$
q=\min(255,313)=255.
$$

The reconstructed value is

$$
\begin{aligned}
\hat r
&=(255-139)\frac{2.2}{255}\\
&\approx1.000784.
\end{aligned}
$$

The absolute error is

$$
|1.5-1.000784|\approx0.499216.
$$

This error is far larger than the half-step bound of approximately $0.004314$. That is because the input is outside the selected calibration range and has been clipped.

The example demonstrates why the range-selection decision matters. A grid may provide excellent resolution for ordinary in-range values while still producing large errors for outliers.

### Comparing the Two Configurations

| Property | Asymmetric quantization | Symmetric quantization |
| --- | --- | --- |
| Zero-point | May be nonzero | Commonly zero |
| Grid alignment | Can be offset relative to zero | Centered on zero |
| Range selection | Can fit offset distributions closely | Covers a range based on maximum absolute magnitude |
| Resolution | Often finer for strongly offset distributions | May be coarser when the symmetric range is wider |
| Integer arithmetic | May require zero-point corrections | Can simplify arithmetic with zero-centered representations |
| Common application | Activations | Weights |

These are common design patterns rather than absolute restrictions. The best configuration depends on the model, the data distribution, the hardware, and the quantization implementation.

### Signedness and Grid Alignment Are Separate Choices

The relationship between signed and unsigned integers and symmetric and asymmetric quantization is easier to understand when two independent decisions are distinguished.

**Decision 1: Which integer codes are available?**

Unsigned 8-bit storage provides

$$
q\in[0,255].
$$

Signed 8-bit two's-complement storage provides

$$
q\in[-128,127].
$$

Both contain 256 distinct codes. Signedness determines the permitted integer values, not the alignment of the real-valued grid.

**Decision 2: How is the real-valued grid aligned?**

Symmetric quantization commonly uses a signed integer representation with zero-point zero and a grid centered on zero.

Asymmetric quantization permits a nonzero zero-point and can use a real-valued range whose positive and negative extents differ.

These choices are often paired in practice, but they are not mathematical requirements. An asymmetric mapping can use signed integers, and an unsigned mapping can represent a symmetric real-valued interval when its zero-point is appropriately positioned.

The common combinations have practical advantages:

- **Asymmetric grids with unsigned integers:** Useful for nonnegative activations, such as ideal ReLU outputs, because codes 0 through 255 can be distributed across the positive range without allocating half the codes to negative values.
- **Symmetric grids with signed integers:** Useful for weights and other values that cross zero, because positive and negative values can be represented around zero-point zero.

Under the common symmetric int8 convention used here, the quantizer uses codes 
[−127,127], leaving the representable code −128 unused to maintain balanced positive and negative magnitudes. The key distinction is that signedness determines the available integer codes, whereas symmetry determines how the real-valued grid is aligned.

### Comparing Reconstruction Error

Consider the real values $0.5$, $1.5$, and $3.0$, using the asymmetric and symmetric mappings defined above.

For asymmetric quantization,

$$
S_a=\frac{7.4}{255},\qquad Z_a=79.
$$

For symmetric quantization,

$$
S_s=\frac{5.1}{127},\qquad Z_s=0.
$$

The corresponding codes and reconstructed values are approximately:

| Real value | Asymmetric code | Asymmetric reconstruction | Symmetric code | Symmetric reconstruction |
| --- | --- | --- | --- | --- |
| 0.5 | 96 | 0.4933 | 12 | 0.4819 |
| 1.5 | 131 | 1.5090 | 37 | 1.4860 |
| 3.0 | 182 | 2.9890 | 75 | 3.0118 |


For these three test values, asymmetric quantization produces smaller absolute reconstruction errors under the specified mappings.
That does not establish that asymmetric quantization is always more accurate. Different input values, distributions, calibration methods, or error objectives can change the comparison.

The important point is that asymmetric quantization can devote more of the available grid to the observed range, whereas symmetric quantization prioritizes a zero-centered representation that can simplify subsequent arithmetic.

## Exact Zero as a Quantization Invariant

Real zero is more than another numerical value in neural-network computation. It has a specific mathematical meaning in multiplication, nonlinear functions, and accumulation.

Affine quantization provides a direct way to preserve that meaning.


### Exact-Zero Invariant

The affine reconstruction equation is

$$
\hat r=S(q-Z).
$$

When the integer code equals the zero-point,

$$
\hat r=S(Z-Z)=0.
$$

Likewise, quantizing real zero gives

$$
q=\operatorname{round}(0/S)+Z=Z,
$$

provided the zero-point lies within the permitted integer range.

Together, these equations establish the **exact-zero invariant**:

$$
r=0\quad\Longrightarrow\quad q=Z
\quad\Longrightarrow\quad\hat r=0.
$$

This property preserves the mathematical meaning of zero even when the corresponding integer code is nonzero. It is important for operations such as ReLU, which uses zero as its activation boundary, and for multiplication and accumulation, where an unintended offset can alter the result.

Exact-zero representation does not eliminate all quantization errors. Values near zero can still be rounded to the same code, and values outside the representable range can still be clipped. Moreover, the use of a nonzero zero-point does not itself introduce an error: the arithmetic must simply account for it consistently.

The next section derives the correction terms needed to preserve the intended dot-product computation when quantized integer codes have nonzero zero-points.


## Why Zero-Point Matters for Integer Computation

Quantized matrix multiplication replaces floating-point operations with integer multiplication and accumulation. Because affine quantization represents real values using offset integer codes, the integer arithmetic must account for the scales and zero-points to reproduce the intended computation.

### Deriving the Dot-Product Correction Terms

Let the reconstructed weights and activations be

$$
\hat w_i=S_w(q_{w_i}-Z_w)
$$

and

$$
\hat x_i=S_x(q_{x_i}-Z_x).
$$

Here, $S_w$ and $S_x$ are the weight and activation scales, $Z_w$ and $Z_x$ are their zero-points, and $q_{w_i}$ and $q_{x_i}$ are their integer codes.

The reconstructed dot product is

$$
\sum_{i=1}^{N}\hat w_i\hat x_i.
$$

Substituting the affine reconstruction equations gives

$$
\sum_{i=1}^{N}\hat w_i\hat x_i
=
S_wS_x
\sum_{i=1}^{N}
(q_{w_i}-Z_w)(q_{x_i}-Z_x).
$$

To understand the arithmetic required, expand the product inside the summation:

$$
\begin{aligned}
(q_{w_i}-Z_w)(q_{x_i}-Z_x)
={}&q_{w_i}q_{x_i}\\
&-Z_xq_{w_i}\\
&-Z_wq_{x_i}\\
&+Z_wZ_x.
\end{aligned}
$$

Summing these terms across all $N$ elements produces

$$
\boxed{
\begin{aligned}
\sum_{i=1}^{N}\hat w_i\hat x_i
=S_wS_x\Bigg[
&\sum_{i=1}^{N}q_{w_i}q_{x_i}\\
&-Z_x\sum_{i=1}^{N}q_{w_i}\\
&-Z_w\sum_{i=1}^{N}q_{x_i}\\
&+NZ_wZ_x
\Bigg].
\end{aligned}
}
$$

This equation contains four terms. Each has a specific role.

- **Integer dot product:** $\sum_i q_{w_i}q_{x_i}$ multiplies the stored integer codes and accumulates their products.
- **Weight-sum correction:** $-Z_x\sum_i q_{w_i}$ compensates for the activation zero-point.
- **Activation-sum correction:** $-Z_w\sum_i q_{x_i}$ compensates for the weight zero-point.
- **Constant correction:** $NZ_wZ_x$ accounts for the product of both offsets across the $N$ elements.

These correction terms follow directly from expanding the product of the two affine reconstruction equations. They are necessary when the integer codes have nonzero zero-points.

### Why These Corrections Matter in Hardware

The integer dot product is often the main computational operation in a quantized matrix multiplication. The correction terms ensure that this computation corresponds to the intended real-valued operation.

When both zero-points are zero,

$$
Z_w=Z_x=0,
$$

the three correction terms vanish, leaving

$$
\sum_{i=1}^{N}\hat w_i\hat x_i
=
S_wS_x\sum_{i=1}^{N}q_{w_i}q_{x_i}.
$$

This is one reason symmetric quantization is attractive for computationally intensive weight tensors. Setting the weight zero-point to zero removes the correction associated with the weight offset.

If weights are symmetric but activations are asymmetric, then $Z_w=0$ and $Z_x\neq0$. The expression simplifies to

$$
\boxed{
S_wS_x
\left[
\sum_i q_{w_i}q_{x_i}
-Z_x\sum_i q_{w_i}
\right].
}
$$

Only the weight-sum correction remains.

Because weights are fixed after model preparation, their integer values and sums can often be precomputed. Depending on the kernel and tensor layout, this can reduce the runtime cost of zero-point correction. The exact benefit depends on the implementation, including whether weight sums can be reused across multiple input vectors.

The practical trade-off is therefore clear. Asymmetric quantization can improve range utilization, while symmetric weights can simplify the arithmetic. An efficient implementation chooses a configuration that balances representation quality with the cost of correction operations.

### Worked Example: Zero-Point Corrections

Consider a dot product containing three terms:

$$
N=3.
$$

Let the integer weight codes and zero-point be

$$
q_w=[8,-6,3],\qquad Z_w=2,
$$

and let the integer activation codes and zero-point be

$$
q_x=[4,7,-5],\qquad Z_x=1.
$$

The uncorrected integer dot product is

$$
\begin{aligned}
\sum_i q_{w_i}q_{x_i}
&=8(4)+(-6)(7)+3(-5)\\
&=32-42-15\\
&=-25.
\end{aligned}
$$

The activation-zero-point correction is

$$
\begin{aligned}
-Z_x\sum_i q_{w_i}
&=-1(8-6+3)\\
&=-5.
\end{aligned}
$$

The weight-zero-point correction is

$$
\begin{aligned}
-Z_w\sum_i q_{x_i}
&=-2(4+7-5)\\
&=-12.
\end{aligned}
$$

The constant correction is

$$
NZ_wZ_x=3(2)(1)=6.
$$

Combining the terms gives

$$
-25-5-12+6=-36.
$$

The corrected integer expression is $-36$, before applying the overall scale factor $S_wS_x$.

The uncorrected dot product is $-25$, so ignoring the zero-point terms would produce a different result. This demonstrates why the correction terms are required whenever the integer codes do not directly represent the real values without offsets.

The example uses an affine signed representation for the weights, with a nonzero weight zero-point, to demonstrate the general equation. In a common symmetric-weight implementation, $Z_w=0$, and the expression simplifies as described above.

## Quantization Error and Neural-Network Behavior

Quantization error depends on the mapping, the selected range, the distribution of values, and the operations performed by the model. It is not necessarily equivalent to independent random noise: when distinct real values map to the same integer code, subsequent computations receive the same reconstructed value for those inputs.

In transformer models, quantization can perturb attention scores, residual-stream representations, and output logits. The effect of an error depends not only on its magnitude but also on where it occurs and how subsequent layers propagate it.

In transformer models, small numerical differences can influence attention scores, residual-stream representations, and the logits used to predict the next token.

The effect of a local quantization error is not necessarily proportional to its magnitude. Some perturbations have little impact, while others propagate through subsequent layers and affect model predictions.

Effective quantization therefore requires more than minimizing the error of individual values. It must preserve the numerical distinctions that matter to the model while taking advantage of lower-precision storage and execution.

## Calibration and Quantization Parameters

Scale and zero-point are typically determined from representative data during calibration or through a quantization procedure appropriate to the model and deployment method.

Calibration helps estimate the real-valued range that should be represented. Depending on the method, it may use observed minimum and maximum values, histograms, percentiles, or an objective that estimates the effect of quantization error.

An **observer** is a component that collects statistics about tensors during calibration or model preparation. These statistics can help determine suitable ranges and quantization parameters.

Several common approaches are used in practice:

- **Static quantization:** Quantization parameters are determined in advance and remain fixed during inference.
- **Dynamic quantization:** Some parameters, often those associated with activations, are calculated at runtime.
- **Per-channel quantization:** Different channels use separate quantization parameters.
- **Groupwise quantization:** Separate parameters are used for groups of values.

The selected parameters must remain consistent with the stored codes and the operations that consume them. Calibration therefore affects how the available integer codes are distributed across the real-valued data and directly influences rounding and clipping error.

Calibration is therefore not merely a preliminary bookkeeping step. It determines how the available integer codes are allocated across the real-valued data and has a direct influence on rounding and clipping error.

## Figure: The Range–Precision Trade-Off

The proposed figure should compare three uniform 8-bit quantization grids using the same illustrative activation distribution. Keeping the distribution unchanged across all panels isolates the effect of changing the selected range.

**Panel A — Tight range: \([-1,1]\)**

Show closely spaced grid points with a step size of approximately $0.007843$. The activation distribution should lie mostly within the selected interval.

Label: _Fine resolution, provided the range captures the relevant values._

**Panel B — Wide range: \([-10,10]\)**

Show grid points spaced approximately $0.078431$ apart. Use the same activation distribution so that it occupies a smaller fraction of the representable interval.

Label: _Coarser resolution; more codes lie in rarely used regions._

**Panel C — Narrow range: \([-0.5,0.5]\)**

Show grid points spaced approximately $0.003922$ apart. Extend the same distribution beyond the selected boundaries and indicate how the tails are mapped to the boundary codes.

Label: _Fine in-range resolution, with clipping outside the range._

Use consistent distribution curves across the panels. Make the selected boundaries, grid spacing, and clipped tails explicit.

Figure takeaway: At a fixed bit width, a wider selected range increases the scale and reduces resolution, while a narrower range improves in-range resolution but increases the risk of clipping. The effective reconstructed endpoints may differ slightly from the selected calibration boundaries because the zero-point is an integer. The best range balances rounding error and clipping error for the distribution being quantized.

## Key Quantization Terms

| Term | Definition |
| --- | --- |
| Quantization | Mapping real-valued numbers to a finite set of representable codes. |
| Dequantization | Reconstructing an approximate real value from a quantized code using the applicable quantization parameters. |
| Quantization grid | The set of representable real-valued levels associated with integer codes. |
| Uniform quantization | Quantization in which adjacent representable levels have equal spacing. |
| Non-uniform quantization | Quantization in which the spacing between representable levels varies. |
| Bit width | The number of bits used to store a value; it determines the number of available codes. |
| Signed integer | An integer representation that supports negative and nonnegative integer values. |
| Unsigned integer | An integer representation that supports only nonnegative integer values. |
| Step size $\Delta$ | The distance between adjacent representable real-valued levels in a uniform quantization grid. |
| Scale $S$ | The real-valued distance represented by one integer-code step in affine quantization. |
| Zero-point $Z$ | The integer code assigned to real-valued zero. |
| Rounding error | The difference between an in-range real value and its reconstructed quantized value. |
| Clipping error | The error introduced when an out-of-range value is clamped to a permitted endpoint code. |
| Calibration | Estimating suitable quantization ranges and parameters from representative data. |
| Observer | A component that collects statistics, such as minimum and maximum values or a histogram, to help estimate quantization parameters. |
| Accumulator | A register or variable that stores an intermediate sum, such as the accumulated products in a matrix multiplication. |
| Multiply-accumulate (MAC) | An operation that multiplies two values and adds their product to an accumulated sum. |
| Requantization | Converting a quantized result from one scale and zero-point to another representation, often after accumulation. |
| Symmetric quantization | A configuration in which the real-valued grid is centered on zero, commonly with zero-point zero. |
| Asymmetric quantization | A configuration that allows the grid to be offset from zero, commonly using a nonzero zero-point. |
| Per-channel quantization | Quantization that uses separate parameters for different channels. |
| Groupwise quantization | Quantization that uses separate parameters for groups of values. |

## Summary
Quantization represents real-valued neural-network tensors using a finite set of integer codes. At a fixed bit width, the selected range determines how the available codes are distributed across the real-valued domain. A wider range increases the spacing between representable values, while a narrower range improves in-range resolution but increases the risk of clipping.

Affine quantization defines this mapping through two parameters: scale 𝑆, which determines the spacing between adjacent representable values, and zero-point 𝑍, which identifies the integer code assigned to real zero. Quantization divides by the scale, adds the zero-point, rounds, and clamps the result to the permitted code range. Reconstruction reverses the mapping to produce an approximate real value. Because the zero-point is an integer, the reconstructed endpoints may differ slightly from the selected calibration boundaries.

Symmetric quantization commonly uses signed integer codes with zero-point zero. This can simplify integer arithmetic, particularly for weights. Asymmetric quantization permits an offset grid and can provide finer resolution for distributions that are not centered on zero. Signedness and grid alignment are separate choices, even though particular combinations are common in practice.

When quantized values participate in dot products, their zero-points must be accounted for in the integer arithmetic. Expanding the affine reconstruction equations produces correction terms for the weight and activation offsets. Setting the weight zero-point to zero eliminates the corresponding weight-offset corrections and can simplify the computation.

Quantization error arises from rounding and clipping and can affect downstream neural-network behavior. Calibration helps select suitable ranges and parameters, while static, dynamic, per-channel, and groupwise methods offer different ways to apply quantization. The best configuration depends on the value distribution, model sensitivity, computational requirements, and target hardware.

The central engineering objective is to preserve the numerical properties important to the model while reducing storage, memory traffic, and computational cost. Understanding scale, zero-point, range selection, and integer arithmetic provides the foundation for more advanced techniques, including calibration optimization, requantization, accumulator design, and fine-grained quantization.