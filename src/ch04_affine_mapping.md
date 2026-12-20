# Chapter 4: The Affine Mapping: Scale and Zero-Point

Chapter 3 laid integer codes onto the real line as a uniform grid. It showed that grid step size trades range against resolution, that values outside the grid are clipped, and that a grid anchored to arbitrary endpoints often has no code for `0.0`. A runtime still needs a formula and saved parameters attached to each tensor—to map real values to codes and reconstruct them back.

In mathematics, an affine transformation is a transformation that preserves relationships such as collinearity (points lying on the same straight line), even as positions are shifted or scaled. In this chapter, we focus on its one-dimensional form: scale, then shift. An affine mapping represents a uniform grid using a real-valued scale, which determines the spacing between grid points, and an integer zero-point, which identifies the integer code corresponding to real 0.0. Together, these parameters define how real values are mapped to integer codes and reconstructed. This chapter derives both parameters from a given range, traces the Part I running example through exact-zero and symmetric and asymmetric mappings, and examines how these parameters are serialized in a saved ONNX model.

## Scale and Zero-Point

Chapter 3 established that quantization places integer codes on a uniformly spaced grid along the real-number line. Two decisions are needed to define that grid completely:

- **How far apart should the grid points be?**
- **Which integer code should represent real zero?**

The **scale** \\(S\\) answers the first question. It is the real-valued width of one grid step—the step size \\(\Delta\\) introduced in Chapter 3, now given its standard name.

The **zero-point** \\(Z\\) answers the second. It specifies which integer code represents real `0.0`.

Both parameters are necessary. Knowing that consecutive codes are separated by \\(0.1\\), for example, tells us the spacing but not where the grid starts. One grid might have code 0 representing `0.0`, while another might have code 20 representing `0.0`. Both have the same spacing, but they represent different real values at each integer code.

Together, scale and zero-point completely define the relationship between real values and integer codes.

### Deriving the Scale

Suppose we want to represent a real-valued range \\([r_{\min}, r_{\max}]\\) using integer codes from \\(q_{\min}\\) to \\(q_{\max}\\).

The scale is chosen so that the available code range spans the real-valued range:

\\[
S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}.
\\]

The numerator is the width of the real-valued range, and the denominator is the number of intervals between the lowest and highest integer codes.

For example, UINT8 provides 256 possible codes, from 0 to 255, but there are only 255 intervals between them. If the real-valued range has a width of 7.4, each interval must therefore represent \\(7.4/255\\) real-valued units.

The scale is approximately \\(0.0290196\\). Moving one code upward changes the represented real value by approximately \\(0.0290196\\).

A smaller scale means the grid points are closer together, giving finer resolution but covering a narrower real-valued range. A larger scale spreads the grid points farther apart, covering a wider range with less resolution.

### Deriving the Zero-Point

The scale tells us how far apart the grid points are, but we still need to decide which code represents real `0.0`.

The zero-point \\(Z\\) provides that anchor. If \\(Z = 79\\), for example, code 79 represents real `0.0`, code 80 represents one step above real `0.0`, and code 78 represents one step below real `0.0` .

To derive \\(Z\\), start with the lower endpoint of the real-valued range. We want \\(r_{\min}\\) to correspond to the lowest integer code \\(q_{\min}\\).

Because each code represents one step of width \\(S\\), a real value \\(r\\) is located \\(r/S\\) steps away from real `0.0`. This step count is positive for positive values and negative for negative values.

Before rounding the zero-point, the relationship between a real value and its code coordinate is therefore:

\\[
q = \frac{r}{S} + Z.
\\]

Here, \\(q\\) is temporarily treated as a continuous code coordinate. It does not have to be an integer yet.

At the lower endpoint, the unrounded code coordinate must equal \\(q_{\min}\\):

\\[
q_{\min} = \frac{r_{\min}}{S} + Z.
\\]

Rearranging gives:

\\[
Z = q_{\min} - \frac{r_{\min}}{S}.
\\]

However, a zero-point must be an integer because it represents an actual integer code. We therefore round the result:

\\[
Z = \mathrm{round}\left(q_{\min} - \frac{r_{\min}}{S}\right).
\\]

This formula places real zero on the nearest available integer code while keeping the grid spacing determined by \\(S\\).

For unsigned formats, where \\(q_{\min} = 0\\), the formula simplifies to:

\\[
Z = \mathrm{round}\left(-\frac{r_{\min}}{S}\right).
\\]

Consider a real-valued range beginning at \\(-2.0\\), with a scale of \\(0.5\\), using UINT8:

\\[
Z = \mathrm{round}\left(-\frac{-2.0}{0.5}\right) = 4.
\\]

Code 4 therefore represents real `0.0`. Each code below 4 represents another half-step in the negative direction:

| Integer code | Reconstructed real value |
|---|---|
| 0 | −2.0 |
| 1 | −1.5 |
| 2 | −1.0 |
| 3 | −0.5 |
| 4 | 0.0 |
| 5 | 0.5 |
| 6 | 1.0 |

Notice what the zero-point accomplishes: it allows the grid to represent both negative and positive values while keeping real zero exactly on one of its points.

The same formula works for signed formats. For INT8, \\(q_{\min} = -128\\), so the lowest code is not zero. The zero-point must account for this different integer starting position.

### Why Rounding the Zero-Point Matters

The calculated zero-point is not necessarily an integer. Rounding it to the nearest integer makes zero representable exactly, but it can slightly shift the grid relative to the original range boundaries.

For example, suppose the calculated zero-point is \\(79.257\\). We must use \\(Z = 79\\), because there is no integer code 79.257.

Using \\(Z=79\\) shifts the grid by \\(0.257\\) of a step. Real zero remains exactly representable, but the lowest and highest integer codes may reconstruct to values slightly different from the original range limits. The running example later in this chapter calculates those reconstructed endpoint values.

Two practical guardrails are also important:

- **Include real zero in the quantization range:** The observed tensor values may all be positive or all negative, so their range may not contain `0.0`. Before calculating the scale and zero-point, extend the range of values the quantizer will represent to include `0.0`:

  \\[
  r_{\min} \leftarrow \min(r_{\min}, 0), \qquad
  r_{\max} \leftarrow \max(r_{\max}, 0).
  \\]

  For example:

  - **Positive-only observed range:** \\([0.5, 3.0]\\)

    \\[
    r_{\min} = \min(0.5, 0) = 0, \qquad
    r_{\max} = \max(3.0, 0) = 3.0.
    \\]

    The expanded quantization range is \\([0, 3.0]\\).

  - **Negative-only observed range:** \\([-3.0, -0.5]\\)

    \\[
    r_{\min} = \min(-3.0, 0) = -3.0, \qquad
    r_{\max} = \max(-0.5, 0) = 0.
    \\]

    The expanded quantization range is \\([-3.0, 0]\\). In both cases, the expanded range includes zero, so zero has a valid code.

- **Clamp \\(Z\\) to valid codes:** The rounded zero-point is clamped to \\([q_{\min}, q_{\max}]\\), ensuring that it always identifies a valid integer code.

## Quantization and Dequantization

With the scale \\(S\\) and zero-point \\(Z\\) established, we can now define the two operations that make affine quantization work: **quantization** and **dequantization**.

Quantization converts a real-valued number into an integer code. Dequantization takes that integer code and reconstructs the corresponding real-valued grid point.

These operations are two directions of the same mapping:

- **Quantization:** Real value \\(\rightarrow\\) Integer code.
- **Dequantization:** Integer code \\(\rightarrow\\) Reconstructed real value.

### Quantization: Real Values to Integer Codes

Quantization maps a real value \\(r\\) to an integer code \\(q\\):

\\[
q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{r}{S}\right) + Z,\ q_{\min},\ q_{\max}\right).
\\]

The equation performs four operations in sequence:

1. **Divide by the scale:** Calculate \\(r/S\\). This expresses the real value as a signed number of grid steps relative to real `0.0`. For example, if \\(r/S = 3.6\\), the value is 3.6 steps above real `0.0`; if \\(r/S = -2.4\\), it is 2.4 steps below it.

2. **Round to the nearest integer:** A code must identify an actual grid point, not a fractional position between two codes. Rounding converts the fractional step count to the nearest integer step count. This is where the original real value is approximated.

3. **Add the zero-point:** The rounded step count is measured relative to real `0.0`, but integer codes are numbered relative to the code range. Adding \\(Z\\) shifts the step count to the corresponding integer code. If \\(Z = 79\\), for example, a value that rounds to 128 steps above real `0.0` becomes code \\(128 + 79 = 207\\).

4. **Clamp to the valid code range:** The resulting code must fit the available integer format. Clamping restricts it to \\([q_{\min}, q_{\max}]\\). A value that would produce a code below \\(q_{\min}\\) is assigned \\(q_{\min}\\); one that would produce a code above \\(q_{\max}\\) is assigned \\(q_{\max}\\).

The order matters: rounding is applied to \\(r/S\\) before adding \\(Z\\). The rounding convention used here is round half to even (Chapter 2), and both this convention and the definition of clamping are recorded in Appendix C.

The clamp operation is defined as:

\\[
\mathrm{clamp}(x, a, b) = \min(\max(x, a), b).
\\]

Here, \\(x\\) is the value being restricted, and \\(a\\) and \\(b\\) are its lower and upper bounds.

Consider the running example, where \\(S \approx 0.0290196\\), \\(Z = 79\\), and the code range is UINT8, from 0 to 255. Quantizing the real value \\(r = 3.0\\) illustrates the four operations:

\\[
\frac{3.0}{0.0290196} \approx 103.38
\\]

Rounding gives 103. Adding the zero-point gives:

\\[
103 + 79 = 182.
\\]

Since 182 is within the valid UINT8 range, clamping does not change it. The final integer code is therefore:

\\[
q = 182.
\\]

Code \\(182\\) represents the nearest available grid point to \\(3.0\\), not \\(3.0\\) exactly. Dequantizing it gives \\((182 - 79) \times 0.0290196 \approx 2.989\\), so the small difference is quantization error.

### Dequantization: Integer Codes to Real Values

Dequantization maps an integer code back to its corresponding real-valued grid point:

\\[
\hat r = S(q - Z).
\\]

The reconstructed value is written as \\(\hat r\\), rather than \\(r\\), because it is generally not identical to the original real value.

The equation performs two operations:

1. **Subtract the zero-point:** Calculate \\(q-Z\\). This gives the signed number of grid steps between the integer code and the code representing real `0.0`. A positive result means the code lies above zero; a negative result means it lies below zero.

2. **Multiply by the scale:** Multiply the signed step count by \\(S\\) to convert it back into real-valued units.

For the previous example, the integer code was 182:

\\[
\hat r = 0.0290196(182 - 79)
\\]

\\[
\hat r = 0.0290196 \times 103 \approx 2.98902.
\\]

The original value was 3.0, but the reconstructed value is approximately 2.98902. The difference comes from rounding during quantization: the original value fell between two grid points, and the mapping selected the nearer one.

This is an important distinction: **dequantization does not recover the original value. It recovers the real-valued grid point represented by the integer code.**

The set of all possible reconstructed values,

\\[
S(q-Z), \qquad q \in [q_{\min}, q_{\max}],
\\]

forms the uniform quantization grid introduced in Chapter 3. Every valid integer code identifies exactly one point on this grid.

The mapping is called **affine** because the reconstructed value is a linear function of the integer code plus a constant offset:

\\[
\hat r = Sq - SZ.
\\]

When \\(Z = 0\\), the offset vanishes and the mapping becomes purely linear:

\\[
\hat r = Sq.
\\]

### Why Quantization Is Many-to-One

An important consequence of quantization is that multiple real values can produce the same integer code.

Consider two real values, 1.50 and 1.51, on the running example's grid. Both are close enough to the same grid point that rounding assigns them code 131. Dequantizing either code produces the same reconstructed value:

\\[
\hat r = 0.0290196(131 - 79) \approx 1.50902.
\\]

The two original values have therefore collapsed into one representation:

\\[
1.50 \longrightarrow 131 \longleftarrow 1.51.
\\]

This happens because rounding assigns real values to their nearest grid points. Values sufficiently close to a particular grid point share its integer code. Away from halfway boundaries, each grid point receives real values within half a step on either side, an interval approximately \\(S\\) wide.

Once those values have been converted to the same code, their original differences cannot be recovered through dequantization. Both reconstruct to the same \\(\hat r\\), regardless of where they originally fell within that interval.

This loss of information is inherent to quantization, not a defect in its implementation. Chapter 6 examines the resulting quantization error and its effect on neural network accuracy.

## The Running Example: [−2.3, 5.1] in UINT8

We now apply the affine mapping to the running example used throughout Part I. Consider an activation tensor whose observed real-valued range is \\([-2.3, 5.1]\\). We want to represent its values using UINT8, which provides 256 integer codes, from \\(q_{\min}=0\\) to \\(q_{\max}=255\\).

Our task is to find a scale and zero-point that allow this real-valued range to be represented on the available integer grid.

### Calculating the Parameters

We begin with the scale:

\\[
S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}
= \frac{5.1 - (-2.3)}{255 - 0}
= \frac{7.4}{255}
\approx 0.0290196.
\\]

The scale tells us that moving from one integer code to the next changes the reconstructed real value by approximately \\(0.0290196\\).

Next, we calculate the zero-point:

\\[
Z = \mathrm{round}\left(q_{\min} - \frac{r_{\min}}{S}\right)
= \mathrm{round}\left(0 - \frac{-2.3}{0.0290196}\right)
= \mathrm{round}(79.257)
= 79.
\\]

The zero-point tells us that integer code 79 represents real `0.0`.

Together, these parameters define the mapping:

- Code 79 represents real `0.0`.
- Codes below 79 represent negative real values.
- Codes above 79 represent positive real values.
- Each increase or decrease of one code changes the reconstructed value by approximately \\(0.0290196\\).

There are 79 codes below the zero-point (0 through 78) and 176 codes above it (80 through 255). Including code 79, all 256 UINT8 codes are accounted for.

### Understanding the Resulting Grid

Figure 4.1 illustrates the resulting mapping between the real-valued range and the UINT8 code range.

<img src="diagrams/ch04_fig_1.svg" alt="Affine mapping of real values to UINT8 codes, with zero at code 79." style="width:100%; height:auto; display:block;" />


*Figure 4.1 — The affine mapping for the running example, with \\(S \approx 0.0290196\\) and \\(Z = 79\\). Code 79 represents real `0.0`, dividing the UINT8 grid into 79 intervals below zero and 176 intervals above it. The reconstructed range \\([-2.29255, 5.10745]\\) differs slightly from the requested range \\([-2.3, 5.1]\\) because the zero-point must be an integer.*

Notice that the reconstructed grid does not land exactly on both original endpoints. This happens because the calculated zero-point, 79.257, had to be rounded to the integer code 79.

The resulting grid is anchored at real `0.0`, and its reconstructed values are:

\\[
\hat r = S(q-Z).
\\]

At the lowest and highest UINT8 codes, the reconstructed endpoints are:

\\[
\hat r_{\min} = 0.0290196(0-79)
\approx -2.29255
\\]

\\[
\hat r_{\max} = 0.0290196(255-79)
\approx 5.10745.
\\]

The grid therefore covers approximately \\([-2.29255, 5.10745]\\), rather than exactly \\([-2.3, 5.1]\\).

This is the small endpoint shift introduced when the zero-point is rounded. The grid has moved by approximately 0.257 of one step, which corresponds to about 0.00745 real-valued units. The shift remains within half a step, as expected from rounding to the nearest integer.

### Quantizing and Reconstructing Values

With \\(S\\) and \\(Z\\) established, we can now apply the quantization and dequantization equations to individual values.

Table 4.1 follows seven real values through the mapping. It includes ordinary in-range values, real `0.0`, the two original range endpoints, and a value outside the range.

| Real value \\(r\\) | \\(r/S\\) | Code \\(q\\) | Reconstructed \\(\hat r\\) | \\(\lvert \hat r-r\rvert\\) | What happens |
|---|---|---|---|---|---|
| 0.0 | 0 | 79 | 0.0 | 0 | Zero maps exactly to \\(Z\\) |
| 3.7 | 127.5 | 207 | 3.71451 | 0.01451 | A tie in exact arithmetic; see the note below |
| −2.3 | −79.257 | 0 | −2.29255 | 0.00745 | Lower endpoint, shifted |
| 5.1 | 175.743 | 255 | 5.10745 | 0.00745 | Upper endpoint, shifted |
| 6.0 | 206.757 | 255 (clamped from 286) | 5.10745 | 0.89255 | Clipped |
| 1.50 | 51.689 | 131 | 1.50902 | 0.00902 | Rounded up |
| 1.51 | 52.034 | 131 | 1.50902 | 0.00098 | Same code as 1.50 |

*Table 4.1 — Quantizing and reconstructing real values on the running UINT8 grid. Reconstructed values and errors are rounded for display.*

Several important properties of affine quantization become visible in this table.

**Real `0.0` is represented exactly.** Dividing by the scale produces zero, adding the zero-point gives code 79, and dequantizing that code returns real `0.0`.

**Rounding introduces reconstruction error.** Consider 1.50. Dividing by the scale gives approximately 51.689 steps. Rounding selects 52, and adding the zero-point produces code 131. Dequantizing code 131 gives approximately 1.50902, not the original 1.50. The difference is the quantization error.

**The original endpoints do not reconstruct exactly.** The values −2.3 and 5.1 map to the lowest and highest available codes, respectively. Their reconstructed values are approximately −2.29255 and 5.10745. Both endpoint errors are approximately 0.00745 because the zero-point rounding shifted the grid by the same amount relative to the requested boundaries.

**Values outside the range are clipped.** The value 6.0 would produce code 286 before clamping. UINT8 cannot represent that code, so it is clamped to 255. Dequantization therefore returns approximately 5.10745, the highest reconstructed grid point. Unlike ordinary rounding error, this clipping error is large because the original value lies beyond the representable range.

**Different real values can share one code.** Both 1.50 and 1.51 map to code 131. They therefore reconstruct to exactly the same value, approximately 1.50902. Their original difference is lost when they collapse into the same integer representation.

> **Note:** In exact arithmetic, \\(3.7/S = 127.5\\), which is exactly halfway between two integer step counts. Under round half to even, 127.5 rounds to 128, producing code 207 after adding the zero-point. Floating-point computation can place the calculated quotient slightly above or below 127.5, depending on how the scale and division are evaluated. Consequently, implementations can disagree at this boundary even when they intend to use the same rounding convention. This is one reason numerical conventions and implementation details matter in quantization.

### Implementing the Mapping in Python

The following listing implements the parameter calculations and both directions of the affine mapping. It uses NumPy to perform the same operations as the mathematical equations.

```python
import numpy as np

def affine_qparams(r_min, r_max, q_min=0, q_max=255):
    r_min, r_max = min(r_min, 0.0), max(r_max, 0.0)
    S = (r_max - r_min) / (q_max - q_min)
    Z = int(np.clip(np.rint(q_min - r_min / S), q_min, q_max))
    return S, Z

def symmetric_qparams(r_min, r_max, q_max=127):
    alpha = max(abs(r_min), abs(r_max))
    return alpha / q_max, 0

def quantize(r, S, Z, q_min, q_max):
    return np.clip(np.rint(r / S) + Z, q_min, q_max).astype(np.int32)

def dequantize(q, S, Z):
    return S * (q.astype(np.float64) - Z)

S, Z = affine_qparams(-2.3, 5.1)  # 0.0290196, 79

r = np.array([0.0, 3.7, -2.3, 5.1, 6.0, 1.50, 1.51])
q = quantize(r, S, Z, 0, 255)

print(q)
print(dequantize(q, S, Z))
```
*Listing 4.1 — Implementing affine and symmetric quantization parameters, quantization and dequantization. The complete file adds input validation, handling of the degenerate all-zero range and the full-range symmetric variant. Full code: `code/ch04/affine_quant.py`.*

The code follows the mathematics in four steps:

1. **`affine_qparams()` calculates the scale and zero-point.** It first ensures that the range includes real `0.0`, then calculates \\(S\\) and \\(Z\\). The zero-point is rounded and clamped to the valid code range.

2. **`symmetric_qparams()` calculates symmetric parameters.** It finds the largest absolute range value, \\(\alpha\\), and uses it to calculate the scale for a symmetric signed grid with zero-point 0. This function is included for the symmetric quantization discussion later in the chapter; it is not used in the running example.

3. **`quantize()` converts real values into integer codes.** It divides by the scale, rounds the resulting step counts, adds the zero-point, clamps to the valid code range and converts the result to an integer array.

4. **`dequantize()` reconstructs real values.** It subtracts the zero-point from each integer code and multiplies the result by the scale. The calculation uses FP64 so that the reconstructed values are not unnecessarily restricted by a lower-precision output type.

Running the example produces the following integer codes:

```text
[ 79 207   0 255 255 131 131]
```

## Exact Zero

In the running example, real `0.0` maps to integer code 79 and reconstructs to exactly real `0.0`. This is not an accidental property of the example. It is guaranteed by the affine mapping whenever the scale is positive and the zero-point is a valid integer code.

To see why, start with the quantization equation and substitute real `0.0`:

\\[
r = 0 \ \Longrightarrow\ q = \mathrm{clamp}(\mathrm{round}(0/S) + Z, q_{\min}, q_{\max}) = Z.
\\]

Because \\(Z\\) is already within the valid code range, clamping does not change it. Now dequantize that code:

\\[
\hat r = S(Z - Z) = 0.
\\]

Real `0.0` therefore becomes integer code \\(Z\\) and reconstructs to exactly real `0.0`, with no quantization error.

This property is called the **exact-zero invariant**:

\\[
\boxed{\text{Real } 0.0 \longrightarrow Z \longrightarrow \text{Real } 0.0}
\\]

Notice what this means: the integer code representing real zero `0.0` does not have to be integer 0. In the running UINT8 example, integer code 79 represents real `0.0`. The important requirement is that the code and zero-point agree, not that the stored integer itself is zero.

Why does this matter? Neural networks use real zero in many operations. Padding, activation functions, masks and buffers all depend on zero having a precise meaning. If a quantized representation approximated zero with a small non-zero value, these operations could introduce errors even when the network explicitly intends to produce zero.

### Why Exact Zero Matters in Convolution Padding

Consider a convolution operating on an image. At the image boundaries, a convolution kernel extends beyond the available input pixels. These positions are treated as padding and are assigned real `0.0`.

In floating-point computation, this is straightforward: the padded positions contain numerical zero, and their contributions to the convolution sum are zero.

In quantized computation, however, the input tensor stores integer codes rather than real values. The runtime must therefore use the integer code that represents real `0.0`, which is the zero-point \\(Z\\).

For the running example, \\(Z = 79\\). A quantized convolution must therefore represent padded input positions using code 79, not code 0.

Why not use integer code 0? Because code 0 does not represent real `0.0` in this mapping. Its reconstructed value is:

\\[
\hat r = S(0-Z)
\\]

\\[
\hat r = 0.0290196(0-79) \approx -2.29255.
\\]

Using integer code 0 for padding would therefore introduce an unintended negative input value instead of zero.

To understand the consequence, recall that a convolution multiplies each input value by its corresponding weight and accumulates the products. A correctly padded position should contribute:

\\[
w \times 0 = 0,
\\]

where \\(w\\) is the corresponding weight.

If integer code 0 is used instead of \\(Z\\), that position is interpreted as approximately \\(-2.29255\\), producing an unwanted contribution:

\\[
w \times (-2.29255).
\\]

These incorrect contributions can alter the convolution output, particularly near image boundaries where padding is present.

Consider a \\(3 \times 3\\) convolution at a corner of an image, with 64 input channels. Five of the nine spatial positions lie outside the image and are padded. Across 64 channels, that means:

\\[
5 \times 64 = 320
\\]

padded input elements.

If those elements are represented using the wrong integer code, their unwanted contributions enter the convolution accumulation. Using \\(Z\\) instead ensures that every padded element reconstructs to real `0.0` and contributes nothing.

The implementation may explicitly fill padded positions with \\(Z\\) or handle out-of-bounds positions through boundary logic. Either way, the mathematical requirement is the same: **quantized padding must behave like real `0.0`, not like integer code 0.**

### Exact Zero in Activations, Masks and Buffers

Convolution padding is one example of why exact zero matters. The same requirement appears throughout neural network computation.

**ReLU activations:** The ReLU function is defined as:

\\[
\mathrm{ReLU}(r) = \max(r, 0).
\\]

It replaces every negative input with real `0.0` while leaving positive inputs unchanged.

In a quantized tensor using the same scale and zero-point, this operation becomes:

\\[
q_{\mathrm{out}} = \max(q_{\mathrm{in}}, Z).
\\]

Why does this work? Codes below \\(Z\\) represent negative values, code \\(Z\\) represents real `0.0`, and codes above \\(Z\\) represent positive values. An integer comparison against \\(Z\\) therefore performs the same operation as ReLU in real-valued space.

For example, with \\(Z = 79\\):

- Code 65 represents a negative value and becomes code 79.
- Code 79 represents real `0.0` and remains unchanged.
- Code 120 represents a positive value and remains unchanged.

The operation does not need to convert the codes back to floating-point values, calculate ReLU and quantize them again. It can operate directly on the integer representation.

**Attention masks and pruned weights:** Masks and pruning operations frequently use zero to suppress particular values or connections. If real `0.0` is represented exactly by \\(Z\\), these operations can preserve zero without introducing a small residual value.

**Zero-initialized buffers:** Neural network runtimes also initialize buffers and intermediate storage with zero. In quantized tensors, those locations must be initialized with the corresponding zero-point rather than assuming that integer code 0 represents real `0.0`.

Across all these operations, the same principle applies: the runtime must use the integer representation of real zero, which is \\(Z\\).

### What If the Grid Does Not Preserve Exact Zero?

It is useful to contrast affine quantization with a grid anchored directly to the lower endpoint of the real-valued range.

Suppose we construct a UINT8 grid over \\([-2.3, 5.1]\\), starting at the lower endpoint:

\\[
\hat r = r_{\min} + qS.
\\]

This construction preserves the lower endpoint exactly, but it does not guarantee that real `0.0` is one of the grid points.

For the running range, the nearest grid point to zero occurs at code 79:

\\[
\hat r = -2.3 + 79\left(\frac{7.4}{255}\right)
\approx -0.00745.
\\]

The next grid point is approximately \\(0.022\\). Neither represents real `0.0` exactly.

Consequently, padding that uses the nearest available grid point would introduce a small non-zero value instead of zero.

The same issue appears in a simpler symmetric range. Consider an endpoint-anchored UINT8 grid over \\([-1,1]\\):

\\[
S = \frac{1-(-1)}{255} = \frac{2}{255}.
\\]

Because there are 255 intervals, the midpoint falls between codes 127 and 128 rather than on either code. Their reconstructed values are:

\\[
\hat r_{127} = -1 + 127\left(\frac{2}{255}\right)
\approx -0.00392
\\]

\\[
\hat r_{128} = -1 + 128\left(\frac{2}{255}\right)
\approx 0.00392.
\\]

The nearest grid points to real `0.0` are therefore approximately \\(-0.00392\\) and \\(0.00392\\), neither of which is zero.

Affine quantization makes a different choice. Instead of insisting that both endpoints align exactly, it adjusts the grid position so that one integer code represents real `0.0` exactly.

This is the trade-off: **an endpoint-anchored grid preserves its chosen endpoints, while an affine grid prioritizes exact representation of zero.**

The endpoint shift introduced by rounding the zero-point is usually small, but the exact-zero property is valuable throughout neural network computation. Padding, ReLU, masks, pruning and zero-initialized buffers can all rely on a precisely represented zero rather than an approximation.

## Asymmetric and Symmetric Quantization

The affine mapping allows the zero-point \\(Z\\) to take any valid integer code. This gives the quantization grid freedom to position real `0.0` wherever the observed range requires it. However, not every quantization scheme uses that freedom. Some schemes allow the zero-point to move freely, while others fix it at integer code zero, so that real 0.0 maps to integer 0.

### Asymmetric Quantization

Asymmetric quantization chooses the zero-point \\(Z\\) from the observed minimum and maximum, subject to the valid integer-code range. This shifts the quantization grid to represent an uneven real-value range more efficiently.

Consider the running example:

\\[
r_{\min}=-2.3,\qquad r_{\max}=5.1.
\\]

The negative range extends only 2.3 units below zero, while the positive range extends 5.1 units above zero. The grid therefore needs more codes to represent positive values than negative values if it is to use the available resolution efficiently.

With UINT8, the zero-point is 79. This leaves 79 code intervals below zero and 176 above it. The grid is not centered on zero; it is positioned according to the relative sizes of the negative and positive ranges.

```text
Real value:   -2.3                    0.0                                   5.1
               |----------------------|-------------------------------------|
UINT8 code:     0                     79                                    255
                 <--- 79 intervals ---> <--------- 176 intervals --------->
                                       ^
                                   zero-point
```

This is the defining characteristic of asymmetric quantization: **the zero-point moves to accommodate the shape of the real-valued range rather than being forced to the center of the integer grid.**

A particularly useful case is a ReLU output. ReLU removes negative values, so its output range is non-negative:

\\[
[r_{\min},r_{\max}] = [0,r_{\max}].
\\]

For UINT8, the zero-point becomes:

\\[
Z = \mathrm{round}\left(0-\frac{0}{S}\right)=0.
\\]

All 256 available codes can therefore represent non-negative values, from real `0.0` through the upper end of the range.

For example, a ReLU6 activation has an output range of \\([0,6]\\). Its scale is:

\\[
S=\frac{6-0}{255-0}=\frac{6}{255}\approx 0.0235,
\qquad Z=0.
\\]

Code 0 represents real `0.0`, code 255 represents approximately 6.0, and the intermediate codes divide the interval into 255 equal steps.

Asymmetric quantization also works with signed integer formats. Signed codes do not require a symmetric real-valued range.

Consider the range \\([-3,2]\\) on INT8, whose code range is \\([-128,127]\\). The scale is:

\\[
S=\frac{2-(-3)}{127-(-128)}
=\frac{5}{255}
\approx 0.0196.
\\]

The zero-point is:

\\[
Z=\mathrm{round}\left(-128-\frac{-3}{5/255}\right)
=\mathrm{round}(-128+153)
=25.
\\]

Code 25 represents real `0.0`. There are 153 code intervals below zero and 102 above it.

Asymmetric quantization can use either unsigned or signed integer codes; it is defined by the grid's offset from real zero, not by whether the codes are signed.

### Symmetric Quantization

Instead of fitting the grid independently to the negative and positive endpoints, symmetric quantization centers the real-valued range on integer code zero.

First, it finds the largest absolute value in the observed range:

\\[
\alpha=\max(\lvert r_{\min}\rvert,\lvert r_{\max}\rvert).
\\]

It then constructs a symmetric range:

\\[
[-\alpha,\alpha].
\\]

For signed INT8 quantization, a common convention uses the restricted integer range \\([-127,127]\\), rather than the full range \\([-128,127]\\).

The scale and zero-point are:

\\[
S=\frac{\alpha}{127},\qquad Z=0.
\\]

Because the zero-point is zero, integer code 0 represents real `0.0`, and positive and negative integer codes represent corresponding positive and negative real values.

For example, consider an observed range of \\([-2.3,5.1]\\). Its largest absolute value is:

\\[
\alpha=\max(2.3,5.1)=5.1.
\\]

Symmetric quantization therefore uses the range \\([-5.1,5.1]\\), giving:

\\[
S=\frac{5.1}{127}\approx 0.0401575,
\qquad Z=0.
\\]

The largest positive and negative magnitudes map to codes \\(+127\\) and \\(-127\\), respectively.

```text
Real value: -5.1               0.0               +5.1
             |------------------|------------------|
INT8 code:  -127                0                 +127
                                ^
                            zero-point
```

Symmetric quantization uses the restricted INT8 range \\([-127,127]\\), rather than the full range \\([-128,127]\\), to make the integer grid exactly symmetric: every positive code has a corresponding negative code:

- Code \\(+1\\) represents the same magnitude as code \\(-1\\), but with the opposite sign.
- Code \\(+127\\) represents the same magnitude as code \\(-127\\), but with the opposite sign.
- Code 0 represents real `0.0`.

The full range is asymmetric because it includes \\(-128\\) but has no matching positive code \\(+128\\). This restriction gives up one available code in exchange for exact symmetry.

There is also a practical arithmetic consideration. The largest possible product of two restricted-range INT8 values is:

\\[
(-127)\times(-127)=16{,}129.
\\]

Two such products sum to 32,258, which remains within the positive INT16 maximum of 32,767.

With the full INT8 range, the corresponding product is:

\\[
(-128)\times(-128)=16{,}384.
\\]

Two such products sum to 32,768, exceeding the INT16 maximum by one. This matters for kernels that accumulate pairs of products in 16-bit registers, a corner case examined in Chapter 7.

#### Framework Conventions

Frameworks differ in whether symmetric INT8 weights can use code \\(-128\\).

- **TensorFlow Lite (now LiteRT)** restricts symmetric INT8 weights to \\([-127,127]\\), with zero-point \\(Z=0\\).
- **PyTorch `MinMaxObserver`**, configured with `dtype=torch.qint8`, `qscheme=torch.per_tensor_symmetric`, and the default `reduce_range=False`, uses the full integer range \\([-128,127]\\).
- **TensorRT** uses signed INT8 codes in \\([-128,127]\\), with rounding and clipping. Its symmetric scale convention differs from the PyTorch `MinMaxObserver` calculation described above.
- **OpenVINO Low Precision Transformations** support either signed INT8 interval, \\([-128,127]\\) or \\([-127,127]\\), according to the model's `FakeQuantize` output interval.

#### Scale Calculation

The scale calculation depends on the integer range and the quantization convention.

Recall that \\(\alpha\\) is the maximum absolute magnitude of the observed real-valued range:

\\[
\alpha=\max(\lvert r_{\min}\rvert,\lvert r_{\max}\rvert).
\\]

The symmetric real-valued range extends from \\(-\alpha\\) to \\(+\alpha\\). Its total width is therefore:

\\[
\alpha-(-\alpha)=2\alpha.
\\]

**1. Restricted INT8 range \\([-127,127]\\)**

The restricted integer range contains 254 intervals between its endpoints.

The scale is:

\\[
S=\frac{2\alpha}{127-(-127)}
=\frac{2\alpha}{254}
=\frac{\alpha}{127}.
\\]

The integer endpoints represent:

\\[
-127S=-\alpha
\\]

\\[
+127S=+\alpha.
\\]

Both endpoints have equal magnitude, and zero maps exactly to zero.

**2. Full INT8 range \\([-128,127]\\)**

The full integer range contains 255 intervals between its endpoints.

PyTorch's symmetric `MinMaxObserver` calculates the scale using the total real-valued width \\(2\alpha\\) and the 255 integer intervals:

\\[
S=\frac{2\alpha}{127-(-128)}
=\frac{2\alpha}{255}.
\\]

With zero-point \\(Z=0\\), the integer endpoints represent:

\\[
-128S=-\frac{256\alpha}{255}
\\]

\\[
+127S=+\frac{254\alpha}{255}.
\\]

The negative endpoint has a slightly larger magnitude than the positive endpoint because the full integer range contains 128 negative codes but only 127 positive codes. Zero still maps exactly to zero.

#### Numerical Examples

Consider an observed real-valued range of \\([-1.0,1.0]\\).

The maximum absolute magnitude is:

\\[
\alpha=\max(1.0,1.0)=1.0.
\\]

**Example 1: Restricted INT8 range \\([-127,127]\\)**

1. Integer range: \\([-127,127]\\).

2. Number of intervals: \\(254\\).

3. Scale:

   \\[
   S=\frac{2}{254}=\frac{1}{127}\approx0.007874.
   \\]

4. Real value represented by code \\(-127\\):

   \\[
   -127S=-1.0.
   \\]

5. Real value represented by code \\(+127\\):

   \\[
   +127S=+1.0.
   \\]

6. Real value represented by code \\(0\\):

   \\[
   0S=0.0.
   \\]

**Example 2: Full INT8 range \\([-128,127]\\)**

1. Integer range: \\([-128,127]\\).

2. Number of intervals: \\(255\\).

3. Scale:

   \\[
   S=\frac{2}{255}\approx0.007843.
   \\]

4. Real value represented by code \\(-128\\):

   \\[
   -128S=-\frac{256}{255}\approx-1.003922.
   \\]

5. Real value represented by code \\(+127\\):

   \\[
   +127S=\frac{254}{255}\approx0.996078.
   \\]

6. Real value represented by code \\(0\\):

   \\[
   0S=0.0.
   \\]

7. Quantizing the observed maximum \\(+1.0\\):

   \\[
   q=\mathrm{clamp}\left(
   \mathrm{round}\left(\frac{1.0}{S}\right),
   -128,127
   \right).
   \\]

   Since \\(1.0/S=127.5\\), the result is clipped to code \\(127\\).

   The dequantized value is:

   \\[
   \hat r=127S=\frac{254}{255}\approx0.996078.
   \\]


For INT4, the equivalent restricted-range convention uses \\([-7,7]\\), with:

\\[
S=\frac{\alpha}{7}.
\\]

With \\(Z=0\\), symmetric quantization also simplifies the general affine equations.

Quantization becomes:

\\[
q=\mathrm{clamp}\left(\mathrm{round}\left(\frac{r}{S}\right),-127,127\right),
\\]

and dequantization becomes:

\\[
\hat r=Sq.
\\]

There is no need to add or subtract a nonzero zero-point. The mapping is simply a scaling between real values and integer codes.

The general zero-point formula gives the same result. Substituting \\(q_{\min}=-127\\) and \\(S=\alpha/127\\):

\\[
Z=\mathrm{round}\left(-127-\frac{-\alpha}{\alpha/127}\right)
\\]

\\[
Z=\mathrm{round}(-127+127)=0.
\\]

Symmetric quantization is therefore a special case of the general affine mapping in which the zero-point is fixed at zero for signed integer codes.

### Signedness and Symmetry Are Separate Choices

Two decisions are easy to confuse when discussing quantization: the signedness of the integer representation and the symmetry of the real-valued grid.

**Signedness** determines which integer codes are available:

- UINT8 uses codes from 0 to 255.
- INT8 uses codes from −128 to 127.

Both formats provide 256 distinct integer codes.

**Symmetry** determines how the real-valued grid is positioned relative to zero:

- A symmetric grid is centered on real `0.0`.
- An asymmetric grid allows the zero-point to move according to the observed range.

These are independent choices. Signed integer codes do not automatically produce symmetric quantization, and unsigned integer codes do not prevent it.

We have already seen an example of asymmetric quantization with signed codes: the INT8 range \\([-3,2]\\), where the zero-point is 25 rather than zero.

Symmetric quantization can also use unsigned codes.

Consider a symmetric real-valued range of \\([-5.1,5.1]\\) represented using UINT8. The scale is:

\\[
S=\frac{5.1-(-5.1)}{255}
=\frac{10.2}{255}
=0.04.
\\]

The zero-point is set to 128, so code 128 represents real `0.0`.

The UINT8 code range has 255 intervals, so its midpoint is 127.5 rather than an integer. The general zero-point formula therefore involves rounding:

\\[
Z=\mathrm{round}\left(0-\frac{-5.1}{0.04}\right)
=\mathrm{round}(127.5).
\\]

Under round-half-to-even, this gives 128. With \\(S=0.04\\) and \\(Z=128\\), the reconstructed grid runs from \\(0.04(0-128)=-5.12\\) to \\(0.04(255-128)=5.08\\). Thus, the target range is symmetric, but the discrete grid is not exactly symmetric: it has 128 intervals below zero and 127 above. Floating-point evaluation can move the quotient slightly above or below the tie, so frameworks that require this UINT8 convention commonly set \\(Z=128\\) directly.

The important point is that signedness describes the integer codes, while symmetry describes the real-valued grid. Neither determines the other.

Toolchains can also convert between signed and unsigned representations without changing the underlying real values. For example, adding 128 to both the integer codes and the zero-point converts an INT8 representation into its corresponding UINT8 representation. Subtracting 128 performs the reverse conversion.

The reconstructed value remains unchanged because:

\\[
(q+128)-(Z+128)=q-Z.
\\]

The integer representation changes, but the distance from the zero-point—and therefore the represented real value—stays the same.

### Comparing the Two on the Running Example

We can now compare asymmetric and symmetric quantization using the same running example, whose observed range is \\([-2.3,5.1]\\).

Asymmetric quantization uses the observed range directly:

\\[
S_{\mathrm{asym}}=\frac{7.4}{255}\approx 0.0290196,
\qquad Z_{\mathrm{asym}}=79.
\\]

Symmetric quantization instead expands the range to \\([-5.1,5.1]\\):

\\[
S_{\mathrm{sym}}=\frac{5.1}{127}\approx 0.0401575,
\qquad Z_{\mathrm{sym}}=0.
\\]

The symmetric scale is approximately 1.38 times larger:

\\[
\frac{S_{\mathrm{sym}}}{S_{\mathrm{asym}}}
\approx 1.38.
\\]

This means adjacent reconstructed values are farther apart under symmetric quantization. The symmetric grid therefore provides coarser resolution for this particular range.

Why does this happen? The original data extends only to −2.3 on the negative side, but symmetric quantization must also accommodate values down to −5.1 to maintain equal positive and negative limits.

The additional negative range contains no observed data. As a result, part of the available code range is spent representing values that the tensor never reaches.

Specifically, codes from −127 through approximately −58 represent values below −2.3. These are unused for the observed data, accounting for about 27% of the 255 intervals on the symmetric grid.

The practical effect can be seen by quantizing the same three values with both schemes:

| Real value | Asymmetric reconstruction | Error | Symmetric reconstruction | Error |
|---|---|---|---|---|
| 0.5 | code 96, 0.49333 | 0.00667 | code 12, 0.48189 | 0.01811 |
| 1.5 | code 131, 1.50902 | 0.00902 | code 37, 1.48583 | 0.01417 |
| 3.0 | code 182, 2.98902 | 0.01098 | code 75, 3.01181 | 0.01181 |

*Table 4.2 — Asymmetric and symmetric reconstructions of three real values from the running example.*

For these three values, asymmetric quantization produces smaller reconstruction errors. The difference is particularly noticeable for 0.5, where the asymmetric error is approximately 0.00667 compared with 0.01811 for symmetric quantization.

However, three individual values are not enough to establish that one scheme will always be more accurate. Quantization error depends on where each value falls relative to its nearest grid point.

The more general difference is the step size. The symmetric grid has a step approximately 1.38 times larger, so its rounding error can be larger. Chapter 6 examines this relationship in detail.

When the observed range is already close to symmetric around zero, the two schemes have much more similar scales, and the resolution advantage of asymmetric quantization becomes smaller.

The choice therefore depends on the data distribution and the requirements of the computation. Asymmetric quantization can use the available codes more efficiently for lopsided ranges, while symmetric quantization offers a simpler representation that can make integer arithmetic more efficient.

### Implementing Asymmetric and Symmetric Quantization

The difference between the two approaches becomes clearer when we calculate their parameters in Python using the same observed range.

The following listing implements both schemes and applies them to the running example, \\([-2.3,5.1]\\). It uses UINT8 for asymmetric quantization and restricted-range INT8 for symmetric quantization.

```python
import numpy as np

def affine_qparams(r_min, r_max, q_min=0, q_max=255):
    r_min, r_max = min(r_min, 0.0), max(r_max, 0.0)
    S = (r_max - r_min) / (q_max - q_min)
    Z = int(np.clip(np.rint(q_min - r_min / S), q_min, q_max))
    return S, Z

def symmetric_qparams(r_min, r_max, q_max=127):
    alpha = max(abs(r_min), abs(r_max))
    return alpha / q_max, 0

def quantize(r, S, Z, q_min, q_max):
    return np.clip(
        np.rint(r / S) + Z, q_min, q_max
    ).astype(np.int32)

def dequantize(q, S, Z):
    return S * (q.astype(np.float64) - Z)


# Running example
r_min, r_max = -2.3, 5.1
values = np.array([0.5, 1.5, 3.0])

# Asymmetric UINT8
S_a, Z_a = affine_qparams(r_min, r_max, 0, 255)
q_a = quantize(values, S_a, Z_a, 0, 255)
r_a = dequantize(q_a, S_a, Z_a)

# Symmetric restricted-range INT8
S_s, Z_s = symmetric_qparams(r_min, r_max)
q_s = quantize(values, S_s, Z_s, -127, 127)
r_s = dequantize(q_s, S_s, Z_s)

print("Asymmetric:")
print(f"Scale: {S_a:.7f}, Zero-point: {Z_a}")
print("Codes:", q_a)
print("Reconstructed:", r_a)

print("\nSymmetric:")
print(f"Scale: {S_s:.7f}, Zero-point: {Z_s}")
print("Codes:", q_s)
print("Reconstructed:", r_s)
```

Listing 4.2 — Comparing asymmetric UINT8 and symmetric restricted-range INT8 quantization on the running example.

Running the example produces:

Asymmetric:
Scale: 0.0290196, Zero-point: 79
Codes: [ 96 131 182]
Reconstructed: [0.49333 1.50902 2.98902]

Symmetric:
Scale: 0.0401575, Zero-point: 0
Codes: [12 37 75]
Reconstructed: [0.48189 1.48583 3.01181]

The same three real values produce different integer codes and reconstructed values because the two schemes use different scales and zero-points.

In the asymmetric case, the grid uses the observed range directly, giving a smaller step size. In the symmetric case, the grid expands to \\([-5.1,5.1]\\), increasing the step size but keeping the positive and negative ranges balanced around zero.

These results reproduce Table 4.2 and make the practical difference between the two approaches visible.

### Why W8A8 Weights Are Symmetric

The distinction between asymmetric and symmetric quantization becomes especially important in integer W8A8 inference.

W8A8 means that both weights and activations are represented using 8-bit integers. A linear layer or convolution then computes dot products between these quantized operands.

To understand why symmetric weights are common, we need to look at the arithmetic performed by the kernel.

Consider a dot product between a weight vector and an activation vector. Their reconstructed real values are:

\\[
\hat w_k=S_w(q_{w,k}-Z_w)
\\]

\\[
\hat x_k=S_x(q_{x,k}-Z_x),
\\]

where the subscripts \\(w\\) and \\(x\\) identify the weight and activation scales and zero-points.

The dot product in real-valued space is:

\\[
\sum_k \hat w_k\hat x_k.
\\]

Substituting the quantization equations gives:

\\[
\sum_k \hat w_k\hat x_k = S_wS_x \sum_k(q_{w,k}-Z_w)(q_{x,k}-Z_x).
\\]

The scales \\(S_w\\) and \\(S_x\\) can be applied after the integer accumulation. The main computation therefore operates on integer codes and their zero-points.

Expanding the product inside the summation gives:

\\[
\sum_k q_{w,k}q_{x,k}
-Z_x\sum_k q_{w,k}
-Z_w\sum_k q_{x,k}
+KZ_wZ_x,
\\]

where \\(K\\) is the number of elements in the dot product.

This expression contains four terms. The first is the ordinary integer dot product. The remaining three correct for the zero-points so that the result corresponds to the original real-valued dot product.

Now consider what happens when the weights use symmetric quantization.

For symmetric INT8 weights:

\\[
Z_w=0.
\\]

Substituting this into the expanded expression eliminates two terms:

\\[
\sum_k q_{w,k}q_{x,k}
-Z_x\sum_k q_{w,k}.
\\]

The remaining correction depends on the activation zero-point \\(Z_x\\) and the sum of the weight codes.

This is useful because weights are fixed after model deployment. Their sums can therefore be calculated ahead of time, during model preparation, rather than repeatedly during inference.

The resulting correction can be folded into the bias for each output channel. Chapter 7 explains how this bias is represented in the integer accumulator's units, using the product scale \\(S_wS_x\\), and derives the complete kernel calculation.

Now consider the alternative: what if the weights also have a nonzero zero-point?

When \\(Z_w\ne0\\), the expanded expression contains an additional term:

\\[
-Z_w\sum_k q_{x,k}.
\\]

Unlike the weight sum, the activation sum changes with each input. It cannot be calculated once during model preparation. The runtime must calculate it from the activation codes.

The arithmetic cost is relatively small. For a layer with \\(K\\) inputs and \\(N\\) outputs:

- The main dot products perform approximately \\(K\times N\\) multiply-accumulates per input row.
- The activation sum requires approximately \\(K\\) additions per input row.
- The resulting correction requires approximately one additional multiply-add per output.

For a \\(4096\times4096\\) layer, this additional arithmetic is approximately:

\\[
\frac{4096+4096}{4096\times4096}
\times100
\approx 0.049\%.
\\]

The arithmetic overhead is therefore very small compared with the main matrix multiplication.

The larger concern is the structure of the kernel. It needs an additional activation reduction and another correction term in its epilogue, the part of the kernel that finishes each output after the main accumulation loop (Chapter 10).

Many optimized kernels and accelerator fast paths are designed around symmetric weights, with \\(Z_w=0\\). Supporting nonzero weight zero-points requires additional handling, even when the extra arithmetic itself is modest.

There is another reason symmetric quantization works well for weights: their distributions are generally centered around zero. Trained weights commonly contain both positive and negative values with magnitudes that are reasonably balanced.

As a result, choosing:

\\[
\alpha=\max(\lvert r_{\min}\rvert,\lvert r_{\max}\rvert)
\\]

usually wastes relatively little range. Symmetric quantization can therefore represent weights efficiently while also simplifying the integer arithmetic.

Activations are often different. ReLU outputs, for example, contain no negative values and can have a strongly asymmetric range. Allowing their zero-point to move can provide better resolution.

This leads to a common W8A8 configuration:

- **Weights:** INT8, symmetric quantization, usually with \\(Z_w=0\\).
- **Activations:** UINT8 or INT8, often using asymmetric quantization, depending on the framework and hardware.

The pairing combines efficient weight arithmetic with good activation resolution.

Some toolchains instead use symmetric activations as well. This sacrifices some resolution for asymmetric activation distributions but simplifies the kernel further by eliminating activation zero-point correction terms.

Table 4.3 summarizes common INT8 conventions used by major inference toolchains.

| Toolchain (default INT8 path) | Activations | Weights |
|---|---|---|
| PyTorch eager/FX, x86 and Arm backends | UINT8, asymmetric | INT8, symmetric |
| TensorFlow Lite / LiteRT | INT8, asymmetric | INT8, symmetric, restricted range [−127, 127] |
| ONNX Runtime static quantization | INT8, asymmetric by default, configurable | INT8, symmetric, per-tensor unless per-channel is requested |
| TensorRT | INT8, symmetric | INT8, symmetric |
| vLLM W8A8 INT8 | INT8, symmetric by default (asymmetric optional) | INT8, symmetric |

*Table 4.3 — Common INT8 activation and weight conventions across inference toolchains. Defaults and supported configurations can vary by version, backend and execution path.*

These conventions illustrate that there is no single quantization configuration shared by every toolchain. Some prioritize activation resolution, while others favor simpler integer arithmetic.

The table describes common default paths rather than every supported configuration. Framework defaults and backend behavior change over time, so the documentation for the specific version and execution backend should always be checked.

Appendix A examines these toolchains and their quantization conventions in greater detail.

## Quantization Parameters Are a Contract

So far, we have treated scale \\(S\\) and zero-point \\(Z\\) as the two values needed to quantize and reconstruct a tensor. In an actual inference system, these parameters have another important role: they tell every part of the system how to interpret the stored integer codes.

Once \\(S\\) and \\(Z\\) are selected for a tensor, they become part of its representation. The integer codes alone are not enough to recover the original real-valued information. The system must also know the scale and zero-point associated with those codes.

Consider an integer code of 200. Without knowing its scale and zero-point, we cannot determine which real value it represents. With one parameter pair, it might represent a value near 3.0; with another, it might represent a value near 5.0.

The reconstruction formula makes this dependency explicit:

\\[
\hat r=S(q-Z).
\\]

The code \\(q\\) has meaning only in combination with its corresponding \\(S\\) and \\(Z\\).

This is why quantization parameters must travel with the tensor rather than being treated as optional metadata.

In a deployed model, these parameters are stored alongside the quantized tensor:

- **ONNX** attaches scale and zero-point tensors to `QuantizeLinear` and `DequantizeLinear` nodes.
- **TensorFlow Lite / LiteRT** stores quantization parameters in each tensor's quantization field.
- **Compilers** carry quantization parameters in the intermediate representation (IR, Chapter 8) type associated with each value.

The scale is stored as a floating-point number, while the zero-point is stored as an integer compatible with the quantized code representation.

### Why the Parameters Must Match

The parameters form a contract between the tensor and every operation that consumes it.

A kernel reading a tensor must use the exact scale and zero-point associated with that tensor. If it applies the wrong zero-point or uses another tensor's scale, it reconstructs incorrect values even though the stored integer codes themselves are valid.

The resulting error can be particularly difficult to detect because the output may still look numerically plausible. The computation can complete without raising an error, yet produce incorrect results throughout the network.

The same requirement applies when a quantized operation produces a new tensor.

For example, a convolution consumes quantized inputs and weights, performs its internal integer computation, and produces an output. That output has its own scale \\(S_y\\) and zero-point \\(Z_y\\).

Before writing the result into the output tensor, the kernel must convert its accumulated integer result into the output tensor's quantization grid. This conversion is called **requantization**, which Chapter 9 examines in detail.

The important point is that the output cannot simply reuse the input's parameters. Each tensor has its own quantization contract, and every operation must respect the contract of the tensor it reads or writes.

### Reading Parameters from a Saved ONNX Model

An ONNX quantize/dequantize (Q/DQ) graph makes this contract visible in the model file.

The scale and zero-point are stored as initializer tensors referenced by `QuantizeLinear` and `DequantizeLinear` nodes. An initializer is a tensor containing a stored constant value, such as a scale or zero-point, rather than a value calculated dynamically during every inference.

Listing 4.3 reads these initializers from a saved ONNX model and reports the parameters associated with each quantization node.

```python
rows = read_qparams(model)

for op, tensor, scale, zero, dtype, axis in rows:
    print(
        f"{op}: {tensor} "
        f"S={np.array2string(scale, precision=7)} "
        f"Z={np.array2string(zero)}"
    )

    axis_name = axis if axis is not None else "per-tensor"
    print(f"  dtype={dtype} axis={axis_name}")
```
*Listing 4.3 — Read scales, zero-points, dtypes and axes from an ONNX Q/DQ model. Full code: `code/ch04/read_qparams.py`.*

In the running example, the activation node reports:

- Scale: \\(S=0.0290196\\)
- Zero-point: \\(Z=79\\)
- Data type: UINT8
- Quantization: per-tensor

The weight node reports four INT8 scales, zero-points of 0, and axis 0.

These values are not arbitrary numbers stored for documentation. They are the parameters that the inference runtime must use to interpret the corresponding tensors.

For the activation tensor, \\(S=0.0290196\\) and \\(Z=79\\) reconstruct the grid over approximately \\([-2.29255,5.10745]\\), matching the running example developed earlier in this chapter.

The tensor name identifies which tensor the parameters belong to, while the axis indicates whether the parameters apply to the entire tensor or vary along a particular dimension. Chapter 5 examines per-channel and other finer-grained quantization schemes.

### Static and Dynamic Quantization

The parameters can be obtained at different stages of the inference workflow.

In **static quantization**, activation parameters are determined before deployment, typically through calibration (Chapter 12). Once calculated, the scales and zero-points are stored in the model and reused during inference.

In **dynamic quantization**, activation parameters are calculated at runtime from the observed input range. The runtime must examine the input values to determine their range and calculate the corresponding scale and zero-point. This introduces an additional reduction operation for each dynamically quantized tensor.

Weight parameters generally remain fixed because deployed model weights do not change during inference.

Regardless of when the parameters are calculated, the same rule applies: the integer codes must always be interpreted using their corresponding scale and zero-point.

This is the central idea behind treating quantization parameters as a contract. The parameters define the meaning of the stored codes, and every operation in the inference pipeline must preserve that meaning.

PyTorch's eager `torch.ao.quantization.quantize_dynamic` API is marked for migration to torchao's `quantize_` API. Chapter 15 describes the legacy workflow and migration target.

## Summary

This chapter developed the affine mapping used to represent real-valued tensors with integer codes. The key concepts are:

1. **Scale and zero-point define the mapping.** The scale \\(S\\) determines the spacing between adjacent reconstructed values, while the zero-point \\(Z\\) identifies the integer code representing real `0.0`.

2. **The parameters are calculated from the observed range.** For a real range \\([r_{\min},r_{\max}]\\) and integer code range \\([q_{\min},q_{\max}]\\):

   \\[
   S=\frac{r_{\max}-r_{\min}}{q_{\max}-q_{\min}}
   \\]

   \\[
   Z=\mathrm{round}\left(q_{\min}-\frac{r_{\min}}{S}\right).
   \\]

   The real-valued range is extended to include zero before calculating the parameters, and the zero-point is clamped to the valid code range.

3. **Quantization and dequantization perform opposite mappings.** Quantization converts a real value into an integer code:

   \\[
   q=\mathrm{clamp}\left(\mathrm{round}\left(\frac{r}{S}\right)+Z,\ q_{\min},q_{\max}\right).
   \\]

   Dequantization reconstructs the corresponding real value:

   \\[
   \hat r=S(q-Z).
   \\]

   Rounding selects the nearest grid point, while clamping saturates values that fall outside the representable range.

4. **The zero-point guarantees exact representation of real zero.** Real `0.0` maps to integer code \\(Z\\), and dequantizing that code returns exactly `0.0`. This exact-zero invariant is important for zero-padding, ReLU, masks, sparse values and zero-initialized buffers. Its cost is that rounding the zero-point can shift the reconstructed endpoints by up to half a step.

5. **Asymmetric quantization adapts to the observed range.** It allows the zero-point to take the position required by the range, making it useful for distributions that extend farther in one direction than the other, such as non-negative ReLU activations.

6. **Symmetric quantization centers the grid on zero.** For restricted-range INT8, it uses \\([-127,127]\\), with:

   \\[
   S=\frac{\alpha}{127},\qquad Z=0,
   \\]

   where \\(\alpha=\max(\lvert r_{\min}\rvert,\lvert r_{\max}\rvert)\\). This gives an exactly symmetric grid and simplifies integer arithmetic, although it can waste codes when the observed range is strongly asymmetric.

7. **Signedness and symmetry are independent choices.** UINT8 and INT8 describe the available integer codes, while symmetric and asymmetric describe how the real-valued grid is positioned relative to zero. Signed codes can be asymmetric, and unsigned codes can be symmetric.

8. **Symmetric weights simplify W8A8 integer computation.** Setting the weight zero-point to zero eliminates correction terms that would otherwise depend on the activation values. Weight-dependent corrections can be precomputed and folded into the bias, making symmetric weights particularly suitable for optimized integer kernels.

9. **Scale and zero-point form a contract for every quantized tensor.** Every operation must use the parameters associated with the tensor it reads or writes. Static quantization fixes activation parameters before deployment, while dynamic quantization calculates them at runtime.

The next chapter builds on this foundation by applying multiple scale and zero-point pairs to different parts of a tensor, including individual channels, tokens and groups.

## Further Reading

- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Wu, H., Judd, P., Zhang, X., Isaev, M., Micikevicius, P. (2020). *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*. arXiv:2004.09602.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
- ONNX. (2026). *QuantizeLinear and DequantizeLinear Operator Specifications,
  Opset 28*. Documentation.
