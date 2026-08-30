# Chapter 2: Quantization Grids and Representational Limits

This chapter defines quantization as a mapping from real-valued activations to a fixed integer grid.



---

## The Grid

Quantization maps a continuous real-valued distribution to a finite, uniformly spaced code set. Bit width sets the number of codes, and the selected real range sets the spacing between adjacent codes. Rounding assigns each real value to one available code, so multiple nearby values can share one representation.


Assume a neural-network layer has an operational range of \\([-1.0, 1.0]\\). Uniform 8-bit quantization produces 256 codes numbered from 0 to \\(L-1\\), where `L - 1 = 255`.

The mapping from a real value \\(r\\) to an integer code \\(q\\) uses scaling and rounding.

The quantization equation is:

\\[q = \text{round}\!\left(\frac{r - r_{\min}}{\Delta}\right)\\]

The reconstruction equation maps the integer code back to an approximate real value \\(r'\\).

\\[r' = r_{\min} + q \cdot \Delta\\]

Tracing two nearby values with \\(r_{\min} = -1.0\\) and \\(\Delta \approx 0.007843\\) shows the grid behavior.

For `r = 0.3021`, the mapping gives:

\\[q = \text{round}\!\left(\frac{0.3021 - (-1.0)}{0.007843}\right) = \text{round}\!\left(\frac{1.3021}{0.007843}\right) = \text{round}(166.02) = 166\\]

\\[r' = -1.0 + (166 \times 0.007843) = -1.0 + 1.301938 = 0.301938 \approx 0.3019\\]

For the nearby value `r = 0.3058`, the same mapping gives:

\\[q = \text{round}\!\left(\frac{0.3058 - (-1.0)}{0.007843}\right) = \text{round}\!\left(\frac{1.3058}{0.007843}\right) = \text{round}(166.49) = 166\\]

\\[r' = -1.0 + (166 \times 0.007843) = 0.3019\\]

The first value reconstructs to approximately `0.3019`, with an error of about `0.0002`. The second value also maps to code 166 because the difference between `0.3021` and `0.3058` is smaller than one grid step. Downstream layers therefore receive the same reconstructed value for both inputs.

---

### Worked Example: One Range, Three Outcomes

This example shows three outcomes on one uniform grid: ordinary rounding, maximum in-range rounding error, and out-of-range clipping.

An activation layer has a data range of \\([-1.2, 1.0]\\). Asymmetric 8-bit quantization maps this range to unsigned integer codes from 0 to 255.

The uniform grid scale \\(S\\) and integer zero-point \\(Z\\) follow the standard asymmetric derivation.

\\[S = \frac{r_{\max} - r_{\min}}{255} = \frac{1.0 - (-1.2)}{255} = \frac{2.2}{255} \approx 0.008627\\]

\\[Z = \text{round}\!\left(\frac{0 - r_{\min}}{S}\right) = \text{round}\!\left(\frac{1.2}{0.008627}\right) = \text{round}(139.09) = 139\\]

In this configuration, integer code 139 represents the real value `0.0`. Integer code 0 maps to `-1.2`, and integer code 255 maps to `1.0`.

For an in-range activation \\(r = 0.37\\), the scale-and-offset mapping gives

\\[q = \text{round}\!\left(\frac{r}{S}\right) + Z = \text{round}\!\left(\frac{0.37}{0.008627}\right) + 139 = \text{round}(42.88) + 139 = 43 + 139 = 182\\]

Reconstructing the code gives

\\[r' = (q - Z) \times S = (182 - 139) \times 0.008627 = 43 \times 0.008627 = 0.370961 \approx 0.3710\\]

The absolute representation error is \\(|0.37 - 0.3710| = 0.0001\\). A uniform grid has a maximum rounding error of half a step.

\\[\text{Maximum Rounding Error} = \frac{S}{2} = \frac{0.008627}{2} \approx 0.004313\\]

The reconstructed value stays within that bound.

For an out-of-range activation \\(r = 1.5\\), the mapping equation yields

\\[q = \text{round}\!\left(\frac{1.5}{0.008627}\right) + 139 = \text{round}(173.87) + 139 = 174 + 139 = 313\\]

An unsigned 8-bit register stores values up to 255, so `313` exceeds the representable range. Hardware clamps the value to boundary code 255.

Converting this clamped code back to a real approximation yields

\\[r' = (255 - 139) \times 0.008627 = 116 \times 0.008627 = 1.000732 \approx 1.0\\]

The outlier error is \\(|1.5 - 1.0| = 0.5\\), which is 5,000 times larger than the in-range rounding error above. The grid maps out-of-range values to boundary codes; this effect is *clipping error*.

The grid assigns 256 representable points uniformly across the selected range. This spacing enables efficient integer matrix multiplication, and calibration sets the range to balance in-range rounding error against boundary clipping error.

---

## The Range-Precision Trade-Off

Step size depends on the selected real range and bit width. For INT8, the same 256 codes produce larger steps as the range widens.

If the baseline range \\([-1.0, 1.0]\\) expands to \\([-10.0, 10.0]\\), the uniform step size becomes

\\[\Delta = \frac{10.0 - (-10.0)}{255} = \frac{20.0}{255} \approx 0.078431\\]

Widening the range by a factor of ten increases step size by a factor of ten. Values such as `0.3021` and `0.3500` then occupy fewer distinct code intervals. This is the range-precision trade-off: wider coverage and lower local resolution.

For 4-bit processing, the code count is 16. Mapping `[-1.0, 1.0]` across 16 uniform levels gives

\\[\Delta = \frac{1.0 - (-1.0)}{16 - 1} = \frac{2.0}{15} \approx 0.133333\\]

The 16 representable real values are

`-1.0`, `-0.8667`, `-0.7333`, `-0.6000`, `-0.4667`, `-0.3333`, `-0.2000`, `-0.0667`, `0.0667`, `0.2000`, `0.3333`, `0.4667`, `0.6000`, `0.7333`, `0.8667`, `1.0`.

The gap between `0.0667` and `0.2000` is `0.1333`. Values such as `0.08`, `0.12`, and `0.15` can map to one code in this INT4 configuration, which reduces numerical distinctions available to the layer.

---

## Information Loss

Quantization error follows the mapping and the value distribution, so it differs from independent Gaussian noise. It produces a structured loss of numerical detail.

When distinct floating-point values map to one grid coordinate, later layers receive identical inputs for those values. Learned transformer parameters can use those small differences to route attention and compute token probabilities, so quantization can shift decision boundaries learned in high-precision space.

Low-precision hardware executes the network with grid-reconstructed values. Accuracy depends on how the quantization step compares with the numerical distinctions encoded by the weights. Effective mappings preserve those distinctions while delivering the throughput and memory gains of integer execution.

> **INSERT DIAGRAM: The Range-Precision Trade-Off**
>
> Three side-by-side number-line diagrams, all using int8 (256 levels), showing the same activation distribution (bell curve centered near 0) under three range choices:
>
> ```
> Panel A: Range [-1, 1] - "Tight range"
>   - Grid points densely packed (step = 0.0078)
>   - Bell curve fits perfectly inside the range
>   - No clipping, high precision
>   - Label: "[OK] Best case: range matches distribution"
>
> Panel B: Range [-10, 10] - "Too wide"
>   - Grid points spread apart (step = 0.078)
>   - Bell curve occupies only ~10% of the grid
>   - No clipping, but ~230 of 256 codes are wasted in empty tails
>   - Label: "[X] Wasted resolution: most codes represent values that never appear"
>
> Panel C: Range [-0.5, 0.5] - "Too narrow"
>   - Grid points very dense inside range (step = 0.0039)
>   - Tails of the bell curve extend past +/-0.5 and are clipped
>   - High precision inside, but values outside are crushed to boundary
>   - Label: "[X] Clipping: tail values destroyed"
> ```
>
> Annotate: "Fundamental trade-off (Ch.5, Ch.9): widen the range and lose precision, or narrow it and clip outliers."

---

## Summary

Quantization executes neural-network operations on a finite grid of uniformly spaced values. Selected boundaries and bit width determine the distance between adjacent codes.

Engineering evaluation checks whether the selected step preserves distinctions required for accurate predictions. A suitable step improves compute efficiency and memory use while preserving accuracy. An unsuitable step alters internal representations and reduces accuracy, so teams track these effects across layers.

---

## Key Terms

These definitions establish technical vocabulary for the rest of the book. The table maps each term to its role in execution and to the chapter that develops it.

| Term | Meaning | Chapter Reference |
|---|---|---|
| **Grid** | The fixed, finite set of representable integer levels determined by bit-width (e.g., 256 levels for 8-bit quantization). | Ch. 2 |
| **Scale (S / \\(\Delta\\))** | The uniform step size between adjacent grid points used to map real floating-point values to integers and vice versa. | Ch. 3 |
| **Zero-point (Z)** | An integer offset that aligns the integer grid's zero marker with the true real-valued zero. | Ch. 3 |
| **Boundary** | A structural intersection in the model graph where quantization parameters (scale, zero-point) change. | Ch. 6 |
| **Domain** | The mathematical triple (Scale, Zero-point, Bit-width) that defines how an integer tensor is interpreted. | Ch. 6 |
| **Requantization** | The process of downscaling a wide \\(\text{INT32}\\) accumulator sum back into a standard \\(\text{INT8}\\) layout. | Ch. 7 |
| **Fusion** | The compilation technique that merges consecutive operators (e.g., MatMul + Bias + ReLU) into one execution kernel. | Ch. 8 |
| **Observer** | A diagnostic module inserted during calibration to track the statistical dynamic range of activations. | Ch. 9 |
| **Accumulator** | A high-precision hardware register (typically \\(\text{INT32}\\)) used to safely sum partial matrix products without overflow. | Ch. 6 |
| **Calibration** | Running a representative validation dataset through the network to determine activation scale factors. | Ch. 9 |
