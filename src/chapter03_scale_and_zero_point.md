# Chapter 3: Scale and Zero-Point

This chapter defines the scale and zero-point parameters that map weights and activations between real values and integer codes.

> **Notation used in this chapter:** \( r \) denotes a real floating-point value; \(q\) denotes a quantized integer; \(S\) (scale) is the real-valued width of one quantization step; \(Z\) (zero-point) is the integer that represents real zero; \( q_{\min}\) and \(q_{\max}\) are the integer endpoints (e.g., 0 and 255 for uint8, or -128 and 127 for int8).

## Affine Mapping Requirements

A quantization grid provides a fixed number of integer levels across a target range. For activations in [-2.3, 5.1], a 256-code grid requires a deterministic mapping from real values to integer codes.

Two parameters define this mapping: *scale*, the real value per integer step, and *zero-point*, the integer code assigned to real zero. Together they form an affine mapping between real numbers and quantized integers. Calibration computes these parameters, and inference uses them in every quantized operation.

---

## Scale

Scale (\(S\)) is the real-valued width of one quantization step, or the distance between adjacent representable values.

Given a real-valued range \([r_{\min}, r_{\max}]\) and an integer range \([q_{\min}, q_{\max}]\):

$$S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}$$

For activations in [-2.3, 5.1] mapped to uint8 [0, 255]:

$$S = \frac{5.1 - (-2.3)}{255 - 0} = \frac{7.4}{255} \approx 0.02902$$

Each integer step represents a real increment of 0.02902. Smaller scale gives finer resolution across a narrower range. Larger scale gives coarser resolution across a wider range. This is the range-precision trade-off from Chapter 2.

---

## Zero-Point

Scale determines spacing, and zero-point (\(Z\)) determines position. A grid with step size 0.02902 can occupy multiple positions on the real line, so zero-point identifies the integer code for real zero.

$$Z = \text{round}\!\left(\frac{-r_{\min}}{S}\right) = \text{round}\!\left(\frac{2.3}{0.02902}\right) = \text{round}(79.26) = 79$$

Round-to-nearest minimizes representation error around zero. Since 79.26 is closer to 79 than 80, the zero-point is 79. Codes below 79 represent negative real values, and codes above 79 represent positive real values.

---

## Affine Quantization Mapping

With \(S\) and \(Z\), the mapping from real values to integers and back is:

**Quantize** (real -> integer):

$$q = \text{clamp}\!\left(q_{\min},\; q_{\max},\; \text{round}\!\left(\frac{r}{S}\right) + Z\right)$$

The \(\text{clamp}(a, b, x)\) function returns \(a\) when \(x < a\), \(b\) when \(x > b\), and \(x\) for values inside the interval. It maps values outside the calibrated range to the nearest endpoint. The examples use round-to-nearest with ties to even, the default in many quantization toolkits.

**Dequantize** (integer -> real):

$$r = S \cdot (q - Z)$$

For the range [-2.3, 5.1], with \(S = 0.02902\) and \(Z = 79\):

**Real value 0.0:**
$$q = \text{round}(0.0 / 0.02902) + 79 = 0 + 79 = 79$$

Dequantized: \(0.02902 \times (79 - 79) = 0.0\). Zero maps to integer 79 and reconstructs exactly.

**Real value 3.7:**
$$q = \text{round}(3.7 / 0.02902) + 79 = \text{round}(127.5) + 79 = 128 + 79 = 207$$

Dequantized: \(0.02902 \times (207 - 79) = 0.02902 \times 128 = 3.715\). The original value is 3.7 and the reconstructed value is 3.715. The difference, 0.015, is the rounding error for this value and stays within one step size of 0.029.

**Real value -2.3:**
$$q = \text{round}(-2.3 / 0.02902) + 79 = \text{round}(-79.26) + 79 = -79 + 79 = 0$$

Dequantized: \(0.02902 \times (0 - 79) = -2.292\). The boundary value reconstructs with a rounding error of 0.008.

---

## Invariant: Zero Must Be Exactly Representable

In the previous example, real 0.0 maps to integer 79 and dequantizes to exactly 0.0. Affine quantization requires this exact-zero mapping because systematic offsets propagate through the graph.

### Accumulation of Systematic Offsets
Consider multiplying an activation tensor by a weight tensor whose real value is zero. In float32, the product is zero. If quantized zero reconstructs as 0.003, each multiply introduces an offset, and thousands of MAC (Multiply-Accumulate) operations accumulate that offset in a dense layer.

### Shift in Non-Linear Boundaries
Nonlinear activation functions such as ReLU use zero as a boundary: negative inputs produce zero and positive inputs pass through unchanged. Zero reconstruction error shifts this boundary, so some inactive neurons emit small signals while some weakly active neurons get suppressed.

### Bias Term Drift
Kernels add bias values directly to accumulation registers. A systematic zero-point error adds a constant offset to each bias operation, and deep stacks compound that offset across layers. Exact-zero mapping is therefore a correctness invariant for affine quantization.

---

## Symmetric vs Asymmetric Quantization

Zero-point choice defines two common quantization modes.

### Asymmetric Quantization

This chapter has used asymmetric quantization. The range is \([r_{\min}, r_{\max}]\), and \(Z\) is selected so zero maps to an integer inside \([q_{\min}, q_{\max}]\). The grid matches the observed data range.

For the running example, range [-2.3, 5.1] gives \(Z = 79\). All 256 levels span observed values.

### Symmetric Quantization

Symmetric quantization sets \(Z = 0\) and centers the range at zero: \([-\alpha, +\alpha]\), where \(\alpha = \max(|r_{\min}|, |r_{\max}|)\).

For the same data, \(\alpha = \max(2.3, 5.1) = 5.1\). The range becomes [-5.1, 5.1], mapped to signed int8 [-128, 127].

$$S = \frac{5.1}{127} \approx 0.04016$$

The step size is 0.04016 versus 0.02902 under asymmetric quantization, so resolution is 38% coarser. The interval from -5.1 to -2.3 lies outside the observed activation support, and about 27% of grid points map to unused values.

**Concrete comparison -- mapping three values through both schemes:**

| Real value | Asymmetric (\(S\) = 0.02902, \(Z\) = 79) | Symmetric (\(S\) = 0.04016, \(Z\) = 0) |
|---|---|---|
| 0.5 | \(q = 96\), \(\hat{r} = 0.493\), error = 0.007 | \(q = 12\), \(\hat{r} = 0.482\), error = 0.018 |
| 1.5 | \(q = 131\), \(\hat{r} = 1.509\), error = 0.009 | \(q = 37\), \(\hat{r} = 1.486\), error = 0.014 |
| 3.0 | \(q = 182\), \(\hat{r} = 2.989\), error = 0.011 | \(q = 75\), \(\hat{r} = 3.012\), error = 0.012 |

Asymmetric quantization gives lower error on these representative values because it allocates all codes to the observed range. Symmetric quantization allocates part of the grid to unused negative space.

Symmetric quantization still matters for compute efficiency because \(Z = 0\) removes correction terms from dot-product arithmetic.

When two quantized values are multiplied and accumulated, let \(q_w = \text{round}(w/S_w) + Z_w\) and \(q_x = \text{round}(x/S_x) + Z_x\). The real-valued dot product \(\sum w_i x_i\) expands to:

$$S_w S_x \left[\sum q_{w_i} q_{x_i} - Z_x \sum q_{w_i} - Z_w \sum q_{x_i} + N \cdot Z_w Z_x\right]$$

The first term, \(\sum q_{w_i} q_{x_i}\), is the accelerated integer dot product. Zero-points add three correction terms:

- \(Z_x \sum q_{w_i}\): vector-scalar multiplication over quantized weights for each output element.
- \(Z_w \sum q_{x_i}\): vector-scalar multiplication over quantized inputs.
- \(N \cdot Z_w Z_x\): constant offset per output element.

These corrections add two vector reductions and one scalar add to each matrix multiply. For a [4096 x 4096] weight matrix, each output row requires sums over 4096 quantized weights and 4096 quantized inputs for each output element at each layer.

### Correction Terms in Practice
Consider a dot product with \(N = 3\), weights \(q_w = [8, -6, 3]\), \(Z_w = 2\), inputs \(q_x = [4, 7, -5]\), and \(Z_x = 1\):

* **Integer Dot Product (Term 1):** \(8 \times 4 + (-6) \times 7 + 3 \times (-5) = 32 - 42 - 15 = -25\)
* **Correction 1:** \(-Z_x \sum q_{w_i} = -1 \times (8 + (-6) + 3) = -1 \times 5 = -5\)
* **Correction 2:** \(-Z_w \sum q_{x_i} = -2 \times (4 + 7 + (-5)) = -2 \times 6 = -12\)
* **Correction 3:** \(N \cdot Z_w \cdot Z_x = 3 \times 2 \times 1 = 6\)
* **Full Resolution:** \(-25 - 5 - 12 + 6 = -36\)

Using only the integer dot product gives -25 instead of -36, an error of about 31% on this output element. At production scale (\(N = 4096\)), correction handling is a central performance concern.

The weight reduction term, \(\sum q_{w_i}\), depends on static parameters and can be precomputed during model compilation. The activation reduction term, \(\sum q_{x_i}\), depends on runtime inputs and is evaluated for each inference pass.

When both zero-points are zero (\(Z_w = 0\), \(Z_x = 0\)), all correction terms disappear and the equation reduces to:

$$S_w S_x \sum q_{w_i} q_{x_i}$$

Hardware then executes the quantized core path with a single multiply-accumulate stream per value pair. This structural simplification drives backend preference for symmetric weight layouts.

Asymmetric quantization improves range fit, while symmetric quantization simplifies arithmetic. Kernel design and precomputation strategy in backends such as FBGEMM, QNNPACK, and TensorRT determine the observed runtime trade-off.

### Symmetric Weights and Asymmetric Activations

Most deployments use a hybrid configuration: symmetric quantization for weights and asymmetric quantization for activations. This is standard in PyTorch quantization, TensorRT, and common mobile backends.

**Weights -> Symmetric.** Trained weight distributions are usually close to symmetric around zero. Setting \(Z_w = 0\) also removes two correction terms in the dot-product expansion: \(Z_w \sum q_{x_i}\) and \(N \cdot Z_w Z_x\). The remaining term, \(Z_x \sum q_{w_i}\), depends on weights only through \(\sum q_{w_i}\), so compilation can precompute it as a constant.

**Activations -> Asymmetric.** ReLU activations occupy \([0, r_{\max}]\). Symmetric mapping would assign half of int8 codes to negative values outside that range, reducing usable resolution. Asymmetric mapping places zero at code 0 for this case and uses the full code budget over \([0, r_{\max}]\). For activations such as GELU or SiLU, the distribution may cross zero, yet asymmetry still often matches observed ranges more closely.

**The net effect.** With \(Z_w = 0\) and \(Z_x \neq 0\), the dot product becomes:

$$S_w S_x \left[\sum q_{w_i} q_{x_i} - Z_x \sum q_{w_i}\right]$$

This leaves one correction term, and \(\sum q_{w_i}\) is precomputed per output channel. Runtime overhead is therefore small.

Appendix B uses this exact setup: asymmetric uint8 activations and symmetric int8 weights. It balances representational precision with compute efficiency.

---

## Scale and Zero-Point Contracts

After calibration, scale and zero-point are fixed constants in the quantized model alongside quantized weights. Every layer, accumulation, and output interpretation depends on these values.

Static quantization uses fixed parameters at inference. Dynamic quantization, covered later, recomputes activation scales per input or batch while weight scales remain fixed. Range estimation quality at calibration time therefore determines downstream error behavior across all inference runs.

---

## Summary

Scale controls resolution. Zero-point anchors the grid at real zero. Together they define the mapping between continuous values and the finite integer set used by quantized execution.

This chapter defined one tensor with one scale and one zero-point. Real models often have channel-wise variation in value distributions, and one global scale can limit precision. Later chapters introduce per-channel and groupwise quantization to assign separate contracts to channels or channel groups.

*Appendix B composes these scale and zero-point computations into a full pipeline, layer by layer, and traces the resulting error to model outputs.*
