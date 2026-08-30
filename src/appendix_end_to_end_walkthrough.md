# Appendix B: End-to-End Quantization Example

## Quantization Workflow

This appendix applies calibration, scale computation, boundary analysis, error estimation, and accuracy comparison to a small model. Chapter references identify the derivation of each method.

---

## Example Model

A 3-layer feedforward classifier:

- **Input:** 4 features (float32)
- **Layer 1:** Linear(4 → 8) + ReLU
- **Layer 2:** Linear(8 → 8) + ReLU
- **Layer 3:** Linear(8 → 2) (output logits)

Total parameters: \\((4 \times 8 + 8) + (8 \times 8 + 8) + (8 \times 2 + 2) = 40 + 72 + 18 = 130\\) weights and biases.

Float32 model size: \\(130 \times 4 = 520\\) bytes.
Quantized parameter size with int8 weights and int32 biases: \\(112 \times 1 + 18 \times 4 = 184\\) bytes, excluding metadata and alignment.

Scale, zero-point, packing, and alignment overhead depends on the deployment format. Chapter 16 describes this overhead for larger models.

---

## Step 1: Calibration

The calibration procedure runs 64 representative inputs through the float32 model. An observer records the activation range at each quantization boundary.

| Boundary | Location | Observed Min | Observed Max | Range |
|---|---|---|---|---|
| B1 | After Layer 1 + ReLU | 0.0 | 3.42 | 3.42 |
| B2 | After Layer 2 + ReLU | 0.0 | 5.17 | 5.17 |
| B3 | After Layer 3 (logits) | -2.83 | 4.61 | 7.44 |

Weight ranges come directly from the trained parameters:

| Layer | Weight Min | Weight Max | Range |
|---|---|---|---|
| W1 | -0.62 | 0.71 | 1.33 |
| W2 | -0.48 | 0.53 | 1.01 |
| W3 | -0.81 | 0.77 | 1.58 |

---

## Step 2: Scale and Zero-Point Computation

The example uses asymmetric uint8 quantization for activations and symmetric int8 quantization for weights. Post-ReLU activations have a lower bound of zero.

**Activation scales:**

| Boundary | \\(S_{\text{act}}\\) | \\(Z_{\text{act}}\\) |
|---|---|---|
| B1 | \\(3.42 / 255 = 0.01341\\) | 0 (min is 0.0) |
| B2 | \\(5.17 / 255 = 0.02027\\) | 0 |
| B3 | \\(7.44 / 255 = 0.02918\\) | \\(\text{round}(2.83 / 0.02918) = 97\\) |

**Weight scales (symmetric, \\(Z = 0\\)):**

| Layer | \\(S_w\\) | \\(S_{\text{acc}} = S_w \times S_{\text{input}}\\) |
|---|---|---|
| W1 | \\(0.71 / 127 = 0.005591\\) | \\(0.005591 \times 0.01 = 0.00005591\\) (input scale assumed 0.01) |
| W2 | \\(0.53 / 127 = 0.004173\\) | \\(0.004173 \times 0.01341 = 0.00005598\\) |
| W3 | \\(0.81 / 127 = 0.006378\\) | \\(0.006378 \times 0.02027 = 0.0001293\\) |

---

## Step 3: Boundary Count

The quantized graph contains the following data-flow boundaries:

1. Input quantized to int8 → **Boundary 0** (input quantization)
2. Layer 1: int8 × int8 → int32 accumulator. Bias added in int32. ReLU in int32. → **Boundary 1**: int32 → int8
3. Layer 2: int8 × int8 → int32 accumulator. Bias added in int32. ReLU in int32. → **Boundary 2**: int32 → int8
4. Layer 3: int8 × int8 → int32 accumulator. Bias added in int32. → **Boundary 3**: int32 → int8 (output)

**Total boundaries: 4** (including input quantization).

Each boundary uses round-to-nearest and introduces rounding error. Linear-ReLU fusion applies ReLU in the int32 accumulator domain before the requantization epilogue, so ReLU adds no separate quantization boundary (Chapter 8).

---

## Step 4: Error Prediction

Using the noise model from Chapter 5 (\\(\text{Var}(\epsilon) = S^2/12\\)):

**Per-boundary rounding noise variance:**

| Boundary | Scale \\(S\\) | \\(\text{Var}(\epsilon)\\) | \\(\sigma\\) |
|---|---|---|---|
| B0 (input) | assume 0.01 | \\(8.33 \times 10^{-6}\\) | 0.0029 |
| B1 | 0.01341 | \\(1.50 \times 10^{-5}\\) | 0.0039 |
| B2 | 0.02027 | \\(3.42 \times 10^{-5}\\) | 0.0059 |
| B3 | 0.02918 | \\(7.10 \times 10^{-5}\\) | 0.0084 |

**Layer 2 output noise estimate:**

Layer 2 has a dot product of width \\(N = 8\\). The output noise from weight quantization alone:

$$\text{Var}(\epsilon_{\text{L2}}) \approx N \times \frac{S_w^2}{12} \times \mathbb{E}[x^2]$$

Assume \\(S_w = 0.004173\\), \\(N = 8\\), and \\(\mathbb{E}[x^2] \approx 1.0\\) for this example:

$$\text{Var}(\epsilon_{\text{L2}}) \approx 8 \times \frac{0.004173^2}{12} \times 1.0 = 8 \times 1.45 \times 10^{-6} = 1.16 \times 10^{-5}$$

Boundary 2 requantization adds \\(\text{Var} = 3.42 \times 10^{-5}\\) under the independent uniform-noise approximation.

**Cumulative noise at the output (rough estimate):**

Summing boundary variances gives a first-order estimate that omits propagation through layer weights:

$$\text{Var}_{\text{total}} \approx 8.33 \times 10^{-6} + 1.50 \times 10^{-5} + 3.42 \times 10^{-5} + 7.10 \times 10^{-5} \approx 1.29 \times 10^{-4}$$

$$\sigma_{\text{total}} \approx 0.0114$$

For output logits spanning [-2.83, 4.61], a standard deviation of 0.011 equals approximately 0.15% of the observed range. Accuracy impact also depends on class margins, so output error must be measured against the evaluation set.

---

## Step 5: Predicted and Observed Error Comparison

The comparison runs the same 64 inputs through the float32 and int8 models. The observed values below illustrate results consistent with the stated assumptions; an actual deployment requires measurements from the specified model and data.

| Metric | Predicted | Observed (typical) |
|---|---|---|
| Output noise \\(\sigma\\) | 0.011 | 0.008 – 0.015 |
| Max output deviation | ~3σ ≈ 0.034 | 0.02 – 0.04 |
| Classification accuracy drop | Model-dependent | 0.1 – 0.3% (illustrative) |

The illustrative observation has the same order of magnitude as the estimate. Differences arise from three omitted effects:

- Signed dot-product terms can produce partial error cancellation.
- Weight and activation quantization errors interact.
- ReLU clips negative perturbations and changes the post-activation error distribution.

**Sanity checks:**
- All zero-points are within [0, 255]: \\(z_{B1}=0\\), \\(z_{B2}=0\\), \\(z_{B3}=97\\). ✓
- Clamp rate on the calibration sample is 0% when min-max observers define the range. ✓
- Predicted \\(\sigma\\) (0.011) roughly matches observed range (0.008–0.015). ✓

---

## Step 6: Outlier Diagnosis Example

Consider a Layer 1 activation channel with a maximum of 50.0 instead of 3.42. The min-max scale becomes:

$$S_{\text{B1}} = 50.0 / 255 = 0.196$$

The B1 noise variance becomes \\(0.196^2 / 12 = 0.0032\\), approximately 213 times the original value. The corresponding boundary-noise standard deviation is \\(\sqrt{0.0032} \approx 0.057\\). Propagated output error and accuracy impact require the downstream weights and evaluation data.

**Diagnosis using the Chapter 13 sequence:**
1. Graph boundaries: 4, as expected. ✓
2. Operator coverage: all linear and ReLU operations use quantized kernels. ✓
3. Scale alignment: the graph contains no elementwise merge that requires scale alignment. ✓
4. Calibration: the maximum-to-99th-percentile ratio is \\(50.0 / 3.1 \approx 16.1\\), which indicates that the maximum consumes a disproportionate part of the range. **Diagnosis: Outlier Explosion (Pattern 1).**
5. Mitigation: a percentile observer with range [0.0, 3.1] clips values above the selected percentile and allocates the quantization grid to the central distribution. Evaluation determines whether this trade-off improves accuracy.

*Canonical category: Distribution Mismatch / Budget Waste, manifesting as Outlier Explosion (Pattern 1, Chapter 13).*

---

## Pipeline Summary

This walkthrough composed every major concept:

| Step | Concept | Chapter |
|---|---|---|
| Calibrate | Observers collect activation ranges | 9 |
| Compute scales | \\(S = \text{range} / (q_{\max} - q_{\min})\\) | 3 |
| Count boundaries | int32 → int8 at each layer output | 6, 7 |
| Predict error | \\(\text{Var}(\epsilon) = S^2/12\\), accumulates across boundaries | 5, 7 |
| Diagnose failure | Check graph → fallbacks → alignment → calibration → sensitivity | 13 |
| Mitigate | Percentile observer, SmoothQuant, or mixed precision | 9, 15, 12, 13 |

The pipeline combines calibration, boundary counting, error estimation, measurement, and diagnosis. The referenced chapters provide the assumptions and deployment constraints for each step.
