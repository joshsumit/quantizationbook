# Chapter 11: Quantization-Aware Training

This chapter covers training-time simulation of quantized weights and activations.

## QAT Motivation

PTQ reaches a structural limit when weight and activation distributions exceed useful int8 resolution. Post-hoc calibration preserves those distributions and their error.

Quantization-aware training (QAT) includes quantization effects during training so the model can adapt to the target representation.

---

## Fake Quantization

QAT simulates quantization during training. At each future quantization boundary, including weight tensors and activation boundaries, it inserts a *fake quantization* node in the forward pass.

A fake quantization node does the following:

1. Takes a floating-point input value.
2. Quantizes it to the nearest int8 grid point.
3. Dequantizes it back to floating-point.

The output remains floating-point, but it equals an int8-representable value. The forward pass therefore experiences quantized values while training still uses floating-point computation for gradient flow.

Consider a weight value of 0.3021 with scale \(S = 0.00784\). Fake quantization maps it to the nearest grid point:

$$q = \text{round}(0.3021 / 0.00784) = \text{round}(38.54) = 39$$
$$\hat{r} = 39 \times 0.00784 = 0.3058$$

The value 0.3021 becomes 0.3058 in the forward pass. The simulated quantization error is 0.0037. The loss, optimizer updates, and gradients all reflect that error.

During training, the model shifts weights toward grid-aligned values that reduce quantization-affected loss.

---

## The Straight-Through Estimator

Rounding in fake quantization is non-differentiable. Its gradient is zero almost everywhere and undefined at grid boundaries. A zero gradient would block learning through fake-quant nodes.

The *Straight-Through Estimator* (STE) replaces the rounding gradient with the identity in backpropagation. The forward pass keeps real rounding, while the backward pass propagates gradients as if rounding were identity.

STE therefore uses a surrogate gradient: the true step-function derivative remains zero between grid points, but backpropagation uses a usable approximation.

### STE Gradient Approximation

STE provides a practical descent direction even with approximate gradient magnitude. Repeated updates move values across grid boundaries, changing quantized outputs and loss.

Formally, STE replaces:

$$\frac{\partial \text{round}(x)}{\partial x} = 0 \quad \text{(true but unusable)}$$

with:

$$\frac{\partial \text{round}(x)}{\partial x} \approx 1 \quad \text{(approximate but useful)}$$

Quantized forward values define the loss \(L\), so \(\partial L / \partial \hat{w}\) is exact for that forward path. STE only approximates the chain-rule link from \(\hat{w}\) to \(w\). Because forward quantization error stays within \(S/2\), this approximation usually yields a stable descent signal.

Many implementations use a *clipped STE*: gradients pass inside the representable range and become zero for saturated values clamped to \(q_{\min}\) or \(q_{\max}\).

### STE Worked Example

Consider one weight \(w = 0.34\) with scale \(S = 0.1\) and loss gradient \(\partial L / \partial y = -0.5\) (the update should increase output).

**Forward pass:**
$$\hat{w} = \text{round}(0.34 / 0.1) \times 0.1 = \text{round}(3.4) \times 0.1 = 3 \times 0.1 = 0.30$$

**Backward pass (true gradient):**
$$\frac{\partial \hat{w}}{\partial w} = 0 \quad \Rightarrow \quad \frac{\partial L}{\partial w} = -0.5 \times 0 = 0$$

**Backward pass (STE):**
$$\frac{\partial \hat{w}}{\partial w} \approx 1 \quad \Rightarrow \quad \frac{\partial L}{\partial w} \approx -0.5 \times 1 = -0.5$$

**Weight update** (learning rate \(\eta = 0.01\)):
$$w \leftarrow 0.34 - 0.01 \times (-0.5) = 0.34 + 0.005 = 0.345$$

After this update, \(w = 0.345\), so fake quantization still returns 0.30 because \(\text{round}(0.345/0.1) = 3\). Additional updates can move \(w\) past 0.35, the boundary between grid points 3 and 4:

$$\hat{w} = \text{round}(0.35 / 0.1) \times 0.1 = 4 \times 0.1 = 0.40$$

At that boundary crossing, the quantized weight jumps from 0.30 to 0.40 and loss changes accordingly.

---

## Fixed vs Learned Quantization Parameters

In standard QAT, scale and zero-point come from observers rather than gradient updates. An observer, as described in Chapter 9, tracks running statistics such as min/max or histogram and updates \(S\) and \(Z\) from those statistics.

Standard QAT therefore learns weight placement through STE while the quantization grid spacing and offset come from observed ranges.

For int8, 256 levels usually make grid placement less sensitive. For int4 (16 levels) and int2 (4 levels), grid placement strongly affects loss because small scale changes can remap many values.

**Learnable fake quantization** treats \(S\) and \(Z\) as trainable parameters with `requires_grad=True`. Backpropagation then updates both weights and quantization parameters.

| Aspect | Standard (observer-derived \(S\), \(Z\)) | Learnable (\(S\), \(Z\) as parameters) |
|---|---|---|
| Scale/zero-point source | Computed from running statistics | Learned via gradient descent |
| What gradients update | Weights only (via STE) | Weights *and* quantization parameters |
| Grid placement | Fixed by data statistics | Optimized for task loss |
| Stability | High - observer statistics are smooth | Requires careful learning-rate tuning for \(S\), \(Z\) |
| Best for | int8 QAT (grid is fine enough) | int4 / int2 QAT (grid placement strongly affects accuracy) |

**When to use which.** Use standard observer-derived QAT as the default for int8. Use learnable quantization parameters when int4 accuracy remains below target.

In PyTorch, these are `FakeQuantize` (observer-derived) and `LearnableFakeQuantize` (gradient-learned). Other frameworks provide equivalent modules.

---

## STE Limitations

STE has a blind spot at clamping boundaries.

When a value exceeds representable range and clamps to a boundary, the true local gradient with respect to that input is zero because boundary output stays constant. STE still propagates gradient as identity, so it misses explicit saturation signaling.

Training still reduces saturation through loss feedback, but this signal arrives indirectly and often converges more slowly when clamp rate is high.

For that reason, teams commonly run QAT as fine-tuning on a pre-trained model. Pre-trained weights start near workable ranges, and QAT aligns them to quantization grids.

---

## QAT Outputs

After QAT, weight and activation distributions usually shift in measurable ways:

- Weight values cluster closer to grid points.
- Per-channel weight ranges tighten, reducing outlier-driven scale expansion.
- Activation distributions become more bounded, reducing clipping pressure.

**QAT vs failure patterns:**

- *Cumulative Rounding Noise*: QAT trains under repeated quantization projections, so the model learns parameters that preserve signal under repeated rounding.
- *Tail Clipping*: QAT reduces saturation by pushing values toward representable ranges.
- *Distribution Mismatch / Budget Waste*: QAT shrinks outliers and tightens per-channel ranges, reducing wasted codes.
- *Calibration Mismatch*: QAT still depends on representative fine-tuning data.

Weight histograms typically show smoother continuous structure before QAT and stronger grid-point clustering after QAT.

### Worked Example: Same Weight, PTQ vs QAT

Trace one weight through PTQ and QAT.

**Setup.** A layer uses per-channel symmetric int8 scale \(S_w = 0.015\), and one float32 weight is \(w = 0.052\).

**PTQ (passive).** The weight rounds to the nearest grid point:

$$q = \text{round}\!\left(\frac{0.052}{0.015}\right) = \text{round}(3.467) = 3 \qquad w_{\text{PTQ}}' = 3 \times 0.015 = 0.045$$

PTQ error is \(|0.052 - 0.045| = 0.007\), which is \(47\%\) of one step.

**QAT (active).** During fine-tuning, optimization can move the weight toward a better grid location. If it shifts to \(w = 0.046\):

$$q = \text{round}\!\left(\frac{0.046}{0.015}\right) = \text{round}(3.067) = 3 \qquad w_{\text{QAT}}' = 3 \times 0.015 = 0.045$$

QAT error becomes \(|0.046 - 0.045| = 0.001\).

If code 4 gives lower task loss, the optimizer can move the weight to \(w = 0.059\):

$$q = \text{round}\!\left(\frac{0.059}{0.015}\right) = \text{round}(3.933) = 4 \qquad w_{\text{QAT}}' = 4 \times 0.015 = 0.060$$

Error remains small: \(|0.059 - 0.060| = 0.001\).

**The point.** PTQ accepts the original location and its rounding error. QAT moves parameters so quantized locations yield lower task loss with smaller rounding error.

On quantization-sensitive models, this process often reduces the PTQ accuracy gap, subject to task and backend.

Weight fake quantization commonly uses per-channel granularity, while activation fake quantization often uses per-tensor granularity, aligned with deployment backend support.

---

## Training Cost

QAT requires:

- Access to training pipeline and infrastructure
- A representative training or fine-tuning dataset
- Additional training epochs, often about 10-30% of original training budget for fine-tuning
- Model changes that insert fake-quant nodes

Compute cost can be substantial. Models with unavailable training data, proprietary training recipes, or exhausted compute budgets usually lack resources for QAT.

Concrete examples: a ResNet-50 trained in 2 hours may need about 30 minutes of QAT fine-tuning; a BERT-base trained in 4 days may need about 8-12 hours; a 70B LLM trained for months makes QAT operationally difficult.

If PTQ misses target and full QAT cost is too high, advanced post-training methods such as GPTQ and AWQ (Chapter 17) offer an intermediate path.

QAT is therefore a targeted tool for models where PTQ reaches its structural limit.

---

## End-to-End QAT Example

Trace QAT through a minimal two-layer network with ReLU and one input.

**Setup:** Input \(x = [1.0, -0.5]\). Layer 1 weights: \(W_1 = \begin{bmatrix} 0.72 & -0.41 \\ 0.33 & 0.89 \end{bmatrix}\), bias \(b_1 = [0.1, -0.2]\). Layer 2 weights: \(W_2 = \begin{bmatrix} 0.55 & -0.28 \end{bmatrix}\), bias \(b_2 = [0.05]\). Scale \(S = 0.01\) for all quantization points (simplified). Target output: \(y_{\text{target}} = 0.6\).

**Step 1: Floating-point forward pass (reference path).**

Layer 1 output: \(h = W_1 x + b_1 = [0.72(1.0) + (-0.41)(-0.5) + 0.1,\; 0.33(1.0) + 0.89(-0.5) + (-0.2)] = [1.025, -0.315]\)

After ReLU: \([1.025, 0.0]\)

Layer 2 output: \(y = 0.55(1.025) + (-0.28)(0.0) + 0.05 = 0.614\)

Loss (MSE): \((0.614 - 0.6)^2 = 0.000196\)

**Step 2: QAT forward pass (with fake quantization).**

Each weight is fake-quantized: \(\hat{w} = S \cdot \text{round}(w / S)\).

\(\hat{W}_1 = \begin{bmatrix} 0.72 & -0.41 \\ 0.33 & 0.89 \end{bmatrix}\) (already on grid points for \(S = 0.01\))

Layer 1 output before ReLU: \([1.025, -0.315]\). After activation fake quantization: \([1.03, -0.32]\). After ReLU: \([1.03, 0.0]\).

Layer 2 with fake-quantized weights: \(y = 0.55(1.03) + (-0.28)(0.0) + 0.05 = 0.6165\). Fake-quantized output: \(0.62\).

QAT loss: \((0.62 - 0.6)^2 = 0.0004\), higher than float loss because quantization adds error.

**Step 3: Backward pass with STE.**

The gradient \(\partial L / \partial y = 2(0.62 - 0.6) = 0.04\) flows backward. STE propagates gradient through fake-quant nodes, and the optimizer updates weights to reduce quantization-affected loss.

**Step 4: After many iterations.**

Weights move to values that improve post-fake-quant output. The final distribution differs from the floating-point optimum because optimization targets quantized inference quality.

This is the core QAT outcome: weights optimized for *post-quantization* accuracy.

---

## Summary

PTQ observes existing distributions and calibrates ranges. QAT trains with quantization in the loop so the model learns distributions that fit deployment constraints.

Choose between PTQ and QAT by measured accuracy after int8 quantization. If PTQ meets target, use PTQ. If PTQ misses target and structural signals from Chapter 10 appear, QAT can reshape distributions at added training cost.

### QAT Is Static Quantization

PTQ and QAT both produce statically quantized deployment graphs. They differ in how they determine quantization parameters.

- **PTQ** derives parameters after training through calibration (Chapter 9-10).
- **QAT** optimizes parameters during training through fake quantization (this chapter).

In both cases, deployment uses int8 weights with fixed activation scales and zero-points, so runtime range estimation stays fixed.

QAT is rarely paired with dynamic quantization because their assumptions differ. QAT optimizes for fixed boundary scales, while dynamic quantization recomputes scales per input.

If a workflow includes QAT, expect static quantization at deployment.

**Failure Signals**

- Quantized validation remains unstable after fine-tuning
- Clamp rate stays high in fake-quant layers
- Accuracy drops during transition from fake-quant simulation to real quantized inference

