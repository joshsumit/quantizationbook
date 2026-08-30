# Chapter 15: SmoothQuant and Activation Outliers

Activation outliers reduce quantization accuracy in transformer layers. This chapter explains SmoothQuant, which redistributes dynamic range from activations into corresponding weights before quantization.

## Activation-to-Weight Range Migration

Channel-level outliers in transformer activations degrade per-tensor resolution. Wider ranges force coarse quantization steps, clipping removes signal, and per-channel activation quantization still carries token-level variation. SmoothQuant addresses this trade by shrinking outlier activation channels and expanding corresponding weight channels while preserving the layer function.

---

## Activation-Weight Quantization Asymmetry

Activations and weights present different quantization difficulty in the same layer. In a typical transformer linear layer:

- **Activations** include extreme outlier channels: 2 out of 512 channels can reach 60 while most stay below 2. The max/median ratio often exceeds 30:1.
- **Weights** stay compact: values are approximately Gaussian, centered near zero, with a per-channel max/median ratio near 3:1 to 5:1.

Weight distributions usually absorb moderate expansion, such as a factor of 5, and still retain useful int8 resolution. Activation outliers already consume most activation range budget.

SmoothQuant exploits this asymmetry by shrinking extreme activations and expanding compact weights. The transformation preserves the same float output and improves quantization behavior.

> **INSERT DIAGRAM: SmoothQuant Before and After - Range Migration**
>
> Two side-by-side histograms showing the same linear layer, before and after SmoothQuant:
>
> ```
> BEFORE SmoothQuant:                         AFTER SmoothQuant:
>
> Activations (X):                            Smoothed Activations (X / s):
> |                    #                      |
> |                    #                      |     #####
> |  #######           #  outlier             |   #########
> |##########         #  channels             |  ###########  <- outliers shrunk
> +----------------------+                     +---------------------
> Range: [-2, 60]  (60:1 ratio)               Range: [-2, 5]  (2.5:1 ratio)
> int8 step: 0.24  <- too coarse              int8 step: 0.027  <- much finer
>
> Weights (W):                                 Scaled Weights (s x W):
> |    ####                                     |       ##
> |  ########                                  |    ########
> | ##########                                 |  ############  <- weights expanded
> +--------------                               +-----------------
> Range: [-0.1, 0.1]  (compact)               Range: [-1.2, 1.2]  (wider, still fine)
> int8 step: 0.00078                          int8 step: 0.0094
> ```
>
> Key annotations:
> - "The output Y = X x W stays identical: division and multiplication cancel"
> - "Activation range shrank 12x -> step size improved 9x"
> - "Weight range grew 12x while weights retained headroom"
> - "Net effect: activations gain resolution while weights absorb the transferred range"

---

## SmoothQuant Scaling Transformation

For a linear layer computing \(Y = XW\), SmoothQuant inserts a per-channel scaling factor \(s\) between the input and the weights.

The transformation preserves output values and changes quantization difficulty:

$$Y = X W = (X \cdot \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \cdot W)$$

Here \(\text{diag}(s)\) is a diagonal matrix with \(s\) on the main diagonal. Multiplication by \(\text{diag}(s)\) scales column \(j\) by \(s_j\), and multiplication by \(\text{diag}(s)^{-1}\) divides column \(j\) by \(s_j\). The operations cancel exactly, so \(Y\) stays identical while quantization properties shift.

Let \(\tilde{X} = X \cdot \text{diag}(s)^{-1}\) and \(\tilde{W} = \text{diag}(s) \cdot W\).

Then \(\tilde{X} \tilde{W} = X W\), so the float computation remains unchanged while tensor ranges change.

For a specific channel \(j\):
- \(\tilde{X}_j = X_j / s_j\): the activation channel divides by \(s_j\)
- \(\tilde{W}_j = W_j \times s_j\): the corresponding weight channel multiplies by \(s_j\)

A larger \(s_j\) shrinks activation channel \(j\) and expands weight channel \(j\), moving range pressure from activations into weights.

---

## SmoothQuant Scaling-Factor Selection

Practitioners choose scaling factor \(s\) to balance quantization difficulty between activations and weights. A common formula:

$$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$$

The parameter \(\alpha \in [0, 1]\) controls migration strength and sets how much difficulty moves from activations into weights.

- \(\alpha\) near 1 emphasizes activation outlier suppression: each activation channel divides by a value near its own maximum, which makes channel ranges more uniform. Weights absorb the corresponding expansion.
- \(\alpha\) near 0 emphasizes weight magnitudes: scaling follows weights more strongly, and activations receive less compression.
- \(\alpha = 0.5\): balanced. Difficulty is split equally between activations and weights.

Typical deployments start near \(\alpha \approx 0.5\), which often works across many transformer families.

---

## SmoothQuant Range-Migration Example

A linear layer with 512 input channels. Channel 137 is an outlier.

**Before smoothing:**
- Activation channel 137: max |value| = 62.0
- All other activation channels: max |value| < 2.0
- Weight channel 137: max |value| = 0.3

Per-tensor activation quantization with range [-62, 62]:
$$S_{\text{act}} = \frac{124}{255} \approx 0.486$$

For normal channels (values in [-2, 2]): usable grid points \(\approx 4.0 / 0.486 \approx 8\). Severe resolution loss.

**After smoothing (\(\alpha = 0.5\)):**

$$s_{137} = \frac{62.0^{0.5}}{0.3^{0.5}} = \frac{7.87}{0.548} \approx 14.4$$

- Smoothed activation channel 137: \(62.0 / 14.4 \approx 4.3\)
- Adjusted weight channel 137: \(0.3 \times 14.4 \approx 4.3\)

Range migration absorbs the activation outlier. Channel 137 now peaks at 4.3, comparable to other channels. The per-tensor activation range shrinks to approximately [-4.3, 4.3]:

$$S_{\text{act}} = \frac{8.6}{255} \approx 0.034$$

For normal channels (values in [-2, 2]): usable grid points \(\approx 4.0 / 0.034 \approx 118\). This is a 15x resolution improvement versus the unsmoothed case.

Weight channel 137 expands from 0.3 to 4.3. Per-channel weight quantization accommodates this range, though step size widens. In this case the original weight range was compact, so int8 capacity remains sufficient.

SmoothQuant commonly targets QKV projections and the first MLP linear layer in each transformer block, where activation outliers dominate. Implementations often fold per-channel scaling into nearby LayerNorm parameters or bias terms, so runtime overhead stays minimal.

*Canonical category: Distribution Mismatch / Budget Waste - SmoothQuant addresses outlier-driven range inflation that wastes quantization grid capacity.*

SmoothQuant carries Calibration Mismatch risk because calibration data provides the per-channel activation scales \(\max(|X_j|)\). Unrepresentative calibration produces mis-scaled \(s\) values and weakens production accuracy.

---

## SmoothQuant Applicability Limits

SmoothQuant assumes *channel-consistent* outliers, where the same channels dominate across tokens. Calibration computes each per-channel scaling factor \(s\) once and applies it to every token.

When outlier locations shift by token, such as channel 137 peaking for token 5 and staying ordinary for token 20, a fixed \(s_{137}\) causes a tradeoff between oversmoothing and undersmoothing. Accuracy then depends on token pattern rather than stable channel structure.

Weights near quantization boundaries can clip after absorbing activation range, so successful migration requires weight headroom.

---

## Function-Preserving Range Redistribution

SmoothQuant preserves the layer function while redistributing dynamic range between operands. Scaling activation channel \(j\) by \(1/s_j\) scales the corresponding weight channel by \(s_j\), so the product stays constant while range budget moves between tensors.

In transformer layers with strong activation outliers, activations carry most range pressure while weights often carry spare range capacity. SmoothQuant compresses activations through division by \(s\) and expands weights through multiplication by \(s\).

This conservation view also defines limits: when weights already span most int8 range, transferred difficulty has little remaining headroom and weight error rises quickly.

*When migration exhausts weight headroom, weights enter Resolution Collapse (the same pattern Chapter 14 describes for activations, now shifted across operands) or Tail Clipping after clamp.*

---

## SmoothQuant Applicability Constraints

SmoothQuant serves specific distribution patterns and fails predictably in three scenarios.

**Scenario 1: Token-varying outlier channels.** Some transformer architectures produce outliers that move across channels by token. A fixed per-channel \(s\) from calibration captures average behavior yet misses token-specific extremes. Symptom: accuracy rises modestly versus unsmoothed quantization and remains far below float16. Diagnostic: compare outlier channel indices across input sequences; when top-5 outlier membership shifts by more than 20%, channel consistency has degraded.

**Scenario 2: Weight saturation.** When a layer already uses most of the int8 weight range, absorbed activation difficulty pushes weight quantization error above tolerance. Symptom: post-smoothing weight error (MSE or max error) rises, and layer output error becomes *worse* than pre-smoothing error. Diagnostic: after applying \(s\), measure per-channel step-size growth and per-channel MSE growth relative to unsmoothed baseline. If expansion exceeds original headroom, SmoothQuant transfers more difficulty than weights can absorb.

**Scenario 3: Extreme alpha sensitivity.** Some models require layer-specific migration strength: alpha = 0.5 can oversmooth weights while alpha = 0.3 can undersmooth activations. This pattern appears when layers carry very different activation-to-weight difficulty ratios. A single global alpha then performs poorly, and per-layer alpha tuning improves results at higher calibration cost.

**Worked example: global vs. per-layer alpha.** Two layers in the same model:

- *Layer A:* activation range [-1, 50] (outlier ratio 50:1), weight range [-0.1, 0.1]. This layer needs aggressive smoothing.
- *Layer B:* activation range [-1, 2] (ratio 2:1), weight range [-0.5, 0.5]. This layer needs light smoothing.

With global \(\alpha = 0.5\):
- Layer A: \(s = 50^{0.5} / 0.1^{0.5} = 7.07 / 0.316 = 22.4\). Smoothed activation max \(= 50/22.4 = 2.23\). Smoothed weight max \(= 0.1 \times 22.4 = 2.24\). Per-tensor activation scale \(= 4.46/255 = 0.0175\) - reasonable.
- Layer B: \(s = 2^{0.5} / 0.5^{0.5} = 1.41 / 0.707 = 2.0\). Smoothed activation max \(= 2/2 = 1.0\). Smoothed weight max \(= 0.5 \times 2.0 = 1.0\). Weight range expands from 0.5 to 1.0, and weight step size doubles from \(1.0/255 = 0.0039\) to \(2.0/255 = 0.0078\). Layer B weights become 2x coarser with little gain because activation quantization already behaves well.

With per-layer tuning, Layer A gets \(\alpha = 0.7\) and Layer B gets \(\alpha = 0.3\):
- Layer A: \(s = 50^{0.7} / 0.1^{0.3} = 18.0 / 0.501 = 35.9\). Smoothed activation max \(= 50/35.9 = 1.39\). Excellent compression.
- Layer B: \(s = 2^{0.3} / 0.5^{0.7} = 1.23 / 0.616 = 2.0\). Smoothed weight max \(= 0.5 \times 2.0 = 1.0\) - similar to global, while Layer A gains much stronger control.

Per-layer alpha tuning adds calibration cost through one alpha value per layer, typically selected by grid sweep, and reduces one-size-fits-all penalties.

When SmoothQuant reaches these limits, next options include weight-only quantization (Chapter 16), which removes activation quantization, and algorithms such as GPTQ and AWQ (Chapter 17), which optimize weight values directly.

*Failure pattern tags: Scenario 1 gives residual Distribution Mismatch along the token dimension. Scenario 2 gives Resolution Collapse or Tail Clipping transferred into weights. Scenario 3 signals layer-level heterogeneity that requires per-layer alpha or an alternate strategy.*

---

## SmoothQuant Operational Principles

SmoothQuant provides a mathematical equivalence: float output stays identical before and after transformation. The method changes value distribution between activations and weights, which changes quantization fidelity.

The core insight is asymmetry: activations carry outlier-driven range pressure, while weights often retain headroom. SmoothQuant migrates difficulty toward the tensor that can absorb it. Under channel-consistent outliers with adequate weight headroom, the method converts a severely quantization-sensitive layer into a stable int8 candidate and preserves model behavior.
