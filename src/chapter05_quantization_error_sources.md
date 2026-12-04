# Chapter 5: Quantization Error Sources

This chapter defines the error sources introduced by quantizing weights and activations.

## Error Classification

Quantization introduces three error classes: rounding, clipping, and representation error. Each class has a distinct cause, scale, and mitigation path.

Continuous intervals of real numbers contain infinitely many values, so mapping them into a limited set of 16 or 256 integer codes introduces two types of approximation error: rounding error and clipping error.

```
                   Real Number Line (r)
<=======|===================|===================|========>
     r_min                                    r_max
       |                                        |
       |<------------ In-Range Region --------->|
       |             (Rounding Error)           |
       |                                        |
  [Clipping]                                [Clipping]
 (Values < r_min                           (Values > r_max
  clamped to q_min)                         clamped to q_max)

```

### Rounding Error

Rounding error occurs when a floating-point value falls **inside** the selected min/max range $[r_{\min}, r_{\max}]$, but lies between two discrete representable integer codes. Under round-to-nearest rules, the value is rounded to the closest integer code.

When a value is mapped to its nearest quantization level without clipping, its absolute rounding error is at most half the scale step, $(S/2)$. This bound assumes round-to-nearest quantization and does not apply to values that saturate at the representable boundaries.

### Clipping Error

Clipping error occurs when a floating-point value falls **outside** the representable range $[r_{\min}, r_{\max}]$.

* Any value $r > r_{\max}$ is clamped to $q_{\max}$.
* Any value $r < r_{\min}$ is clamped to $q_{\min}$.

Unlike rounding error, clipping error has no fixed upper bound relative to the quantization step. Once a value exceeds the representable range, it is saturated at the nearest boundary, and its absolute error increases with the distance between the original value and that boundary.

**Example:** 
Consider a representable real-valued interval of $[-1.0, 1.0]$. If an input value reaches $r = 1.5$, it exceeds the upper boundary and clipped to $1.0$. The resulting absolute clipping error is $\vert{}1.5 - 1.0\vert{} = 0.5$, which is drastically larger than typical rounding errors.

---

### The Range–Precision Trade-Off
Quantization engineering requires selecting the real-valued interval $[r_{\min}, r_{\max}]$. 

$$\text{Bit Width } b \text{ is fixed } \implies \text{ Number of integer codes } L=2^b \text{ is constant}$$

These fixed integer codes must be distributed across the selected floating-point interval. As the interval becomes wider, the distance between adjacent representable values increases; as the interval becomes narrower, that distance decreases.

* **Setting a Wide Interval ($[-10, 10]$):** Eliminates clipping errors because outliers fit inside $[r_{\min}, r_{\max}]$. However, spreading 256 codes across a width of 20 forces larger gaps between neighboring codes, causing **larger rounding errors** for typical values.

Accommodates larger magnitudes within the selected range, reducing the risk of clipping for those values. However, distributing a fixed number of codes across a wider interval increases the scale step and the rounding error for typical values.

* **Setting a Narrow Interval ($[-0.5, 0.5]$):** Packs the same 256 codes into a much smaller range, creating smaller gaps between neighboring codes and reducing rounding error for typical values. However, any activation larger than $0.5$ experiences **severe clipping error**.

Decreases the scale step and improves resolution within the selected range. However, values outside that range may be clipped, producing substantially larger errors.



## Rounding Error

Rounding error appears when a real value lies between adjacent grid points and maps to the nearest level.

Consider the range [-1.0, 1.0] quantized to int8 with 256 levels. The step size (Chapter 2) is:

$$S = \frac{2.0}{255} \approx 0.00784$$

Grid spacing equals 0.00784. The value 0.5023 lies between 0.4980 and 0.5059:

$$q = \text{round}\!\left(\frac{0.5023 - (-1.0)}{0.00784}\right) = \text{round}(191.54) = 192$$

$$r' = -1.0 + 192 \times 0.00784 \approx 0.5059$$

The absolute error is:

$$|0.5023 - 0.5059| = 0.0036$$

The worst-case rounding error equals half a step:

$$\text{max rounding error} = \frac{S}{2} \approx 0.0039$$

Within the representable range, rounding error stays bounded by \(S/2\). Finer grids from higher bit-widths or tighter per-channel ranges reduce this error.

*Accuracy pattern: Rounding Noise - gradual degradation from coarse step size.*

### First-Order Quantization-Noise Model

Model rounding as additive noise. For a value \\(r\\), quantization reconstructs \\(\hat{r} = r + \epsilon\\), where \\(\epsilon\\) is rounding error. For neural network weights and activations, values usually lack fixed alignment with grid points, so \\(\epsilon\\) is well approximated by a uniform random variable on \\([-S/2, +S/2]\\).

\\[\text{Var}(\epsilon) = \frac{S^2}{12}\\]

This expression gives a direct noise estimate across bit-widths. For int8 over \\([-1, 1]\\), \\(S = 0.00784\\), \\(\text{Var}(\epsilon) = 5.12 \times 10^{-6}\\), and \\(\sigma \approx 0.0023\\). For int4 over the same range, \\(S = 0.133\\), \\(\text{Var}(\epsilon) = 1.48 \times 10^{-3}\\), and \\(\sigma \approx 0.038\\), about 17x larger noise standard deviation.

For a dot product of \\(N\\) independently quantized terms, output noise variance accumulates as:

\\[\text{Var}(\epsilon_{\text{output}}) \approx N \times \text{Var}(\epsilon_w) \times \mathbb{E}[x^2] + N \times \text{Var}(\epsilon_x) \times \mathbb{E}[w^2]\\]

\\(\epsilon_w\\) and \\(\epsilon_x\\) denote weight and activation rounding errors. \\(\mathbb{E}[x^2]\\) and \\(\mathbb{E}[w^2]\\) denote average squared magnitudes of unquantized activations and weights. Activation magnitude scales weight-noise contribution, and weight magnitude scales activation-noise contribution.

Variance grows linearly with width \\(N\\). The table isolates weight quantization noise with \\(S = 0.00784\\), \\(\sigma = 0.0023\\), and \\(\mathbb{E}[x^2] \approx 1.0\\):

| Dot-product width \\(N\\) | Accumulated \\(\text{Var}\\) | Accumulated \\(\sigma\\) |
| :--- | :--- | :--- |
| 1 | \\(5.12 \times 10^{-6}\\) | 0.0023 |
| 64 | \\(3.28 \times 10^{-4}\\) | 0.018 |
| 512 | \\(2.62 \times 10^{-3}\\) | 0.051 |
| 1024 | \\(5.24 \times 10^{-3}\\) | 0.072 |
| 4096 | \\(2.10 \times 10^{-2}\\) | 0.145 |

Standard deviation rises from 0.0023 for one product to 0.145 at width 4096, over 60x larger. For outputs in \\([-1, 1]\\), 0.145 corresponds to about 15% amplitude, so wide layers show higher quantization sensitivity.

### Quantization Noise as a Diagnostic

Quantization noise is the fidelity loss from mapped values \\(\hat{r} = r + \epsilon\\). This error enters tensor values and propagates through later layers. Per-layer noise metrics guide precision selection, scale calibration, and clipping policy. SQNR and local MSE provide practical estimates of downstream quality impact.

  **SQNR worked example.** For int8 with \\(\sigma_{\text{noise}} = 0.0023\\) and signal standard deviation \\(\sigma_{\text{signal}} = 0.2\\):

  $$\text{SQNR} = 20 \log_{10}\!\left(\frac{0.2}{0.0023}\right) = 20 \log_{10}(87.0) = 20 \times 1.939 = 38.8 \text{ dB}$$

  For int4 with \\(\sigma_{\text{noise}} = 0.038\\):

  $$\text{SQNR} = 20 \log_{10}\!\left(\frac{0.2}{0.038}\right) = 20 \log_{10}(5.26) = 20 \times 0.721 = 14.4 \text{ dB}$$

  A 20 dB threshold is a common practical reference for noticeable degradation. In this example, int8 at 38.8 dB keeps noise far below signal scale, while int4 at 14.4 dB makes noise a large signal fraction. The 24.4 dB gap corresponds to about 16x noise-power difference.

- **To train robustness.** QAT injects simulated quantization noise during training so parameters adapt to deployment precision. The injected term remains representation distortion.

*Quantization noise expresses how much precision a deployment removes while preserving model behavior.*

The uniform-noise model has two limits:

1. **After QAT** (Chapter 11): weights cluster near grid points, pushing rounding errors toward zero and changing the error distribution.
2. **Across layers**: error terms from layer \\(k\\) become part of layer \\(k+1\\) input, creating error-signal correlation that simple independent-noise accumulation omits.

The \\(S^2/12\\) relation is a first-order estimate for comparing quantization configurations and checking observed accuracy shifts against expected noise scale. Deep networks add cross-layer correlations that reduce predictive accuracy of the independent assumption.

> **INSERT DIAGRAM: Error Propagation Through a Multi-Layer Pipeline**
>
> A vertical flow showing four sequential layers:
>
> ```
> Layer 1 input (float) -> [Quantize] -> int8 x int8 matmul -> int32 acc -> [Requant] -> int8 output
>      | rounding error e1                                       | requant error d1
>      v                                                         v
> Layer 2 input = signal + e1 + d1 -> [Quantize] -> ... -> [Requant] -> output
>      | prior errors enter the next layer input; new error e2 adds to them
>      v
> Layer 3 input = signal + accum(e1+d1+e2+d2) -> ...
>      v
> Layer 4 input = signal + accumulated errors from prior layers
> ```
>
> Key annotations:
> - Error budget growth at boundaries: +/-0.004 -> +/-0.012 -> +/-0.03 -> +/-0.06
> - Downstream weights multiply early-layer errors
> - Early-layer errors affect more downstream layers than late-layer errors
> - Callout: Early layers usually have higher quantization sensitivity

---

## Clipping Error

Clipping error appears when a real value lies outside the representable range. The grid spans \\([r_{\min}, r_{\max}]\\), and out-of-range values map to the nearest boundary.

Using [-1.0, 1.0], value 1.7 maps to 1.0. The error is:

$$|1.7 - 1.0| = 0.7$$

With max rounding error 0.0039, this clipping error is about 180x larger. A value 10.0 mapped to 1.0 yields error 9.0, over 2300x larger than max rounding error. Clipping error grows with boundary distance.

Clipping comes from range mismatch. Narrow ranges clamp tails; wide ranges reduce clipping and increase step size, which raises rounding error across the distribution.

This is the Chapter 2 range-resolution trade-off: wider range reduces clipping and coarsens resolution, narrower range improves resolution and clips tails.

*Accuracy pattern: Tail Clipping - sharp failures and outlier sensitivity; mitigated with calibration range tuning or percentile observers.*

---

## Representation Error

Representation error comes from mismatch between data distribution and a uniform quantization grid. It is distribution-level loss rather than a single-value mapping error.

Uniform grids allocate equal spacing across the full range, while model values usually concentrate in a narrow region with sparse tails.

Example: 95% of activations lie in [-0.1, 0.1], and 5% spread across [-1.0, -0.1] and [0.1, 1.0]. Under int8 quantization over [-1.0, 1.0]:

- The full range receives 256 levels with step 0.00784.
- The dense region [-0.1, 0.1] spans 0.2 and receives about \\(0.2 / 0.00784 \approx 26\\) levels.
- 95% of values share 26 of 256 levels, while 230 levels cover sparse regions.

Values remain in range, and per-value rounding error still stays below \\(S/2\\). Grid allocation, however, remains inefficient for the observed distribution. If task behavior depends on fine variation inside [-0.1, 0.1], 26 levels can be too coarse.

Representation error measures that allocation mismatch.

*Accuracy pattern: Distribution Mismatch - mitigated with per-channel scales, groupwise quantization, or non-uniform schemes.*

---

## Comparison of Error Classes

The three error classes differ in cause, magnitude, and mitigation:

| Error Type | Cause | Bounded? | Remedy Direction |
|---|---|---|---|
| Rounding | Value falls between grid points | Yes, by \\(S/2\\) | Use more bits (finer grid) |
| Clipping | Value falls outside the range | Unbounded; grows with distance | Widen the range (with resolution cost) |
| Representation | Uniform grid mismatches non-uniform distribution | Distribution-dependent | Adjust range or use non-uniform quantization |

For quantized accuracy drops, identify the dominant error class first. Range widening reduces clipping and increases step size and allocation waste. Distribution mismatch usually requires per-channel, groupwise, or non-uniform quantization.

Error class selection determines the mitigation path.

---

## Summary

Quantization error appears as rounding, clipping, and representation mismatch. A layer can contain all three at different magnitudes.

For each accuracy regression, classify the dominant source: large-step rounding, narrow-range clipping, or distribution-grid mismatch. That classification maps directly to the correct engineering trade-off.

*Appendix B applies this framework to one model and quantifies layers dominated by rounding, clipping, or representation mismatch.*

**Failure Signals**

- Boundary saturation spikes
- Noisy layer outputs after quantization
- Accuracy drops with unchanged architecture


