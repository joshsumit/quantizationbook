# Chapter 9: Calibration and Observer Design

In this chapter, we quantize activations by estimating and freezing their runtime ranges.

## Quantization-Parameter Estimation

Scale and zero-point define each quantized domain (Chapter 3), and every quantized computation depends on their values.

Fixed weights allow direct range calculation after training. Activations vary by input, so representative data must estimate their scale and zero-point before deployment.

*Calibration* runs representative data to estimate fixed quantization ranges. An *observer* records the required statistics at each boundary. Together, they determine how well the quantized ranges match production data.

### Static Quantization Parameters

In *static* quantization, deployment begins with fixed quantization parameters. Weight and activation parameters use different estimation methods:

| Component | Values available before inference | Quantization parameters (scale, zero-point) |
|-----------|-------------------------------|---------------------------------------------|
| **Weights** | Weights remain constant after training. | Direct calculation from weight values, followed by int8 storage. |
| **Activations** | Activation values vary with each input. | Estimation from representative calibration data, followed by freezing as constants. |

The model converts and stores weight *values* as int8 before deployment. For activations, calibration calculates and freezes the conversion *parameters*. At inference, hardware applies the stored scale and zero-point to each activation tensor without computing its range.

Static quantization fixes every quantization parameter before inference. Dynamic quantization instead computes activation scales for each input at runtime (Chapter 12).

---

## Calibration Function

### Calibration Boundaries

Chapter 6 defined a *quantization boundary* as a graph location where the numeric domain changes. A linear layer or convolution consumes int8 values, accumulates in int32, and converts its output to the int8 domain expected by the next operator. After fusion, a model typically has about one boundary per layer.

Calibration determines the scale and zero-point for each int32-to-int8 boundary.

### Observer Mechanism

An *observer* attaches to a quantization boundary and records float32 statistics during calibration. Depending on its type, it collects minimums, maximums, histograms, or running averages.

A model with three linear layers has roughly three boundaries. Calibration attaches one observer to each boundary, and each observer produces the scale and zero-point for that domain.

### Fake-Quantization Simulation

During calibration, the model runs in float32. Some workflows insert *fake-quantization nodes* at boundaries so downstream observers measure distributions that include simulated quantization effects.

A fake-quant node rounds and clamps a float32 value to the integer grid defined in Chapter 3, then reconstructs it as float32. The reconstructed value carries the rounding and clipping error described in Chapter 5 while preserving floating-point execution and gradient flow for QAT (Chapter 11).

Without fake quantization, downstream observers measure float32 distributions. With fake quantization, they measure distributions modified by rounding and clamping at earlier boundaries. The resulting scales account for propagated quantization error.

Simple post-training calibration (Chapter 10) often records float32 distributions directly. Workflows that model error propagation use fake-quant nodes to expose downstream observers to quantized distributions.

### The Calibration Process

Calibration follows four steps:

1. **Insertion.** Attach an observer to every quantization boundary and add fake-quant nodes when the workflow models propagated error.
2. **Observation.** Run representative inputs through the float32 model while each observer records range or distribution statistics.
3. **Calculation.** Compute the scale and zero-point for each boundary from its recorded statistics.
4. **Freezing and conversion.** Freeze the parameters, remove temporary observer and fake-quant nodes, and convert the graph to quantized execution.

The calibration dataset provides representative statistics for range estimation and serves a different purpose from training and validation data. Its coverage of the production distribution directly affects deployment accuracy.

---

## Observer Statistics

Observer type determines which statistics define the scale and zero-point, directly affecting quantized-model accuracy.

### Min-Max Observer

A min-max observer tracks the smallest and largest values across calibration inputs and sets the range to \\([x_{\min}, x_{\max}]\\).

Across 100 calibration images, suppose a layer produces values from -0.8 to 47.2, with 47.2 occurring once as an outlier activation. Min-max observation gives:

$$S = \frac{47.2 - (-0.8)}{255} = \frac{48.0}{255} \approx 0.188$$

The step size is 0.188. Since 99.9% of values fall in [-0.8, 3.1], that 3.9-unit interval receives approximately \\(3.9 / 0.188 \approx 21\\) of 256 grid points. The range [3.1, 47.2] receives the other 235 levels despite containing few values.

One outlier sets the tensor scale, leaving approximately 21 levels for common values instead of nearly 256. This allocation reduces resolution across most of the distribution.

*Accuracy pattern: Observer Misfit: min-max observation allocates levels to a sparsely populated tail.*
### Histogram / Percentile Observer

A histogram observer records the observed distribution and sets the range to a target percentile, commonly 99.99% or 99.999%.

For the same layer: the 99.99th percentile falls at 3.1. The observer sets the range to [-0.8, 3.1]:

$$S = \frac{3.1 - (-0.8)}{255} = \frac{3.9}{255} \approx 0.0153$$

The 0.0153 step is more than 12 times finer than the min-max step, giving values in [-0.8, 3.1] all 256 levels.

The observer clips the outlier at 47.2 to 3.1, producing error \\(47.2 - 3.1 = 44.1\\) for one value while preserving finer resolution for the rest.

This applies the rounding-versus-clipping trade-off from Chapter 5: percentile observation accepts controlled tail clipping to reduce representation error across the main distribution.

*Accuracy pattern: Tail Clipping: the observer trades controlled clipping at the extremes for finer resolution in the main distribution.*

### Moving Average Observer

A moving-average observer tracks running averages of minimum and maximum values across calibration batches. This method reduces the influence of an extreme batch while using less distribution detail than a histogram observer.

---

## Observer Freezing

During calibration, observers update their statistics with each batch. *Freezing* stops these updates and makes the current scale and zero-point permanent for each boundary.

Static quantization compiles downstream operations for specific scale and zero-point values. Continued observer updates change those values per input and make tensor codes inconsistent with the compiled domains, producing incorrect and nondeterministic results.

Static quantization requires frozen observers. Dynamic quantization instead recomputes activation scales at runtime under the invariants described in Chapter 12.

*Accuracy pattern: Mutable Domain: observer updates during static inference produce incorrect outputs and nondeterminism.*

---

## Calibration and Validation

Calibration determines quantization parameters from representative inputs and requires no labels. Validation measures task quality on labeled or otherwise scored data from the deployment distribution.

Calibration data must reflect the production input distribution. Differences in image resolution, text length, or domain distribution produce ranges that fit calibration data rather than deployment data. Validation then measures the resulting task quality on labeled or otherwise scored production-like samples.

---

## Detecting Calibration Insufficiency

Small or unrepresentative calibration datasets produce unstable scale parameters. Three tests measure this risk before deployment.

**The variance test:** Run calibration five times with different random subsets of the same size, such as 128 samples, and record each boundary's scale after every run.

Measure scale variability at each boundary as \\(\max(S) / \min(S) - 1\\). Variability above 5% indicates that the sample set has produced an unstable estimate.

**Worked example.** Five calibration runs at one boundary produce scales [0.0501, 0.0498, 0.0515, 0.0492, 0.0505]. The variability, \\(0.0515 / 0.0492 - 1 = 0.047 = 4.7\%\\), falls below 5%, indicating a stable estimate for this boundary.

An unstable set [0.0501, 0.0450, 0.0520, 0.0390, 0.0600] has variability \\(0.0600 / 0.0390 - 1 = 0.538 = 53.8\%\\). At \\(S = 0.060\\), code 127 represents \\(7.62\\); at \\(S = 0.039\\), it represents \\(4.95\\). The calibration subset therefore shifts the clipping boundary from 4.95 to 7.62. Increasing the sample count should reduce this variability.

The 5% heuristic follows from scale error: near the ends of the int8 range, a 5% error can shift values by approximately 13 codes and move the clipping boundary by several steps. The acceptable threshold remains task-dependent.

**The range exceedance test:** Run held-out data through the quantized model. At each boundary, count float values outside the calibrated range and int8 values clamped to \\(q_{\min}\\) or \\(q_{\max}\\).

**Worked example.** A held-out batch produces 50,000,000 activation values. Of these, 50,045 exceed the calibrated range and 48,932 saturate at +/-127. The exceedance rate is \\(50{,}045 / 50{,}000{,}000 = 0.10\%\\), and the saturation rate is \\(48{,}932 / 50{,}000{,}000 = 0.098\%\\). Both meet a 0.1% heuristic threshold.

An exceedance count of 752,000 (1.5%) and saturation count of 738,000 (1.48%) indicate a narrow range. At \\(S = 0.015\\), each clipped value loses at least one step. More diverse calibration samples or a wider percentile threshold can reduce this clipping.

A clipping rate above the task-specific threshold, such as 0.1%, indicates insufficient calibration coverage or an overly narrow observer percentile.

*Accuracy pattern: Calibration Mismatch: calibration data and production data produce different activation ranges.*

**The domain shift test:** Compare activation means and standard deviations at each boundary for calibration and production data. A mean difference above one standard deviation or a standard-deviation ratio above 2 indicates substantial distribution shift.

These tests require forward passes with statistics collection. Running them before deployment detects the calibration drift described in Chapter 13, Pattern 4.

*Accuracy pattern: Calibration Drift: production distributions change after deployment and reduce the validity of fixed scales. Calibration Mismatch describes an initial difference between calibration and production data.*

---

## Summary

> **INSERT DIAGRAM: Calibration Workflow Timeline**
>
> A horizontal timeline showing the calibration process:
>
> ```
> TRAINING PHASE                    CALIBRATION PHASE              DEPLOYMENT PHASE
> (weeks/months)                    (minutes/hours)                (forever)
>                                         |
> Train model    ------------------------> Fuse operators
> in float32                               |
>                                   Insert observers at boundaries
>                                          |
>                                   Run calibration data (100-1000 samples)
>                                          |
>                                   Observers record min/max/histogram
>                                          |
>                                   Freeze observers -> fix (S, Z) per boundary
>                                          |
>                                   Quantize weights ------------> Deploy:
>                                          |                       int8 weights
>                                   Remove observers               fixed scales
>                                                                   quantized graph
> ```
>
> Key annotations:
> - "Calibration uses observers; conversion removes them before deployment"
> - "After freezing, scales become graph constants"
> - "Calibration data should represent production data"

Calibration estimates quantization parameters from observer statistics. Representative data aligns these fixed ranges with production inputs.

Quantized-model evaluation should verify calibration coverage and observer fit. Min-max observation covers every observed value, while outliers can enlarge the step size and reduce resolution. Percentile observation clips selected extremes to provide finer resolution across the main distribution. The model, task, and production data determine the appropriate balance.

**Observer choice guide:**

- **Min-max**: use for bounded distributions with controlled tails; outliers directly set the range.
- **Percentile / histogram**: use for long-tailed activations; tune the percentile to balance clipping and resolution.
- **Moving average**: use to reduce batch-level range variation with moderate tail sensitivity.

Backend capabilities determine whether deployments calibrate activations per tensor, channel, or group. Observer type and granularity together determine the attainable quantization accuracy.

