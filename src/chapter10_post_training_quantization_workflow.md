# Chapter 10: Post-Training Quantization Workflow

In this chapter, we quantize weights and activations after training is complete.

## Post-Training Strategy

*Post-training quantization* (PTQ) maps a trained floating-point model to low-precision weights and operations. Calibration estimates activation parameters, and conversion applies the resulting quantization configuration without further optimization.

---

## End-to-End PTQ Process

PTQ follows seven steps:

1. **Load a trained floating-point model.** Keep its optimized weights fixed.
2. **Fuse operators** according to backend support (Chapter 8), reducing requantization boundaries.
3. **Insert observers** at the remaining boundaries in the fused graph (Chapter 9).
4. **Run calibration data** while observers collect activation statistics.
5. **Freeze observers** to produce a final scale and zero-point for each boundary.
6. **Quantize weights** to int8 or int4 with per-tensor or per-channel scales calculated from their values.
7. **Replace floating-point operators** with backend-supported quantized operators.

This post-processing workflow maps fixed weights to their nearest grid points and requires no gradient computation.

### Deployed Model

After PTQ, the model stores integer weights and fixed activation scales and zero-points. Each graph boundary references its quantization constants during inference.

**Concrete memory layout.** A layer with [4096 x 4096] weights under per-channel int8 quantization:

- Weight data: \\(4096 \times 4096 \times 1\\) byte = 16 MB (int8)
- Scale metadata: 4096 scales (one per output channel) x 2 bytes (float16) = 8 KB
- Per-layer footprint: 16.008 MB
- Compared to float32: \\(4096 \times 4096 \times 4\\) bytes = 64 MB
- Compression: \\(64 / 16.008 \approx 4.0\times\\)

For a 24-layer model, the weights require \\(24 \times 16.008 \approx 384\\) MB and the scales require 192 KB. The float32 weights require \\(24 \times 64 = 1{,}536\\) MB. Scale metadata adds 0.05% to the quantized weight storage.

During inference, hardware converts activations to int8 with stored constants and executes the quantized operation. Static quantization omits runtime range scans because calibration and conversion determine the parameters in steps 3-6.

Conversion removes the observers from steps 3-5 and retains their calculated constants in the deployed graph.

---

## PTQ Preserves Trained Distributions

PTQ calculates quantization ranges from trained weight and activation distributions. It supports deployment when training infrastructure or data is unavailable, and its accuracy depends on how well those fixed distributions fit the target grid. QAT instead adapts distributions during training (Chapter 11).

**Worked example: distribution-limited resolution.** Consider a layer with 4096 output channels. The ranges of 4095 channels fall in [0.01, 0.05], a width of 0.04. One outlier channel spans [0.01, 5.2], a width of 5.19. Under per-channel int8 quantization:

- Normal channels: step size \\(= 0.04 / 255 \approx 0.000157\\)
- Outlier channel: step size \\(= 5.19 / 255 \approx 0.0204\\), approximately 130 times larger

A weight of 0.03 in a normal channel maps to code \\(\text{round}((0.03 - 0.01) / 0.000157) = 127\\), with error \\(< 0.000079\\). In the outlier channel, it maps to code \\(\text{round}((0.03 - 0.01) / 0.0204) = 1\\) and reconstructs as \\(0.01 + 1 \times 0.0204 = 0.0304\\), with error 0.0004. A weight of 0.035 also maps to code 1 in the outlier channel, while the normal channel maps 0.030 and 0.035 to distinct codes 127 and 159.

PTQ retains this distribution. QAT (Chapter 11) can move the outlier channel toward a tighter range during training and reduce its step size.

---

## PTQ Applicability

PTQ works well under three conditions:

- **Compact weight distributions.** Weights cluster near zero with similar per-channel ranges, such as ratios from 3:1 to 5:1, preserving useful resolution in each channel.
- **Bounded activation distributions.** Min-max or percentile observers cover meaningful activation values with limited range expansion.
- **Supported fusion patterns.** Backend fusion of chains such as Conv-BN-ReLU reduces the boundary count (Chapter 8).

Many vision CNNs meet these conditions. ResNet-50, MobileNet, and EfficientNet can often maintain top-1 accuracy within one percentage point under int8 PTQ with representative calibration. Batch normalization and ReLU contribute to compact, bounded distributions in these architectures.

---

## PTQ Accuracy Limits

PTQ loses accuracy when model distributions require more resolution than the target grid provides.

Consider weight channels with values 50 times larger than the median. Under per-tensor quantization, the extreme channel sets the scale and reduces resolution in other channels. Per-channel quantization isolates the ranges, although the extreme channel may still have a step size too large for the distinctions required by the model.

Activation channels show the same effect. If some channels reach 60.0 while others peak below 2.0, outliers set the per-tensor scale and leave few representable levels for common channels, producing the representation error described in Chapter 5.

In both cases, the calibrated scales accurately describe distributions that fit an int8 grid poorly.

When existing distributions exceed the useful resolution of the target grid, distribution shaping (Chapter 15) or QAT (Chapter 11) can improve accuracy by changing those distributions.

**Per-layer sensitivity analysis.** Quantize one layer at a time while retaining floating-point execution elsewhere, measure the accuracy change, and rank layers by their contribution. In many models, three to five layers account for most PTQ accuracy loss.

> **INSERT DIAGRAM: Per-Layer Sensitivity Analysis (Bar Chart)**
>
> A horizontal bar chart for a 24-layer model:
>
> ```
> Layer  | Accuracy drop from quantizing this layer alone to int8
> -------|---------------------------------------------------------
>   1    | ##############  1.4%     <-- first layer (large impact)
>   2    | ####  0.4%
>   3    | ##  0.2%
>  4-20  | #  0.05% each             <-- middle layers (small impact)
>  21    | ###  0.3%
>  22    | ##  0.2%
>  23    | ###########  1.1%         <-- near-output layer (large impact)
>  24    | ################  1.6%    <-- output layer (largest impact)
> ```
>
> Annotations:
> - Highlight that ~3 layers (1, 23, 24) account for >70% of total accuracy loss
> - Label these as "keep in FP16" candidates (mixed precision, Chapter 12)
> - Show that the middle layers (4-20) have low measured sensitivity
> - Add callout: "Sensitivity analysis identifies candidates for mixed precision"

Input layers can show high sensitivity because their errors propagate through subsequent layers (Chapter 5). Output-layer errors directly affect final predictions.

When a few layers dominate error, mixed precision can retain those layers in float16 and quantize the rest (Chapter 12). Error distributed across many layers indicates a broader distribution or representation constraint.

Heuristic signals of distribution-limited PTQ accuracy depend on the backend and task:
- Top-line metric drop above approximately 2-3% after representative calibration
- Per-channel weight range ratio (maximum / median) above approximately 10
- Activation channels with persistent outliers an order of magnitude above the bulk
- Limited improvement after switching from min-max to percentile observation

**PTQ failure patterns:**

- *Calibration Mismatch*: calibration and production data produce different activation ranges.
- *Tail Clipping*: narrow ranges cause frequent saturation at boundary clamps.
- *Distribution Mismatch / Budget Waste*: outliers widen ranges and allocate codes to sparsely populated regions.
- *Resolution Collapse*: per-channel step sizes exceed the distinctions required by the model.

Low PTQ throughput indicates potential Fusion Loss or Silent Fallback (Chapter 4). Accuracy signals indicate a need for mixed precision, distribution shaping, or training with the quantization constraint.

> **INSERT DIAGRAM: PTQ Accuracy Decision Flowchart**
>
> A decision tree for PTQ accuracy analysis:
>
> ```
> PTQ accuracy drop > threshold?
>   |
>   +-- Within threshold -> Deploy PTQ model
>   |
>   +-- Above threshold -> Run per-layer sensitivity analysis
>              |
>              +-- Few layers dominate -> Mixed Precision (Ch.12)
>              |     Keep sensitive layers in FP16; quantize the rest.
>              |
>              +-- Error spans many layers -> QAT (Ch.11)
>                    Retrain with fake-quantization nodes.
>                    Requires training infrastructure and data.
> ```
>
> Include a side note: "Each step adds compute, engineering work, and infrastructure requirements."

---

## Summary

PTQ maps existing distributions to integer grids. Compact distributions support accurate, low-cost conversion; high dynamic range, extreme outliers, and large per-channel variance reduce attainable resolution.

Diagnosis should separate range-estimation error from distribution-shape constraints. Calibration and observer selection address Tail Clipping caused by range estimates. Distribution shaping or retraining addresses Distribution Mismatch and Resolution Collapse.

**Failure Signals**

- Accuracy drops sharply after conversion despite stable float baseline
- Many values clamp to min/max codes
- Small set of layers dominates sensitivity analysis
