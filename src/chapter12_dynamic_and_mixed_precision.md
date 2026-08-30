# Chapter 12: Dynamic Quantization and Mixed Precision

This chapter covers dynamic activation quantization and mixed-precision layer assignment.

## Alternatives to Static Scaling

Static quantization fixes scales before inference - from calibration (PTQ) or training (QAT) - and quantizes every input with the same parameters. This approach performs well when activation distributions stay stable across inputs.

When activation ranges vary strongly across inputs, one static scale clips large inputs and wastes levels on small inputs. Two approaches address that regime: dynamic quantization computes scales at runtime, and mixed precision keeps sensitive layers in higher precision.

---

## Dynamic Quantization

Dynamic quantization keeps weight quantization static and computes activation scales at inference time, usually per batch or per token.

In static quantization (Chapter 9), temporary observers collect activation statistics during calibration, produce fixed scales and zero-points, and then leave the model. The deployed graph carries only the resulting constants.

Dynamic quantization computes activation parameters at runtime. For each input, a lightweight statistic such as absmax or min/max derives scale and zero-point, sometimes per row or token. Implementations often approximate the statistic to reduce full-tensor reduction cost.

The contrast is:

| | Static quantization | Dynamic quantization |
|---|---|---|
| **Weight parameters** | Fixed before deployment | Fixed before deployment |
| **Activation parameters** | Fixed during calibration, stored as constants | Computed at runtime for each input |
| **Observer logic at inference** | Absent - removed after calibration | Present - runs every layer, every input |
| **Calibration dataset required?** | Yes | No |

The runtime scale tracks each input range. An input peaking at 3.0 uses a scale for [-3.0, 3.0], while an input peaking at 8.0 uses a wider scale. Each input then uses quantization levels over its own range.

Scale computation adds a reduction over the activation tensor, often in a separate kernel before matrix multiplication. Each layer executes this sequence:

1. Compute activation range (extra reduction pass)
2. Derive scale and zero-point
3. Quantize activations to int8
4. Execute the int8 matmul
5. Convert output - depending on the regime, results may stay in int8 for subsequent integer ops or return to floating-point at the next graph boundary

Steps 1-3 add latency per layer, and deep models accumulate that cost. Overall value depends on model characteristics and hardware behavior.

### Dynamic Quantization Applicability

Dynamic quantization is most useful when:

- **Calibration data is unavailable or unrepresentative.** If available inputs fail to represent production traffic, fixed static scales miss the true runtime ranges. Dynamic scales follow each current input.
- **Input distributions vary widely.** Examples include NLP workloads with variable sequence lengths and streaming workloads with shifting distributions.
- **Weight quantization is the primary goal.** In many LLM serving scenarios, loading weights from memory dominates cost (Chapter 1). Teams quantize weights statically and either keep activations in float16 or quantize activations per token. In autoregressive decoding, per-token or per-row scaling usually matches runtime constraints.

**Concrete example - memory-bound vs. compute-bound.** A 70B model with int8 weights (35 GB). At 900 GB/s bandwidth:

- *Batch 1 decode (memory-bound):* weight load = \(35 / 900 = 38.9\) ms. Compute for 1 token: ~70 billion MACs at ~500 TOPS = 0.14 ms. The GPU stays idle 99.6% of the time - purely bandwidth-bound. Weight-only quantization directly improves tokens/second.
- *Batch 32 prefill:* weight load still 38.9 ms (loaded once, shared). Compute: \\(32 \times 0.14 = 4.5\\) ms. Still bandwidth-bound, but compute is catching up.
- *Batch 256 prefill:* compute = \(256 \times 0.14 = 35.8\) ms - roughly equal to memory load. Beyond this batch size, compute dominates, and weight-only quantization stops improving throughput. Full int8 quantization (weights *and* activations) cuts compute by ~2x via native int8 matmul.

Dynamic quantization changes quantization *parameters* per input; it keeps the same operator set and precision assignment in typical deployments. Dynamic *precision selection* is a different mechanism that switches between int8 and fp16 paths from runtime conditions.

**Why weight quantization is the primary goal in LLMs.** During autoregressive generation, each layer activation tensor has shape [1, hidden_dim] - one row per layer, usually a few kilobytes. Even in float16, activation load cost per inference stays small. Weights still contribute the same 35-40 GB per token, so reducing weight size directly reduces per-token bandwidth cost.

**Dynamic quantization vs failure patterns:**

- *Calibration Mismatch / Calibration Drift*: dynamic scales avoid baking in fixed activation ranges from unrepresentative or shifting calibration data.
- *Tail Clipping*: per-input scale reduces saturation on inputs with larger-than-calibrated ranges.
- *Budget Waste / Distribution Mismatch*: per-input scale avoids over-wide ranges caused by other inputs' statistics.
- *Fusion Loss* (runtime): extra reduction and conversion kernels can block operator fusion - a cost that competes with the accuracy benefit.

---

## Mixed Precision

Layer sensitivity to quantization varies. In typical models, robust layers accept int8 with minimal accuracy change, while sensitive layers produce larger accuracy loss.

Mixed precision uses that variation by assigning different precisions per layer. Sensitive layers stay in float16 (or float32), and robust layers run in int8.

### Identifying Sensitive Layers

The standard approach is *sensitivity analysis*: quantize one layer at a time, keep all others in float, and measure the independent accuracy effect.

For a 12-layer model, per-layer quantization on a validation set might produce:

| Layer | Accuracy drop when quantized alone |
|-------|------|
| 1 | 2.3% |
| 2 | 0.05% |
| 3 | 0.08% |
| 4 | 0.04% |
| 5 | 0.07% |
| 6 | 1.8% |
| 7 | 0.03% |
| 8 | 0.06% |
| 9 | 0.09% |
| 10 | 0.04% |
| 11 | 0.07% |
| 12 | 2.1% |

Layers 1, 6, and 12 are clearly sensitive. The rest are robust. A mixed-precision policy might keep layers 1, 6, and 12 in float16 and quantize the remaining 9 layers to int8.

The result (illustrative numbers):
- **Uniform int8:** all 12 layers quantized -> 4.5% total accuracy drop
- **Mixed precision:** 3 layers float16, 9 layers int8 -> 0.3% total accuracy drop
- **Model size:** ~1.3x the fully quantized version, ~3x smaller than the floating-point baseline

Actual gains and size ratios depend on tensor choices, weight share of total footprint, and task behavior. A common pattern appears: a small set of sensitive layers contributes most quantization error.

### Sensitivity Analysis Procedure

The procedure follows a fixed sequence:

1. **Establish a baseline.** Run the full floating-point model on a validation set and record the task metric (top-1 accuracy, perplexity, F1, or equivalent).

2. **Quantize one layer at a time.** For each layer \\(i\\) in the model, quantize only layer \\(i\\) to int8 while keeping all other layers in floating-point. Run the validation set. Record the accuracy drop \\(\Delta_i\\).

3. **Rank by sensitivity.** Sort layers by \\(\Delta_i\\) in descending order; the highest values identify the largest quantization-error contributions.

4. **Set a threshold.** Choose an acceptable per-layer accuracy drop - typically 0.1% for classification tasks and 0.5 perplexity points for language models. Keep layers above this threshold in float16. Quantize layers below it to int8.

5. **Validate the combination.** Quantize all robust layers simultaneously and measure total accuracy drop. The sum of individual drops gives an upper bound - combined drop can run lower from partial cancellation or higher from cross-layer interaction.

For the 12-layer example, steps 2-3 require 12 forward passes over the validation set - roughly 12x the cost of one evaluation. A 100-layer model requires 100x. This process costs time, yet teams run it once per model-hardware combination.

### Deliberate Mixed-Precision Assignment

Keeping sensitive layers in float introduces precision boundaries in the graph. Each transition between an int8 layer and a float16 layer converts values between formats, consumes bandwidth, adds conversion work, and reduces fusion opportunities (Chapter 4).

Mixed precision assigns higher precision to sensitive layers, budgets conversion costs at boundaries, and quantizes remaining layers. This design balances accuracy, model size, and throughput.

Mixed precision is the standard remedy for Resolution Collapse concentrated in a small subset of layers. When results underperform expectations, inspect Fusion Loss at precision transitions and Silent Fallback in backends that lack efficient mixed-precision kernels for specific ops.

---

## Summary

Static quantization fixes scales before inference - simple and rigid. Dynamic quantization adapts scales per input - flexible with per-inference overhead. Mixed precision assigns precision by layer - targeted with inter-precision boundaries.

Choice depends on deployment constraints:

**Decision checklist:**

- If the issue is **calibration representativeness** (Calibration Mismatch / Drift) -> dynamic quantization.
- If the issue is **a few sensitive layers** (Resolution Collapse in a subset) -> mixed precision.
- If the issue is **widespread distribution hostility** (Tail Clipping / Distribution Mismatch across many layers) -> QAT.
- If latency overhead from dynamic scale computation exceeds the budget -> static quantization with better calibration.

Each strategy carries quantifiable trade-offs.

### Quantization Strategy Comparison

| Strategy | What It Fixes | What It Cannot Fix | Cost |
|---|---|---|---|
| **PTQ** (Ch.10) | Compact, well-behaved distributions | Hostile distributions, outlier channels | Minutes of calibration |
| **Dynamic Quant** (Ch.12) | Calibration drift, input-dependent ranges | Structural weight issues, throughput limits | Per-inference overhead |
| **Mixed Precision** (Ch.12) | A few sensitive layers with high error | Widespread distribution hostility across many layers | Precision boundaries, larger model size for FP16 layers |
| **QAT** (Ch.11) | Structurally difficult distributions (the model learns to survive quantization) | Models with limited retraining access; extreme outlier architectures | Days of retraining; needs training data and infrastructure |
| **SmoothQuant** (Ch.15) | Activation outliers (migrates range difficulty to weights) | Weight-side outliers; non-linear ops | Offline calibration; minimal |
| **GPTQ / AWQ** (Ch.17) | Suboptimal weight rounding (redistributes error intelligently) | Activation quantization; runtime overhead | Hours of offline optimization; retraining-free |
| **Weight-Only** (Ch.16) | Memory-bandwidth bottleneck for large models at low batch sizes | Compute-bound workloads; activation errors | Dequantization overhead at runtime |
| **FP8** (Ch.19) | Outlier distributions that break int8 grids; training + inference | Legacy hardware; availability begins at H100/B200-class GPUs | Requires H100/B200 or equivalent hardware |

