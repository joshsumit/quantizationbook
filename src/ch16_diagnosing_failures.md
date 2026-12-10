# Chapter 16: Diagnosing Quantization Failures

The previous four chapters produced quantized models by calibration, post-training repair, training and runtime scaling, and each step recorded statistics along the way: observer ranges, saturation counts, outlier ratios, sensitivity sweeps. This chapter turns those statistics into a diagnosis. When a quantized model is less accurate or slower than expected, the cause is almost always one of a small number of mechanisms, and each mechanism leaves a recognisable signature in the measurements Part III already taught you to collect.

The chapter first defines a single taxonomy of failures with stable names. Earlier chapters described these mechanisms in plain words; from here on the book refers to them by these names, and Chapter 24 reuses them for large language models. The chapter then gives one diagnostic order, from the cheapest and most decisive checks to the most expensive, with the tools for each step: a three-way comparison that separates quantization error from implementation bugs, per-layer SQNR diffing that localises the error, bisection by block, and the statistics that classify the mechanism at the layer found. By the end you can take a failing quantized model and name what is wrong with it, where, and which chapter's remedy applies.

## A Taxonomy of Quantization Failures

The taxonomy has two halves. **Accuracy patterns** are mechanisms that make the quantized model compute a worse function. **Runtime patterns** are mechanisms that make it slower than the integer path promised, with accuracy often intact. Each pattern has one name, one mechanism and one first check.

| Accuracy pattern | Mechanism | Signature | First check | Background |
|---|---|---|---|---|
| **Rounding Noise** | The step size is too coarse for the signal; error spreads evenly over all values | Layer SQNR close to the \\(S^2/12\\) prediction, no saturation | Isolated per-layer SQNR against the prediction | Chapter 6 |
| **Cumulative Rounding Noise** | Many boundaries each add rounding error, and later layers propagate it | Accumulated SQNR falls steadily with depth while isolated SQNR stays healthy | Accumulated versus isolated SQNR profile | Chapters 6, 9 |
| **Tail Clipping** | The range is too narrow, so large values saturate | Saturation rate far above the observer's nominal clipped fraction | Saturation counters at each boundary | Chapters 3, 12 |
| **Resolution Collapse** | An outlier stretches the range, leaving few levels for typical values | Outlier ratio \\(\rho > 10\\), low saturation, few distinct codes used | Outlier ratio and code histogram | Chapters 12, 13 |
| **Distribution Mismatch** | The grid spends its levels where the data is sparse | Large blocks of codes never used although no single outlier exists | Code-usage histogram | Chapter 6 |
| **Calibration Drift** | Production data falls outside the calibrated ranges | Offline validation passes, production degrades; exceedance rises over time | Production exceedance telemetry | Chapter 12 |
| **Graph Mismatch** | Calibration ran on a different graph than the one deployed | Deployed tensors' ranges differ from the frozen scales | Re-measure ranges in the deployed graph | Chapters 10, 14 |
| **Merge Scale Mismatch** | Branches with different scales meet at an add or concat | SQNR drops at merge nodes; extra rescale operators | Scales on each merge input | Chapter 9 |
| **Concentrated Sensitivity** | A few layers cause most of the loss | Sensitivity sweep with a few large outliers | Sensitivity sweep | Chapter 15 |
| **Broad Sensitivity** | The loss is spread across most layers | Flat sensitivity sweep, combined loss large | Sensitivity sweep | Chapter 15 |
| **Numerical Overflow** | The accumulator or an intermediate wraps or saturates | Rare, input-dependent, very large errors on a few elements | Compare against a wide-integer reference | Chapters 7, 11 |

| Runtime pattern | Mechanism | Signature | First check | Background |
|---|---|---|---|---|
| **Silent Fallback** | An operator runs in float without warning | Dequantize-compute-quantize sequences in the profile; INT8 model no faster than float | Kernel-level profile | Chapter 11 |
| **Fusion Loss** | An expected fusion did not happen | Extra kernels and boundaries; separate conv, BN or activation kernels | Exported graph against the fusion recipe | Chapter 10 |
| **Dequantization Overhead** | Unpack and convert work cancels the bandwidth saving | Low-bit weights faster than FP16 at batch 1 and slower at large batch | Latency across batch sizes | Chapters 11, 20 |

The accuracy patterns fall into three groups. Rounding Noise, Cumulative Rounding Noise, Tail Clipping, Resolution Collapse, Distribution Mismatch and Numerical Overflow describe what goes wrong inside a tensor or an accumulator. Calibration Drift, Graph Mismatch and Merge Scale Mismatch describe a disagreement between what the parameters assumed and what the model encounters: other data, another graph, another branch. Concentrated Sensitivity and Broad Sensitivity describe where the loss sits across the network, and they decide the remedy once the mechanism is known. A real failure often carries one name from the first two groups and one from the third, for example Resolution Collapse with Concentrated Sensitivity.

Two further classes of problem share symptoms with these patterns and appear in the diagnostic order. Implementation bugs, such as a wrong zero-point, a mis-scaled bias or a transposed per-channel axis, make the deployed model disagree with its own simulation. Slow kernel selection, where the profile shows the INT8 kernel running but on a padded or scalar path because of misaligned shapes (Chapter 11), produces the runtime symptom of Silent Fallback without any float operator.

## The Diagnostic Order

Diagnose in a fixed order. The early steps are cheap and decisive, and each one removes a class of causes that would otherwise contaminate the measurements of later steps. A per-layer SQNR profile of a model with a zero-point bug, for example, points at the bug's layer and says nothing about quantization.

1. **Establish a trustworthy comparison.** Evaluate the float model, the simulated (fake-quantized) model and the deployed integer model in the same harness on the same inputs.
2. **Check the runtime graph.** Profile the deployed model for fallbacks, missing fusions and dequantization cost, and compare its boundaries with the graph that was calibrated.
3. **Check numerical correctness.** Compare the deployed model with its simulation layer by layer to find implementation bugs and overflow.
4. **Localise with per-layer SQNR.** Diff each layer's output between the float model and the simulated model.
5. **Bisect by block** where per-layer outputs are unavailable or where errors interact.
6. **Classify the mechanism** at the localised layers from their statistics.
7. **Check the data** when the model degrades in production only.
8. **Read the sensitivity profile** to choose the remedy.

Figure 16.1 condenses the order into a decision tree from symptom to pattern.

```text
Quantized model misses its target
|
+-- Slower than expected? ---> profile kernels (step 2)
|     +-- float kernels between INT8 kernels ............. Silent Fallback
|     +-- separate conv / BN / activation, extra Q-DQ .... Fusion Loss
|     +-- low-bit weights slow at large batch ............ Dequantization Overhead
|
+-- Less accurate?
      |
      +-- only on production traffic (step 7) ............ Calibration Drift
      |
      +-- simulated model accurate, deployed model not (steps 2-3)
      |     +-- constant offsets, sign flips, wrong rows ... implementation bug
      |     +-- rare, very large, input-dependent errors ... Numerical Overflow
      |     +-- frozen scales fit a different graph ........ Graph Mismatch
      |
      +-- simulated model also inaccurate (steps 4-6)
            per-layer SQNR and bisection, then at the worst layers:
            +-- saturation far above nominal ............... Tail Clipping
            +-- outlier ratio > 10, few codes in use ....... Resolution Collapse
            +-- code blocks unused, no single outlier ...... Distribution Mismatch
            +-- SQNR near S^2/12, no saturation ............ Rounding Noise
            +-- SQNR falls steadily with depth ............. Cumulative Rounding Noise
            +-- SQNR drops at adds and concats ............. Merge Scale Mismatch
            then the sensitivity profile (step 8):
            +-- a few layers dominate ...................... Concentrated Sensitivity
            +-- loss spread across layers .................. Broad Sensitivity
```

*Figure 16.1 — Diagnostic decision tree. Each leaf is a pattern from the taxonomy or an implementation bug; the step numbers refer to the diagnostic order.*

## Step 1: Establish a Trustworthy Comparison

Every diagnosis compares a quantized model with a reference, and the comparison is only as good as the harness. Run the float model through the exact preprocessing, tokenisation, batching and post-processing of the deployed pipeline, because a mismatch there masquerades as quantization loss. Then evaluate three models on the same inputs: the float model, the simulated model with fake-quant nodes (Chapter 14) and the frozen scales, and the deployed integer model.

The three-way comparison splits the error into two parts. The gap between the float and the simulated model is quantization error: the model with these scales and bit widths really is worse. The gap between the simulated and the deployed model is implementation error: the device does not compute what the simulation promised. The two parts have disjoint causes and remedies. A small first gap and a large second gap send the diagnosis to steps 2 and 3; a large first gap sends it to steps 4 to 6.

## Step 2: Check the Runtime Graph

The deployed graph decides both speed and which scales meet which tensors, so inspect it before measuring numerics. Every runtime offers a per-kernel profile: `trtexec --dumpProfile --dumpLayerInfo` for TensorRT, the ONNX Runtime profiler, the PyTorch profiler for Inductor-compiled models, and vendor tools for NPUs (Appendix A). Read the list of kernels and their precisions against the graph you expected.

**Silent Fallback** shows as an operator executing in FP16 or FP32 between INT8 neighbours, bracketed by dequantize and quantize kernels. Chapter 11 described the round trip. Its cost is easiest to see on small tensors, where kernel-launch overhead dominates. In an illustrative transformer with 24 GELU activations, a backend that runs GELU natively fuses it into the preceding GEMM's epilogue at no extra cost, while a fallback adds three kernels per site (dequantize, float GELU, quantize). At about 5 µs of launch and scheduling overhead per small kernel on a GPU, the fallback adds \\(24 \times 3 \times 5 = 360\\) µs, 18% of a 2 ms inference budget, with accuracy unchanged. The remedy is an operator the backend supports natively, a different export pattern that the backend fuses, or an explicit decision to run that region in float with the conversions grouped.

**Fusion Loss** shows as separate convolution, batch-norm and activation kernels, or as quantize-dequantize pairs inside a chain the backend should have fused (Chapter 10). It costs both speed, through extra memory traffic, and accuracy, through extra rounding at every boundary that fusion would have removed. The usual causes are an export that breaks the pattern the backend matches (an extra reshape, a non-default activation, a batch-norm left in training mode) and a fusion the backend does not implement.

**Dequantization Overhead** shows in low-bit weight-only models as a latency curve that crosses FP16: the INT4 model is faster at batch 1, where it saves weight bandwidth, and slower at large batch, where the unpack and convert work competes with the matrix units. Chapter 20 analyses the kernels that avoid it.

**Graph Mismatch** belongs to this step as well, although it is an accuracy pattern. Compare the boundaries of the deployed graph with the boundaries that were calibrated. Observers placed between a convolution and its batch norm, on a graph calibrated before folding, measured a tensor that does not exist after folding; a QAT model whose fake-quant nodes sat between a GEMM and its activation simulated a boundary that the deployed fusion removed (Chapter 14). The frozen scales then describe the wrong tensors. The check is direct: record the ranges of the deployed graph's actual boundary tensors on calibration data and compare them with the frozen scales. The remedy is the fuse-before-calibrate rule of Chapter 10.

## Step 3: Check Numerical Correctness

If the simulated model is accurate and the deployed model is not, compare them layer by layer. Integer runtimes and their simulations should agree to within a code or two per element, the residue of rounding-mode and fixed-point-multiplier differences (Chapter 9). Differences of one code, scattered without pattern, are expected. A systematic pattern is a bug, and each common bug has a characteristic shape.

**Zero-point errors** produce a constant offset. If a producer writes the Part I tensor with \\(Z = 79\\) and the consumer dequantizes with \\(Z = 0\\), every reconstructed value shifts by \\(79 \times 0.0290196 = 2.2925\\), a third of the tensor's range. The mean difference between simulated and deployed outputs equals \\(Z \cdot S\\) exactly, which identifies the bug.

**Signedness errors** produce wrap-around. A code written as UINT8 and read as INT8 differs by 256 for every code above 127: code 200 reads as \\(-56\\). Every value stored with a code above 127 reconstructs \\(256 S\\) too low, and every value at or below code 127 is exact, so the error splits the tensor at one real value. A related bug offsets every code by 128 when a runtime converts between UINT8 and INT8 representations and forgets to adjust the zero-point.

**Bias errors** produce per-channel offsets. A bias quantized at the weight scale \\(S_w\\), where the accumulator scale \\(S_x S_w\\) (Chapter 7) belongs, is stored as an integer \\(S_x\\) times the correct one, 34.5 times too small for the Part I scale. A bias that omits the folded zero-point correction \\(-Z_x \sum_i q_{w,ji}\\) is wrong by an amount proportional to each channel's weight sum, so the offset correlates with that sum across channels.

**Export errors** produce structured damage. Per-channel scales applied along the wrong axis scale columns where rows were intended, which damages some output channels severely and others little. A weight transposed between \\([\text{out}, \text{in}]\\) and \\([\text{in}, \text{out}]\\) on export produces garbage in every channel. A scale stored in reduced precision loses accuracy where the value is small: an accumulator scale of \\(0.0290196 \times 0.0003 = 8.7 \times 10^{-6}\\) is subnormal in FP16, where the spacing is \\(2^{-24} = 5.96 \times 10^{-8}\\), so it carries only about 1 part in 146 of precision and up to 0.34% error. A grid exported as \\([-128, 127]\\) where training used \\([-127, 127]\\) shifts one code at the edge.

**Numerical Overflow** produces rare, very large errors. Chapter 7 showed that an INT32 accumulator holds 65,793 worst-case UINT8 × INT8 products, so INT32 overflow is rare in practice; the overflows that occur are in narrower intermediates. The `vpmaddubsw` INT16 pair sums of Chapter 11 saturate with full-range UINT8 activations, INT16 accumulators on some DSPs and NPUs overflow on long dot products, and FP16 intermediates in mixed kernels overflow to infinity beyond 65,504. Integer overflow wraps silently and produces a wrong finite value; floating-point overflow produces infinity, which then spreads as NaN. The signature is a handful of elements with enormous error on specific inputs, often those with long reductions or extreme activations, which shrinks or disappears when the input is scaled down. Confirm by recomputing the suspect layer with a 64-bit integer reference.

## Step 4: Localise with Per-Layer SQNR

Once the implementation is trustworthy, the remaining error is quantization error, and the next task is to find where it enters. **Per-layer SQNR diffing** runs the float model and the simulated model on the same inputs, captures each layer's output in both, and computes the SQNR (Chapter 6) and cosine similarity of every pair. Listing 16.1 implements the capture with forward hooks.

```python
import torch

def capture(model, names, x):
    acts, mods = {}, dict(model.named_modules())
    hooks = [mods[n].register_forward_hook(
                 lambda m, i, o, n=n: acts.__setitem__(n, o.detach().float()))
             for n in names]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return acts

def sqnr_db(ref, test):
    noise = (ref - test).pow(2).sum().clamp_min(1e-30)
    return (10 * torch.log10(ref.pow(2).sum() / noise)).item()

def per_layer_diff(float_model, sim_model, names, x):
    """Accumulated-error profile: both models run end to end on the same x."""
    ref, test = capture(float_model, names, x), capture(sim_model, names, x)
    cos = torch.nn.functional.cosine_similarity
    return {n: (sqnr_db(ref[n], test[n]),
                cos(ref[n].flatten(), test[n].flatten(), dim=0).item())
            for n in names}
```

*Listing 16.1 — Per-layer SQNR and cosine diffing between a float and a simulated model. Full code: `code/ch16/per_layer_sqnr.py`.*

The listing produces the **accumulated** profile, in which each quantized layer receives the quantized model's own input, so its SQNR includes all error from earlier layers. The **isolated** profile feeds each quantized layer the float model's input to that layer and measures only the error the layer itself adds; the full code file computes it by running each simulated layer on the captured float inputs. The two profiles read differently:

- An isolated SQNR far below its neighbours, 10 dB or more, marks a layer that adds error locally. Step 6 classifies it.
- An accumulated SQNR that falls steadily with depth while every isolated SQNR stays healthy marks **Cumulative Rounding Noise**: every layer is healthy on its own, and many small errors add and propagate. Chapter 9's four-layer chain showed the mechanism: an error entering at one boundary reaches the output multiplied by the gains of every later layer, so the profile falls fastest after the early boundaries.
- Accumulated drops that coincide with residual adds or concats, while the layers feeding them look healthy, mark **Merge Scale Mismatch**, examined in step 6.

Most toolchains ship this comparison. PyTorch provides the Numeric Suite for eager and FX models and a numeric debugger for PT2E graphs, TensorFlow Lite provides `QuantizationDebugger` with per-layer error statistics, ONNX Runtime provides `qdq_loss_debug`, and TensorRT's Polygraphy compares every marked layer output against ONNX Runtime. Appendix A lists them.

## Step 5: Bisect by Block

Per-layer capture fails in two situations: compiled engines that do not expose intermediate tensors, and errors that appear only when several layers are quantized together. **Bisection** handles both by toggling quantization per block and measuring the end-to-end metric. Quantize only the first half of the blocks; if the drop exceeds the tolerance, the cause lies there, otherwise test the second half, and repeat on the half that fails. Listing 16.2 implements the search.

```python
def bisect_blocks(blocks, quantize_only, evaluate, baseline, tol):
    """Narrow down the block range whose quantization alone exceeds tol.

    quantize_only(subset) quantizes exactly `subset` and leaves the rest float.
    Returns the smallest range found; if neither half fails alone, returns the
    range whose halves fail only together (a cumulative effect).
    """
    lo, hi = 0, len(blocks)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        quantize_only(blocks[lo:mid])
        if baseline - evaluate() > tol:
            hi = mid
            continue
        quantize_only(blocks[mid:hi])
        if baseline - evaluate() > tol:
            lo = mid
            continue
        break                       # neither half alone: interaction or accumulation
    return blocks[lo:hi]
```

*Listing 16.2 — Bisection by block on the end-to-end metric. Full code: `code/ch16/bisect_blocks.py`.*

Bisection needs at most two evaluations per halving, so 32 blocks take at most 10 evaluations. When it stops with both halves passing alone, the failure is a cumulative or interaction effect, which points to Cumulative Rounding Noise or to Broad Sensitivity.

## Step 6: Classify the Mechanism

At each layer that steps 4 and 5 identified, four statistics separate the local mechanisms. All of them come from the calibration tooling of Chapter 12: the saturation rate at the layer's boundaries, the outlier ratio \\(\rho = \max\lvert x\rvert / P_{99.9}(\lvert x \rvert)\\) of Chapter 13 for its input activation and its weights, the histogram of codes actually used, and the layer's isolated SQNR compared with the \\(S^2/12\\) prediction of Chapter 6.

**Tail Clipping** has a saturation rate far above the fraction the observer chose to clip, for example 1.5% at a 99.99th-percentile boundary. The range is too narrow for the data. Widen it with a higher percentile or an MSE observer, or recalibrate with data that exercises the tail.

**Resolution Collapse** has an outlier ratio above 10, low saturation and most values packed into a few dozen codes. The range is wide enough but one value or channel stretched it. The remedy depends on where the outlier lives: per-channel scales for weights, cross-layer equalization for weight channels under per-tensor scales (Chapter 13), a clipping observer when the outlier carries no signal, and range migration or higher precision when it does (Chapter 18 and Chapter 15).

**Distribution Mismatch** has large blocks of codes that the data never uses, with no single outlier responsible. Typical causes are a signed symmetric grid on non-negative data, which leaves half the codes empty, and a uniform grid on a sharply peaked or bimodal distribution. The remedy is a grid matched to the data: an unsigned or asymmetric grid (Chapter 4), or a non-uniform format such as NF4 or FP8 (Chapters 19 and 20).

**Rounding Noise** has healthy statistics on every count: little saturation, a small outlier ratio, the full code range in use, and an isolated SQNR close to what \\(S^2/12\\) predicts. The grid is used well and is too coarse for what the layer needs. The remedies add resolution: finer granularity (per-channel or per-group, Chapter 5), more bits for that layer (Chapter 15), or training the model to tolerate the noise (Chapter 14).

**Merge Scale Mismatch** shows at an add or concat whose inputs carry very different scales. Chapter 9 showed that the integer add rescales both inputs into the output's domain. Take a residual add whose main branch has absolute maximum 4.0 and whose skip branch has 0.5. Their symmetric INT8 scales are 0.0315 and 0.00394, and the output, with absolute maximum 4.5, gets \\(S = 0.0354\\). The skip branch's contribution is now represented with a step 9 times coarser than its own, spanning only 14 codes on each side, a loss of \\(20 \log_{10} 9 = 19.1\\) dB of SQNR for that branch's information. Feature-pyramid networks show the same effect at concatenations of levels with different ranges. The remedies are the alignment strategies of Chapter 9: a shared observer across the merge inputs, INT16 for the merge, or higher precision for the merge region; QAT also teaches the branches compatible ranges.

## Step 7: Check the Data

A model that passes offline validation and degrades in production has a data problem. **Calibration Drift** is the pattern: production inputs exercise the layers differently from the calibration inputs, so the frozen ranges clip or waste resolution. A speech model calibrated on studio recordings and deployed on noisy phone audio is the textbook case; its activation ranges grow with the noise floor, and the boundaries saturate. The range-exceedance and domain-shift tests of Chapter 12 detect it before deployment if production samples are available, and saturation counters at a few boundaries detect it afterwards. The remedies are recalibration with production samples covering every input segment, a wider observer percentile, scheduled recalibration where the input distribution changes over time, or dynamic quantization (Chapter 15) for the boundaries that drift most.

## Step 8: Read the Sensitivity Profile

The last step decides the remedy's scope. A sensitivity sweep (Chapter 15) after the mechanism-specific fixes shows one of two shapes. **Concentrated Sensitivity**, where a few layers account for most of the remaining loss, calls for targeted remedies: keep those layers in higher precision, or apply the mechanism-specific fix of step 6 only to them. **Broad Sensitivity**, where the loss is spread thinly over most layers, means the bit width or granularity is too aggressive for the model as a whole. The remedies are global: QAT (Chapter 14), a higher bit width, or finer granularity everywhere. Small models are more prone to Broad Sensitivity than large ones, because each weight carries more of the function and redundancy absorbs less of the noise.

## Interactions Between Remedies

Remedies move error around, so measure again after each one. A wider observer range that cures Tail Clipping coarsens the step for every value and can produce Resolution Collapse or Rounding Noise. A shared scale that cures Merge Scale Mismatch widens one branch's range. Keeping a layer in FP16 for Concentrated Sensitivity adds two precision boundaries, which can cost Fusion Loss and conversion time. Dynamic quantization that cures Calibration Drift adds a reduction per layer and float outputs between layers. Re-run the per-layer profile and the end-to-end metric after every change, and change one thing at a time.

## Summary

Quantization failures reduce to fourteen named patterns. Eleven are accuracy patterns: Rounding Noise, Cumulative Rounding Noise, Tail Clipping, Resolution Collapse, Distribution Mismatch and Numerical Overflow act inside a tensor or accumulator; Calibration Drift, Graph Mismatch and Merge Scale Mismatch arise from disagreement between the parameters and the data, graph or branch they meet; Concentrated Sensitivity and Broad Sensitivity describe how the loss is distributed across layers. Three are runtime patterns: Silent Fallback, Fusion Loss and Dequantization Overhead. Implementation bugs in zero-points, biases, signedness and export produce their own signatures and are found by comparing the deployed model with its simulation.

The diagnostic order runs from cheap and decisive to expensive: a three-way comparison of float, simulated and deployed models; the runtime graph; numerical correctness; per-layer SQNR in accumulated and isolated form; bisection by block; classification of the localised layers by saturation rate, outlier ratio, code usage and SQNR against the \\(S^2/12\\) prediction; production data; and finally the sensitivity profile, which decides whether the remedy is targeted or global.

The patterns and the order were developed on networks whose activations are well behaved apart from occasional outliers. Transformers break that assumption systematically: their activations carry large values in a few fixed channels on almost every token, and their attention and normalisation layers stress the integer pipeline in new ways. Part IV begins with Chapter 17, which explains the transformer's anatomy and why it produces exactly the Resolution Collapse and sensitivity profiles this chapter taught you to recognise.

## Further Reading

- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295. (Section on the standard PTQ debugging flow.)
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- PyTorch. *PyTorch Numeric Suite* and the PT2E numeric debugger. PyTorch documentation.
- TensorFlow. *Inspecting Quantization Errors with Quantization Debugger*. TensorFlow documentation.
- ONNX Runtime. *Quantization Debugging*. ONNX Runtime documentation. (`qdq_loss_debug`.)
- NVIDIA. *Polygraphy*. Polygraphy documentation. (Comparing per-layer outputs across backends.)
