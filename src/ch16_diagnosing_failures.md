# Chapter 16: Diagnosing Quantization Failures

Chapters 12–15 produced quantized models through calibration, post-training repair, training, and runtime scaling. Their measurements—observer ranges, saturation counts, outlier ratios, and sensitivity sweeps—provide evidence for identifying why a deployed model loses accuracy or runs slowly.

The diagnostic sequence separates implementation bugs from quantization error, locates damaged layers, classifies the mechanism, and selects a remedy. By the end, a failing model can be traced to a measurable cause and retested; Chapter 24 applies the same failure names to large language models.

## A Taxonomy of Quantization Failures

The taxonomy has two halves. **Accuracy patterns** make the quantized model compute a worse function. **Runtime patterns** make it slower than expected, with accuracy often intact. Table 16.1 groups accuracy patterns by their mechanism and first measurement.

| Accuracy pattern | Mechanism and first measurement |
|---|---|
| **Rounding Noise** | Coarse grid steps; compare isolated SQNR with the \\(S^2/12\\) prediction (Chapter 6) |
| **Cumulative Rounding Noise** | Errors propagate across boundaries; compare accumulated and isolated SQNR (Chapters 6, 9) |
| **Tail Clipping** | Range cuts off signal; count float inputs outside its bounds (Chapters 3, 12) |
| **Resolution Collapse** | Large range wastes codes; inspect per-channel ranges and code use (Chapters 12, 13) |
| **Distribution Mismatch** | Grid mismatches the data; inspect unused codes and outliers (Chapter 6) |
| **Calibration Drift** | Production differs from calibration; measure production range exceedance (Chapter 12) |
| **Graph Mismatch** | Calibrated and deployed boundaries differ; compare ranges (Chapters 10, 14) |
| **Merge Scale Mismatch** | Branch inputs have different scales; inspect merge SQNR and scales (Chapter 9) |
| **Concentrated Sensitivity** | A few layers cause most loss; run a layer sensitivity sweep (Chapter 15) |
| **Broad Sensitivity** | Loss spans many layers; run a layer sensitivity sweep (Chapter 15) |
| **Numerical Overflow** | Intermediate wraps or saturates; compare with a wide-integer reference (Chapters 7, 11) |

*Table 16.1 — Accuracy failure patterns and their first measurements.*

The measurements in Table 16.1 distinguish tensor-level mechanisms from data,
graph, merge, or layer-sensitivity problems. Table 16.2 lists runtime patterns
and the profile that exposes each one.

| Runtime pattern | Mechanism and first measurement |
|---|---|
| **Silent Fallback** | Float operator between quantized ones; profile precision and conversions (Chapter 11) |
| **Fusion Loss** | Expected fusion is absent; compare graph with fusion recipe (Chapter 10) |
| **Dequantization Overhead** | Unpack costs cancel bandwidth savings; compare latency by batch size (Chapters 11, 20) |

*Table 16.2 — Runtime failure patterns and their first measurements.*

Table 16.2 separates float fallback and lost fusion from a low-bit kernel
that runs but pays more for unpacking than it saves in memory traffic.

The accuracy patterns fall into three groups. Rounding Noise, Cumulative Rounding Noise, Tail Clipping, Resolution Collapse, Distribution Mismatch and Numerical Overflow describe what goes wrong inside a tensor or an accumulator. Calibration Drift, Graph Mismatch and Merge Scale Mismatch describe a disagreement between what the parameters assumed and what the model encounters: other data, another graph, another branch. Concentrated Sensitivity and Broad Sensitivity describe where the loss sits across the network, and they decide the remedy once the mechanism is known. A real failure often carries one name from the first two groups and one from the third, for example Resolution Collapse with Concentrated Sensitivity.

Two further classes of problem share symptoms with these patterns and appear in the diagnostic order. Implementation bugs, such as a wrong zero-point, a mis-scaled bias or a transposed per-channel axis, make the deployed model disagree with its own simulation. Slow kernel selection, where the profile shows the INT8 kernel running but on a padded or scalar path because of misaligned shapes (Chapter 11), produces the runtime symptom of Silent Fallback without any float operator.

## The Diagnostic Order

Diagnose in a fixed order. The early steps are cheap and decisive, and each one removes a class of causes that would otherwise contaminate the measurements of later steps. A per-layer SQNR profile of a model with a zero-point bug, for example, points at the bug's layer and says nothing about quantization.

1. **Establish a trustworthy comparison.** Evaluate the float model, the simulated (fake-quantized) model and the deployed integer model in the same harness on the same inputs.
2. **Check the runtime graph.** Profile the deployed model for fallbacks, missing fusions and dequantization cost, and compare its boundaries with the graph that was calibrated.
3. **Check numerical correctness.** Compare deployed and simulated outputs.
   For exposed intermediate tensors, use ONNX Runtime's
   `qdq_loss_debug` or TensorRT Polygraphy's layer comparison; compiled
   engines may expose only selected outputs. Check for implementation bugs
   and overflow before interpreting quantization error.
4. **Localise with per-layer SQNR.** Diff each layer's output between the float model and the simulated model.
5. **Bisect by block** where per-layer outputs are unavailable or where errors interact.
6. **Classify the mechanism** at the localized layers from their statistics.
7. **Check the data** when the model degrades in production only.
8. **Read the sensitivity profile** to choose the remedy.

Figure 16.1 condenses the order into a decision tree from symptom to pattern.

```text
Quantized model misses its target
|
+-- Slower than expected? ---> profile kernels (step 2)
|     +-- float kernels between INT8 kernels ............. Silent Fallback
|     +-- separate conv / BN / activation, extra Q-DQ .... Fusion Loss
|     +-- low-bit weights slow at large batch .......... Dequantization Overhead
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
            +-- code blocks unused, no single outlier .... Distribution Mismatch
            +-- SQNR near S^2/12, no saturation ............ Rounding Noise
            +-- SQNR falls with depth ..... Cumulative Rounding Noise
            +-- SQNR drops at adds and concats .......... Merge Scale Mismatch
            then the sensitivity profile (step 8):
            +-- a few layers dominate ................ Concentrated Sensitivity
            +-- loss spread across layers .................. Broad Sensitivity
```

*Figure 16.1 — Diagnostic decision tree. Each leaf is a pattern from the taxonomy or an implementation bug; the step numbers refer to the diagnostic order.*

## Step 1: Establish a Trustworthy Comparison

Every diagnosis compares a quantized model with a reference, and the comparison is only as good as the harness. Run the float model through the exact preprocessing, tokenization, batching, and post-processing of the deployed pipeline, because a mismatch there masquerades as quantization loss. Then evaluate three models on the same inputs: the float model, the simulated model with fake-quant nodes (Chapter 14) and the frozen scales, and the deployed integer model.

The three-way comparison splits the error into two parts. The gap between the float and the simulated model is quantization error: the model with these scales and bit widths really is worse. The gap between the simulated and the deployed model is implementation error: the device does not compute what the simulation promised. The two parts have disjoint causes and remedies. A small first gap and a large second gap send the diagnosis to steps 2 and 3; a large first gap sends it to steps 4 to 6.

## Measuring Accuracy Reliably

Accuracy is an estimate from a finite sample. For \(n\) independent labeled
items and measured accuracy \(\hat p\), its binomial standard error is
\(\mathrm{SE}(\hat p)=\sqrt{\hat p(1-\hat p)/n}\). At 76.0% accuracy on
50,000 items, this gives 0.19 percentage points; a normal-approximation 95%
interval has a half-width of 0.37 points. This interval describes uncertainty
in one model's accuracy, not the uncertainty of the difference between two
models.

Compare models on the same examples and retain each paired outcome. Let
\(D_i=1\) when the reference is correct and the quantized model is wrong,
\(D_i=-1\) for the reverse, and \(D_i=0\) when both have the same correctness.
The estimated reference-minus-quantized accuracy difference is
\(\hat\Delta=\bar D\). If \(f\) is the fraction of examples on which
correctness differs, then \(E[D^2]=f\) and
\(\mathrm{Var}(D)=f-\Delta^2\); a plug-in standard error is
\(\sqrt{(f-\hat\Delta^2)/n}\). This paired estimate uses the examples on
which correctness changes, so it can be much smaller than the uncertainty
from treating the two accuracies as independent.

Listing 16.2 computes prediction flip rate and the exact two-sided McNemar
test. McNemar's test uses only discordant correctness outcomes: if \(b\)
examples change from correct to wrong and \(c\) change from wrong to correct,
the exact null distribution is \(b\sim\mathrm{Binomial}(b+c, 1/2)\). The
bootstrap routine in the full code resamples paired item indices and computes
a percentile interval for \(\Delta\); resampling the two models independently
would discard the pairing. In the illustrative 50,000-item run, the models
score 76.0% and 75.6%, with \(b=600\), \(c=400\), a paired standard error of
0.063 points, and a paired-bootstrap 95% interval of [0.270, 0.526] points
for the drop. The exact McNemar \(p\)-value is \(2.7\times10^{-10}\). A
1,000-item paired subset has \(b=12\), \(c=8\), and \(p=0.50\): it cannot
resolve the same small difference.

The **prediction flip rate** is the fraction of items for which the predicted
label changes, whether or not correctness changes. It detects behavior
changes hidden by aggregate accuracy; for generated text, answer flips and
output-distribution distances such as KL divergence can add useful signals.
It is distinct from the correctness-discordance fraction \(f\) used
in the paired standard error and sample-size formula. Do not treat a small
accuracy difference as evidence of equivalence until the paired interval is
narrow enough for the decision being made.

For a target difference \(\delta\), estimated correctness discordance \(f\),
two-sided false-positive rate \(\alpha\), and power \(1-\beta\), the normal
approximation gives
\[
n \approx \frac{(z_{1-\alpha/2}+z_{1-\beta})^2(f-\delta^2)}{\delta^2}.
\]
At \(\alpha=0.05\), 80% power, and a pilot discordance rate of 2%, resolving
0.1, 0.2, and 0.5 percentage points requires about 156,970, 39,237, and
6,272 paired examples, respectively. These are planning estimates, not
guarantees: they assume representative independent items and a stable
discordance rate. Clustered examples require resampling at the user or
conversation level. Per-layer sweeps create many comparisons; use them to
localize a mechanism, then confirm a selected change on held-out examples
rather than treating the smallest layer \(p\)-value as a discovery.

```python
import numpy as np
from scipy import stats

def _paired(first, second):
    a, b = np.asarray(first), np.asarray(second)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(
            "paired inputs must be nonempty vectors of equal shape")
    return a, b

def flip_rate(pred_a, pred_b):
    pred_a, pred_b = _paired(pred_a, pred_b)
    return float(np.mean(pred_a != pred_b))

def mcnemar(correct_a, correct_b):
    correct_a, correct_b = _paired(correct_a, correct_b)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)
```

*Listing 16.2 — Paired prediction flips and exact McNemar test. Full code: `code/ch16/accuracy_stats.py`.*

### Control numerical nondeterminism

A comparison also needs a stable numerical reference. TF32 uses fewer
significand bits than FP32 for supported matrix operations, so enabling it can
change the reference outputs even when repeated runs are stable. Framework
settings are operation-specific: record the TF32 and convolution-precision
flags, runtime version, device, and batch shape, and set them explicitly for
the reference. In PyTorch, `torch.set_float32_matmul_precision("highest")`
selects full FP32 precision for CUDA matrix multiplication; convolution
precision has a separate cuDNN setting. A deterministic-algorithm setting
selects deterministic implementations where available and reports unsupported
operations; it does not promise bitwise agreement across different devices or
software versions.

Split-K kernels divide a reduction among thread blocks and combine partial
sums. The resulting reduction tree can round differently from a single
reduction, and variants that use floating-point atomics can accumulate partial
sums in different orders across runs. Since floating-point addition is
non-associative, compare repeated float-reference runs before attributing a
small difference to quantization. Also compare at the serving batch size:
batch 1 and batch 64 can select different kernels, reduction trees, and
precision paths. Measure the float-to-float output and prediction noise
floor, then require a quantized change to exceed that floor or report its
uncertainty.

## Step 2: Check the Runtime Graph

The deployed graph decides both speed and which scales meet which tensors, so inspect it before measuring numerics. Every runtime offers a per-kernel profile: `trtexec --dumpProfile --dumpLayerInfo` for TensorRT, the ONNX Runtime profiler, the PyTorch profiler for Inductor-compiled models, and vendor tools for NPUs (Appendix A). Read the list of kernels and their precisions against the graph you expected.

**Silent Fallback** shows as an operator executing in FP16 or FP32 between INT8 neighbors, bracketed by dequantize and quantize kernels. Chapter 11 described the round trip. Its cost is easiest to see on small tensors, where kernel-launch overhead dominates. In an illustrative transformer with 24 GELU activations, a backend that runs GELU natively fuses it into the preceding GEMM's epilogue at no extra cost, while a fallback adds three kernels per site (dequantize, float GELU, quantize). At about 5 µs of launch and scheduling overhead per small kernel on a GPU, the fallback adds \\(24 \times 3 \times 5 = 360\\) µs, 18% of a 2 ms inference budget, with accuracy unchanged. The remedy is an operator the backend supports natively, a different export pattern that the backend fuses, or an explicit decision to run that region in float with the conversions grouped.

**Fusion Loss** shows as separate convolution, batch-norm and activation kernels, or as quantize-dequantize pairs inside a chain the backend should have fused (Chapter 10). It costs both speed, through extra memory traffic, and accuracy, through extra rounding at every boundary that fusion would have removed. The usual causes are an export that breaks the pattern the backend matches (an extra reshape, a non-default activation, a batch-norm left in training mode) and a fusion the backend does not implement.

**Dequantization Overhead** shows in low-bit weight-only models as a latency curve that crosses FP16: the INT4 model is faster at batch 1, where it saves weight bandwidth, and slower at large batch, where the unpack and convert work competes with the matrix units. Chapter 20 analyzes the kernels that avoid it.

**Graph Mismatch** belongs to this step as well, although it is an accuracy pattern. Compare the boundaries of the deployed graph with the boundaries that were calibrated. Observers placed between a convolution and its batch norm, on a graph calibrated before folding, measured a tensor that does not exist after folding; a QAT model whose fake-quant nodes sat between a GEMM and its activation simulated a boundary that the deployed fusion removed (Chapter 14). The frozen scales then describe the wrong tensors. The check is direct: record the ranges of the deployed graph's actual boundary tensors on calibration data and compare them with the frozen scales. The remedy is the fuse-before-calibrate rule of Chapter 10.

## Step 3: Check Numerical Correctness

If the simulated model is accurate and the deployed model is not, compare them layer by layer. Integer runtimes and their simulations should agree to within a code or two per element, the residue of rounding-mode and fixed-point-multiplier differences (Chapter 9). Differences of one code, scattered without pattern, are expected. A systematic pattern is a bug, and each common bug has a characteristic shape.

**Zero-point errors** produce a constant offset. If a producer writes the Part I tensor with \\(Z = 79\\) and the consumer dequantizes with \\(Z = 0\\), every reconstructed value shifts by \\(79 \times 0.0290196 = 2.2925\\), a third of the tensor's range. The mean difference between simulated and deployed outputs equals \\(Z \cdot S\\) exactly, which identifies the bug.

**Signedness errors** produce wrap-around. A code written as UINT8 and read as INT8 differs by 256 for every code above 127: code 200 reads as \\(-56\\). Every value stored with a code above 127 reconstructs \\(256 S\\) too low, and every value at or below code 127 is exact, so the error splits the tensor at one real value. A related bug offsets every code by 128 when a runtime converts between UINT8 and INT8 representations and forgets to adjust the zero-point.

**Bias errors** produce per-channel offsets. A bias quantized at the weight scale \\(S_w\\), where the accumulator scale \\(S_x S_w\\) (Chapter 7) belongs, is stored as an integer \\(S_x\\) times the correct one, 34.5 times too small for the Part I scale. A bias that omits the folded zero-point correction \\(-Z_x \sum_i q_{w,ji}\\) is wrong by an amount proportional to each channel's weight sum, so the offset correlates with that sum across channels.

**Export errors** produce structured damage. Per-channel scales applied along the wrong axis scale columns where rows were intended, which damages some output channels severely and others little. A weight transposed between \\([\text{out}, \text{in}]\\) and \\([\text{in}, \text{out}]\\) on export produces garbage in every channel. A scale stored in reduced precision loses accuracy where the value is small: an accumulator scale of \\(0.0290196 \times 0.0003 = 8.7 \times 10^{-6}\\) is subnormal in FP16, where the spacing is \\(2^{-24} = 5.96 \times 10^{-8}\\), so it carries only about 1 part in 146 of precision and up to 0.34% error. A grid exported as \\([-128, 127]\\) where training used \\([-127, 127]\\) shifts one code at the edge.

**Numerical Overflow** produces rare, very large errors. Chapter 7 showed that an INT32 accumulator holds 65,793 worst-case UINT8 × INT8 products, so INT32 overflow is rare in practice; the overflows that occur are in narrower intermediates. The `vpmaddubsw` INT16 pair sums of Chapter 11 saturate with full-range UINT8 activations, INT16 accumulators on some DSPs and NPUs overflow on long dot products, and FP16 intermediates in mixed kernels overflow to infinity beyond 65,504. Integer intermediates can wrap or saturate silently and produce a wrong finite value; floating-point overflow produces infinity, which then spreads as NaN. The signature is a handful of elements with enormous error on specific inputs, often those with long reductions or extreme activations, which shrinks or disappears when the input is scaled down. Confirm by recomputing the suspect layer with a 64-bit integer reference.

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

The fixed-seed run of Listing 16.1 produces the profile in Table 16.4.

| Layer | Isolated SQNR (dB) | Accumulated SQNR (dB) | Accumulated cosine |
|---|---:|---:|---:|
| fc0 | 39.1 | 39.1 | 0.99994 |
| fc1 | 39.1 | 36.1 | 0.99988 |
| fc2 | 38.2 | 33.6 | 0.99978 |
| fc3 | 38.4 | 32.3 | 0.99971 |
| fc4 | 35.4 | 30.5 | 0.99955 |
| fc5 | 40.1 | 30.8 | 0.99960 |
| fc6 | 1.9 | 1.9 | 0.76781 |
| fc7 | 38.1 | 2.1 | 0.77793 |
| fc8 | 35.7 | 2.6 | 0.81494 |
| fc9 | 34.5 | 2.9 | 0.82630 |

*Table 16.4 — Isolated and accumulated error in the ten-layer MLP.*

Table 16.4 isolates `fc6`: its local error is 32.5 dB below the next-worst
layer, while the later layers have healthy isolated SQNR and inherit the
accumulated error.

- An isolated SQNR far below its neighbors, 10 dB or more, marks a layer that adds error locally. Step 6 classifies it.
- An accumulated SQNR that falls steadily with depth while every isolated SQNR stays healthy marks **Cumulative Rounding Noise**: every layer is healthy on its own, and many small errors add and propagate. Chapter 9's four-layer chain showed the mechanism: downstream layers transform an earlier output difference by their weights, so accumulated error persists even when each later layer adds little local error.
- Accumulated drops that coincide with residual adds or concats, while the layers feeding them look healthy, mark **Merge Scale Mismatch**, examined in step 6.

Most toolchains ship this comparison. PyTorch provides the Numeric Suite for eager and FX models and a numeric debugger for PT2E graphs, TensorFlow Lite provides `QuantizationDebugger` with per-layer error statistics, ONNX Runtime provides `qdq_loss_debug`, and TensorRT's Polygraphy compares every marked layer output against ONNX Runtime. Appendix A lists them.

## Step 5: Bisect by Block

Per-layer capture fails in two situations: compiled engines that do not expose intermediate tensors, and errors that appear only when several layers are quantized together. **Bisection** handles both by toggling quantization per block and measuring the end-to-end metric. Quantize only the first half of the blocks; if the drop exceeds the tolerance, the cause lies there, otherwise test the second half, and repeat on the half that fails. Listing 16.3 implements the search.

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
        break                       # Neither half fails alone.
    return blocks[lo:hi]
```

*Listing 16.3 — Bisection by block on the end-to-end metric. Full code: `code/ch16/bisect_blocks.py`.*

Bisection needs at most two evaluations per halving. Since
\(\log_2 32=5\), 32 blocks take at most \(2\times5=10\) evaluations. It
reports one failing region and tests the first half first;
after fixing that region, rerun the search because another failure may remain.
If both halves pass alone, the search stops at their parent range, which
indicates an interaction or cumulative effect.

## Step 6: Classify the Mechanism

At each layer that steps 4 and 5 identified, four statistics separate the local mechanisms: saturation rate, the outlier ratio
\\(\rho = \max\lvert x\rvert / P_{99.9}(\lvert x\rvert)\\) from Chapter 13,
the histogram of codes used, and isolated SQNR against Chapter 6's
\\(S^2/12\\) noise model. Compute saturation from float inputs strictly
outside the real interval
\\([r_{\min},r_{\max}] = [S(q_{\min}-Z),S(q_{\max}-Z)]\\). On an unsigned
ReLU grid with \\(q_{\min}=Z=0\\), a real zero equals the lower endpoint and
is represented exactly; counting code \\(q_{\min}\\) would falsely mark every
zero as clipped. For post-ReLU values, count only inputs above \\(r_{\max}\\);
for a general tensor, count values below \\(r_{\min}\\) or above
\\(r_{\max}\\), using strict comparisons.

The uniform-noise model gives a predicted SQNR when values stay in range and
rounding error is approximately uniform and independent of the signal:
\\[
E[\varepsilon^2]\approx\frac{S^2}{12},\qquad
\mathrm{SQNR}_{\mathrm{pred}} =
10\log_{10}\!\left(\frac{E[x^2]}{S^2/12}\right).
\\]
Use signal mean-square power \\(E[x^2]\\), not variance unless \\(x\\) is
zero-mean. For Chapter 15's token
\\(x_1=(12,-3,6.5,1)\\), \\(E[x_1^2]=(144+9+42.25+1)/4=49.0625\\) and
\\(S=12/127=0.09449\\). The prediction is 48.2 dB; the measured 49.0 dB
is 0.8 dB higher. Agreement within about 1–2 dB supports Rounding Noise;
clipping, correlated error, and nonuniform signal phase can widen the gap.

The diagnostic cutoffs are screening rules rather than acceptance criteria.
Table 16.3 states what each one indicates and how to interpret it across bit
widths.

| Screen | Interpretation | Bit-width dependence |
|---|---|---|
| 0.1% range exceedance | Investigate production values outside calibrated ranges (Chapter 12) | The rate threshold is fixed; the error cost depends on scale and bit width |
| 10 dB isolated-SQNR gap | Flag a layer whose local error is far below its neighbors | A localization heuristic, not an accuracy guarantee |
| \\(\rho>10\\) | Flag a large maximum-to-percentile range ratio (Chapter 13) | The ratio is format-independent; the lost code resolution depends on bit width |

*Table 16.3 — Chapter 16 screening heuristics and their limits.*

The three screens in Table 16.3 select layers for closer analysis; none
replaces a paired end-to-end accuracy interval.

**Tail Clipping** has a saturation rate far above the fraction the observer chose to clip, for example 1.5% at a 99.99th-percentile boundary. The range is too narrow for the data. Widen it with a higher percentile or an MSE observer, or recalibrate with data that exercises the tail.

**Resolution Collapse** can have an outlier ratio above 10, low saturation and most values packed into a few dozen codes. The range is wide enough but one value or channel stretched it. A global max-to-percentile ratio can miss a channel that is consistently larger than its peers; compare per-channel ranges and histograms when the layer profile isolates one channel. The remedy depends on where the outlier lives: per-channel scales for weights, cross-layer equalization for channel ranges under per-tensor scales (Chapter 13), a clipping observer when the outlier carries no signal, and range migration or higher precision when it does (Chapters 15 and 18).

**Distribution Mismatch** has large blocks of codes that the data never uses, with no single outlier responsible. Typical causes are a signed symmetric grid on non-negative data, which leaves half the codes empty, and a uniform grid on a sharply peaked or bimodal distribution. The remedy is a grid matched to the data: an unsigned or asymmetric grid (Chapter 4), or a non-uniform format such as NF4 or FP8 (Chapters 19 and 20).

**Rounding Noise** has healthy statistics on every count: little saturation, a small outlier ratio, the full code range in use, and an isolated SQNR close to the predicted SQNR above. The grid is used well and is too coarse for what the layer needs. The remedies add resolution: finer granularity (per-channel or per-group, Chapter 5), more bits for that layer (Chapter 15), or training the model to tolerate the noise (Chapter 14).

**Merge Scale Mismatch** shows at an add or concat whose inputs carry very different scales. Chapter 9 showed that the integer add rescales both inputs into the output's domain. Take a residual add whose main branch has absolute maximum 4.0 and whose skip branch has 0.5. Their symmetric INT8 scales are 0.0315 and 0.00394, and the output, with absolute maximum 4.5, gets \\(S = 0.0354\\). The skip branch's contribution is now represented with a step 9 times coarser than its own, spanning only 14 codes on each side, a loss of \\(20 \log_{10} 9 = 19.1\\) dB of SQNR for that branch's information. Feature-pyramid networks, which fuse feature maps from different spatial resolutions, show the same effect at concatenations of levels with different ranges. The remedies are the alignment strategies of Chapter 9: a shared observer across the merge inputs, INT16 for the merge, or higher precision for the merge region; QAT also teaches the branches compatible ranges.

## Step 7: Check the Data

A model that passes offline validation and degrades in production has a data problem. **Calibration Drift** is the pattern: production inputs exercise the layers differently from the calibration inputs, so the frozen ranges clip or waste resolution. A speech model calibrated on studio recordings and deployed on noisy phone audio is the textbook case; its activation ranges grow with the noise floor, and the boundaries saturate. The range-exceedance and domain-shift tests of Chapter 12 detect it before deployment if production samples are available, and saturation counters at a few boundaries detect it afterwards. The remedies are recalibration with production samples covering every input segment, a wider observer percentile, scheduled recalibration where the input distribution changes over time, or dynamic quantization (Chapter 15) for the boundaries that drift most.

## Step 8: Read the Sensitivity Profile

The last step decides the remedy's scope. A sensitivity sweep (Chapter 15) after the mechanism-specific fixes shows one of two shapes. **Concentrated Sensitivity**, where a few layers account for most of the remaining loss, calls for targeted remedies: keep those layers in higher precision, or apply the mechanism-specific fix of step 6 only to them. **Broad Sensitivity**, where the loss is spread thinly over most layers, means the bit width or granularity is too aggressive for the model as a whole. The remedies are global: QAT (Chapter 14), a higher bit width, or finer granularity everywhere. Small models are more prone to Broad Sensitivity than large ones, because each weight carries more of the function and redundancy absorbs less of the noise.

## Worked Diagnosis: Resolution Collapse at fc6

Listing 16.1's fixed-seed, ten-layer MLP produces an accumulated-output
symptom: SQNR falls from 30.8 dB at `fc5` to 1.9 dB at `fc6`, then remains at
2.9 dB at `fc9`. On the same 512 test inputs, the isolated profile measures
1.9 dB at `fc6` and at least 34.5 dB at every other linear layer. The 32.5 dB
gap localizes the new error to `fc6`; errors from `fc0` through `fc5` do not
explain it. This CPU demonstration compares float and simulated models. A
deployed model still needs the Step 1 comparison against the actual engine;
the toy has no separate integer runtime to profile.

The calibration input to `fc6` has a maximum magnitude of 444.552, so the
per-tensor INT8 scale is 3.500. The global max-to-p99.9 ratio is only 1.49,
but channel 0's p99.9 magnitude is 442.388, compared with a 2.271 median
p99.9 magnitude across the other channels. This 195-fold channel contrast
explains why the global ratio misses the systematic outlier channel. The
test-set values outside the calibrated range are 0.0031%, so range clipping
does not explain the SQNR collapse. These statistics classify the fault as
Resolution Collapse: one channel stretches a shared scale and leaves the
other channels with less than one quantization step at their p99.9 values.

The script applies the inverse of the planted channel imbalance: divide row
0 of `fc5`'s weights and bias by 100, then multiply column 0 of `fc6`'s
weights by 100. A positive scale commutes with the intervening ReLU, so the
real-valued function is unchanged; the maximum observed FP32 output change
is \(1.67\times10^{-6}\). Recalibration reduces the `fc6` scale to 0.0571,
raises its isolated SQNR from 1.9 to 34.0 dB, and raises final accumulated
SQNR from 2.9 to 25.2 dB. The changed boundary ranges and the recovered
profile confirm the diagnosis and remedy. This synthetic model has no labels,
so it establishes a numerical-function improvement, not a task-accuracy
claim; a deployed classifier still requires paired labeled evaluation.

Appendix B's INT8 classifier walkthrough follows the same diagnostic order
for Tail Clipping, including range exceedance, a calibration remedy, and
remeasurement on labeled examples.

## Interactions Between Remedies

Remedies move error around, so measure again after each one. A wider observer range that cures Tail Clipping coarsens the step for every value and can produce Resolution Collapse or Rounding Noise. A shared scale that cures Merge Scale Mismatch widens one branch's range. Keeping a layer in FP16 for Concentrated Sensitivity adds two precision boundaries, which can cost Fusion Loss and conversion time. Dynamic quantization that cures Calibration Drift adds a reduction per layer and float outputs between layers. Re-run the per-layer profile and the end-to-end metric after every change, and change one thing at a time.

## Summary

Quantization failures reduce to fourteen named patterns. Eleven are accuracy patterns: Rounding Noise, Cumulative Rounding Noise, Tail Clipping, Resolution Collapse, Distribution Mismatch and Numerical Overflow act inside a tensor or accumulator; Calibration Drift, Graph Mismatch and Merge Scale Mismatch arise from disagreement between the parameters and the data, graph or branch they meet; Concentrated Sensitivity and Broad Sensitivity describe how the loss is distributed across layers. Three are runtime patterns: Silent Fallback, Fusion Loss and Dequantization Overhead. Implementation bugs in zero-points, biases, signedness and export produce their own signatures and are found by comparing the deployed model with its simulation.

The diagnostic order runs from cheap and decisive to expensive: a three-way comparison of float, simulated, and deployed models; paired uncertainty for small accuracy differences; a stable numerical reference; the runtime graph and numerical correctness; per-layer SQNR in accumulated and isolated form; bisection by block; classification of localized layers by saturation rate, outlier ratio, code usage, and SQNR against the \\(S^2/12\\) prediction; production data; and finally the sensitivity profile, which decides whether the remedy is targeted or global.

The patterns and the order were developed on networks whose activations are well behaved apart from occasional outliers. Transformers break that assumption systematically: their activations carry large values in a few fixed channels on almost every token, and their attention and normalization layers stress the integer pipeline in new ways. Part IV begins with Chapter 17, which explains the transformer's anatomy and why it produces the Resolution Collapse and sensitivity profiles described here.

## Further Reading

- Dutta, A., Krishnan, S., Kwatra, N., Ramjee, R. (2024). *Accuracy is Not All You Need*. arXiv:2407.09141.
- Efron, B. (1979). *Bootstrap Methods: Another Look at the Jackknife*. The Annals of Statistics.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- McNemar, Q. (1947). *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. Psychometrika.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
- NVIDIA. (2026). *Polygraphy*. Documentation.
- ONNX Runtime. (2026). *Quantization Debugging*. Documentation.
- PyTorch. (2026). *PyTorch Numeric Suite*. Documentation.
- PyTorch. (2026). *Reproducibility*. Documentation.
- PyTorch. (2026). *torch.set_float32_matmul_precision*. Documentation.
- TensorFlow. (2026). *Inspecting Quantization Errors with Quantization Debugger*. Documentation.
