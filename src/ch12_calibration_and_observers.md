# Chapter 12: Calibration and Observers

Part II derived integer kernels from known scales and zero-points. Deployment
requires those constants before inference, even though activation ranges depend
on the inputs. Calibration estimates them from representative data.

An observer records each tensor's range or distribution and converts that
summary into quantization parameters. The choice of observer controls the
trade between rounding error and clipping; held-out data tests whether its
parameters cover production inputs. After this chapter, a reader can select an
observer, predict its scale, and check its calibration on production data.

## Static Quantization and the Range Problem

**Static quantization** fixes every quantization parameter of the model before inference starts. Each weight tensor is stored as integer codes with its scales, and each activation boundary carries a constant \\((S, Z)\\) pair that the compiler bakes into the requantization multipliers of Chapter 9. At inference time no kernel inspects the data to choose a scale. This is the regime that every integer pipeline in Part II assumed, and it is the deployment form produced by both post-training quantization (Chapter 13) and quantization-aware training (Chapter 14). The alternative, dynamic quantization, computes activation scales at runtime and is the subject of Chapter 15. Within static quantization, weights and activations are treated differently because their values become known at different times.

| Tensor | When its values are known | How its parameters are set |
|---|---|---|
| Weights | After training, fixed for every input | Computed directly from the stored values, usually per output channel |
| Bias | After training | Derived: quantized to INT32 at scale \\(S_x S_w\\) (Chapter 7), never observed |
| Activations | Only when an input runs through the model | Estimated from a calibration dataset, then frozen as constants |
*Table 12.1 — Quantization parameters by tensor type.*

Table 12.1 separates parameters read from fixed weights from those estimated
for activations. **Calibration** runs representative inputs through the model,
records activation statistics at every boundary, and converts those statistics
into frozen \\((S, Z)\\) pairs. Its result depends on the observer statistic and
the inputs used to estimate it.

## Observers and Where They Attach

An **observer** is a small stateful module attached to a tensor during calibration. It watches every value that flows through that tensor, updates a summary (a running minimum and maximum, a histogram, or a sample of values), and on request converts the summary into \\((S, Z)\\) for a given integer format. Observers run in floating point and exist only during calibration. Conversion removes them and keeps only the constants they computed.

Observers attach at the quantization boundaries of the graph that will be deployed. Chapter 8 defined a boundary as a point where the numeric domain changes, and Chapter 10 showed that fusion removes many of them. The fuse-before-calibrate rule from Chapter 10 therefore decides observer placement: calibrate the fused graph, so that each observer measures the tensor the integer kernel will actually produce. Figure 12.1 shows the Part II running block after fusion.

```text
            obs_x                      obs_h                         obs_y
              |                          |                             |
  x (FP32) --[Q]--> [ Linear1 + ReLU (fused) ] --> h --> [ Linear2 ] --> y
                          |                                  |
                    obs_W1 (per-channel,               obs_W2 (per-channel,
                    axis 0, symmetric)                 axis 0, symmetric)
```

*Figure 12.1 — Observer placement on the fused Linear1→ReLU→Linear2 block. Activation observers sit at the three boundaries that survive fusion; weight observers read the weight tensors directly. No observer sits between Linear1 and ReLU, because that tensor never exists in INT8.*

Figure 12.1 places observers at each fused-group output and directly on the
weights. The ReLU output `h` is non-negative, so its observer can choose an
unsigned grid with \\(Z = 0\\). Residual-add inputs share an observer or receive
a unified scale because the integer add requires aligned domains (Chapter 9).
Bias has no observer: its scale is \\(S_x S_w\\), derived after input and weight
scales are known.

### Per-Channel Weight Observers

Weight observers need no calibration data. A per-channel MinMax observer reads the weight tensor once, reduces over every axis except the output-channel axis (axis 0 for the \\([\text{out}, \text{in}]\\) layout of Appendix C), and produces one scale per output channel. Chapter 5 explained why the output-channel axis is the one that matters: each row of \\(W\\) feeds one accumulator, so a per-row scale factors out of the dot product and lands in the per-channel requantization multiplier of Chapter 9. Weight observers almost always use a symmetric grid, \\(S_j = \max_i \lvert W_{ji} \rvert / 127\\), with the restricted range \\([-127, 127]\\) from Chapter 4. Symmetric weights keep \\(Z_w = 0\\) and remove the weight zero-point correction terms that Chapter 7 counted.

At INT4, a per-channel absmax scale can waste codes because one unusually
large weight sets the interval for the other values in its row. Search a
clipping threshold by minimizing the row's quantize-dequantize mean squared
error (MSE), then use the selected threshold for the row's symmetric scale.
PyTorch's `PerChannelMinMaxObserver` is a per-channel MinMax baseline; on a
symmetric weight grid, its range reduces to absmax. An MSE-searched threshold
can reduce reconstruction error when the INT4 grid is coarse.
For a seeded 4096-value Gaussian row, an illustrative INT4 search raises
SQNR from 16.4 dB with absmax to 19.3 dB with an MSE-selected threshold.
GPTQ and AWQ also search clipping ranges for low-bit weights; Chapter 21
develops those methods. Listing 12.3 contains the MSE search used here.

### Symmetric or Asymmetric per Tensor

Activation observers choose a grid per tensor, and the choice follows the data and the hardware. A tensor that follows a ReLU is non-negative, so an unsigned grid \\([0, 255]\\)
with \\(Z = 0\\) uses all 256 codes. A tensor with a skewed signed range, such as
the Part I example \\([-2.3, 5.1]\\), gains resolution from an asymmetric UINT8
grid, which places \\(Z = 79\\). X86 VNNI accepts unsigned activations with
signed weights, while GPU tensor-core INT8 paths commonly use symmetric INT8
activations. Configure the observer for the format the target kernel consumes.

## Observer Algorithms

All observers answer the same question: given the values seen during calibration, which interval \\([r_{\min}, r_{\max}]\\) should the grid cover? Chapter 3 established the trade-off behind every answer. A wide interval avoids clipping but enlarges the step size and the rounding error of every value; a narrow interval refines the step but clips the tail. The five algorithms differ in how they weigh those two errors.

### MinMax

A **MinMax observer** records the smallest and largest value seen across all calibration batches and sets \\(r_{\min} = \min(x)\\), \\(r_{\max} = \max(x)\\). It never clips a calibration value. Its weakness is that a single extreme value sets the scale for the entire tensor.

Continue the Part I running example. Suppose that across the calibration set, 99.99% of the values at one boundary fall in \\([-2.3, 5.1]\\), but one input produces a value of 41.0. With UINT8 asymmetric quantization, MinMax gives

\\[
S = \frac{41.0 - (-2.3)}{255} = \frac{43.3}{255} = 0.16980, \qquad Z = \mathrm{round}\left(\frac{2.3}{0.16980}\right) = \mathrm{round}(13.545) = 14.
\\]

The interval \\([-2.3, 5.1]\\), which holds almost every value, now spans \\(7.4 / 0.16980 = 43.6\\) steps, so the bulk of the distribution uses about 44 of the 255 steps. The remaining 211 steps cover \\([5.1, 41.0]\\), where a handful of values live. The step size is 5.85 times larger than the one Part I computed for the same bulk range, and by the \\(S^2/12\\) model of Chapter 6 the rounding-noise power on every typical value rises by a factor of \\(5.85^2 \approx 34\\).

MinMax is the right choice when the range is bounded by construction: weights,
outputs of saturating activations such as ReLU6 or sigmoid, and normalized
inputs. For unbounded activations it ties the model's accuracy to the most
extreme value in the calibration set.

### Moving-Average MinMax

A **Moving-Average MinMax observer** tracks an exponential moving average of each batch's minimum and maximum:

\\[
\bar r_{\min} \leftarrow (1 - c)\,\bar r_{\min} + c \cdot \min(x_{\text{batch}}), \qquad
\bar r_{\max} \leftarrow (1 - c)\,\bar r_{\max} + c \cdot \max(x_{\text{batch}}),
\\]

with a small averaging constant \\(c\\) (PyTorch's default is 0.01). A single extreme batch moves the average by only \\(c\\) times its excess, so the observer reports a typical batch extreme. The result depends on batch size, because a larger batch has a larger expected maximum. Moving-average observers are the standard choice during quantization-aware training (Chapter 14), where weights and activation ranges change while the observer watches and the average follows the drift smoothly. For one-shot calibration of a fixed model, a percentile observer states the same intent more directly.

Listing 12.1 shows both MinMax variants as one observer class. The `qparams`
method converts the recorded range into an asymmetric UINT8 scale and
zero-point; it widens the range to include zero so that real 0.0 stays exactly
representable (Chapter 4).

```python
import torch

class MinMaxObserver(torch.nn.Module):
    def __init__(self, averaging_constant=None, qmin=0, qmax=255):
        super().__init__()
        self.c = averaging_constant
        self.qmin, self.qmax = qmin, qmax
        self.register_buffer("lo", torch.tensor(float("inf")))
        self.register_buffer("hi", torch.tensor(float("-inf")))

    def forward(self, x):
        lo, hi = x.detach().min(), x.detach().max()
        if self.c is None or torch.isinf(self.lo):
            # Plain MinMax or first batch of moving-average MinMax.
            self.lo = torch.minimum(self.lo, lo)
            self.hi = torch.maximum(self.hi, hi)
        else:
            self.lo = (1 - self.c) * self.lo + self.c * lo
            self.hi = (1 - self.c) * self.hi + self.c * hi
        return x

    def qparams(self):
        lo, hi = min(self.lo.item(), 0.0), max(self.hi.item(), 0.0)
        scale = (hi - lo) / (self.qmax - self.qmin)
        zero_point = int(round(self.qmin - lo / scale))
        return scale, max(self.qmin, min(self.qmax, zero_point))
```

*Listing 12.1 — MinMax and moving-average MinMax observer. Full code: `code/ch12/observers.py`.*

### Percentile

A **Percentile observer** sets the range endpoints to chosen percentiles,
commonly 99.9, 99.99 or 99.999. It clips the stated fraction of the tail on
purpose. Applied to the same boundary with the 99.99th percentile, it finds
the bulk range directly:

\\[
S = \frac{5.1 - (-2.3)}{255} = 0.0290196, \qquad Z = \mathrm{round}(79.257) = 79,
\\]

which are the Part I parameters. The outlier at 41.0 clamps to code 255, which
reconstructs to \\(S(255 - 79) = 5.1075\\), an error of 35.89. Every other
value gets a step size 5.85 times finer. Whether that trade is useful depends
on whether the clipped value carries information the next layer needs. The
percentile itself is a hyperparameter: the comparison below shows that
99.9 clips too much on a heavy-tailed distribution where 99.99 does well.
For an asymmetric UINT8 grid, choose a lower and upper percentile separately.
The Part I example uses the 0.01th percentile as the lower endpoint and the
99.99th percentile as the upper endpoint.

Listing 12.2 computes those percentile endpoints and the asymmetric UINT8
parameters. The lower and upper percentiles come from the observed tensor,
then the range expands only as needed to include real zero.

```python
import numpy as np

def percentile_qparams(x, lower_pct=0.01, upper_pct=99.99,
                       qmin=0, qmax=255):
    lo, hi = np.percentile(np.asarray(x), [lower_pct, upper_pct])
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi == lo:
        return 1.0, qmin, lo, hi
    scale = (hi - lo) / (qmax - qmin)
    zero_point = int(np.rint(qmin - lo / scale))
    zero_point = int(np.clip(zero_point, qmin, qmax))
    return scale, zero_point, lo, hi
```

*Listing 12.2 — Asymmetric UINT8 percentile parameters. Full code: `code/ch12/observers.py`.*

### MSE Search

An **MSE-search observer** chooses the clipping threshold that minimizes the
mean squared error between each value and its reconstruction. It sweeps
candidate thresholds \\(\alpha\\) (the range magnitude of Chapter 6), fake
quantizes the values (quantizes and immediately dequantizes in floating point;
Chapter 14) with \\(S = \alpha/q_{\max}\\), and keeps the threshold with the
lowest error. Since SQNR divides signal power by this MSE, maximizing SQNR
selects the same threshold for a fixed tensor. The search supports symmetric
INT8 and other signed bit widths; it evaluates a few hundred candidate
reconstructions on the calibration sample.

Listing 12.3 shows the core of an MSE search over a symmetric signed grid.

```python
import numpy as np

def fake_quant_sym(x, alpha, qmax=127):
    S = alpha / qmax
    return np.clip(np.round(x / S), -qmax, qmax) * S

def mse_threshold(x, num_candidates=400, bits=8):
    """Return the symmetric threshold minimizing fake-quantization MSE."""
    qmax = 2 ** (bits - 1) - 1
    amax = np.abs(x).max()
    candidates = np.linspace(amax / num_candidates, amax, num_candidates)
    errors = [
        np.mean((fake_quant_sym(x, a, qmax=qmax) - x) ** 2)
        for a in candidates
    ]
    best = int(np.argmin(errors))
    return candidates[best], errors[best]
```

*Listing 12.3 — MSE-search observer for a symmetric signed grid. Full code: `code/ch12/observers.py`.*

### Entropy (KL) Calibration

The **Entropy observer**, also called KL calibration, is a histogram method
that minimizes relative entropy, or Kullback–Leibler (KL) divergence. The
original TensorRT implicit INT8 workflow assigned calibration to the builder;
an **implicit-quantization graph** contains floating-point operators whose
precision is selected during engine building. An explicit **Q/DQ graph**
places quantize and dequantize operators at chosen boundaries so those
parameters are part of the model (Chapter 8). TensorRT deprecated its
implicit calibrator APIs in 10.1 and removed them in 11.0; the histogram
algorithm remains useful beyond that API. It treats the histogram of absolute
values as a probability distribution \\(P\\) and asks which threshold
\\(\alpha\\) produces a quantized distribution \\(Q\\) with the least
\\(D_{\mathrm{KL}}(P \,\|\, Q) = \sum_i P_i \log(P_i / Q_i)\\). The name
"entropy calibration" refers to this relative-entropy objective. The procedure
from Migacz (2017) runs per tensor:

1. Build a histogram of \\(\lvert x \rvert\\) with 2048 bins over \\([0, \max \lvert x \rvert]\\).
2. For each candidate threshold at bin \\(i\\) from 128 to 2048, form \\(P\\)
   from the first \\(i\\) bins and add mass beyond \\(i\\) to the last retained
   bin. The 128-bin minimum gives each of the 128 positive INT8 levels at
   least one source bin; narrower candidates cannot represent every level.
3. Form \\(Q\\) by merging the original histogram counts in the retained bins
   into 128 groups, one per positive INT8 level. Do not fold the clipped tail
   into these groups: \\(P\\) records that tail at the threshold, while \\(Q\\)
   models the coarse reconstruction of the retained bins. Spread each
   group's merged mass evenly over its non-empty source bins. An empty source
   bin gets no probability under \\(Q\\); assigning it mass would lower the
   probability of bins where \\(P > 0\\) and inflate KL divergence.
4. Normalize both, compute \\(D_{\mathrm{KL}}(P \,\|\, Q)\\), and keep the \\(i\\) with the smallest divergence. The threshold is the upper edge of that bin.

For a small worked example, let eight histogram-bin counts be
\\([4,0,2,2,0,1,1,0]\\), and merge into two quantized levels. At candidate
threshold \\(i=4\\), the two clipped tail counts join the fourth bin, giving
\\(P=[0.4,0,0.2,0.4]\\). Build \\(Q\\) from the original retained counts
\\([4,0,2,2]\\): the first pair has one nonempty bin, so its mass stays there;
the second pair has two, so its mass is split evenly. After normalization,
\\(Q=[0.5,0,0.25,0.25]\\) and \\(D_{\mathrm{KL}}=0.0541\\). At \\(i=6\\),
\\(P=[0.4,0,0.2,0.2,0,0.2]\\) and
\\(Q=[0.333,0,0.333,0.167,0,0.167]\\), giving
\\(D_{\mathrm{KL}}=0.0437\\). The second candidate preserves more tail shape
and wins this two-candidate comparison; the real observer evaluates every
candidate.

KL weighs errors by histogram probability. A rare value contributes little to
\\(P\\), so clipping it can cost little divergence even when its magnitude is
large. MSE weighs squared magnitude, so clipping the same value can dominate
its objective.

Listing 12.4 implements the search.

```python
import numpy as np

def kl_threshold(x, bins=2048, levels=128):
    hist, edges = np.histogram(np.abs(x), bins=bins, range=(0, np.abs(x).max()))
    best_kl, best_i = np.inf, levels
    for i in range(levels, bins + 1):
        p = hist[:i].astype(np.float64)
        p[-1] += hist[i:].sum()                        # clipped mass
        nonzero = hist[:i] > 0
        q = np.zeros(i)
        for idx in np.array_split(np.arange(i), levels):  # 128 merged levels
            n = nonzero[idx].sum()
            if n:
                q[idx[nonzero[idx]]] = hist[idx].sum() / n
        p, q = p / p.sum(), q / q.sum()
        m = p > 0
        if np.any(q[m] == 0):
            continue
        kl = np.sum(p[m] * np.log(p[m] / q[m]))
        if kl < best_kl:
            best_kl, best_i = kl, i
    return edges[best_i]                                # threshold alpha
```

*Listing 12.4 — Histogram entropy (KL) calibration. Full code: `code/ch12/observers.py`.*

### Comparing the Observers

To compare the algorithms on equal terms, the experiment draws one million
values from a Laplace distribution with scale 1 and quantizes them to symmetric
INT8. Table 12.2 reports each observer's threshold and the resulting metrics
for this synthetic tensor.

| Observer | Threshold \\(\alpha\\) | Scale \\(S = \alpha/127\\) | Values clipped | SQNR (dB) |
|---|---|---|---|---|
| MinMax | 15.28 | 0.1203 | 0% | 32.2 |
| Percentile 99.9 | 6.93 | 0.0545 | 0.1000% | 29.5 |
| Percentile 99.99 | 9.32 | 0.0733 | 0.0100% | 35.2 |
| MSE search | 9.69 | 0.0763 | 0.0062% | 35.3 |
| Entropy (KL) | 10.55 | 0.0831 | 0.0022% | 35.1 |
*Table 12.2 — Observer comparison on one million Laplace samples.*

Table 12.2 shows that MinMax loses 3.1 dB to MSE on this sample, while the
99.9th percentile clips enough Laplace-tail values that its SQNR is lower.
MSE, KL and the 99.99th percentile differ by at most 0.2 dB here. SQNR uses
MSE as its distortion term, so the MSE observer wins this comparison by
construction; it does not predict task accuracy.

Adding 100 values of magnitude 30 to 50 changes the comparison. Table 12.3
shows MinMax at 22.3 dB, MSE at 23.4 dB, KL at 13.8 dB, and the 99.99th
percentile at 15.1 dB. KL clips those rare values; the MSE objective penalizes
their squared error. The right threshold depends on whether those values carry
signal. SQNR alone cannot establish that distinction; Chapter 17 discusses
task-level evidence for transformer activation outliers.

| Observer | Threshold \\(\alpha\\) | Scale \\(S\\) | Values clipped | SQNR (dB) |
|---|---:|---:|---:|---:|
| MinMax | 49.90 | 0.3929 | 0% | 22.3 |
| Percentile 99.9 | 7.03 | 0.0553 | 0.1001% | 12.7 |
| Percentile 99.99 | 15.26 | 0.1202 | 0.0101% | 15.1 |
| MSE search | 41.12 | 0.3237 | 0.0044% | 23.4 |
| Entropy (KL) | 10.67 | 0.0840 | 0.0117% | 13.8 |
*Table 12.3 — Observer comparison after adding 100 large values.*

To test whether a tail carries task signal, compare a no-clipping baseline
with a clipped candidate on the same labeled held-out examples. Record the
task metric and prediction-flip rate (the fraction whose top prediction
changes; Chapter 16); paired outcomes, not SQNR alone, decide whether the
clipped range is acceptable.

## The Calibration Process

Calibration turns a float model and a dataset into frozen activation parameters.

1. **Prepare the graph.** Put the model in evaluation mode, apply the fusions and batch-norm folds of Chapter 10, and decide the integer format of every boundary from the target backend.
2. **Insert observers.** Attach one observer per activation boundary of the fused graph and one per-channel observer per weight tensor (Figure 12.1).
3. **Observe.** Run the calibration inputs through the float model. Each observer updates its statistics on every batch. Gradients are off.
4. **Compute and freeze.** Ask each observer for its \\((S, Z)\\), then **freeze** it. Freezing stops all further updates, so the parameters become constants.
5. **Convert.** Remove the observers and hand the constants to the conversion step, which quantizes weights, computes INT32 biases and requantization multipliers, and lowers the graph to integer kernels.

Freezing is what makes the quantization static. The compiled kernels of Part II bake each \\((S, Z)\\) into multipliers, shifts and bias corrections. If an observer kept updating after conversion, the codes a producer writes and the scale a consumer assumes would disagree, and the output would depend on the order of past inputs. Frameworks enforce freezing by deleting the observers at conversion time.

Three practical details decide whether step 3 measures what deployment will see. First, evaluation mode matters: a batch-norm layer left in training mode normalizes with the statistics of each calibration batch, which differ from the running statistics that the deployed fold uses, so every downstream observer records the wrong distribution. Second, batch size affects some observers and not others. A MinMax observer's
global extremes are the same whether the data arrives in batches of 1 or 64.
A moving-average observer averages per-batch extremes, so its result depends
on batch size. Third, some flows calibrate layer by layer with upstream layers
already quantized, so each observer sees error from earlier boundaries. This
sequential calibration uses fake quantization, the floating-point simulation
of a quantize-dequantize pair (Chapter 14), and matters most at low bit widths.

### Calibration Data

The calibration dataset needs only inputs; labels play no part. Its job is to exercise every boundary with the range of values that production traffic produces, so its composition matters more than its size. Images with the deployment resolution and preprocessing, text with the
deployment's length distribution and domain mix, and audio from the
deployment's capture devices all matter, because each shifts activation
ranges. For CNNs, begin with a few hundred representative images and verify
range stability and held-out coverage; there is no universal sample count.
For large language models, a practical starting point is 128 to 512 sequences
of 512 to 2048 tokens drawn from a general web-text corpus.

Activation distributions also change within an inference workload. Vision
transformers can have distinct post-softmax, post-GELU and post-LayerNorm
ranges; calibration should retain those boundaries and use images processed
with deployment resolution and preprocessing. For diffusion denoisers, sample
timesteps across the deployed scheduler's range because each timestep drives a
different activation distribution. Compare shared scales with per-timestep or
runtime-computed scales where the backend supports them. Post-training
quantization for diffusion models (PTQ4DM) samples calibration timesteps from
a skew-normal distribution; Q-Diffusion uses timestep-aware calibration and
splits shortcut activations with bimodal distributions. A single timestep can
miss either pattern.

Keep the calibration set disjoint from the validation set. Calibration selects parameters and validation measures the task metric that results; reusing the same samples for both hides any overfit of the ranges to those samples.

## Detecting Insufficient Calibration

A calibration run produces numbers whether or not the dataset was adequate. Three tests, each a few forward passes with statistics collection, estimate whether the frozen parameters will hold.

### The Variance Test

The variance test measures whether the calibration set is large enough for the observer's statistic to be stable. Run calibration five times on disjoint random subsets of equal size, for example 128 samples each, and record every boundary's scale after each run. Compute the spread at each boundary as \\(\max(S)/\min(S) - 1\\) and flag boundaries above 5%.

The 5% threshold is a screening heuristic. On a symmetric INT8 grid, the
largest code 127 reconstructs to \\(127S\\), so a 5% change in \\(S\\) moves the
clipping edge by \\(0.05 \times 127 = 6.35\\) steps.

Two boundaries illustrate the test (illustrative values, symmetric INT8 activations). The first produces scales \\([0.0501, 0.0498, 0.0515, 0.0492, 0.0505]\\), a spread of \\(0.0515/0.0492 - 1 = 4.7\%\\), which passes. The second produces \\([0.0501, 0.0450, 0.0520, 0.0390, 0.0600]\\), a spread of \\(0.0600/0.0390 - 1 = 53.8\%\\). At \\(S = 0.039\\) code 127 represents 4.95, and at \\(S = 0.060\\) it represents 7.62, so the choice of subset alone moves the clipping edge by more than half of its value. The fix is more samples, or an observer whose statistic converges faster: a 99.99th percentile is estimated from the largest 0.01% of values, so it needs many more samples than a median does before it settles.

### The Range-Exceedance Test

The range-exceedance test checks whether held-out data stays inside the
calibrated ranges. Before running it, set this screening rule: flag a boundary
when its exceedance rate exceeds \\(\max(0.1\%, 10\\times t)\\), where \\(t\\)
is the observer's nominal clipped-tail fraction. The 0.1% floor catches a
measurable drift when an observer's nominal tail is smaller; the ten-times
factor scales the limit for more aggressive clipping. This is a screening
threshold, not an accuracy guarantee.

Run held-out inputs through the float model and count values outside
\\([r_{\min}, r_{\max}]\\) at each boundary. Also count output codes at the
grid edges: saturation includes out-of-range values and in-range values
within half a step of an edge. On an unsigned grid with \\(Z=0\\) after ReLU,
exclude \\(q_{\min}\\) from the saturation count because every genuine zero
maps there; count \\(q_{\max}\\), or use the float exceedance count. For
example (illustrative), 50,000,000 values with 40,000 exceedances and 45,500
saturations give rates 0.080% and 0.091%. With \\(t=0.01\\%\\), the limit is
0.1%, so the boundary passes the screen but merits inspection. A second batch
with 752,000 exceedances and 761,000 saturations gives rates 1.50% and 1.52%,
which fail the same rule.

### The Domain-Shift Test

The domain-shift test compares calibration data with production data directly, without involving the quantized model. Record each boundary's activation mean and standard deviation on both sets. A mean difference larger than one calibration standard deviation, or a standard-deviation ratio above 2, indicates that production inputs exercise the layer differently from the calibration inputs. These thresholds are coarse screening values chosen to catch gross mismatches, such as studio-recorded calibration audio against noisy phone audio in production; tune them per task once telemetry is available.

Run all three tests before deployment, and keep exceedance counters running in
production because model inputs can shift over time.

## Summary

Static quantization fixes every scale and zero-point before inference. Weight parameters come directly from the weight values, usually as symmetric per-channel scales along the output-channel axis, and bias follows from the input and weight scales. Activation parameters must be estimated, and calibration does that by running representative inputs through the fused graph with an observer at every boundary that survives fusion, then freezing each observer's result into constants.

The five observers trade rounding error against clipping error in different ways. MinMax never clips and lets the most extreme calibration value set the step. Moving-average MinMax follows typical batch extremes and serves quantization-aware training. Percentile observers clip a chosen tail fraction, MSE search minimizes reconstruction error and therefore protects large values, and KL calibration minimizes information loss and therefore clips rare values regardless of their size. On smooth heavy-tailed data the last three agree within a fraction of a decibel; on data with a small population of large values they disagree sharply, and the right answer depends on whether those values carry signal.

A calibration set needs representative inputs more than it needs many of them. The variance, range-exceedance and domain-shift tests check, respectively, that the statistics are stable, that the ranges cover held-out data and that the held-out data resembles the calibration data. With observers and calibration in hand, Chapter 13 assembles them into the complete post-training quantization pipeline and adds the weight-side techniques that make post-training quantization work on harder models.

## Further Reading

- Migacz, S. (2017). *8-bit Inference with TensorRT*. NVIDIA GPU Technology Conference.
- NVIDIA. (2024). *TensorRT 10.1.0 Release Notes*. Documentation. https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.1.0.html
- NVIDIA. (2026). *TensorRT 11.0.0 Release Notes*. Documentation. https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/release-notes-11/11.0.0.html
- Li, Y., et al. (2023). *Q-Diffusion: Quantizing Diffusion Models*. ICCV.
- Shang, Y., Yuan, Z., Xie, B., Wu, B., Yan, Y. (2023). *Post-training Quantization on Diffusion Models*. CVPR.
- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Wu, H., Judd, P., Zhang, X., Isaev, M., Micikevicius, P. (2020). *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*. arXiv:2004.09602.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
