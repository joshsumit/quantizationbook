# Chapter 13: Post-Training Quantization

Chapter 12 estimated activation parameters from representative inputs. **Post-
training quantization** (PTQ) combines those frozen parameters with quantized
weights and converts a trained floating-point model into an integer model
without further training.

Round-to-nearest (RTN) is the baseline. Range imbalance, output bias, and
interactions among rounded weights can require repairs. After this chapter, a
reader can run PTQ, diagnose range and rounding problems, and choose a repair.

## The PTQ Pipeline

The PTQ pipeline has nine steps. Every framework implements some subset of them under different names, and the order matters: each step consumes the output of the one before.

1. **Load the trained model in evaluation mode.** The float weights are the starting point and stay fixed, except where steps 3 and 7 rewrite them exactly or deliberately.
2. **Fuse and fold.** Apply the backend's fusion recipe and fold batch normalization into the preceding convolution or linear layer (Chapter 10). This fixes the set of boundaries that will exist at deployment.
3. **Equalize (optional).** Apply cross-layer equalization to rescale weight channels so that they quantize well. This rewrite is exact in floating point.
4. **Insert observers** at every remaining activation boundary and on every weight tensor (Chapter 12).
5. **Calibrate.** Run the calibration set through the model; observers record statistics.
6. **Freeze.** Compute each boundary's \\((S, Z)\\) and stop the observers.
7. **Quantize weights.** Round each weight to INT8 (or INT4) with its per-channel scale, by round-to-nearest or by AdaRound, and apply bias correction.
8. **Convert and lower.** Quantize biases to INT32 at scale \\(S_x S_w\\) (Chapter 7), compute each boundary's requantization multiplier and shift (Chapter 9), and replace float operators with the backend's integer kernels.
9. **Validate.** Measure the task metric on a labeled validation set disjoint from the calibration set, and compare it with the float baseline.

Training takes days to months; PTQ takes minutes for a CNN to an hour or two
for a large language model on one machine; deployment uses the fixed constants
indefinitely (Figure 13.1).

```text
TRAINING          POST-TRAINING QUANTIZATION          DEPLOYMENT
(days to months)  (minutes to hours, one machine)     (ongoing)

trained FP32 ---> 1 eval mode
model             2 fuse, fold BN ............ fixes the boundary set
                  3 cross-layer equalization (optional)
                  4 insert observers
                  5 calibrate: 100-1000 unlabeled samples
                  6 freeze (S, Z) per boundary
                  7 quantize weights: RTN or AdaRound,
                    then bias correction
                  8 convert: INT32 bias, multipliers M and
                    shifts n, integer kernels                ---> INT8 weights
                  9 validate on held-out labels              constant (S, Z)
                                                                  integer graph
```

*Figure 13.1 — The PTQ pipeline as a timeline. Observers exist only during steps 4–6; conversion removes them and keeps their constants.*

PyTorch 2 Export (PT2E) captures the model as an **ATen graph**, a graph of
PyTorch operators produced by `torch.export`. A backend-specific quantizer
annotates tensors and emits quantize-dequantize pairs (Q/DQ; Chapter 8).
Inductor is PyTorch's compiler backend; its `freezing` option treats parameters
as constants so compiled Q/DQ patterns can lower to supported INT8 kernels.
Listing 13.1 applies PT2E to the x86 Inductor backend, whose configuration uses
UINT8 asymmetric per-tensor activations and INT8 symmetric per-channel weights.

```python
import torch
from torch.ao.quantization.quantize_pt2e import prepare_pt2e, convert_pt2e
from torch.ao.quantization.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)

def ptq_pt2e(model, example_inputs, calib_loader, num_batches=32):
    model.eval()                                                 # step 1
    graph = torch.export.export(
        model, example_inputs, strict=True).module()
    quantizer = X86InductorQuantizer()
    quantizer.set_global(get_default_x86_inductor_quantization_config())
    prepared = prepare_pt2e(graph, quantizer)
    with torch.no_grad():
        for i, (x, _) in enumerate(calib_loader):
            if i == num_batches:
                break
            prepared(x)
    quantized = convert_pt2e(prepared)
    torch._inductor.config.freezing = True
    return torch.compile(quantized)
```

*Listing 13.1 — PTQ with the PyTorch PT2E flow (prepare, calibrate, convert, lower). Full code: `code/ch13/ptq_pt2e.py`.*

> **Note:** The PT2E entry points have moved between releases. Older PyTorch versions capture the graph with `torch.export.export_for_training`. PyTorch 2.10 still accepts the `torch.ao.quantization` imports shown, with a deprecation warning, and needs `strict=True` at export so that the quantizer can match its patterns. The maintained home of `prepare_pt2e`, `convert_pt2e` and the quantizers is the `torchao.quantization.pt2e` package, under the same names. The steps are unchanged. Appendix A lists the equivalent flows in ONNX Runtime, TensorRT and vendor toolchains.

### Weight Quantization and Bias

Step 7 is where PTQ touches the weights. The baseline is **round-to-nearest**
(RTN): each weight independently takes the nearest code under the scale that
covers it,

\\[
q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{w}{S}\right),\; q_{\min},\; q_{\max}\right),
\\]

where \\(S\\) is the weight's scale (here the per-channel scale \\(S_j\\) of its
output channel; Chapter 20 uses one scale per group of input columns) and
\\([q_{\min}, q_{\max}]\\) is the target code range, \\([-127, 127]\\) for
symmetric INT8. RTN needs no data and minimizes each weight's error in
isolation. As the AdaRound section shows, that differs from minimizing the
layer's output error. Step 8 quantizes each bias to INT32 at accumulator scale
\\(S_x S_{w,j}\\) and folds in the zero-point corrections from Chapter 7.

### Keeping First and Last Layers in Higher Precision

Some PTQ recipes keep the first and last layers wider than the rest of the
network: INT8 for an INT4 model, or FP16 for an INT8 model. Chapter 6's
expected rounding-noise SQNR does not worsen merely because a dot product has
smaller reduction length \\(K\\). The first layer can still be sensitive
because raw pixels can be spatially structured and have nonzero per-feature
means; its errors then pass through every later layer. The last layer produces
logits directly, so a small change can alter the winning class or token without
a later layer to transform it. These are distribution- and task-dependent
effects, not consequences of a short reduction. Both layers use a small
fraction of total compute, but widen them only after measuring the task metric;
Chapter 15 describes layer sensitivity analysis.

## The Deployed Model

A PTQ model is a set of integer tensors plus the constants that interpret them. For one 4096×4096 linear layer with per-channel INT8 weights, the artifact holds the following.

| Component | Count | Size |
|---|---|---|
| INT8 weight codes | 4096 × 4096 | 16,777,216 B (16 MiB) |
| FP32 weight scales, one per output channel | 4096 | 16 KiB |
| INT32 bias at scale \\(S_x S_{w,j}\\) | 4096 | 16 KiB |
| Requantization multiplier \\(M_j\\) (INT32) and shift \\(n_j\\) (INT8) | 4096 | 20 KiB |
| Input and output activation \\((S, Z)\\) | 2 pairs | 16 B |
*Table 13.1 — Quantized linear-layer weights and metadata.*

Table 13.1 totals 52 KiB of metadata, 0.32% of the weight bytes; the layer
uses one quarter the storage of its 64 MiB FP32 original. Per-channel
quantization costs little in storage; its cost lies in the kernel support
described in Chapter 11. TFLite FlatBuffers and ONNX Q/DQ models store scales
and zero-points and let the runtime derive \\(M_j\\) and \\(n_j\\), while
compiled engines can store the derived integers. Activation parameters remain
fixed at inference, so no kernel scans the tensor to find its range.

## When PTQ Works

PTQ preserves the trained distributions exactly as they are. It works when those distributions fit the grid, which in practice means three conditions. Weight channels have compact ranges, so per-channel INT8 gives each channel fine resolution. Activations are bounded, so a percentile or entropy observer covers the meaningful values with a small step. And the backend fuses the model's operator chains, so the number of boundaries, and thus of rounding steps, stays close to one per layer.

ResNet-style convolutional networks meet all three. Batch normalization keeps
pre-activation statistics centered and scaled, ReLU bounds activations below
at zero, and Conv-BN-ReLU commonly fuses. INT8 PTQ with per-channel weights
and entropy or percentile calibration often stays within a few tenths of a
point of float top-1 accuracy.

Vision transformers, DETR detectors and Whisper encoders need their own
calibration checks. Inspect post-softmax values, post-GELU activations and
LayerNorm outputs for peaked distributions or channel outliers. PTQ4ViT uses
twin-uniform quantization and a Hessian-guided metric for ViT activations;
RepQ-ViT reparameterizes channel-wise LayerNorm quantization to a
hardware-friendly layer-wise grid and uses a log2 grid for post-softmax
values. For DETR, vary image scales and object-query counts; for Whisper, use the
deployed audio lengths, language mix and mel-spectrogram preprocessing. These
models often lack batch normalization, so batch-statistic-based synthetic
data is not a drop-in replacement for their real input distributions.

## Calibration Without Original Data

When policy or licensing prevents access to training examples, a data-free
method can synthesize calibration inputs from model statistics. ZeroQ
optimizes synthetic images so intermediate batch-normalization means and
variances match the stored running statistics, then uses those images to
calibrate ranges. This provides a fallback for convolutional networks with
batch normalization; it does not recover the true input distribution, and
its statistics offer little guidance for ViT, DETR or Whisper models without
batch normalization. Validate the resulting model on an approved held-out
task set before deployment.

## Where Plain PTQ Breaks

PTQ can lose resolution when a few values set a shared tensor range. Chapter
12 showed this for an activation under MinMax; the weight example shows why
granularity matters as much as observer choice.

Consider a weight tensor with 4096 output channels, each holding one value:
4095 are 0.05 and one is 5.2. Suppose the target supports only per-tensor
weight scales, as some NPUs and DSPs do (Chapter 11). Symmetric INT8 gives

\\[
S = \frac{5.2}{127} = 0.04094.
\\]

The typical values span only \\(0.05 / 0.04094 = 1.22\\) steps per side, so
they map to codes \\(-1, 0, 1\\). Values 0.030 and 0.035 both become code 1
(0.0409). With per-channel scales, \\(S = 0.05/127 = 0.000394\\), and the
same values map to codes 76 and 89. Listing 13.2 computes these codes and
\\(\rho\\).

Activations are the harder case, because Chapter 5 showed that per-channel activation scales do not factor out of the dot product and so integer kernels use per-tensor activation scales. One activation channel that runs 50 times larger than the others produces exactly the arithmetic above, and no choice of observer recovers it: MinMax collapses the typical channels and any clipping observer destroys the large channel. The repairs move range between tensors. Cross-layer equalization, later in this chapter, does it between consecutive weight tensors. SmoothQuant (Chapter 18) applies the same idea between activations and weights.

### The Outlier Ratio

Define the **outlier ratio** \\(\rho\\) over the values that share one scale:

\\[
\rho = \frac{\max \lvert x \rvert}{P_{99.9}(\lvert x \rvert)},
\\]

the largest absolute value divided by the 99.9th percentile of absolute values.
For per-tensor quantization, compute both statistics over the tensor; for
per-channel quantization, compute them over each row. When the maximum sets
the range, the bulk uses about \\(1/\rho\\) of the available codes. With a
symmetric \\(b\\)-bit grid, that is approximately
\\((q_{\max}-q_{\min}+1)/\rho\\) codes. Thus \\(\rho=10\\) leaves about 25.5
INT8 codes but only 1.5 INT4 codes for the 99.9th-percentile range. The
threshold is a screening heuristic, not a universal pass/fail limit.

In the weight example, the largest channel contains 1 of 4096 values above
the others. The per-tensor 99.9th percentile is about 0.05, giving
\\(\rho \approx 104\\); within each output channel, \\(\rho\\) is near 1.
Listing 13.2 computes the shared-scale range collapse and the per-tensor
outlier ratio.

```python
import numpy as np

weights = np.full((4096, 1), 0.05)
weights[-1, 0] = 5.2
values = np.array([0.030, 0.035])
scale_tensor = np.max(np.abs(weights)) / 127
scale_rows = np.max(np.abs(weights), axis=1) / 127
codes_tensor = np.rint(values / scale_tensor).astype(int)
codes_row = np.rint(values / scale_rows[0]).astype(int)
rho = np.max(np.abs(weights)) / np.percentile(
    np.abs(weights), 99.9)
print(codes_tensor, codes_row, rho)
assert np.array_equal(codes_tensor, [1, 1])
assert np.array_equal(codes_row, [76, 89])
assert rho == 104
```

*Listing 13.2 — Per-tensor weight collapse and outlier ratio. Full code: `code/ch13/ptq_diagnostics.py`.*

## Cross-Layer Equalization

**Cross-layer equalization** (CLE) rescales the channels of two consecutive layers so that each channel's range is balanced between them, without changing the function the pair computes. It applies to a linear or convolution layer followed by a piecewise-linear activation such as ReLU and then another linear layer, which is exactly the Part II block.

ReLU is positively homogeneous,
\\(\mathrm{ReLU}(x / s) = \mathrm{ReLU}(x)/s\\) for any \\(s > 0\\). Divide
output channel \\(i\\) of Linear1 (row \\(i\\) of \\(W_1\\), and bias
\\(b_{1,i}\\)) by \\(s_i\\), and multiply input channel \\(i\\) of Linear2
(column \\(i\\) of \\(W_2\\)) by \\(s_i\\). In matrix form, with
\\(D = \mathrm{diag}(s)\\),

\\[
W_1^{\prime} = D^{-1} W_1, \qquad b_1^{\prime} = D^{-1} b_1, \qquad W_2^{\prime} = W_2 D,
\\]

The pair's output is preserved:

\\[
W_2D\,\mathrm{ReLU}\!\left(D^{-1}(W_1x+b_1)\right)
= W_2\,\mathrm{ReLU}(W_1x+b_1).
\\]

Let \\(r_{1,i}\\) be the absolute maximum of row \\(i\\) of \\(W_1\\) and
\\(r_{2,i}\\) the absolute maximum of column \\(i\\) of \\(W_2\\). After scaling
they become \\(r_{1,i}/s_i\\) and \\(r_{2,i}s_i\\). Choosing

\\[
s_i = \sqrt{r_{1,i} / r_{2,i}}
\\]

makes both equal to \\(\sqrt{r_{1,i}r_{2,i}}\\). This balances the two
per-tensor ranges for each channel without changing the floating-point
function.

Take a two-channel example. Linear1 has row ranges \\(r_1 = (8.0, 0.5)\\)
and Linear2 has column ranges \\(r_2 = (0.2, 1.0)\\). Under per-tensor
symmetric INT8, \\(W_1\\) gets \\(S = 8.0/127\\), and the second channel
(range 0.5) spans only 7.9 codes per side. The equalization factors are
\\(s = (\sqrt{40}, \sqrt{0.5}) = (6.325, 0.707)\\). After scaling, both
layers have channel ranges \\((1.265, 0.707)\\), so the second channel of
\\(W_1\\) spans \\(0.707 / (1.265/127) = 71\\) codes per side and the smallest
channel of \\(W_2\\) also gets 71, up from 25. Listing 13.3 implements the
rewrite for a pair of linear layers.

```python
import torch

@torch.no_grad()
def equalize_pair(lin1, lin2, eps=1e-8):
    """Cross-layer equalization for Linear1 -> ReLU -> Linear2, in place."""
    W1, b1, W2 = lin1.weight, lin1.bias, lin2.weight   # W: [out, in]
    r1 = W1.abs().amax(dim=1)                          # rows of W1
    r2 = W2.abs().amax(dim=0)                          # columns of W2
    s = torch.sqrt(r1 / (r2 + eps)).clamp(min=eps)
    W1.div_(s[:, None])
    b1.div_(s)
    W2.mul_(s[None, :])
    return s
```

*Listing 13.3 — Cross-layer equalization of one layer pair. Full code: `code/ch13/cross_layer_equalization.py`.*

CLE matters most where weights must use per-tensor scales, and the canonical case is MobileNet-style depthwise-separable networks, whose depthwise layers have per-channel ranges spanning orders of magnitude. Nagel et al. (2019) report that per-tensor INT8 PTQ of MobileNetV2 collapses to 0.1% top-1 accuracy and that CLE, bias absorption and bias correction together restore it to 71.2%, about half a point below the 71.7% float model. Under per-channel weight scales CLE adds less, because each channel already has its own step. CLE requires the activation between the pair to be positively homogeneous. ReLU qualifies, ReLU6 qualifies only when the clamp at 6 is moved by the same factor, and GELU and SiLU do not qualify.

Equalization divides channel \\(i\\) of the intermediate activation by
\\(s_i\\), so channels with \\(s_i < 1\\) grow. A large positive bias can then
dominate the activation's per-tensor range. **Bias absorption** removes that
offset: if the preceding batch-normalization output is approximately
\\(\mathcal{N}(\beta_i,\gamma_i^2)\\), choose
\\(c_i=\max(0,\beta_i-3|\gamma_i|)\\), three standard deviations below its
mean. Subtract \\(c\\) from \\(b_1\\) and add \\(W_2c\\) to \\(b_2\\). For
\\(z\ge c\\), \\(\mathrm{ReLU}(z-c)=\mathrm{ReLU}(z)-c\\), so this rewrite
preserves outputs in that region while reducing the activation's range.

## Bias Correction

Rounding errors in one output channel's weights rarely cancel exactly. When
inputs have a nonzero mean, as post-ReLU activations do, leftover error shifts
that channel's output. **Bias correction** measures and subtracts the shift.

Let \\(\Delta W = \hat W - W\\) be the weight quantization error. The quantized layer's output error is \\(\Delta y = \Delta W x\\) for one input column \\(x\\), and its expectation over inputs is

\\[
\mathbb{E}[\Delta y] = \Delta W \, \mathbb{E}[x].
\\]

Replacing the bias by \\(b^{\prime} = b - \Delta W\,\mathbb{E}[x]\\) makes
the quantized layer's mean output match the float layer's. *Empirical* bias
correction estimates \\(\mathbb{E}[x]\\) from calibration data. *Data-free*
bias correction derives it from the preceding batch-normalization layer's
\\(\beta\\) and \\(\gamma\\) under a Gaussian-then-ReLU assumption, as in Nagel
et al. (2019).

An illustrative channel with a coarse step \\(S = 0.1\\) shows the size of the effect. Its weights are \\((0.42, -0.17, 0.88, 0.06)\\), which round to \\((0.4, -0.2, 0.9, 0.1)\\), so \\(\Delta w = (-0.02, -0.03, +0.02, +0.04)\\). With input means \\(\mathbb{E}[x] = (1.2, 0.8, 0.5, 2.0)\\),

\\[
\mathbb{E}[\Delta y] = -0.024 - 0.024 + 0.010 + 0.080 = 0.042,
\\]

so the corrected bias is \\(b - 0.042\\). In the deployed INT32 bias this
becomes a shift of \\(-0.042/(S_x S_w)\\) accumulator units. Bias correction
removes the error mean; per-input variation remains. Listing 13.4 shows the
empirical version.

```python
import torch

@torch.no_grad()
def empirical_bias_correction(lin, w_quant, calib_inputs):
    """Shift lin.bias so the quantized layer's mean output matches float."""
    x = torch.cat([t.reshape(-1, t.shape[-1]) for t in calib_inputs])
    x_mean = x.mean(dim=0)                 # E[x], one value per input channel
    delta_w = w_quant - lin.weight         # [out, in]
    lin.bias -= delta_w @ x_mean           # b' = b - dW E[x]
```

*Listing 13.4 — Empirical bias correction using calibration inputs. Full code: `code/ch13/bias_correction.py`.*

## AdaRound

Round-to-nearest treats each weight alone. **AdaRound** (adaptive rounding)
chooses each weight's direction using the layer's calibration inputs. Correlated
inputs make combinations of rounding errors matter: errors that increase
individual weight error can reduce a neuron's output error.

A neuron computes \\(y=w_1x_1+w_2x_2\\), with \\(w=(0.26,0.33)\\) and
illustrative step \\(S=0.1\\). Four correlated calibration inputs are
\\((1.0,0.9)\\), \\((0.5,0.45)\\), \\((0.8,0.75)\\) and \\((1.2,1.0)\\).
Table 13.2 compares the four possible up/down choices. Codes (3,3) are RTN:
the first weight rounds up and the second down.

| Codes \\((q_1,q_2)\\) | Direction \\((w_1,w_2)\\) | MSE |
|---|---|---:|
| (3, 3) | up, down (RTN) | \\(1.56\\times10^{-4}\\) |
| (2, 4) | down, up | \\(8.9\\times10^{-6}\\) |
| (2, 3) | down, down | \\(6.21\\times10^{-3}\\) |
| (3, 4) | up, up | \\(8.58\\times10^{-3}\\) |
*Table 13.2 — Mean squared output error for the two-weight example.*

For RTN (3,3), the output errors are \\((0.0130,0.0065,0.0095,0.0180)\\);
for (2,4) they are \\((0.0030,0.0015,0.0045,-0.0020)\\). The RTN weight errors
are \\(+0.04\\) and \\(-0.03\\); the lower-error choice uses \\(-0.06\\) and
\\(+0.07\\), which cancel on these inputs. The output MSE falls by about 18×
even though both individual weight errors grow. For one output row and input
vector \\(x\\), this reconstruction error is
\\(\mathbb{E}[(\Delta w^\top x)^2]
=\Delta w^\top\mathbb{E}[xx^\top]\Delta w\\). The input correlation matrix
therefore determines which combinations of rounding errors are inexpensive.

AdaRound relaxes each binary up/down decision into a trainable value
\\(h(V)\\). For a weight tensor \\(W\\), fixed scale \\(S\\), and rounding
variable tensor \\(V\\), the soft-quantized weight is

\\[
\widetilde W=S\cdot\mathrm{clamp}
\left(\left\lfloor W/S\right\rfloor+h(V),q_{\min},q_{\max}\right),
\qquad
h(V)=\mathrm{clamp}\left(\sigma(V)(\zeta-\eta)+\eta,0,1\right),
\\]

where \\(\sigma\\) is the sigmoid, \\(\zeta=1.1\\), and \\(\eta=-0.1\\).
Stretching the sigmoid beyond \\([0,1]\\) lets the outer clamp reach exactly
zero and one at finite \\(V\\); the un-stretched sigmoid approaches those
values only asymptotically. The regularizer

\\[
f_{\mathrm{reg}}(V)=\sum_{i,j}
\left(1-\left|2h(V_{i,j})-1\right|^\beta\right)
\\]

penalizes soft decisions near one half. The exponent \\(\beta\\) controls
penalty sharpness; the INT4 example skips the regularizer for the first 20%
of steps, then anneals \\(\beta\\) linearly from 20 to 2. Its weight is
\\(\lambda=10^{-7}\\). AdaRound minimizes the expected
reconstruction error plus this regularizer:

\\[
\mathcal{L}(V)=
\mathbb{E}_{x}\left[
\left\|f_a(Wx)-f_a(\widetilde W\widehat x)\right\|_F^2
\right]+\lambda f_{\mathrm{reg}}(V).
\\]

Here \\(\widehat x\\) is the input produced by already-quantized preceding
layers, and \\(f_a\\) is the layer's activation; the two-weight example uses
\\(\widehat x=x\\) and the identity activation. The full script in Listing 13.5
initializes \\(V\\) by inverting the stretched sigmoid at each weight's
fractional code, clipping the inverse input to \\([10^{-4},1-10^{-4}]\\), then
optimizes it with Adam at learning rate 0.01.
For the two-weight example, it evaluates all four binary choices
directly; this exhaustive search is the exact discrete solution for two
weights and reproduces Table 13.2.

```python
for step in range(steps):
    h = rectified_sigmoid(v)
    quantized = scale * (base + h).clamp(qmin, qmax)
    error = inputs @ (weight - quantized).T
    loss = error.square().mean()
    if step >= warmup:
        progress = (step - warmup) / max(1, steps - warmup)
        beta = 20.0 - 18.0 * progress
        loss += 1e-7 * (1.0 - (2.0 * h - 1.0).abs().pow(beta)).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

hard_h = (rectified_sigmoid(v).detach() >= 0.5).to(weight.dtype)
result = scale * (base + hard_h).clamp(qmin, qmax)
```

*Listing 13.5 — AdaRound reconstruction and β annealing. Full code: `code/ch13/adaround.py`.*

AdaRound treats layers independently and can miss interactions across layer
boundaries. BRECQ reconstructs adjacent-layer blocks, weighting output errors
with a Fisher-information approximation. Block granularity balances
cross-layer dependence against overfitting a small calibration set. Li et al.
(2021) report low-bit results, including W4A4 image models; the gains depend
on architecture, data and metric. In a seeded Linear-ReLU-Linear example,
jointly tuning both layers' INT4 rounding variables against the block output
reduces MSE from \\(7.67\\times10^{-4}\\) (RTN) to
\\(4.33\\times10^{-4}\\). Listing 13.6 shows the reconstruction loop. It is
a teaching example with fixed activation parameters and plain output MSE,
not a full BRECQ implementation with Fisher weighting.

```python
for step in range(steps):
    quantized1 = soft_weight(weight1, scale1, v1)
    quantized2 = soft_weight(weight2, scale2, v2)
    hidden = activation_qdq(
        F.relu(F.linear(inputs_q, quantized1)), hidden_scale, 255)
    output = F.linear(hidden, quantized2)
    loss = (target - output).square().mean()
    if step >= warmup:
        progress = (step - warmup) / (steps - warmup)
        beta = 20.0 - 18.0 * progress
        reg = sum(rounding_regularizer(v, beta) for v in (v1, v2))
        loss += 1e-7 * reg
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

*Listing 13.6 — Joint reconstruction of a two-layer block. Full code: `code/ch13/brecq_block.py`.*

QDrop randomly bypasses activation quantization during reconstruction while
jointly optimizing weights and activation parameters. Wei et al. (2022)
evaluate it at W4A4 and other
settings. Random drops expose the optimizer to a wider set of intermediate
activations. Both methods need representative inputs and task-level
validation. AdaRound is the layer-local baseline; BRECQ and QDrop spend more
reconstruction work to model interactions or perturb activation paths.

## Choosing the Next Step

Validate the PTQ model against the float baseline on the task metric. If the gap is within the budget, deploy. If it is not, the statistics collected during the pipeline point at the next step. Large outlier ratios on weight tensors under per-tensor scales call for CLE or per-channel scales. A high saturation rate at some boundaries calls for a different observer or a broader calibration set (Chapter 12). A systematic mean shift in some layers' outputs calls for bias correction. If none of these apply, or they apply and the gap remains, measure which layers cause the loss: Chapter 15 gives the sensitivity analysis that does this, and its result decides between keeping a few layers in higher precision and training the model to tolerate quantization with QAT (Chapter 14).

## Summary

Post-training quantization converts a trained float model into an integer model with no further training. Its pipeline loads the model in evaluation mode, fuses and folds the graph, optionally equalizes weight ranges, calibrates activation observers and freezes them, quantizes weights and biases, lowers the graph to integer kernels and validates the result. The deployed artifact is the integer weights plus a few kilobytes of constants per layer, and all activation parameters are fixed.

Plain PTQ works when trained distributions fit the grid and loses resolution
when a few values set a shared scale. The outlier ratio
\\(\rho = \max\lvert x \rvert / P_{99.9}(\lvert x \rvert)\\) estimates the
remaining grid resolution: at \\(\rho=10\\), the bulk has about 25.5 INT8
codes or 1.5 INT4 codes. Per-channel weight scales repair the weight case;
per-tensor activation ranges can be balanced by cross-layer equalization.

Cross-layer equalization balances adjacent weight-channel ranges through a
ReLU, and bias correction removes the mean output shift from rounding errors.
AdaRound uses calibration inputs to choose correlated weight-rounding
directions; BRECQ reconstructs blocks and QDrop perturbs activation
quantization during reconstruction. ZeroQ-style synthetic inputs provide a
fallback when original calibration data is unavailable. When PTQ repairs leave
an unacceptable task-metric gap, Chapter 14 trains the model with quantization
in the forward pass.

## Further Reading

- Nagel, M., van Baalen, M., Blankevoort, T., Welling, M. (2019). *Data-Free Quantization Through Weight Equalization and Bias Correction*. ICCV.
- Nagel, M., Amjad, R. A., van Baalen, M., Louizos, C., Blankevoort, T. (2020). *Up or Down? Adaptive Rounding for Post-Training Quantization*. ICML.
- Li, Y., et al. (2021). *BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction*. ICLR.
- Wei, X., Gong, R., Li, Y., Liu, X., Yu, F. (2022). *QDrop: Randomly Dropping Quantization for Extremely Low-bit Post-Training Quantization*. arXiv:2203.05740.
- Cai, Y., Yao, Z., Dong, Z., Gholami, A., Mahoney, M., Keutzer, K. (2020). *ZeroQ: A Novel Zero Shot Quantization Framework*. CVPR.
- Yuan, Z., Xue, C., Chen, Y., Wu, Q., Sun, G. (2022). *PTQ4ViT: Post-Training Quantization for Vision Transformers with Twin Uniform Quantization*. ECCV.
- Li, Z., Xiao, J., Yang, L., Gu, Q. (2023). *RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers*. ICCV.
- Li, X., et al. (2023). *Q-Diffusion: Quantizing Diffusion Models*. ICCV.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Wu, H., et al. (2020). *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*. arXiv:2004.09602.
- PyTorch. (2026). *PT2E Quantization*. torchao Documentation.
