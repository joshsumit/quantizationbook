# Chapter 13: Post-Training Quantization

Chapter 12 produced the activation half of a statically quantized model: observers at every boundary of the fused graph, a calibration run, and frozen \\((S, Z)\\) pairs. This chapter assembles those pieces with the weight side into **post-training quantization** (PTQ), the workflow that converts a trained floating-point model into an integer model without further training. PTQ needs a trained model, a few hundred unlabelled inputs and minutes to hours of compute on one machine, which makes it the first thing to try on any model.

Plain PTQ rounds every weight to its nearest grid point and accepts whatever error results. On many convolutional networks that is enough. On others, a few channels with large ranges or a systematic bias in the rounding error cost several points of accuracy. The chapter therefore covers the pipeline first, then the deployed artifact, then where plain PTQ breaks, and finally three techniques that repair it without training: cross-layer equalization, bias correction and adaptive rounding (AdaRound). By the end you can run a PTQ flow, predict from a tensor's statistics whether it will quantize well, and apply the right repair when it does not.

## The PTQ Pipeline

The PTQ pipeline has nine steps. Every framework implements some subset of them under different names, and the order matters: each step consumes the output of the one before.

1. **Load the trained model in evaluation mode.** The float weights are the starting point and stay fixed, except where steps 3 and 7 rewrite them exactly or deliberately.
2. **Fuse and fold.** Apply the backend's fusion recipe and fold batch normalisation into the preceding convolution or linear layer (Chapter 10). This fixes the set of boundaries that will exist at deployment.
3. **Equalize (optional).** Apply cross-layer equalization to rescale weight channels so that they quantize well. This rewrite is exact in floating point.
4. **Insert observers** at every remaining activation boundary and on every weight tensor (Chapter 12).
5. **Calibrate.** Run the calibration set through the model; observers record statistics.
6. **Freeze.** Compute each boundary's \\((S, Z)\\) and stop the observers.
7. **Quantize weights.** Round each weight to INT8 (or INT4) with its per-channel scale, by round-to-nearest or by AdaRound, and apply bias correction.
8. **Convert and lower.** Quantize biases to INT32 at scale \\(S_x S_w\\) (Chapter 7), compute each boundary's requantization multiplier and shift (Chapter 9), and replace float operators with the backend's integer kernels.
9. **Validate.** Measure the task metric on a labelled validation set disjoint from the calibration set, and compare it with the float baseline.

Figure 13.1 lays the same steps on a timeline, which makes the cost structure visible. Training takes days to months and happens once. PTQ runs on one machine in minutes for a CNN and in an hour or two for a large language model. Deployment runs indefinitely with constants that PTQ fixed.

```text
TRAINING              POST-TRAINING QUANTIZATION                         DEPLOYMENT
(days to months)      (minutes to hours, one machine)                    (indefinitely)

trained FP32 ---> 1 eval mode
model             2 fuse, fold BN ............ fixes the boundary set
                  3 cross-layer equalization (optional)
                  4 insert observers
                  5 calibrate: 100-1000 unlabelled samples
                  6 freeze (S, Z) per boundary
                  7 quantize weights: RTN or AdaRound,
                    then bias correction
                  8 convert: INT32 bias, multipliers M and
                    shifts n, integer kernels                ---> INT8 weights
                  9 validate on held-out labelled data            constant (S, Z)
                                                                  integer graph
```

*Figure 13.1 — The PTQ pipeline as a timeline. Observers exist only during steps 4–6; conversion removes them and keeps their constants.*

In PyTorch the current entry point is the PT2E flow, which captures the model as an ATen graph with `torch.export`, lets a backend-specific *quantizer* annotate which tensors to quantize and how, and emits a graph of quantize-dequantize pairs (the QDQ form of Chapter 8) that the backend compiler lowers to integer kernels. Listing 13.1 runs it for the x86 Inductor backend, whose default configuration uses UINT8 asymmetric per-tensor activations with a histogram observer and INT8 symmetric per-channel weights.

```python
import torch
from torch.ao.quantization.quantize_pt2e import prepare_pt2e, convert_pt2e
from torch.ao.quantization.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)

def ptq_pt2e(model, example_inputs, calib_loader, num_batches=32):
    model.eval()                                                 # step 1
    graph = torch.export.export(model, example_inputs, strict=True).module()  # ATen graph
    quantizer = X86InductorQuantizer()
    quantizer.set_global(get_default_x86_inductor_quantization_config())
    prepared = prepare_pt2e(graph, quantizer)     # steps 2 and 4: fold BN, observers
    with torch.no_grad():                         # step 5: labels are ignored
        for i, (x, _) in enumerate(calib_loader):
            if i == num_batches:
                break
            prepared(x)
    quantized = convert_pt2e(prepared)            # steps 6-7: freeze, emit Q/DQ
    torch._inductor.config.freezing = True        # constant weights: INT8 lowering
    return torch.compile(quantized)               # step 8: lower to INT8 kernels
```

*Listing 13.1 — PTQ with the PyTorch PT2E flow (prepare, calibrate, convert, lower). Full code: `code/ch13/ptq_pt2e.py`.*

> **Note:** The PT2E entry points have moved between releases. Older PyTorch versions capture the graph with `torch.export.export_for_training`. PyTorch 2.10 still accepts the `torch.ao.quantization` imports shown, with a deprecation warning, and needs `strict=True` at export so that the quantizer can match its patterns. The maintained home of `prepare_pt2e`, `convert_pt2e` and the quantizers is the `torchao.quantization.pt2e` package, under the same names. The steps are unchanged. Appendix A lists the equivalent flows in ONNX Runtime, TensorRT and vendor toolchains.

### Weight Quantization and Bias

Step 7 is where PTQ touches the weights. The baseline is **round-to-nearest** (RTN): each weight independently takes the nearest code under the scale that covers it,

\\[
q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{w}{S}\right),\; q_{\min},\; q_{\max}\right),
\\]

where \\(S\\) is the weight's scale (here the per-channel scale \\(S_j\\) of its output channel; Chapter 20 uses one scale per group of input columns) and \\([q_{\min}, q_{\max}]\\) is the code range of the target format, \\([-127, 127]\\) for symmetric INT8. RTN needs no data and no optimisation, which makes it the reference point for every weight-rounding method in this book. It minimises the error of each weight in isolation, which Section 'AdaRound' shows is a different goal from minimising the error of the layer's output. After the weights are rounded, step 8 quantizes each bias to INT32 at the accumulator scale \\(S_x S_{w,j}\\) and folds in the zero-point correction terms from Chapter 7. The bias keeps 32 bits because its rounding error at that tiny scale is negligible and because it is the cheapest place to absorb corrections, a property bias correction exploits.

### Keeping First and Last Layers in Higher Precision

Many PTQ recipes keep the first and last layers of a network in higher precision by default, either INT8 when the rest of the model goes to INT4, or FP16 when the rest goes to INT8. The first layer of a vision model sees raw pixels on three input channels, so each output depends on only \\(3 k^2\\) products (27 for a 3×3 kernel) and any error it introduces passes through every later layer, which can amplify it (Chapter 9). The last layer produces the logits or token probabilities directly, so its error reaches the task metric without passing through any later layer that might attenuate it. Both layers are a small fraction of the compute in most models, so keeping them wide costs little speed. Treat the rule as a starting point; Chapter 15 measures which layers are actually sensitive.

## The Deployed Model

A PTQ model is a set of integer tensors plus the constants that interpret them. For one 4096×4096 linear layer with per-channel INT8 weights, the artifact holds the following.

| Component | Count | Size |
|---|---|---|
| INT8 weight codes | 4096 × 4096 | 16,777,216 B (16 MiB) |
| FP32 weight scales, one per output channel | 4096 | 16 KiB |
| INT32 bias at scale \\(S_x S_{w,j}\\) | 4096 | 16 KiB |
| Requantization multiplier \\(M_j\\) (INT32) and shift \\(n_j\\) (INT8) | 4096 | 20 KiB |
| Input and output activation \\((S, Z)\\) | 2 pairs | 16 B |

The metadata totals 52 KiB, 0.32% of the weight bytes, and the layer is 4× smaller than its 64 MiB FP32 original. Per-channel quantization therefore costs almost nothing in storage; its cost lies in the kernel support Chapter 11 described. Formats such as TFLite flatbuffers and ONNX QDQ models store the scales and zero-points and let the runtime derive \\(M_j\\) and \\(n_j\\) at load time, while compiled engines such as TensorRT plans and QNN context binaries store the derived integers directly. Either way, the activation constants are fixed: at inference time no kernel scans a tensor to find its range.

## When PTQ Works

PTQ preserves the trained distributions exactly as they are. It works when those distributions fit the grid, which in practice means three conditions. Weight channels have compact ranges, so per-channel INT8 gives each channel fine resolution. Activations are bounded, so a percentile or entropy observer covers the meaningful values with a small step. And the backend fuses the model's operator chains, so the number of boundaries, and thus of rounding steps, stays close to one per layer.

ResNet-style convolutional networks meet all three. Batch normalisation keeps pre-activation statistics centred and scaled, ReLU bounds activations below at zero, and Conv-BN-ReLU fuses on every backend. INT8 PTQ with per-channel weights and entropy or percentile calibration typically keeps these models within a few tenths of a point of their float top-1 accuracy. Large language models violate the second condition systematically, for reasons Chapter 17 develops.

## Where Plain PTQ Breaks

The common way PTQ breaks is a tensor whose range is set by a few values far larger than the rest. Chapter 12 showed it for one activation under MinMax. The weight-side version shows why granularity matters as much as the observer.

Consider a 4096-channel weight tensor in which 4095 output channels have absolute maximum 0.05 and one channel reaches 5.2. Suppose the target supports only per-tensor weight scales, as some NPUs and DSPs do (Chapter 11). Symmetric INT8 gives

\\[
S = \frac{5.2}{127} = 0.04094.
\\]

A typical channel's range \\([-0.05, 0.05]\\) spans \\(0.05 / 0.04094 = 1.22\\) steps on each side, so every weight in 4095 channels quantizes to one of the three codes \\(-1, 0, 1\\). The weights 0.030 and 0.035 both become code 1 (0.0409), and the layer has lost almost all of its information. With per-channel scales the same channel gets \\(S = 0.05/127 = 0.000394\\), and 0.030 and 0.035 map to the distinct codes 76 and 89. Per-channel quantization repairs the weight case completely.

Activations are the harder case, because Chapter 5 showed that per-channel activation scales do not factor out of the dot product and so integer kernels use per-tensor activation scales. One activation channel that runs 50 times larger than the others produces exactly the arithmetic above, and no choice of observer recovers it: MinMax collapses the typical channels and any clipping observer destroys the large channel. The repairs move range between tensors. Cross-layer equalization, later in this chapter, does it between consecutive weight tensors. SmoothQuant (Chapter 18) applies the same idea between activations and weights.

### The Outlier Ratio

A single statistic predicts this failure before any quantization runs, and the rest of the book uses it as its outlier heuristic. Define the **outlier ratio** of a tensor as

\\[
\rho = \frac{\max \lvert x \rvert}{P_{99.9}(\lvert x \rvert)},
\\]

the largest absolute value divided by the 99.9th percentile of absolute values, measured over the scope that will share one scale (the whole tensor for per-tensor quantization, one row for per-channel). Under a range set by the maximum, the values below the 99.9th percentile occupy about \\(1/\rho\\) of the grid. A ratio above 10 leaves the bulk of the tensor less than a tenth of the grid, fewer than 26 of the 255 steps of an 8-bit grid and about 4.7 bits of effective resolution, and marks the tensor for attention. In the weight example, the outlier channel holds 1 of every 4096 elements, fewer than the 0.1% that the percentile excludes, so the 99.9th percentile is about 0.05 and \\(\rho \approx 104\\) per tensor. Per channel, every row has \\(\rho\\) near 1. Compute \\(\rho\\) for every weight tensor and every calibrated activation as a routine part of step 5.

## Cross-Layer Equalization

**Cross-layer equalization** (CLE) rescales the channels of two consecutive layers so that each channel's range is balanced between them, without changing the function the pair computes. It applies to a linear or convolution layer followed by a piecewise-linear activation such as ReLU and then another linear layer, which is exactly the Part II block.

The rewrite rests on one property: ReLU is positively homogeneous, \\(\mathrm{ReLU}(x / s) = \mathrm{ReLU}(x)/s\\) for any \\(s > 0\\). Divide output channel \\(i\\) of Linear1 (row \\(i\\) of \\(W_1\\), and bias \\(b_{1,i}\\)) by \\(s_i\\), and multiply input channel \\(i\\) of Linear2 (column \\(i\\) of \\(W_2\\)) by \\(s_i\\). In matrix form, with \\(D = \mathrm{diag}(s)\\),

\\[
W_1^{\prime} = D^{-1} W_1, \qquad b_1^{\prime} = D^{-1} b_1, \qquad W_2^{\prime} = W_2 D,
\\]

and the pair computes the same output as before. Let \\(r_{1,i}\\) be the absolute maximum of row \\(i\\) of \\(W_1\\) and \\(r_{2,i}\\) the absolute maximum of column \\(i\\) of \\(W_2\\). After scaling they become \\(r_{1,i}/s_i\\) and \\(r_{2,i} s_i\\). Choosing

\\[
s_i = \sqrt{r_{1,i} / r_{2,i}}
\\]

makes both equal to \\(\sqrt{r_{1,i} r_{2,i}}\\), which Nagel et al. (2019) show maximises the total relative precision of the pair under per-tensor quantization.

Take a two-channel example. Linear1 has row ranges \\(r_1 = (8.0, 0.5)\\) and Linear2 has column ranges \\(r_2 = (0.2, 1.0)\\). Under per-tensor symmetric INT8, \\(W_1\\) gets \\(S = 8.0/127\\), and channel 1 spans only 7.9 codes per side. The equalization factors are \\(s = (\sqrt{40}, \sqrt{0.5}) = (6.325, 0.707)\\). After scaling, both layers have channel ranges \\((1.265, 0.707)\\), so channel 1 of \\(W_1\\) spans \\(0.707 / (1.265/127) = 71\\) codes per side and the smallest channel of \\(W_2\\) also gets 71, up from 25. The narrowest channel in either layer gained a factor of 9 in resolution, at no cost at inference time. Listing 13.2 implements the rewrite for a pair of linear layers.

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

*Listing 13.2 — Cross-layer equalization of one layer pair. Full code: `code/ch13/cross_layer_equalization.py`.*

CLE matters most where weights must use per-tensor scales, and the canonical case is MobileNet-style depthwise-separable networks, whose depthwise layers have per-channel ranges spanning orders of magnitude. Nagel et al. report that per-tensor INT8 PTQ of MobileNetV2 collapses to 0.1% top-1 accuracy and that CLE, bias absorption and bias correction together restore it to 71.2%, about half a point below the 71.7% float model. Under per-channel weight scales CLE adds less, because each channel already has its own step. CLE requires the activation between the pair to be positively homogeneous. ReLU qualifies, ReLU6 qualifies only when the clamp at 6 is moved by the same factor, and GELU and SiLU do not qualify.

Equalization divides channel \\(i\\) of the intermediate activation by \\(s_i\\), so channels with \\(s_i < 1\\) grow, and a channel with a large positive bias can then dominate that activation's per-tensor range. **Bias absorption**, the companion rewrite from the same paper, removes the offset: for each channel, pick an offset \\(c_i\\) that the pre-activation exceeds on almost every input (Nagel et al. use \\(c_i = \max(0, \beta_i - 3\gamma_i)\\) from the preceding batch norm), subtract \\(c\\) from \\(b_1\\) and add \\(W_2 c\\) to \\(b_2\\). Wherever the ReLU is in its linear region the subtraction passes straight through it, so the pair computes the same function on those inputs while the activation's range shrinks by \\(c_i\\).

## Bias Correction

Rounding errors in one output channel's weights rarely cancel exactly. When the inputs have a non-zero mean, as every post-ReLU activation does, the leftover error becomes a systematic shift in that channel's output. **Bias correction** measures that shift and subtracts it from the bias.

Let \\(\Delta W = \hat W - W\\) be the weight quantization error. The quantized layer's output error is \\(\Delta y = \Delta W x\\) for one input column \\(x\\), and its expectation over inputs is

\\[
\mathbb{E}[\Delta y] = \Delta W \, \mathbb{E}[x].
\\]

Replacing the bias by \\(b^{\prime} = b - \Delta W\,\mathbb{E}[x]\\) makes the quantized layer's mean output match the float layer's. *Empirical* bias correction estimates \\(\mathbb{E}[x]\\) from the calibration set. *Data-free* bias correction derives it from the preceding batch-norm layer's \\(\beta\\) and \\(\gamma\\) under a Gaussian-then-ReLU assumption, which is how Nagel et al. (2019) use it.

An illustrative channel with a coarse step \\(S = 0.1\\) shows the size of the effect. Its weights are \\((0.42, -0.17, 0.88, 0.06)\\), which round to \\((0.4, -0.2, 0.9, 0.1)\\), so \\(\Delta w = (-0.02, -0.03, +0.02, +0.04)\\). With input means \\(\mathbb{E}[x] = (1.2, 0.8, 0.5, 2.0)\\),

\\[
\mathbb{E}[\Delta y] = -0.024 - 0.024 + 0.010 + 0.080 = 0.042,
\\]

so the corrected bias is \\(b - 0.042\\). In the deployed INT32 bias this becomes a shift of \\(-0.042/(S_x S_w)\\) accumulator units. Bias correction removes the mean of the error only; the per-input variation around it remains. It helps most where each output depends on few weights, as in depthwise convolutions and in low-bit layers where \\(\Delta w\\) is large. Listing 13.3 shows the empirical version.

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

*Listing 13.3 — Empirical bias correction using calibration inputs. Full code: `code/ch13/bias_correction.py`.*

## AdaRound

Round-to-nearest treats each weight alone. The layer's output, however, depends on sums of weight errors weighted by inputs, and when inputs are correlated, errors on different weights can cancel or reinforce each other. **AdaRound** (adaptive rounding) chooses, for every weight, whether to round down or up so that the layer's output error is small, using a few hundred to a thousand unlabelled calibration samples.

A two-weight example shows why the choice matters. A neuron computes \\(y = w_1 x_1 + w_2 x_2\\) with \\(w = (0.26, 0.33)\\) and an illustrative coarse step \\(S = 0.1\\). Four calibration inputs, \\((1.0, 0.9)\\), \\((0.5, 0.45)\\), \\((0.8, 0.75)\\) and \\((1.2, 1.0)\\), have strongly correlated components. Each weight can round down or up:

| Codes \\((q_1, q_2)\\) | Rounding | Output errors on the four inputs | Mean squared error |
|---|---|---|---|
| (3, 3) | nearest, nearest | 0.0130, 0.0065, 0.0095, 0.0180 | \\(1.56 \times 10^{-4}\\) |
| (2, 4) | down, up | 0.0030, 0.0015, 0.0045, −0.0020 | \\(8.9 \times 10^{-6}\\) |
| (2, 3) | down, nearest | −0.0870, −0.0435, −0.0705, −0.1020 | \\(6.21 \times 10^{-3}\\) |
| (3, 4) | nearest, up | 0.1030, 0.0515, 0.0845, 0.1180 | \\(8.58 \times 10^{-3}\\) |

Rounding both weights to their nearest codes gives errors of \\(+0.04\\) and \\(-0.03\\) that only partly cancel. Rounding the first weight down (\\(-0.06\\)) and the second up (\\(+0.07\\)) moves each weight farther from its float value but cancels almost completely on these inputs, and the mean squared output error falls by a factor of about 18.

The example generalises through a second-order view of the loss. For one layer, the increase in output error from a weight perturbation \\(\Delta w\\) of one row is \\(\Delta w^\top \mathbb{E}[x x^\top] \Delta w\\), so the input correlation matrix \\(\mathbb{E}[x x^\top]\\) decides which combinations of rounding errors are cheap. Nagel et al. (2020) turn the binary up-or-down choice into a continuous optimisation per layer. Each weight gets a variable \\(V\\), and the quantized weight is

\\[
\tilde w = S \cdot \mathrm{clamp}\left(\left\lfloor \frac{w}{S} \right\rfloor + h(V),\; q_{\min},\; q_{\max}\right), \qquad h(V) = \mathrm{clamp}\left(\sigma(V)(\zeta - \gamma) + \gamma,\; 0,\; 1\right),
\\]

with \\(\sigma\\) the sigmoid and the stretch constants \\(\zeta = 1.1\\), \\(\gamma = -0.1\\). AdaRound minimises the layer's output reconstruction error \\(\lVert W x - \tilde W x \rVert^2\\) over the calibration inputs plus a regulariser that pushes every \\(h(V)\\) to exactly 0 or 1 as an annealed exponent tightens. At the end each weight has a hard up-or-down decision, and the result is an ordinary INT8 or INT4 tensor that any kernel consumes.

AdaRound runs one optimisation of about ten thousand gradient steps per layer, and it needs the inputs of each layer, which a forward pass over the calibration set provides; the original paper quantizes a whole ResNet-18 in about ten minutes on one GPU. Its gains are small at INT8, where every weight has many codes and RTN is already close, and large at 4 bits and below: with 4-bit weights the paper reports ResNet-18 at 68.7% top-1 against 69.7% in float, where RTN reaches only 24.0%. GPTQ (Chapter 21) uses the same \\(\mathbb{E}[x x^\top]\\) objective with a closed-form update that scales to the billions of weights in a large language model.

## Choosing the Next Step

Validate the PTQ model against the float baseline on the task metric. If the gap is within the budget, deploy. If it is not, the statistics collected during the pipeline point at the next step. Large outlier ratios on weight tensors under per-tensor scales call for CLE or per-channel scales. A high saturation rate at some boundaries calls for a different observer or a broader calibration set (Chapter 12). A systematic mean shift in some layers' outputs calls for bias correction. If none of these apply, or they apply and the gap remains, measure which layers cause the loss: Chapter 15 gives the sensitivity analysis that does this, and its result decides between keeping a few layers in higher precision and training the model to tolerate quantization with QAT (Chapter 14). Chapter 16 brings all these signals into one diagnostic order.

## Summary

Post-training quantization converts a trained float model into an integer model with no further training. Its pipeline loads the model in evaluation mode, fuses and folds the graph, optionally equalizes weight ranges, calibrates activation observers and freezes them, quantizes weights and biases, lowers the graph to integer kernels and validates the result. The deployed artifact is the integer weights plus a few kilobytes of constants per layer, and all activation parameters are fixed.

Plain PTQ preserves the trained distributions exactly, so it works when they fit the grid and fails when a few large values set a shared scale. The outlier ratio \\(\rho = \max\lvert x \rvert / P_{99.9}(\lvert x \rvert)\\) predicts that failure: above 10, the bulk of the tensor is left with fewer than 26 steps. Per-channel weight scales repair the weight case, and per-tensor activations need range migration between tensors.

Three repairs need no training. Cross-layer equalization rescales consecutive layers' channels through a ReLU so that both quantize well. Bias correction subtracts the mean output shift that rounding errors cause. AdaRound chooses each weight's rounding direction to minimise the layer's output error, exploiting the correlation of inputs, and matters most at 4 bits. When loss remains after these repairs, the remaining options change the model itself, and Chapter 14 begins with the most direct of them: training the model with quantization in the forward pass.

## Further Reading

- Nagel, M., van Baalen, M., Blankevoort, T., Welling, M. (2019). *Data-Free Quantization Through Weight Equalization and Bias Correction*. ICCV.
- Nagel, M., Amjad, R. A., van Baalen, M., Louizos, C., Blankevoort, T. (2020). *Up or Down? Adaptive Rounding for Post-Training Quantization*. ICML.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Wu, H., et al. (2020). *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*. arXiv:2004.09602.
- Li, Y., et al. (2021). *BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction*. ICLR.
- PyTorch. *PyTorch 2 Export Post Training Quantization*. PyTorch tutorial.
