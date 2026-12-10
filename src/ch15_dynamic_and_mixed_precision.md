# Chapter 15: Dynamic Quantization and Mixed Precision

Chapters 12 to 14 produced statically quantized models: every scale is fixed before inference, whether calibration chose it (PTQ) or training did (QAT). Static quantization rests on two assumptions. The first is that one range per boundary fits every input the model will see. The second is that every layer tolerates the chosen bit width. This chapter covers the two standard remedies for when an assumption fails. **Dynamic quantization** drops the first assumption by computing activation scales from each input at runtime. **Mixed precision** drops the second by giving different layers different precisions, with sensitivity analysis deciding which layers need more bits.

The two remedies answer different questions, one about inputs and one about layers, and they combine freely: a large language model commonly runs dynamic per-token activation scales in most layers and keeps a few layers in higher precision. By the end of this chapter you can choose between static and dynamic activation scales, explain how a runtime implements the dynamic path and what it costs, run a sensitivity analysis, and turn its result into a precision assignment.

## Dynamic Quantization

**Dynamic quantization** keeps weight quantization static and computes activation quantization parameters at inference time from the values actually present. Before each quantized matrix multiply, the runtime reduces the incoming activation tensor to a statistic, usually its absolute maximum (absmax, Chapter 5) or its minimum and maximum, derives \\(S\\) and \\(Z\\) from it, quantizes the tensor and runs the integer kernel. The scale can cover the whole tensor, or one row per token, which Chapter 5 called per-token granularity.

Because the scale comes from the current input, an input whose activations peak at 3.0 gets a grid over \\([-3.0, 3.0]\\) and one that peaks at 8.0 gets a wider grid. Neither input is clipped and neither shares its resolution with the other. No calibration set is needed for activations, so the range-estimation problems of Chapter 12 disappear. The price is runtime work and the loss of the constant-folding that static scales allow. The following table sets the two regimes side by side; it is the single comparison of static and dynamic quantization in this book.

| Property | Static quantization | Dynamic quantization |
|---|---|---|
| Weight parameters | Fixed before deployment | Fixed before deployment |
| Activation parameters | Fixed by calibration or QAT, stored as constants | Computed from each input at runtime |
| Calibration data for activations | Required | Not required |
| Range statistic at inference | None | One reduction per quantized activation |
| Inputs outside the calibrated range | Clipped | Covered by their own scale |
| Requantization between layers | INT32 → INT8 with constant multipliers (Chapter 9) | Usually INT32 → float, then re-quantized by the next layer |
| Typical granularity | Per-tensor activations | Per-tensor or per-token activations |

The requantization row matters for performance. A static graph keeps activations in INT8 from one layer to the next, because the next layer's scale is known when the current layer's epilogue runs. A dynamic graph cannot know the next scale until the next layer's input exists in full, so each quantized layer usually writes a float output, and the next layer computes its scale and quantizes again.

### The Runtime Sequence

Each dynamically quantized linear layer runs five steps:

1. **Reduce.** Compute the absmax or min/max of the input activation, per tensor or per row.
2. **Derive parameters.** Compute \\(S\\) (and \\(Z\\) for asymmetric grids) from the statistic.
3. **Quantize.** Convert the activation to INT8 with those parameters.
4. **Multiply.** Run the INT8 GEMM with INT32 accumulation (Chapter 7).
5. **Rescale.** Multiply the accumulator by \\(S_x S_w\\) in the epilogue and write the output, usually in FP16 or FP32.

Steps 1 to 3 are the overhead. Step 1 must see the entire row or tensor before step 3 can start, so an unfused implementation reads the activation once for the reduction and again for the quantization.

### Per-Token Dynamic Quantization

Per-token scales are the form that large language models use, and a two-token example shows why. Take the activation rows

\\[
x_0 = (0.5,\; -1.2,\; 0.3,\; 0.8), \qquad x_1 = (12.0,\; -3.0,\; 6.5,\; 1.0).
\\]

One symmetric INT8 scale for the whole tensor is \\(12.0/127 = 0.09449\\). Token 0 then quantizes to the codes \\((5, -13, 3, 8)\\) and reaches an SQNR (Chapter 6) of only 28.1 dB, because its values use a tenth of the grid. Per-token scales give token 0 its own \\(S_0 = 1.2/127 = 0.009449\\), its codes become \\((53, -127, 32, 85)\\), and its SQNR rises to 51.8 dB. Token 1 keeps \\(S_1 = 0.09449\\) and its 49.0 dB.

Per-token activation scales combine with per-channel weight scales at no extra cost inside the GEMM. Output element \\((t, j)\\) is the dot product of token row \\(t\\) and weight row \\(j\\), and both scales factor out of it:

\\[
y_{tj} = S_t\, S_{w,j} \sum_i q_{x,ti}\, q_{w,ji}.
\\]

The integer kernel computes the INT32 accumulator, and the epilogue (Chapter 10) multiplies it by the outer product of the token-scale vector and the channel-scale vector. Continue the example with one weight row \\(w = (0.21, -0.05, 0.40, -0.33)\\), quantized with \\(S_w = 0.40/127 = 0.0031496\\) to codes \\((67, -16, 127, -105)\\). Token 0's accumulator is 722, so \\(y_0 = 722 \times 0.009449 \times 0.0031496 = 0.02149\\), against the float result 0.02100. Token 1's accumulator is 16,629, so \\(y_1 = 4.9488\\), against 4.9400. Listing 15.1 implements the per-token path in NumPy.

```python
import numpy as np

def quantize_per_token(x):
    """Symmetric INT8, one scale per row (token). x: [tokens, in]."""
    s = np.abs(x).max(axis=1, keepdims=True) / 127.0
    s = np.where(s == 0, 1.0, s)                      # all-zero rows
    q = np.clip(np.round(x / s), -127, 127).astype(np.int8)
    return q, s                                       # s: [tokens, 1]

def quantize_per_channel(w):
    """Symmetric INT8 weights, one scale per output channel. w: [out, in]."""
    s = np.abs(w).max(axis=1, keepdims=True) / 127.0
    return np.clip(np.round(w / s), -127, 127).astype(np.int8), s

def w8a8_dynamic_linear(x, w_q, s_w):
    x_q, s_x = quantize_per_token(x)                  # steps 1-3
    acc = x_q.astype(np.int32) @ w_q.astype(np.int32).T   # step 4: INT32
    return acc * s_x * s_w.T                          # step 5: outer-product epilogue
```

*Listing 15.1 — Per-token dynamic activation quantization with per-channel weights (W8A8). Full code: `code/ch15/per_token_dynamic.py`.*

### Runtime Implementations

Every major runtime ships a dynamic path, and they differ mainly in granularity and in how much of the sequence they fuse. PyTorch's eager-mode `quantize_dynamic` replaces `nn.Linear` and `nn.LSTM` modules with dynamic versions that hold prepacked INT8 weights (per-tensor symmetric by default) and quantize each input to UINT8 per tensor at call time. ONNX Runtime's `quantize_dynamic` rewrites an ONNX model so that each MatMul is preceded by a `DynamicQuantizeLinear` node, which computes \\(x_{\min} = \min(0, \min x)\\), \\(x_{\max} = \max(0, \max x)\\), \\(S = (x_{\max} - x_{\min})/255\\) and \\(Z = \mathrm{round}(-x_{\min}/S)\\) and emits UINT8, followed by a `MatMulInteger` and a float rescale. ONNX Runtime's graph optimizer fuses that chain into a single `DynamicQuantizeMatMul` contrib operator for its CPU execution provider. Listing 15.2 shows both entry points.

```python
import torch
from torch.ao.quantization import quantize_dynamic

model = build_model().eval()
model_int8 = quantize_dynamic(
    model,
    {torch.nn.Linear, torch.nn.LSTM},   # module types to replace
    dtype=torch.qint8,                  # INT8 weights; inputs quantized per call
)
with torch.no_grad():
    y = model_int8(torch.randn(8, 128, 768))

# ONNX Runtime: inserts DynamicQuantizeLinear + MatMulInteger per MatMul
from onnxruntime.quantization import quantize_dynamic as ort_quantize_dynamic
from onnxruntime.quantization import QuantType

ort_quantize_dynamic("model.onnx", "model.int8.onnx", weight_type=QuantType.QInt8)
```

*Listing 15.2 — Dynamic quantization in PyTorch and ONNX Runtime. Full code: `code/ch15/quantize_dynamic.py`.*

> **Hardware note:** PyTorch's dynamic linear module calls its x86 kernel with `reduce_range=True`, so activations use the 7-bit range \\([0, 127]\\). Chapter 11 showed why: pairs of full-range UINT8 × INT8 products overflow the saturating INT16 lanes of `vpmaddubsw`, and 7-bit activations keep every pair sum within INT16.

Large-language-model servers implement W8A8 with per-token dynamic activations and per-channel static weights, as in Listing 15.1, but fuse the quantization into the operator that produces the activation. A normalisation layer already reduces over each token's row, so a fused RMSNorm-and-quantize kernel computes the absmax in the same pass and writes INT8 directly, and the GEMM's epilogue applies the outer-product rescale. On GPUs with FP8 tensor cores (NVIDIA Ada, Hopper and Blackwell, AMD MI300 and later) the same per-token dynamic scheme runs with FP8 activations, which Chapter 19 covers.

### The Cost of Dynamic Scales

The overhead of steps 1 to 3 depends on whether they are fused. Consider a prefill-sized input of 2048 tokens with hidden size 4096 entering a 4096×4096 linear layer. The GEMM performs \\(2048 \times 4096 \times 4096 = 34.4 \times 10^9\\) MACs, or \\(68.7 \times 10^{9}\\) operations at two operations per MAC, which takes 34.7 µs at the H100's dense INT8 rate of about 1,979 TOP/s from Chapter 1. An unfused quantization pass reads the FP16 activation (16 MiB), writes the INT8 copy (8 MiB) and the per-token scales, about 25 MB of traffic, which takes 7.5 µs at the same GPU's 3.35 TB/s. Both figures are lower bounds at peak rates. The overhead is about 22% of the GEMM time for this layer, and a fused kernel that quantizes inside the producing operator removes most of it. For a single decode token the activation is 8 KiB and the overhead is a few nanoseconds of traffic plus a kernel launch, which fusion also removes.

### When to Use Dynamic Quantization

Dynamic activation quantization fits three situations. The first is when no representative calibration data exists, or production inputs vary in ways no fixed range covers, such as text whose length and topic change the activation statistics. The second is when ranges vary strongly from token to token within one input, the situation per-token scales were built for and the one that transformer activations exhibit (Chapter 17). The third is when weight memory dominates the cost and the activation path is a small part of it, as in LSTM and transformer encoders on CPUs, where dynamic quantization of the linear layers gives most of the available speedup with no calibration step at all.

Static scales remain the better choice when the activation ranges are stable and the target is a fixed-function accelerator. Most NPUs and DSPs support only static activation scales, because their pipelines chain INT8 layers with constant requantization multipliers and have no fast path for a per-input reduction. QAT pairs naturally with static scales, since it trains the model against fixed grids; a QAT model can run with dynamic scales, but it then sees grids it was not trained for.

## Mixed Precision

Layers differ widely in how much quantization hurts them. In a typical network most layers lose almost nothing at INT8, while a few lose a great deal: layers whose activations have large outlier ratios (Chapter 13), layers with few weights per output, and layers near the output whose error reaches the metric directly. **Mixed precision** assigns each layer its own precision, high where the layer needs it and low elsewhere. The usual pairings are FP16 or BF16 with INT8, and INT8 with INT4 for weights.

### Sensitivity Analysis

**Sensitivity analysis** measures how much each layer contributes to the quantization loss, and it is the input to every mixed-precision decision. The standard procedure quantizes one layer at a time:

1. **Baseline.** Evaluate the float model on a validation set and record the task metric.
2. **Sweep.** For each layer \\(i\\), quantize only layer \\(i\\) (its weights and its input activation) and keep every other layer in float. Evaluate and record the drop \\(\Delta_i\\).
3. **Rank.** Sort the layers by \\(\Delta_i\\), largest first.
4. **Select.** Keep the layers whose \\(\Delta_i\\) exceeds a per-layer threshold in higher precision, and quantize the rest.
5. **Validate.** Quantize the selected set together and measure the combined drop.

The task metric is the ground truth, but it is noisy for small drops and expensive to evaluate. A cheaper and smoother proxy compares the quantized and float model outputs directly on the calibration set: the SQNR of the final output, or the KL divergence between the float and quantized output distributions for a classifier or language model. Rank with the proxy and validate the final choice on the task metric.

The following illustrative results show the typical shape for a 12-layer network.

| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy drop when quantized alone (points) | 2.30 | 0.05 | 0.08 | 0.04 | 0.07 | 1.80 | 0.03 | 0.06 | 0.09 | 0.04 | 0.07 | 2.10 |

Three layers stand out: the first, the sixth and the last. With a threshold of 0.1 points, the policy keeps layers 1, 6 and 12 in FP16 and quantizes the other nine to INT8.

Step 5 is necessary because individual drops do not add. The twelve drops sum to 6.73 points, but quantizing all twelve layers together might cost 4.5 points in this illustration, because the errors partly cancel; in another model the combined drop exceeds the sum, because an error introduced early grows as later quantized layers process it (Chapter 9). The sum of individual drops is therefore an estimate with no guarantee in either direction. The nine robust layers sum to 0.53 points, and the measured drop of the mixed model, say 0.3 points, is the number that matters.

Listing 15.3 runs the sweep and a greedy assignment that uses its ranking. The `quantize_layer` and `restore_layer` callbacks swap one layer between its float and fake-quantized form.

```python
import torch

@torch.no_grad()
def sensitivity_sweep(model, layers, quantize_layer, restore_layer, evaluate):
    """Quantize one layer at a time; return layers sorted by metric drop."""
    baseline = evaluate(model)
    drops = {}
    for name in layers:
        saved = quantize_layer(model, name)
        drops[name] = baseline - evaluate(model)
        restore_layer(model, name, saved)
    return baseline, sorted(drops, key=drops.get, reverse=True)

@torch.no_grad()
def greedy_assign(model, ranked, quantize_layer, restore_layer, evaluate,
                  baseline, budget):
    """Quantize from least to most sensitive while the combined drop fits."""
    kept_high_precision = []
    for name in reversed(ranked):                  # least sensitive first
        saved = quantize_layer(model, name)
        if baseline - evaluate(model) > budget:
            restore_layer(model, name, saved)
            kept_high_precision.append(name)
    return kept_high_precision
```

*Listing 15.3 — One-at-a-time sensitivity sweep and greedy cumulative assignment. Full code: `code/ch15/sensitivity.py`.*

The sweep costs one evaluation per layer, so a 100-layer model needs 100 evaluations; using a few hundred validation samples and an output-divergence proxy keeps each evaluation short. Run it once per model, target precision and backend.

### Search Beyond One Layer at a Time

The one-at-a-time sweep measures each layer in a float context, while deployment places it among other quantized layers. Two refinements address this.

**Greedy cumulative search**, the second function in Listing 15.3, quantizes layers in order of increasing sensitivity and measures the combined model after each addition. A layer that pushes the combined drop over the budget goes back to high precision. Every decision therefore accounts for the interactions with the layers already quantized, at the cost of one evaluation per layer, the same as the sweep.

**Hessian-aware methods** replace measurement with a second-order estimate. The Hessian here is that of the task loss \\(L\\) with respect to one layer's weights, \\(H = \partial^2 L / \partial w^2\\), where \\(w\\) is the layer's weight tensor flattened into a vector. At a trained model the gradient is close to zero, so a small weight perturbation \\(\Delta w\\) raises the loss by about \\(\tfrac{1}{2} \Delta w^\top H \Delta w\\), and a layer whose loss surface curves sharply is sensitive. This differs from the layer-wise matrix \\(\mathbb{E}[x x^\top]\\) that AdaRound uses in Chapter 13, which measures the curvature of one layer's output reconstruction error and needs no labels; Chapter 21 builds GPTQ on that second kind. HAWQ (Dong et al., 2019) ranks layers by the top Hessian eigenvalue, HAWQ-V2 by the average Hessian trace \\(\mathrm{Tr}(H_i)/n_i\\) multiplied by the layer's quantization perturbation \\(\lVert Q(W_i) - W_i \rVert^2\\), and HAWQ-V3 feeds those sensitivities into an integer linear program that chooses a bit width per layer subject to a model-size or latency budget. The trace comes from Hutchinson's estimator, \\(\mathrm{Tr}(H) \approx \mathbb{E}[v^\top H v]\\) with random \\(\pm 1\\) vectors \\(v\\), which needs only Hessian-vector products that autograd computes with two backward passes. Listing 15.4 shows the estimator.

```python
import torch

def hessian_trace(model, loss_fn, batch, params, num_samples=32):
    """Hutchinson estimate of Tr(H) for the loss w.r.t. one layer's params."""
    x, target = batch
    loss = loss_fn(model(x), target)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    total = 0.0
    for _ in range(num_samples):
        vs = [torch.randint_like(p, 2) * 2.0 - 1.0 for p in params]  # Rademacher
        hvs = torch.autograd.grad(grads, params, grad_outputs=vs, retain_graph=True)
        total += sum((hv * v).sum() for hv, v in zip(hvs, vs)).item()
    return total / num_samples

def hawq_v2_sensitivity(trace, w, w_quant):
    return trace / w.numel() * (w_quant - w).pow(2).sum().item()
```

*Listing 15.4 — Hutchinson Hessian-trace estimate and HAWQ-V2 layer sensitivity. Full code: `code/ch15/hawq_trace.py`.*

The Hessian approach needs labelled data and backpropagation, but it scores every layer and every candidate bit width from one set of trace estimates, which makes it the practical choice when the search space is large: three candidate bit widths over 50 layers give \\(3^{50}\\) assignments, far beyond measurement. Hardware-aware searches such as HAQ (Wang et al., 2019) go further and feed latency and energy measured on a hardware simulator of the target back into the search loop.

### Assigning Precisions

A precision assignment costs model size, and the cost depends on the baseline it is compared with. For the 12-layer example with equal-sized layers, three FP16 layers and nine INT8 layers occupy \\(3 \times 2 + 9 \times 1 = 15\\) units against 12 for all-INT8, 24 for all-FP16 and 48 for all-FP32. The mixed model is 1.25 times the size of the fully quantized one, 1.6 times smaller than an FP16 baseline and 3.2 times smaller than an FP32 baseline.

Each change of precision between adjacent layers is a boundary with its own cost, which Chapter 11 analysed: a conversion kernel or epilogue, extra memory traffic in the wider format, and lost fusion across the boundary. Keeping layers 1, 6 and 12 in FP16 creates four transitions: after layer 1, before and after layer 6, and before layer 12. Group high-precision layers where possible, so that one pair of conversions covers several of them, and prefer layers at the ends of the network, where one of the two conversions is the model's own input or output conversion. Check the assignment against the target's capability envelope as well. A layer kept in FP16 on an accelerator that runs only INT8 executes on a different device, and that transfer costs far more than the conversion itself.

## Choosing Among the Remedies

The four ways of producing a quantized model in Part III differ in what they fix and what they cost.

| Method | Fixes | Cost | Deployed form |
|---|---|---|---|
| PTQ (Chapters 12–13) | Models whose distributions fit the grid; repairable weight ranges | Minutes to hours of calibration, unlabelled data | Static |
| Dynamic quantization | Activation ranges that vary across inputs or tokens | Runtime reduction per layer, float outputs between layers | Dynamic activations, static weights |
| Mixed precision | Loss concentrated in a few layers | Sensitivity analysis, larger model, precision boundaries | Static or dynamic, per-layer precision |
| QAT (Chapter 14) | Loss spread across many layers; low bit widths | Training pipeline, labelled data, GPU time | Static |

The methods compose. A common sequence runs PTQ first, applies sensitivity analysis to its result, keeps the few sensitive layers in higher precision, and reaches for QAT only when the remaining loss is spread too widely for mixed precision to absorb. Chapter 24 extends this comparison with the transformer-specific techniques of Part IV.

## Summary

Dynamic quantization computes activation scales from each input at runtime, per tensor or per token, while weights stay statically quantized. It needs no calibration data for activations, covers every input with its own range, and pays with a reduction before each quantized layer and with float outputs between layers. Per-token activation scales combine with per-channel weight scales as an outer product in the GEMM epilogue, which is how W8A8 inference of large language models works. Runtimes implement the path as `quantize_dynamic` in PyTorch, `DynamicQuantizeLinear` with `MatMulInteger` in ONNX Runtime, and fused normalise-and-quantize kernels in LLM servers, and fusion reduces its overhead from about a fifth of the GEMM time to almost nothing.

Mixed precision gives each layer the precision it needs, and sensitivity analysis decides which layers need more. The one-at-a-time sweep ranks layers by their individual effect; because individual effects do not add, the combined assignment must be validated, and greedy cumulative search builds interactions into each decision. Hessian-based methods such as HAWQ estimate sensitivities analytically and make large bit-width searches tractable. Every precision boundary has the conversion cost of Chapter 11, so the assignment groups high-precision layers and respects the target's capabilities.

Part III has now produced quantized models in four ways and named the statistics that each step records. When a quantized model still falls short, the remaining task is to find out why, and Chapter 16 turns those statistics into a systematic diagnosis with a single taxonomy of failures.

## Further Reading

- Wang, K., Liu, Z., Lin, Y., Lin, J., Han, S. (2019). *HAQ: Hardware-Aware Automated Quantization with Mixed Precision*. CVPR.
- Dong, Z., Yao, Z., Gholami, A., Mahoney, M. W., Keutzer, K. (2019). *HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision*. ICCV.
- Dong, Z., et al. (2020). *HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks*. NeurIPS.
- Yao, Z., et al. (2021). *HAWQ-V3: Dyadic Neural Network Quantization*. ICML.
- Wu, H., et al. (2020). *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*. arXiv:2004.09602.
- ONNX. *ONNX Operator Specification*. `DynamicQuantizeLinear` and `MatMulInteger`.
- PyTorch. *Dynamic Quantization*. PyTorch documentation. (`torch.ao.quantization.quantize_dynamic`.)
