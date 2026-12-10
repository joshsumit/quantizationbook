# Chapter 14: Quantization-Aware Training

Chapter 13 showed how far post-training quantization goes without touching the training loop. Cross-layer equalization, bias correction and AdaRound all adjust the model to its grid, but each works on one layer at a time against a local objective. When a model still misses its accuracy target, the remaining lever is to let the whole network adapt: train it with quantization present in the forward pass, so that every weight is optimised for the quantized model the device will run. That is **quantization-aware training** (QAT).

QAT needs three mechanisms that this chapter develops in order. Fake quantization puts the quantization error into a float training graph. The straight-through estimator lets gradients pass through the rounding that fake quantization introduces. Learnable quantization parameters, through LSQ and PACT, let training adjust the grid itself where the estimator alone gives no signal. The chapter then covers what QAT adds to the training recipe (batch-norm handling and an observer schedule), the pitfalls of converting a QAT model into the integer model that deploys, and when QAT is worth its cost. By the end you can set up a QAT run, explain each gradient it computes, and check that the deployed model matches what training optimised.

## Fake Quantization

**Fake quantization** simulates a quantize-dequantize pair in floating point. A fake-quant node takes a float tensor, quantizes it to codes with the affine map of Chapter 4, and immediately dequantizes the codes back to float:

\\[
\hat r = S \left( \mathrm{clamp}\left( \mathrm{round}\left(\frac{r}{S}\right) + Z,\; q_{\min},\; q_{\max} \right) - Z \right).
\\]

The output is a float tensor whose every value lies on the quantization grid. It carries the rounding and clipping error of Chapter 6 exactly, so a float graph with fake-quant nodes at the right places computes what the integer model will compute, up to the integer-arithmetic details of Chapter 9. Chapter 8 introduced this simulated graph as a representation; QAT is the main consumer of it.

A single weight shows the effect. With \\(S = 0.00784\\) and \\(Z = 0\\), the weight 0.3021 becomes

\\[
q = \mathrm{round}(0.3021 / 0.00784) = \mathrm{round}(38.533) = 39, \qquad \hat r = 39 \times 0.00784 = 0.30576,
\\]

an error of 0.00366. The forward pass, the loss and every gradient downstream see 0.30576.

QAT places fake-quant nodes exactly where the deployed integer graph has quantization: on every weight tensor, with the per-channel scales the deployment will use, and at every activation boundary that survives fusion. Figure 14.1 shows the Part II block prepared for QAT.

```text
 x --[FQ]--> Linear1 + ReLU --[FQ]--> Linear2 --[FQ]--> y
                  ^                       ^
                [FQ]                    [FQ]
                  |                       |
            W1 (float latent,       W2 (float latent,
            per-channel S)          per-channel S)

 forward:  FQ(r) = S * (clamp(round(r/S) + Z, qmin, qmax) - Z)
 backward: straight-through estimator (next section)
```

*Figure 14.1 — The Linear1→ReLU→Linear2 block with fake-quant (FQ) nodes for QAT. The float "latent" weights are the trainable parameters; the fake-quantized weights are what the forward pass uses and what deploys.*

The float weights that the optimiser updates are called **latent weights**. They never deploy. Only their fake-quantized values, the codes, reach the device. Keeping this distinction in mind removes most of the confusion about what QAT does.

## The Straight-Through Estimator

Rounding is a step function. Its derivative is zero everywhere except at the half-way points between codes, where it is undefined. If backpropagation used that derivative, every gradient reaching a latent weight through a fake-quant node would be zero and training would stop.

The **straight-through estimator** (STE) replaces the derivative of rounding with 1 in the backward pass while keeping true rounding in the forward pass:

\\[
\frac{\partial\, \mathrm{round}(u)}{\partial u} := 1.
\\]

For a weight, the chain rule then reads

\\[
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial \hat w} \cdot \frac{\partial \hat w}{\partial w} \approx \frac{\partial L}{\partial \hat w}.
\\]

The first factor is exact: the loss \\(L\\) was computed from the quantized weight \\(\hat w\\), so its gradient with respect to \\(\hat w\\) is an ordinary backpropagated gradient. Only the second factor is approximated. STE thus answers the question "in which direction should the quantized weight move to lower the loss?" exactly, and then applies that answer to the latent weight.

### A Worked STE Update

Take one weight \\(w = 0.34\\) with \\(S = 0.1\\), used in \\(y = \hat w x\\) with input \\(x = 1.5\\), and suppose backpropagation delivers \\(\partial L / \partial y = -0.5\\) (the loss wants \\(y\\) larger). The forward pass quantizes:

\\[
\hat w = 0.1 \cdot \mathrm{round}(3.4) = 0.3.
\\]

The backward pass needs \\(\partial L / \partial \hat w = (\partial L / \partial y)(\partial y / \partial \hat w)\\), and for \\(y = \hat w x\\) the second factor is the input, \\(\partial y / \partial \hat w = x = 1.5\\). So \\(\partial L/\partial \hat w = -0.5 \times 1.5 = -0.75\\), and STE passes it to the latent weight unchanged. With learning rate 0.01 the update is \\(w \leftarrow 0.34 + 0.0075 = 0.3475\\). The forward value is still \\(0.1 \cdot \mathrm{round}(3.475) = 0.3\\): the loss has not changed, but the latent weight has moved toward the boundary. If the next step delivers the same gradient, \\(w = 0.355\\), \\(\mathrm{round}(3.55) = 4\\), and \\(\hat w\\) jumps to 0.4.

The latent weight acts as an accumulator. Small gradient steps add up in it until they carry it across a decision boundary at a half-step (here 0.35, where round-half-to-even sends exactly 3.5 to 4), and only then does the deployed code change. Listing 14.1 implements a fake-quant node with this backward rule.

```python
import torch

class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, scale, zero_point, qmin, qmax):
        u = torch.round(r / scale) + zero_point       # round-half-to-even
        ctx.save_for_backward((u >= qmin) & (u <= qmax))
        q = torch.clamp(u, qmin, qmax)
        return (q - zero_point) * scale

    @staticmethod
    def backward(ctx, grad_out):
        (inside,) = ctx.saved_tensors
        # clipped STE: identity inside the grid, zero where the clamp was active
        return grad_out * inside, None, None, None, None

def fake_quant(r, scale, zero_point=0, qmin=-127, qmax=127):
    return FakeQuantSTE.apply(r, scale, zero_point, qmin, qmax)
```

*Listing 14.1 — Fake quantization with a clipped straight-through estimator. Full code: `code/ch14/fake_quant_ste.py`.*

### Clipped STE

The listing implements the **clipped STE**, which passes the gradient through only where the value landed inside \\([q_{\min}, q_{\max}]\\) and sets it to zero where the clamp was active. A clamped value's output does not change when its input changes slightly, so zero is the true gradient of the clamp. The plain STE, which passes the gradient through everywhere, is wrong in exactly that region. PyTorch's `FakeQuantize` modules use the clipped form.

## Limits of the STE

The STE is a heuristic, and its three limits explain the techniques that follow. The first limit concerns the plain STE at the clamp. A weight already beyond the grid's edge produces the same \\(\hat w = S\,q_{\max}\\) whatever its latent value. The plain STE still sends it a gradient, which can push the latent weight further out with no effect on the loss, so the latent and quantized weights drift apart without bound. The clipped STE fixes this by zeroing that gradient.

The second limit concerns the clipped STE and the range. Once a value is clamped, the clipped STE gives it no gradient at all, so nothing in the backward pass tells the model that the range is too narrow and that \\(S\\) should grow to let the value back in. With observer-derived scales, the range only changes when the observer's statistics change, which happens indirectly as the weights move. Learnable scales, the subject of the next section, give the range its own gradient and close this gap.

The third limit is oscillation. A latent weight that sits near a decision boundary receives a gradient that pushes it across, after which the gradient on the new code points back, and the weight flips between two codes at every step. Nagel et al. (2022) measured this in low-bit QAT of efficient networks and showed that it corrupts batch-norm statistics and the final weights. The worked example in Section 'What QAT Optimises' reproduces the effect in two weights. The standard remedies are decaying the learning rate to zero by the end of training, and freezing weights whose code flips frequently.

## Learnable Quantization Parameters

Observer-derived QAT, the default, trains only the weights. The scale and zero-point of each fake-quant node come from a moving-average observer (Chapter 12) that follows the tensor's range. At INT8 this works well, because 256 levels make the exact placement of the grid a second-order effect. At 4 bits, with 16 levels, a small change in \\(S\\) remaps a large fraction of the values, and the best scale depends on the task loss more than on the range statistics. Learnable-parameter methods treat \\(S\\) (and sometimes \\(Z\\)) as trainable parameters with their own gradients.

### LSQ

**Learned Step Size Quantization** (LSQ; Esser et al., 2020) makes the step size \\(S\\) a parameter and derives its gradient through the same STE. For a symmetric quantizer with codes in \\([-Q_N, Q_P]\\),

\\[
\hat r = S \cdot \mathrm{clamp}\left(\mathrm{round}\left(\frac{r}{S}\right), -Q_N, Q_P\right),
\\]

and treating the derivative of round as 1 gives

\\[
\frac{\partial \hat r}{\partial S} =
\begin{cases}
-Q_N & \text{if } r/S \le -Q_N, \\\\
\mathrm{round}(r/S) - r/S & \text{if } -Q_N < r/S < Q_P, \\\\
Q_P & \text{if } r/S \ge Q_P.
\end{cases}
\\]

The middle case is the signed rounding error measured in steps, so in-range values nudge \\(S\\) to align the grid with them: with \\(S = 0.1\\) and \\(r = 0.34\\), the derivative is \\(3 - 3.4 = -0.4\\). The outer cases give clamped values a gradient proportional to the code limit, which is exactly the signal the clipped STE lacked. For a 4-bit quantizer (\\(Q_P = 7\\)) and a clamped value \\(r = 2.0\\) at \\(S = 0.1\\), \\(\partial \hat r / \partial S = 7\\); if the loss wants \\(\hat r\\) larger, the gradient on \\(S\\) is negative and the step grows. The gradient with respect to \\(r\\) itself is the clipped STE.

Two details make LSQ train stably. The step size's gradient sums contributions from every element of the tensor, so LSQ multiplies it by \\(g = 1/\sqrt{N Q_P}\\), where \\(N\\) is the number of elements; for a 4096×4096 weight tensor at 4 bits, \\(g = 1/\sqrt{16{,}777{,}216 \times 7} = 9.2 \times 10^{-5}\\). The step size is initialised from the data as \\(S_0 = 2\,\mathbb{E}\lvert r \rvert / \sqrt{Q_P}\\). Listing 14.2 implements LSQ with the two one-line tricks commonly used for its gradients.

```python
import math
import torch

def grad_scale(x, g):          # forward: x;  backward: gradient times g
    return (x - x * g).detach() + x * g

def round_ste(x):              # forward: round(x);  backward: identity
    return (torch.round(x) - x).detach() + x

class LSQQuantizer(torch.nn.Module):
    def __init__(self, bits=4, signed=True):
        super().__init__()
        self.qn = 2 ** (bits - 1) if signed else 0
        self.qp = 2 ** (bits - 1) - 1 if signed else 2 ** bits - 1
        self.step = torch.nn.Parameter(torch.tensor(1.0))
        self.initialized = False

    def forward(self, r):
        if not self.initialized:  # S0 = 2 E|r| / sqrt(Qp)
            self.step.data = 2 * r.detach().abs().mean() / math.sqrt(self.qp)
            self.initialized = True
        s = grad_scale(self.step, 1.0 / math.sqrt(r.numel() * self.qp))
        return round_ste(torch.clamp(r / s, -self.qn, self.qp)) * s
```

*Listing 14.2 — LSQ quantizer with a learnable step size. Full code: `code/ch14/lsq.py`.*

The clamp in the listing has its own gradient (1 inside, 0 outside) with respect to `r / s`, so autograd produces the clipped STE for \\(r\\) and all three cases of \\(\partial \hat r / \partial S\\) without a custom backward function. With 4-bit weights and activations, LSQ reports ImageNet ResNet-18 at 71.1% top-1 against 70.5% for the full-precision model, so fine-tuning with a learned step size can recover the full accuracy.

### PACT

**PACT** (Parameterized Clipping Activation; Choi et al., 2018) learns the clipping level of a post-ReLU activation. It replaces ReLU with a clamp to \\([0, \alpha]\\), quantizes that interval with an unsigned grid, and trains \\(\alpha\\):

\\[
y = \mathrm{clamp}(x, 0, \alpha), \qquad \frac{\partial y}{\partial \alpha} = \begin{cases} 1 & x \ge \alpha, \\\\ 0 & x < \alpha. \end{cases}
\\]

Clipped values push \\(\alpha\\) up when the loss wants them larger, and an L2 penalty on \\(\alpha\\) pushes it down, so training settles at a clipping level that balances the two errors of Chapter 6 against the task loss. PACT predates LSQ and covers only activations; LSQ covers both weights and activations and subsumes PACT's clipping gradient through its \\(Q_P\\) case.

### Observer-Derived or Learned

| Aspect | Observer-derived \\(S, Z\\) | Learned \\(S\\) (LSQ, PACT) |
|---|---|---|
| Source of the scale | Moving-average range statistics | Gradient descent on the task loss |
| What the gradients update | Weights only | Weights and quantization parameters |
| Signal for a too-narrow range | Indirect, through changing statistics | Direct, through the clamp case of the gradient |
| Tuning burden | Low | Learning rate and gradient scale for \\(S\\) |
| Typical use | INT8 QAT | INT4 and lower, or INT8 models that still miss target |

Use observer-derived QAT by default at INT8, and switch to learned scales when a 4-bit target or a stubborn INT8 model needs the grid to move. PyTorch exposes the two as `FakeQuantize` and `_LearnableFakeQuantize`; other frameworks provide equivalent modules.

## What QAT Optimises

QAT minimises the task loss of the quantized model. The latent weights matter only through the codes they round to, so the meaningful question is which codes, together with the float-side parameters such as biases, give the lowest loss. A two-weight example makes this concrete and shows both the strength of the approach and the oscillation limit.

A neuron computes \\(y = \hat w_1 x_1 + \hat w_2 x_2 + b\\) with float weights \\(w = (0.26, 0.33)\\), bias \\(b = 0.05\\) and an illustrative coarse step \\(S = 0.1\\). The training set is four inputs, \\((1.0, 0.9)\\), \\((0.8, 1.0)\\), \\((1.2, 0.7)\\) and \\((0.9, 1.1)\\), and the target for each is the float neuron's output, so the loss is the mean squared difference between the quantized and float outputs. The bias stays in high precision, as an INT32 bias does in deployment. Computing the loss for the candidate solutions gives the following.

| Solution | Codes \\((q_1, q_2)\\) | Bias | Loss |
|---|---|---|---|
| PTQ, round-to-nearest | (3, 3) | 0.0500 | \\(2.28 \times 10^{-4}\\) |
| Round-to-nearest plus bias correction | (3, 3) | 0.0388 | \\(1.01 \times 10^{-4}\\) |
| Best codes with a re-fitted bias | (2, 3) | 0.1362 | \\(2.9 \times 10^{-5}\\) |

The best solution rounds \\(w_1 = 0.26\\) down to 0.2, which is the farther grid point, and compensates with a larger bias. Its loss is 8 times lower than PTQ's. No per-weight criterion finds it, because it trades error between a weight and the bias.

One STE step shows how training starts toward such solutions. At the PTQ point the output errors on the four inputs are \\((0.013, 0.002, 0.027, 0.003)\\). The loss gradient with respect to each output is \\(2e_k/4\\), and the gradient with respect to each quantized weight is the sum of those times the corresponding input: \\(\partial L/\partial \hat w = (0.02485, 0.01795)\\), with \\(\partial L / \partial b = 0.0225\\). STE applies the weight gradients to the latent weights. With learning rate 0.1, the latent weights move to \\((0.2575, 0.3282)\\), which still round to (3, 3), and the bias moves to 0.0478. The loss drops to \\(1.82 \times 10^{-4}\\), all of it from the bias, while the latent weights have started toward their decision boundaries.

Continuing the same full-batch training shows the third STE limit. Both latent weights reach their boundaries at 0.25 and 0.35 and then oscillate: over 2000 steps with a cosine-decayed learning rate the codes flip more than 1500 times between neighbouring solutions, and the run ends at (3, 3) with a loss of \\(3.4 \times 10^{-4}\\), worse than PTQ. Adding iterative freezing, which fixes a weight's code once its flip frequency exceeds a threshold, stops the oscillation and ends at (3, 3) with the corrected bias, the \\(1.01 \times 10^{-4}\\) solution. The toy has two weights and a deterministic gradient, the worst case for oscillation; a real network has millions of weights receiving noisy minibatch gradients, and its loss landscape offers many near-equivalent code assignments. The lesson carries over intact: QAT optimises codes and float-side parameters jointly against the loss, the latent-to-grid distance of any one weight is irrelevant, and oscillation control is part of a working recipe.

## Batch Normalization During QAT

Chapter 10 folded batch normalisation into the preceding convolution as an offline rewrite. The deployed weights are therefore the folded weights \\(w_{\text{fold}} = \gamma w / \sqrt{\sigma^2 + \epsilon}\\), and QAT must fake-quantize those, because they are what the device rounds. Fake-quantizing the unfolded \\(w\\) would train the model for a grid it never uses.

Folding during training raises a problem: batch normalisation in training mode normalises with each minibatch's statistics, which change every step, while deployment uses the running statistics. The standard solution (Jacob et al., 2018), implemented in PyTorch's fused QAT modules such as `ConvBn2d`, folds the weights with the *running* variance before fake quantization, runs the convolution with the fake-quantized folded weights, and then rescales the output so that batch statistics still drive training. After a few epochs, the recipe **freezes the batch-norm statistics**: the running mean and variance stop updating, and the layer uses them for both normalisation and folding. From then on, the forward pass computes exactly the folded, quantized convolution that will deploy.

### The Observer and Batch-Norm Schedule

QAT fine-tuning runs three phases, controlled by two switches:

1. **Warm-up.** Observers and batch-norm statistics both update. The moving-average observers track the ranges as the weights adjust to quantization.
2. **Batch-norm freeze.** Batch-norm statistics stop updating; observers continue for a short while so that the scales follow the now-stable folded weights.
3. **Observer freeze.** Observers stop, the scales become constants, and the remaining epochs fine-tune the weights against a fixed grid, which is the static grid that deploys.

PyTorch's QAT tutorials use this shape, freezing batch-norm statistics after three epochs and observers after four. Listing 14.3 shows the loop with the PT2E QAT flow; `freeze_bn_stats` is a short helper, given in the full file, that switches the exported batch-norm nodes to use their running statistics.

```python
import torch
from torch.ao.quantization import disable_observer
from torch.ao.quantization.quantize_pt2e import prepare_qat_pt2e, convert_pt2e

def qat(model, quantizer, example_inputs, train_loader, epochs=8,
        bn_freeze_epoch=3, observer_freeze_epoch=4, lr=1e-4):
    graph = torch.export.export(model, example_inputs, strict=True).module()
    prepared = prepare_qat_pt2e(graph, quantizer)        # fake-quant + BN fold sim
    opt = torch.optim.SGD(prepared.parameters(), lr=lr, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for epoch in range(epochs):
        if epoch == bn_freeze_epoch:
            freeze_bn_stats(prepared)                     # helper in full file
        if epoch == observer_freeze_epoch:
            prepared.apply(disable_observer)              # scales become constants
        for x, target in train_loader:
            loss = torch.nn.functional.cross_entropy(prepared(x), target)
            opt.zero_grad()
            loss.backward()                               # STE through fake-quant
            opt.step()
        sched.step()
    return convert_pt2e(prepared)                         # static integer model
```

*Listing 14.3 — A QAT fine-tuning loop with batch-norm and observer freezing. Full code: `code/ch14/qat_loop.py`.*

## From QAT to Deployment

QAT ends with a fake-quantized float model, and conversion turns it into the integer model of Part II. Like PTQ, the result is a statically quantized model: weights as integer codes, every activation scale a constant. QAT and PTQ differ only in how they chose the codes and the scales.

The fake-quant graph and the integer graph agree only if every detail of the simulation matches the target. The following mismatches account for most QAT models that train well and then lose accuracy after conversion:

- **Rounding mode.** `torch.round` rounds half to even, while some integer runtimes requantize with half-away-from-zero or with the rounding right shift of Chapter 9. Each disagreement is one code at a tie, which matters little at INT8 and noticeably at INT4.
- **Requantization arithmetic.** Fake quantization rescales in FP32; the device uses the fixed-point multiplier \\(M\\) and shift \\(n\\) of Chapter 9. The difference is usually below one code but compounds over many layers.
- **Fake-quant placement.** A fake-quant node between a convolution and its ReLU, where deployment fuses the two, simulates a boundary that does not exist; a missing node at a residual add simulates a float add that the device performs in integers with aligned scales.
- **Batch-norm folding.** The deployed fold must use the same frozen running statistics that training used after the freeze.
- **Grid definition.** Training and target must agree on \\([-128, 127]\\) or \\([-127, 127]\\), on symmetric or asymmetric grids, on the per-channel axis, and on any constraint the hardware imposes, such as power-of-two scales on some NPUs. A learned scale that the target rounds to a power of two is a different scale.
- **Operator coverage.** An operator that QAT simulated in integers but the backend runs in float, or the reverse, changes the error the model sees at that point (Chapter 11).
- **Live observers.** An observer left enabled during evaluation keeps moving the scales, so the evaluated model differs from the exported one.

Check conversion directly. Run the fake-quantized model and the converted integer model on the same inputs and compare outputs layer by layer; differences should be a code or two from rounding and arithmetic, with no systematic shift. Chapter 16 gives the per-layer comparison tooling.

## Cost and When to Use QAT

QAT needs the training pipeline, representative training data and labels (or a teacher), and GPU time. It usually runs as fine-tuning from the trained float model for a small fraction of the original schedule, commonly a few epochs for an ImageNet CNN at a learning rate near the end of the original schedule. Starting from the float weights matters: they already sit near a good solution, and QAT only has to move them onto a grid. Each step costs more than a float training step because every quantized tensor adds fake-quant operations in the forward and backward passes.

Use QAT when PTQ, including the repairs of Chapter 13, misses the target and the loss is spread across many layers, or when the target is 4 bits or lower for weights and activations. When a few layers cause most of the loss, keeping them in higher precision (Chapter 15) is cheaper. When no training pipeline exists, the post-training methods of Part IV are the alternative.

Large language models change the cost calculation. Full QAT of a model with billions of parameters needs the model's training-scale data and compute, which few deployers have. Two adaptations make it practical. LLM-QAT (Liu et al., 2023) replaces the original training data with text generated by the float model itself and trains the quantized model by distillation, matching the float model's output distribution with a KL-divergence loss. Block-wise and parameter-efficient variants such as EfficientQAT train one transformer block, or a small set of parameters, at a time. Model vendors have also released QAT-trained 4-bit checkpoints of open models, such as Google's Gemma 3 QAT releases, which deployers use directly. For most large-model deployments, however, the post-training methods of Chapters 18 to 21 come first.

## Summary

Quantization-aware training trains the model with quantization in its forward pass, so that the weights optimise the loss of the quantized model. Fake quantization places quantize-dequantize pairs at every weight tensor and activation boundary of the deployed graph and leaves the graph in floating point. The straight-through estimator replaces the zero derivative of rounding with 1, which gives the latent float weights an exact gradient for the quantized weight and lets small updates accumulate until a code changes. The clipped STE zeroes that gradient where the clamp is active.

The STE has three limits: the plain form sends meaningless gradients to clamped values, the clipped form gives the range no signal to grow, and latent weights near decision boundaries oscillate. LSQ addresses the range limit by learning the step size with a gradient that includes a term from clamped values, and PACT does the same for an activation's clipping level. Learning-rate decay and freezing of oscillating weights address the third.

A working QAT recipe fake-quantizes batch-norm-folded weights, freezes batch-norm statistics and then observers on a schedule, and converts to a static integer model whose rounding, arithmetic, fusion and grid definitions match what training simulated. QAT costs a training pipeline and GPU time, which makes it the remedy for loss spread across many layers or for very low bit widths. When the loss is concentrated, or when activation ranges vary too much across inputs for any fixed scale, cheaper remedies exist, and Chapter 15 develops both of them: dynamic quantization and mixed precision.

## Further Reading

- Bengio, Y., Léonard, N., Courville, A. (2013). *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation*. arXiv:1308.3432.
- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- Choi, J., et al. (2018). *PACT: Parameterized Clipping Activation for Quantized Neural Networks*. arXiv:1805.06085.
- Esser, S. K., McKinstry, J. L., Bablani, D., Appuswamy, R., Modha, D. S. (2020). *Learned Step Size Quantization*. ICLR.
- Nagel, M., Fournarakis, M., Bondarenko, Y., Blankevoort, T. (2022). *Overcoming Oscillations in Quantization-Aware Training*. ICML.
- Liu, Z., et al. (2023). *LLM-QAT: Data-Free Quantization Aware Training for Large Language Models*. arXiv:2305.17888.
- Chen, M., et al. (2024). *EfficientQAT: Efficient Quantization-Aware Training for Large Language Models*. arXiv:2407.11062.
