# Chapter 18: Activation Outliers: SmoothQuant and Rotation Methods

Chapter 17 located the obstacle to W8A8 quantization of large transformers. The input \\(X\\) of each linear layer carries a few fixed channels that are tens to hundreds of times larger than the rest, the weights of the same layer are compact, and the integer GEMM can absorb only per-token activation scales and per-output-channel weight scales. LLM.int8() kept the outlier channels in FP16 and paid for it with a split, slower layer.

This chapter presents the two families of methods that keep a single dense low-precision GEMM and still remove the outliers. **SmoothQuant** rescales each input channel, moving range from the activations into the weights, and folds the rescaling into neighbouring operators so it costs nothing at runtime. **Rotation methods** (QuaRot, SpinQuant) multiply activations and weights by an orthogonal matrix that spreads every outlier across all channels. Both rely on the same algebraic fact: a linear layer can be rewritten as a product of two transformed matrices without changing its output. After this chapter you can compute smoothing factors, predict their cost on the weight quantizer, fold them into a Llama layer, and explain when a rotation is the better tool.

## The W8A8 Baseline and Its Asymmetry

The INT8 baseline that both methods improve is the one the axis rule of Chapter 5 permits and Chapter 17 adopted for transformers: activations quantized per token, usually dynamically (Chapter 15), and weights quantized per output channel, both symmetric INT8. For token \\(t\\) and output channel \\(i\\),

\\[
Y_{ti} \approx S_{x,t}\, S_{w,i} \sum_j q_{x,tj}\, q_{w,ij},
\\]

so the kernel accumulates in INT32 and applies the outer product of the two scale vectors in its epilogue. On the running example this baseline works for the weights and fails for the activations. A typical row of \\(W\\) in q_proj has a maximum about three to five times its standard deviation; a typical row of \\(X\\) contains an outlier channel thirty or more times larger than its ordinary channels. The activation quantizer has too much range to cover, and the weight quantizer has range to spare. SmoothQuant moves the excess from one to the other.

## The Smoothing Identity

For any vector \\(s\\) of positive per-input-channel factors, with \\(\mathrm{diag}(s)\\) the diagonal matrix holding them,

\\[
Y = XW^\top = \big(X\,\mathrm{diag}(s)^{-1}\big)\big(W\,\mathrm{diag}(s)\big)^\top = \tilde X \tilde W^\top .
\\]

Right-multiplying \\(X\\) by \\(\mathrm{diag}(s)^{-1}\\) divides column \\(j\\) of \\(X\\), which is input channel \\(j\\), by \\(s_j\\). Right-multiplying \\(W\\) by \\(\mathrm{diag}(s)\\) multiplies column \\(j\\) of \\(W\\), the weights that read input channel \\(j\\), by \\(s_j\\). With the Appendix C convention (\\(W\\) shaped [out, in]) the smoothing factors act on **columns** of \\(W\\). In exact arithmetic \\(\tilde X \tilde W^\top = XW^\top\\); the transformation changes only how hard each tensor is to quantize.

```text
 before smoothing                         after smoothing (alpha = 0.5)

 X  (input channels ->)                   X~ = X / s
   ordinary channels   |x| <= 2.0           ordinary channels   |x| <= 0.49
   outlier channel     |x| <= 62            outlier channel     |x| <= 4.31
   per-token INT8: ordinary values          per-token INT8: ordinary values
   reach code 4 of 127                      reach code 14 of 127

 W  (columns = input channels)            W~ = W * s  (column j times s_j)
   ordinary columns    |w| <= 0.12          ordinary columns    |w| <= 0.49
   outlier column      |w| <= 0.30          outlier column      |w| <= 4.31
   per-row INT8 scale set by the            per-row INT8 scale now set by the
   largest entry of each row                outlier column in many rows
```

*Figure 18.1 — Range migration in the running example. The product is unchanged; the activation range shrinks and the outlier column of W grows.*

## Choosing the Smoothing Factors

SmoothQuant sets each factor from the calibrated absmax of activation channel \\(j\\) and of weight column \\(j\\):

\\[
s_j = \frac{\max_t \lvert X_{tj}\rvert^{\alpha}}{\max_i \lvert W_{ij}\rvert^{\,1-\alpha}}, \qquad \alpha \in [0, 1].
\\]

The **migration strength** \\(\alpha\\) controls how much range moves. Writing \\(x_j = \max\lvert X_{:,j}\rvert\\) and \\(w_j = \max\lvert W_{:,j}\rvert\\), the smoothed maxima are

\\[
\frac{x_j}{s_j} = (x_j w_j)^{1-\alpha}, \qquad w_j s_j = (x_j w_j)^{\alpha}.
\\]

These two expressions explain the method. After smoothing, both maxima depend only on the product \\(x_j w_j\\). At \\(\alpha = 0.5\\) the activation channel and the weight column end with the same maximum, \\(\sqrt{x_j w_j}\\). At \\(\alpha = 1\\) every activation channel has maximum 1 and the weights carry all the variation; at \\(\alpha = 0\\) every weight column has maximum 1 and the activations carry it.

Two consequences follow. First, smoothing helps only through the **relative** factors across channels. Multiplying every \\(s_j\\) by the same constant rescales \\(X\\) and \\(W\\) as wholes, and per-token and per-row absmax scales absorb that change exactly. Second, a single channel analysed in isolation can mislead. For a channel with \\(x_j = 50\\) and \\(w_j = 0.1\\) at \\(\alpha = 0.7\\), \\(s_j = 50^{0.7}/0.1^{0.3} = 15.46/0.501 = 30.9\\): the activation maximum falls to \\((5)^{0.3} = 1.62\\) and the weight column rises to \\(5^{0.7} = 3.09\\). Whether that is good depends on the maxima of the other channels and of the rows that the column joins. A channel with \\(x_j w_j = 1\\) ends with both maxima equal to 1 for every \\(\alpha\\), so its own numbers cannot be used to choose \\(\alpha\\) at all.

## The Cost on Per-Output-Channel Weight Scales

The weight quantizer assigns one scale per **row** of \\(W\\) (per output channel). Smoothing multiplies **columns**. Column \\(j\\) intersects every row, so a large \\(s_j\\) raises the maximum of every row in which the entry \\(W_{ij} s_j\\) becomes the row's largest element, and the scale of each such row grows. Every ordinary weight in those rows then gets fewer codes. This is the price of smoothing, and it makes \\(\alpha\\) a trade-off.

The running example makes the price concrete. Model q_proj's input with two classes of channels (illustrative statistics): ordinary channels with \\(x_j = 2.0\\) and weight-column maximum \\(w_j = 0.12\\), and one outlier channel with \\(x_o = 62\\) and \\(w_o = 0.30\\). A typical row of \\(W\\) has ordinary entries up to 0.12 and an entry of 0.06 in the outlier column; the worst row has the 0.30 entry. For each \\(\alpha\\) the table gives the code that the largest ordinary value reaches under symmetric INT8 absmax quantization (127 is the full grid), for the activations (per token, the outlier present in the token) and for the ordinary weights of a typical and of the worst row.

| \\(\alpha\\) | \\(s\\) ordinary | \\(s\\) outlier | Activation max, ordinary / outlier | Ordinary activation code | Ordinary weight code, typical row | Ordinary weight code, worst row |
|---|---|---|---|---|---|---|
| none | 1 | 1 | 2.0 / 62 | 4.1 | 127 | 50.8 |
| 0.25 | 5.83 | 6.92 | 0.34 / 8.96 | 4.9 | 127 | 42.8 |
| 0.50 | 4.08 | 14.38 | 0.49 / 4.31 | 14.4 | 72.1 | 14.4 |
| 0.75 | 2.86 | 29.85 | 0.70 / 2.08 | 42.8 | 24.3 | 4.9 |
| 1.00 | 2.00 | 62.0 | 1.00 / 1.00 | 127 | 8.2 | 1.6 |

Reading across the rows shows the exchange. Without smoothing the ordinary activations use 4 codes of 127, the per-tensor and per-token collapse of Chapter 17. At \\(\alpha = 0.25\\) every channel is rescaled by a similar factor, so almost nothing changes. At \\(\alpha = 0.5\\) ordinary activations gain a factor of 3.5 in resolution, typical weight rows lose a factor of 1.8, and the worst row, in which the outlier column now dominates, loses a factor of 3.5. At \\(\alpha = 1\\) the activations are perfect and the weights have collapsed. Smoothing redistributes a fixed resolution budget between the two operands, and the best \\(\alpha\\) is where their combined error is smallest. Per-column weight scales would absorb the column growth, but they vary along the reduction dimension, and the axis rule of Chapter 5 leaves the GEMM epilogue only per-row (per-output-channel) weight scales, so the cost is real.

## Tuning \\(\alpha\\) per Layer

The combined error is measured directly: quantize the smoothed layer and compare its output to the BF16 output on calibration data. The table reports this for two synthetic q_proj-shaped layers (illustrative: \\(d = 4096\\), 256 tokens, Gaussian weights, per-token INT8 activations, per-row INT8 weights). Layer A has four outlier channels about 30 times the ordinary scale, varying by token; layer B has four channels only 3 times the ordinary scale. The metric is the relative output error \\(\lVert \hat Y - Y\rVert / \lVert Y\rVert\\).

| Layer | none | \\(\alpha\\)=0.25 | 0.40 | 0.50 | 0.60 | 0.75 | 0.90 |
|---|---|---|---|---|---|---|---|
| A (outliers ≈ 30×) | 8.34% | 3.45% | 2.25% | 2.09% | 2.47% | 4.00% | 6.94% |
| B (outliers ≈ 3×) | 1.48% | 1.30% | 1.24% | 1.23% | 1.24% | 1.29% | 1.40% |

Layer A improves fourfold at its best \\(\alpha\\) and degrades on either side: too little migration leaves the activation collapse, too much moves it into the weights. Layer B gains little at any \\(\alpha\\), because its activations were never the problem. In real models the optimum differs between layers and between model families; the SmoothQuant authors report 0.5 as the sweet spot for OPT and BLOOM, 0.75 for GLM-130B, whose activations are harder to quantize, and values from 0.8 to 0.9 for the Llama families. The standard procedure is a per-layer grid sweep of \\(\alpha\\) over a calibration set, choosing the value that minimises the output error, at the cost of one calibration pass per candidate.

Listing 18.1 computes the factors for the three attention projections, which share one input, and folds them into the preceding RMSNorm. The weight statistic is the column maximum over all three matrices, because one \\(s\\) must serve all of them.

```python
import torch

@torch.no_grad()
def smooth_qkv(norm, linears, act_absmax, alpha=0.5, eps=1e-5):
    """norm.weight: gamma [in]; each linear.weight: [out, in];
    act_absmax: calibrated max |X[:, j]| of the norm output, shape [in]."""
    w_absmax = torch.stack(
        [l.weight.abs().amax(dim=0) for l in linears]).amax(dim=0)   # per column
    s = act_absmax.clamp(min=eps).pow(alpha) / w_absmax.clamp(min=eps).pow(1 - alpha)
    s = s.clamp(min=eps)
    norm.weight.div_(s)              # X~ = X diag(s)^-1, folded into gamma
    for l in linears:
        l.weight.mul_(s)             # W~ = W diag(s): column j scaled by s_j
    return s
```

*Listing 18.1 — SmoothQuant factor computation and folding into RMSNorm and the q/k/v projections. Full code: `code/ch18/smoothquant.py`.*

## Folding the Factors into the Layer

The division of \\(X\\) by \\(s\\) has to happen somewhere. If it ran as a separate elementwise kernel before quantization, it would add a pass over the activations and erase much of the gain. SmoothQuant avoids this by folding \\(\mathrm{diag}(s)^{-1}\\) into the operator that produces \\(X\\), an offline graph rewrite of the kind Chapter 10 described for batch-norm folding. Each linear layer of the running example has a different producer.

- **q_proj, k_proj, v_proj.** The producer is the attention RMSNorm. Replace \\(\gamma\\) by \\(\gamma / s\\) and multiply the columns of all three weight matrices by \\(s\\) (Listing 18.1). With LayerNorm, divide \\(\beta\\) by \\(s\\) as well.
- **gate_proj, up_proj.** The producer is the MLP RMSNorm. The same rewrite applies, with one \\(s\\) shared by both matrices.
- **o_proj.** Its input is the attention output \\(PV\\), which is linear in \\(V\\). Dividing output channel \\(c\\) of v_proj (row \\(c\\) of \\(W_v\\)) by \\(s_c\\) divides the matching channel of every head output that reads that value head, so the columns of \\(W_o\\) for those channels are multiplied by \\(s_c\\). Under GQA four query heads read each value head, so the 4096 factors of o_proj are constrained to 1024 free values, one per value channel, repeated across the four query heads of each group.
- **down_proj.** Its input is \\(\mathrm{SiLU}(XW_{\text{gate}}^\top) \odot XW_{\text{up}}^\top\\), which is linear in the up_proj output. Dividing row \\(c\\) of \\(W_{\text{up}}\\) by \\(s_c\\) and multiplying column \\(c\\) of \\(W_{\text{down}}\\) by \\(s_c\\) folds the factors. In a GELU MLP the input of the second linear layer is the output of a nonlinearity with no linear producer, so this fold is unavailable and the layer is either left unsmoothed or given an explicit runtime multiply.

The original SmoothQuant applied only the first two folds and left o_proj and the second MLP linear layer in their unsmoothed form, which suffices for W8A8 on OPT and BLOOM. AWQ, a 4-bit weight-only method that scales up salient weight columns (Chapter 21), uses the same fold positions, including up_proj→down_proj and, when the head counts match, v_proj→o_proj, for a different purpose; with GQA, AWQ implementations skip the v_proj→o_proj pair. Because \\(s\\) comes from calibrated activation maxima, a calibration set that misses the production distribution yields mis-scaled factors, the Calibration Drift pattern of Chapter 16.

## Where Smoothing Runs Out

Smoothing has three limits, each with a measurable signature. The first is **token-dynamic outliers**. A fixed \\(s_j\\) assumes that channel \\(j\\) is large for every token by a similar amount. The massive activations of Chapter 17 violate this: a channel that reaches thousands at the first token and stays ordinary elsewhere gets a factor sized for the first token, which over-shrinks that channel for every other token. Check consistency by comparing the top outlier channels across calibration sequences with Listing 17.1; if the top-8 sets differ substantially between sequences, a fixed \\(s\\) cannot track them.

The second is **weight headroom**. The cost table showed the weight resolution shrinking as \\(\alpha\\) grows. If the weights of a layer already have outlier columns or rows, there is no spare range to absorb, and every \\(\alpha\\) that helps the activations pushes the weight error above the original activation error. Measure the per-row weight scales before and after smoothing; a growth by more than the activation gain means the layer is losing.

The third is **bit width**. At INT8 the 127 codes of the weight grid leave room to absorb a factor of 3 to 5. At INT4 there are 7 positive codes, and moving range into the weights destroys them. SmoothQuant alone does not reach W4A4. When smoothing runs out, the options are to keep activations in 16 bits and quantize only weights (Chapters 20 and 21), to change the activation grid to FP8 (Chapter 19), or to remove the outliers by rotation, the subject of the next section.

## Rotation Methods

### Orthogonal Invariance

Smoothing uses a diagonal matrix. Any invertible matrix works in the same identity, and orthogonal matrices (\\(RR^\top = I\\)) are the most useful:

\\[
Y = XW^\top = (XR)(WR)^\top .
\\]

A diagonal \\(s\\) can only shrink an outlier channel by moving its range to a weight column. An orthogonal \\(R\\) mixes channels: each new channel of \\(XR\\) is a weighted sum of all old channels, so an outlier in one old channel is spread across many new ones. The rotation preserves the norm of each token, \\(\lVert x R\rVert = \lVert x\rVert\\), and pulls its maximum down toward the root-mean-square value. The weights receive the same rotation, and because they had no outliers to begin with, they stay well-behaved. Each operand keeps its own range budget, and both become easier to quantize.

### Hadamard Transforms

The rotation used in practice is a **Hadamard matrix**: an \\(n \times n\\) matrix with entries \\(\pm 1\\), scaled by \\(1/\sqrt{n}\\), whose rows are mutually orthogonal. For \\(n\\) a power of two it is built recursively, \\(H_{2n} = \frac{1}{\sqrt 2}\begin{bmatrix} H_n & H_n \\\\ H_n & -H_n \end{bmatrix}\\), and multiplying a vector by it takes \\(n \log_2 n\\) additions with the **fast Walsh–Hadamard transform**, the same butterfly structure as an FFT. Every entry has the same magnitude, so a single outlier is spread with equal weight onto every output channel. Multiplying by a random diagonal of \\(\pm 1\\) first (a randomized Hadamard transform) prevents an adversarial input from aligning with a row of \\(H\\).

A small example shows the effect. Take the 8-channel token \\(x = [0.5, -0.3, 0.8, -0.6, 0.2, 0.4, -0.7, 12.0]\\) with an outlier in the last channel. The normalized \\(H_8\\) maps it to \\([4.35, -3.78, -3.78, 4.21, -4.07, 5.34, 3.78, -4.63]\\). The norm stays 12.08, the maximum falls from 12.0 to 5.34, and the INT8 absmax step falls from 0.094 to 0.042. At the width of the running example the effect is stronger. On an illustrative batch of 4096-channel tokens with four outlier channels about 30 times the ordinary scale, a randomized Hadamard rotation lowers the mean ratio of maximum to RMS per token from 30.6 to 3.6. Per-token INT8 quantization error falls from 7.9% to 0.8% of the signal, and per-token INT4 error from 67% to 14%.

```python
import math, torch

def fwht(x):
    """Normalized fast Walsh-Hadamard transform over the last dim (power of 2)."""
    n, h, y = x.shape[-1], 1, x.clone()
    while h < n:
        y = y.view(*x.shape[:-1], n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return y.reshape(x.shape) / math.sqrt(n)

@torch.no_grad()
def rotate_input_offline(linear, signs):
    """R = diag(signs) H. Offline: W <- W R, so (X R)(W R)^T = X W^T."""
    W = linear.weight.float()                         # [out, in]
    linear.weight.copy_(fwht(W * signs).to(linear.weight.dtype))

def rotate_activation_online(x, signs):
    return fwht(x * signs)                            # X R, inside the kernel
```

*Listing 18.2 — Randomized Hadamard rotation: the offline weight transform and the online activation transform. Full code: `code/ch18/hadamard_rotation.py`.*

### QuaRot and SpinQuant

A rotation pays off only if applying it costs less than the quantization error it removes. **QuaRot** (Ashkboos et al., 2024) places rotations so that most of them cost nothing. It first folds each RMSNorm gain \\(\gamma\\) into the columns of the linear layers that read the norm, leaving a norm without a per-channel gain. Such a norm commutes with any orthogonal \\(R\\), because \\(\lVert xR\rVert = \lVert x\rVert\\). The whole residual stream can then live in a rotated basis: the embedding matrix is multiplied by \\(R\\), every linear layer that reads the stream (q, k, v, gate, up) has its weight replaced by \\(WR\\), and every layer that writes to it (o_proj, down_proj) has its weight replaced by \\(R^\top W\\). All of this happens offline, and the model computes the same function with outlier-free inputs to five of its seven linear layers.

Three places need an online rotation. The input of down_proj is produced by the SwiGLU product, which is nonlinear, so the rotation cannot be folded backwards; QuaRot applies a fast Hadamard transform to it at runtime and folds the same rotation into the columns of \\(W_{\text{down}}\\). Where the width is not a power of two, QuaRot factors it as \\(2^n m\\) with \\(m\\) the order of a known Hadamard matrix and uses their Kronecker product; 14,336, for example, is \\(28 \times 512\\). The input of o_proj gets a two-part rotation: a per-head Hadamard folded into \\(W_v\\) and \\(W_o\\) at no cost, and a Hadamard across the 32 heads applied online. The third online rotation acts on queries and keys after the rotary position embedding, per head, so that the KV cache stores rotated, outlier-free keys (Chapter 22); the two rotations cancel in \\(QK^\top\\). With weights quantized by GPTQ, an output-aware rounding method (Chapter 21), QuaRot runs Llama-2 models with 4-bit weights, activations and KV cache at a small perplexity increase over FP16.

Random Hadamard rotations work well on average, but different random sign vectors give noticeably different accuracy. **SpinQuant** (Liu et al., 2024) treats the offline rotations as parameters and learns them on a small calibration set, optimizing over orthogonal matrices with the Cayley parametrization so that every update keeps them orthogonal. The online Hadamard transforms stay fixed. Learned rotations close part of the remaining gap to FP16 at W4A4 and remove the dependence on the random seed.

### Smoothing and Rotation Compared

The two families solve the same problem with different trade-offs.

| Property | SmoothQuant | Rotation (QuaRot, SpinQuant) |
|---|---|---|
| Transform | diagonal, per input channel | orthogonal, mixes all channels |
| Effect on weights | range grows (cost) | stays well-behaved |
| Runtime cost | none (folded) | online Hadamard before down_proj, across heads before o_proj, and on Q/K |
| Calibration | activation absmax per channel; \\(\alpha\\) sweep | none for random; training run for learned |
| Typical target | W8A8 INT8 | W4A4, W4A8, 4-bit KV cache |
| Token-dynamic outliers | poorly handled | handled (rotation is per token) |

Smoothing is the cheaper choice when the target is INT8 and the outliers are channel-consistent; it needs no new kernels and leaves the graph shape intact. Rotation is required at 4 bits, where no weight headroom exists, and it handles massive activations at specific tokens because it acts on each token vector independently. The two combine: rotations remove the bulk of the outliers, and a mild smoothing or a clipping search handles the rest.

## Summary

The W8A8 baseline quantizes activations per token and weights per output channel, so its integer GEMM can absorb exactly those two scale vectors. On a large transformer the activations carry outlier channels while the weights have spare range. SmoothQuant exploits the identity \\(XW^\top = (X\,\mathrm{diag}(s)^{-1})(W\,\mathrm{diag}(s))^\top\\), which divides activation channel \\(j\\) and multiplies weight column \\(j\\) by the same factor \\(s_j = x_j^{\alpha}/w_j^{1-\alpha}\\). After smoothing, both maxima are powers of the product \\(x_j w_j\\), only the relative factors across channels matter, and the cost appears in the per-output-channel weight scales: a large \\(s_j\\) enlarges every row that column \\(j\\) comes to dominate. On the running example \\(\alpha = 0.5\\) raised ordinary activation resolution by 3.5 times while typical weight rows lost 1.8 times, and the best \\(\alpha\\) differs by layer and is found by a sweep that minimises output error.

The factors fold into the RMSNorm gain for q, k, v, gate and up, into v_proj rows for o_proj (constrained to one factor per value channel under GQA), and into up_proj rows for down_proj in SwiGLU models. Smoothing fails when outliers vary by token, when the weights lack headroom, and at 4-bit precision. Rotation methods replace the diagonal factor by an orthogonal matrix, usually a randomized Hadamard transform, that spreads every outlier across all channels without enlarging the weights. QuaRot folds most rotations offline through the computational invariance of a gain-free RMSNorm and applies fast Hadamard transforms online before down_proj, across heads before o_proj, and on queries and keys; SpinQuant learns the offline rotations. Rotations make W4A4 and 4-bit KV caches practical.

Both families keep the integer grid and reshape the tensor to fit it. The opposite approach keeps the tensor and changes the grid: a floating-point format with 8 bits spaces its codes geometrically, so large and small values each receive relative precision. Chapter 19 develops FP8, its two encodings, and the scaling recipes that make it work.

## Further Reading

- Xiao, G., et al. (2023). *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*.
- Wei, X., et al. (2022). *Outlier Suppression: Pushing the Limit of Low-bit Transformer Language Models*.
- Ashkboos, S., et al. (2024). *SliceGPT: Compress Large Language Models by Deleting Rows and Columns*. (Computational invariance.)
- Ashkboos, S., et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*.
- Liu, Z., et al. (2024). *SpinQuant: LLM Quantization with Learned Rotations*.
- Chee, J., et al. (2023). *QuIP: 2-Bit Quantization of Large Language Models With Guarantees*. (Incoherence processing.)
