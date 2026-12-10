# Chapter 18: Activation Outliers: SmoothQuant and Rotation Methods

Chapter 17 located the obstacle to W8A8 quantization of large transformers. The input \\(X\\) of each linear layer carries a few fixed channels that are tens to hundreds of times larger than the rest, the weights of the same layer are compact, and the integer GEMM can absorb only per-token activation scales and per-output-channel weight scales. LLM.int8() kept the outlier channels in FP16 and paid for it with a split, slower layer.

This chapter derives two transformations that make a difficult activation easier to quantize. **SmoothQuant** rescales input channels, moving range into the weights; an offline graph rewrite folds the factors into neighboring operators. **Rotation methods** multiply activations and weights by an orthogonal matrix, spreading outlier energy across channels. The reader can calculate smoothing factors, derive the rotation invariance, and check both transformations on a small decoder.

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

Right-multiplying \\(X\\) by \\(\mathrm{diag}(s)^{-1}\\) divides column \\(j\\) of \\(X\\), which is input channel \\(j\\), by \\(s_j\\). Right-multiplying \\(W\\) by \\(\mathrm{diag}(s)\\) multiplies column \\(j\\) of \\(W\\), the weights that read input channel \\(j\\), by \\(s_j\\). With the Appendix C convention (\\(W\\) shaped [out, in]) the smoothing factors act on **columns** of \\(W\\). In exact arithmetic \\(\tilde X \tilde W^\top = XW^\top\\); the transformation changes only how hard each tensor is to quantize. Figure 18.1 shows the range change for the running example.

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

*Figure 18.1 — Range migration in the running example; the \\(\alpha=0.5\\) factors are defined in the next section.*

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

| \\(\alpha\\) | \\(s\\), ordinary / outlier | Activation max, ordinary / outlier | Ordinary activation code |
|---|---|---|---|
| none | 1 / 1 | 2.0 / 62 | 4.1 |
| 0.25 | 5.83 / 6.92 | 0.34 / 8.96 | 4.9 |
| 0.50 | 4.08 / 14.38 | 0.49 / 4.31 | 14.4 |
| 0.75 | 2.86 / 29.85 | 0.70 / 2.08 | 42.8 |
| 1.00 | 2.00 / 62.0 | 1.00 / 1.00 | 127 |
*Table 18.1 — Smoothing factors and ordinary-activation resolution.*

| \\(\alpha\\) | Ordinary weight code, typical row | Ordinary weight code, worst row |
|---|---|---|
| none | 127 | 50.8 |
| 0.25 | 127 | 42.8 |
| 0.50 | 72.1 | 14.4 |
| 0.75 | 24.3 | 4.9 |
| 1.00 | 8.2 | 1.6 |
*Table 18.2 — Weight-resolution cost of smoothing.*

Tables 18.1 and 18.2 separate the activation gain from its weight cost. Without smoothing the ordinary activations use 4 codes of 127, the per-tensor and per-token collapse of Chapter 17. At \\(\alpha = 0.25\\) every channel is rescaled by a similar factor, so almost nothing changes. At \\(\alpha = 0.5\\) ordinary activations gain a factor of 3.5 in resolution, typical weight rows lose a factor of 1.8, and the worst row, in which the outlier column now dominates, loses a factor of 3.5. At \\(\alpha = 1\\) the activations are perfect and the weights have collapsed. Smoothing redistributes a fixed resolution budget between the two operands, and the best \\(\alpha\\) is where their combined error is smallest. Per-column weight scales would absorb the column growth, but they vary along the reduction dimension, and the axis rule of Chapter 5 leaves the GEMM epilogue only per-row (per-output-channel) weight scales, so the cost is real.

## Tuning \\(\alpha\\) per Layer

The combined error is measured directly: quantize the smoothed layer and compare its output to the BF16 output on calibration data. The table reports this for two synthetic q_proj-shaped layers (illustrative: \\(d = 4096\\), 256 tokens, Gaussian weights, per-token INT8 activations, per-row INT8 weights). Layer A has four outlier channels about 30 times the ordinary scale, varying by token; layer B has four channels only 3 times the ordinary scale. The metric is the relative output error \\(\lVert \hat Y - Y\rVert / \lVert Y\rVert\\).

| Layer | \\(\alpha\\) | Relative output error |
|---|---|---|
| A (outliers ≈ 30×) | none | 8.34% |
| A | 0.25 | 3.45% |
| A | 0.40 | 2.25% |
| A | 0.50 | 2.09% |
| A | 0.60 | 2.47% |
| A | 0.75 | 4.00% |
| A | 0.90 | 6.94% |
| B (outliers ≈ 3×) | none | 1.48% |
| B | 0.25 | 1.30% |
| B | 0.40 | 1.24% |
| B | 0.50 | 1.23% |
| B | 0.60 | 1.24% |
| B | 0.75 | 1.29% |
| B | 0.90 | 1.40% |
*Table 18.3 — Per-layer output error across the \(\alpha\) sweep.*

Table 18.3 shows that Layer A improves fourfold at its best \\(\alpha\\) and degrades on either side: too little migration leaves the activation collapse, too much moves it into the weights. Layer B gains little at any \\(\alpha\\), because its activations were never the problem. The original SmoothQuant paper also defines three operating points: O1 uses per-token dynamic activations, O2 per-tensor dynamic activations, and O3 per-tensor static activations. In real models the optimum differs between layers and model families; the SmoothQuant authors report 0.5 for OPT and BLOOM, 0.75 for GLM-130B, and 0.8–0.9 for Llama-family models. The standard procedure is a per-layer grid sweep of \\(\alpha\\) over a calibration set, choosing the value that minimizes output error.

Listing 18.1 computes the factors for the three attention projections, which share one input, and folds them into the preceding RMSNorm. The weight statistic is the column maximum over all three matrices, because one \\(s\\) must serve all of them.

```python
import torch

@torch.no_grad()
def smooth_qkv(norm, linears, act_absmax, alpha=0.5, eps=1e-5):
    """norm.weight: gamma [in]; each linear.weight: [out, in];
    act_absmax: calibrated max |X[:, j]| of the norm output, shape [in]."""
    w_absmax = torch.stack(
        [l.weight.abs().amax(dim=0) for l in linears]).amax(dim=0)
    s = (act_absmax.clamp(min=eps).pow(alpha)
         / w_absmax.clamp(min=eps).pow(1 - alpha))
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
- **o_proj.** Its input is the attention output \\(PV\\), which is linear in \\(V\\). Because \\(P\\) mixes token positions and leaves value-channel indices unchanged, dividing value channel \\(c\\) by \\(s_c\\) divides channel \\(c\\) of every head output by the same factor. The matching columns of \\(W_o\\) are multiplied by \\(s_c\\). Under GQA four query heads read each value head, so the factors are constrained to one per value channel, repeated across the four query heads of each group.
- **down_proj.** Its input is \\(\mathrm{SiLU}(XW_{\text{gate}}^\top) \odot XW_{\text{up}}^\top\\), which is linear in the up_proj output. Dividing row \\(c\\) of \\(W_{\text{up}}\\) by \\(s_c\\) and multiplying column \\(c\\) of \\(W_{\text{down}}\\) by \\(s_c\\) folds the factors. In a GELU MLP the input of the second linear layer is the output of a nonlinearity with no linear producer, so this fold is unavailable and the layer is either left unsmoothed or given an explicit runtime multiply.

The original SmoothQuant applied the first two folds and left o_proj and the second MLP linear layer unsmoothed. AWQ uses a related weight-only transformation, covered in Chapter 21. Because \\(s\\) comes from calibrated activation maxima, a calibration set that misses the production distribution yields mis-scaled factors, the Calibration Drift pattern of Chapter 16.

## Where Smoothing Runs Out

Smoothing has three limits, each with a measurable signature. The first is **token-dynamic outliers**. A fixed \\(s_j\\) assumes that channel \\(j\\) is large for every token by a similar amount. The massive activations of Chapter 17 violate this: a channel that reaches thousands at the first token and stays ordinary elsewhere gets a factor sized for the first token, which over-shrinks that channel for every other token. Check consistency by comparing the top outlier channels across calibration sequences with Listing 17.1; if the top-8 sets differ substantially between sequences, a fixed \\(s\\) cannot track them.

The second is **weight headroom**. The cost table showed the weight resolution shrinking as \\(\alpha\\) grows. If the weights of a layer already have outlier columns or rows, there is no spare range to absorb, and every \\(\alpha\\) that helps the activations pushes the weight error above the original activation error. Measure the per-row weight scales before and after smoothing; a growth by more than the activation gain means the layer is losing.

The third is **bit width**. At INT8 the 127 positive codes of the weight grid leave room to absorb a factor of 3 to 5. At INT4 there are 7 positive codes; in the example, a threefold column growth leaves ordinary weights about 2 of those 7 codes. SmoothQuant alone does not reach W4A4. When smoothing runs out, the options are to keep activations in 16 bits and quantize only weights (Chapters 20 and 21), to change the activation grid to FP8 (Chapter 19), or to remove the outliers by rotation.

## Rotation Methods

### Orthogonal Invariance

Smoothing uses a diagonal matrix. Any invertible matrix works in the same identity, and orthogonal matrices (\\(RR^\top = I\\)) are the most useful:

\\[
Y = XW^\top = (XR)(WR)^\top
  = X R R^\top W^\top = XW^\top,\qquad RR^\top=I .
\\]

A diagonal \\(s\\) shrinks an outlier channel by moving its range to a weight column. An orthogonal \\(R\\) mixes channels: each new channel of \\(XR\\) is a weighted sum of the old channels, so an outlier spreads across the output. The rotation preserves the token norm, \\(\lVert xR\rVert=\lVert x\rVert\\), while often lowering its maximum coordinate. For a reader layer, rotating the activation requires \\(W'=WR\\): \\((XR)(WR)^\top=XRR^\top W^\top=XW^\top\\). For a writer that must emit its result in the rotated residual basis, \\(yR=xW^\top R=x(R^\top W)^\top\\), so its new weights are \\(R^\top W\\). These identities show how the whole residual stream can change basis without changing the model's function.

### Hadamard Transforms

The rotation used in practice is a **Hadamard matrix**: an \\(n \times n\\) matrix with entries \\(\pm 1\\), scaled by \\(1/\sqrt{n}\\), whose rows are mutually orthogonal. For \\(n\\) a power of two it is built recursively, \\(H_{2n} = \frac{1}{\sqrt 2}\begin{bmatrix} H_n & H_n \\\\ H_n & -H_n \end{bmatrix}\\). The fast Walsh–Hadamard transform (FWHT) performs \\(\log_2 n\\) passes; at each pass it pairs entries \\(a,b\\) at the current stride and writes \\((a+b,a-b)\\), for \\(n\log_2n\\) additions or subtractions. Every entry of a normalized Hadamard matrix has the same magnitude, so an isolated outlier contributes equally to all output coordinates. A randomized Hadamard transform multiplies the input by random signs before applying \\(H\\). If \\(x\\) happens to equal a row of \\(H\\), then \\(xH\\) is a single spike; random signs make that alignment unlikely.

The maximum also has a probabilistic bound. With independent random signs and normalized Hadamard entries, each output coordinate is a Rademacher sum with variance \\(\lVert x\rVert^2/n\\). Hoeffding's inequality and a union bound over the \\(n\\) coordinates give

\\[
\\Pr\!\left[\max_i |(xR)_i|>t\right]
\\le 2n\\exp\!\left(-\frac{nt^2}{2\lVert x\rVert^2}\right),
\qquad
\max_i |(xR)_i|
\le \lVert x\rVert\sqrt{\frac{2\ln(2n/\delta)}{n}}
\\]

with probability at least \\(1-\delta\\). This randomized incoherence bound is used in QuIP and QuaRot (Chee et al., 2023; Ashkboos et al., 2024). At \\(n=4096\\) and \\(\delta=0.01\\), it gives a conservative 5.2 times the RMS; the illustrative batch below measures a mean ratio of 3.6.

A small example shows the effect. Take the 8-channel token \\(x = [0.5, -0.3, 0.8, -0.6, 0.2, 0.4, -0.7, 12.0]\\) with an outlier in the last channel. The normalized \\(H_8\\) maps it to \\([4.35, -3.78, -3.78, 4.21, -4.07, 5.34, 3.78, -4.63]\\). The norm stays 12.08, the maximum falls from 12.0 to 5.34, and the INT8 absmax step falls from 0.094 to 0.042. At the width of the running example the effect is stronger. On an illustrative batch of 4096-channel tokens with four outlier channels about 30 times the ordinary scale, a randomized Hadamard rotation lowers the mean max/RMS ratio per token from 30.6 to 3.6. Per-token INT8 quantization error falls from 7.9% to 0.8% of the signal, and per-token INT4 error from 67% to 14%.

```python
import math, torch

def fwht(x):
    """Normalized fast Walsh-Hadamard transform over the last dim
    (power of 2)."""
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

In the FWHT loop of Listing 18.2, the reshape groups values into pairs at stride \\(h\\): each pass replaces \\((a,b)\\) with \\((a+b,a-b)\\). The pass doubles \\(h\\), so the same operation covers successively wider groups.

### QuaRot and SpinQuant

**QuaRot** (Ashkboos et al., 2024) uses the reader and writer identities from Section "Orthogonal Invariance" to rotate the residual stream. First it folds each RMSNorm gain into the columns of every matrix that reads the normalized stream:

\\[
\\mathrm{RMSNorm}_{\\gamma}(x)W^\\top
= \\mathrm{RMSNorm}_{1}(x)(W\\,\\mathrm{diag}(\\gamma))^\\top .
\\]

The gain-free RMSNorm depends on \\(x\\) only through its root-mean-square, so \\(\\mathrm{RMSNorm}_{1}(xR)=\\mathrm{RMSNorm}_{1}(x)R\\). The embedding becomes \\(E'=ER\\); each reader becomes \\(W'=WR\\); each writer becomes \\(W'=R^\\top W\\). The final RMSNorm and LM head follow the same rule: fold the final gain into the LM head, then replace \\(W_{\\mathrm{head}}\\) with \\(W_{\\mathrm{head}}R\\). These substitutions preserve every residual update and the final logits.

The equations can be checked numerically on a small decoder-shaped network. Listing 18.3 rotates the embedding, folds norm gains into attention and MLP readers, applies inverse rotations to writers, and verifies that the logits match while the residual max/RMS ratio falls.

```python
R = random_hadamard(d, signs)
h_rot = (embedding @ R)[token_ids]
rotated_weights = {
    "q": fold_reader(weights["q"], gains["attn"], R),
    "k": fold_reader(weights["k"], gains["attn"], R),
    "v": fold_reader(weights["v"], gains["attn"], R),
    "o": fold_writer(weights["o"], R),
    "gate": fold_reader(weights["gate"], gains["mlp"], R),
    "up": fold_reader(weights["up"], gains["mlp"], R),
    "down": fold_writer(weights["down"], R),
    "head": fold_reader(weights["head"], gains["final"], R),
}
logits = forward_original(h, weights, gains)
logits_rot = forward_rotated(h_rot, rotated_weights)
assert torch.allclose(logits_rot, logits, atol=1e-10, rtol=1e-10)
```

*Listing 18.3 — Residual-basis rewrite with a numerical invariance check. Full code: `code/ch18/quarot_invariance.py`.*

Three nonlinear or cross-head boundaries require online work. **Before down_proj**, the SwiGLU product has no linear producer into which its rotation can be folded, so QuaRot applies a Hadamard transform and folds the matching inverse into the down_proj weights. For the 14,336-wide vector, the transform uses \\(H_{28}\otimes H_{512}\\): 28 blocks of 512 channels, with a 512-point FWHT within blocks and a 28-point Hadamard across blocks. The 512-point FWHTs take \\(28\\cdot512\\cdot9=129{,}024\\) additions/subtractions per token. A direct 28-point matrix implementation takes 387,072 additions and 14,336 multiplications; normalization adds 28,672 multiplications across both stages. A BF16 read and write of the vector moves at least 57,344 bytes. These are operation and payload counts, not measured latency, and optimized implementations can change the arithmetic schedule.

**Before o_proj**, a per-head Hadamard can be folded into v_proj and o_proj because \\(P\\) mixes token positions and leaves channel coordinates unchanged: \\(P(VR)=(PV)R\\). A second Hadamard across the concatenated heads is applied online.

**After RoPE**, QuaRot rotates queries and keys by the same per-head orthogonal matrix; \\((QR)(KR)^\\top=QK^\\top\\), so the score matrix and its softmax are unchanged while the cache stores rotated keys. On Llama 2-7B, QuaRot reports WikiText-2 perplexity 6.10 versus 5.47 for FP16 with 4-bit weights, activations, and KV cache; SpinQuant reports 5.9 versus 5.5 for W4A4KV4 (Liu et al., 2024). These are separate paper results, not a controlled head-to-head comparison. QuaRot's Llama 2-70B result is 3.79 versus 3.32 for FP16, and its maximum reported loss is 0.47 PPL. The paper reports at most 7% forward-pass overhead from the Hadamard transforms; these measurements are specific to its models and kernels.

The RMSNorm argument does not apply directly to LayerNorm because mean subtraction selects the all-ones direction. SliceGPT first absorbs that subtraction into adjacent linear maps, converting the network to an RMSNorm-equivalent form before applying orthogonal transformations. A LayerNorm model needs this conversion before using the QuaRot derivation.

Random Hadamard signs can produce different quantization errors. **SpinQuant** (Liu et al., 2024) learns offline rotations on a calibration set, using the Cayley map \\((I-A)(I+A)^{-1}\\) with skew-symmetric \\(A\\) to keep each learned matrix orthogonal; online Hadamard transforms remain fixed. Other transformation methods optimize a broader affine or structured basis: AffineQuant and FlatQuant learn equivalent affine transforms, DuQuant combines block rotations with channel permutations, and OSTQuant learns orthogonal and scaling transforms (Ma et al., 2024; Lin et al., 2024; Sun et al., 2024; Hu et al., 2025). OmniQuant also optimizes equivalent transformations with weight quantization; Chapter 21 covers that objective (Shao et al., 2024). Their calibration objectives and runtime kernels differ, so compare them on the target model and quantizer.

The block size changes what a rotation can improve. A full rotation spreads each value across blocks, which can increase local maxima after the block partition and weaken small-group NVFP4 quantization. For MXFP4, a block-aligned or block-diagonal rotation can reduce within-block outliers while preserving the E8M0 scale boundaries. MR-GPTQ reports this distinction for MXFP4 and NVFP4; it means rotations should be evaluated together with the target format's block size, not assumed to help every block-scaled format.

### Smoothing and Rotation Compared

Table 18.4 compares the two primary approaches.

| Property | SmoothQuant | Rotation (QuaRot, SpinQuant) |
|---|---|---|
| Transform | diagonal, per input channel | orthogonal, mixes all channels |
| Effect on weights | range grows (cost) | stays well-behaved |
| Runtime cost | none (folded) | online Hadamard before down_proj, across heads before o_proj, and on Q/K |
| Calibration | activation absmax per channel; \\(\alpha\\) sweep | none for random; training run for learned |
| Typical target | W8A8 INT8 | W4A4, W4A8, 4-bit KV cache |
| Token-dynamic outliers | poorly handled | handled (rotation is per token) |
*Table 18.4 — SmoothQuant and rotation trade-offs.*

Smoothing suits INT8 when outliers are channel-consistent; rotation suits low-bit activations when the extra transforms are supported by the kernel.

## Summary

The W8A8 baseline quantizes activations per token and weights per output channel, so its integer GEMM can absorb exactly those two scale vectors. On a large transformer the activations carry outlier channels while the weights have spare range. SmoothQuant exploits the identity \\(XW^\top = (X\,\mathrm{diag}(s)^{-1})(W\,\mathrm{diag}(s))^\top\\), which divides activation channel \\(j\\) and multiplies weight column \\(j\\) by the same factor \\(s_j = x_j^{\alpha}/w_j^{1-\alpha}\\). After smoothing, both maxima are powers of the product \\(x_j w_j\\), only the relative factors across channels matter, and the cost appears in the per-output-channel weight scales: a large \\(s_j\\) enlarges every row that column \\(j\\) comes to dominate. On the running example \\(\alpha = 0.5\\) raised ordinary activation resolution by 3.5 times while typical weight rows lost 1.8 times, and the best \\(\alpha\\) differs by layer and is found by a sweep that minimizes output error.

The factors fold into the RMSNorm gain for q, k, v, gate and up, into v_proj rows for o_proj (constrained to one factor per value channel under GQA), and into up_proj rows for down_proj in SwiGLU models. Smoothing loses effectiveness when outliers vary by token, when the weights lack headroom, or at 4-bit precision. QuaRot folds reader and writer rotations through gain-free RMSNorm and applies Hadamard transforms online at nonlinear and attention boundaries; Listing 18.3 verifies the output invariance numerically. SpinQuant learns its offline rotations. Block-scaled FP4 needs a rotation matched to the block partition because a full-channel transform can spread outliers across block boundaries.

Both families keep the integer grid and reshape the tensor to fit it. The opposite approach keeps the tensor and changes the grid: an 8-bit floating-point format spaces its codes geometrically, so large and small values each receive relative precision. Chapter 19 develops FP8, its encodings, and the scaling recipes that make it work.

## Further Reading

- Xiao, G., et al. (2023). *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*. ICML.
- Wei, X., et al. (2023). *Outlier Suppression: Pushing the Limit of Low-bit Transformer Language Models*. ICML.
- Ashkboos, S., et al. (2024). *SliceGPT: Compress Large Language Models by Deleting Rows and Columns*. ICLR.
- Ashkboos, S., et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. NeurIPS.
- Liu, Z., et al. (2024). *SpinQuant: LLM Quantization with Learned Rotations*. arXiv:2405.16406.
- Chee, J., et al. (2023). *QuIP: 2-Bit Quantization of Large Language Models With Guarantees*. NeurIPS.
- Ma, Y., et al. (2024). *AffineQuant: Affine Transformation Quantization for Large Language Models*. arXiv:2403.12544.
- Lin, H., et al. (2024). *DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs*. arXiv:2406.01721.
- Sun, Y., et al. (2024). *FlatQuant: Flatness Matters for LLM Quantization*. arXiv:2410.09426.
- Hu, X., et al. (2025). *OSTQuant: Refining Large Language Model Quantization with Orthogonal and Scaling Transformations for Better Distribution Fitting*. arXiv:2501.13987.
- Shao, W., et al. (2024). *OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models*. ICLR.
- Castro, R., et al. (2025). *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization*. arXiv:2509.23202.
