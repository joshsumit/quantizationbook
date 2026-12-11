# Appendix B: End-to-End Walkthroughs

The chapters of this book develop each mechanism in isolation, with its own small example. This appendix runs two complete examples from a float model to a measured quantized result, so the mechanisms appear in the order a toolchain applies them. Each step names the chapter that owns the concept and restates only the result it needs from that chapter. The appendix introduces no new concepts.

The first walkthrough takes a small classifier through the full INT8 post-training pipeline of Parts II and III: fold batch normalization, calibrate, quantize weights per channel, quantize the bias at the accumulator scale, requantize with a fixed-point multiplier, and evaluate with SQNR. The second takes one decoder layer of the Part IV running example through the LLM path: W4A16 weights at group size 128, first with round-to-nearest and then with AWQ, followed by an FP8 E4M3 KV cache for one attention head. Both walkthroughs use synthetic weights and data, so every result in this appendix is illustrative. Every number was computed with NumPy from the stated inputs, and the listings give the computations in short form.

## Walkthrough 1: An INT8 Classifier

### The Model and Its Data

The model is the kind of small classifier head that sits at the end of a CNN feature extractor: three linear layers, the first two followed by batch normalization (BN) and ReLU. It reads four input features and produces two logits.

```text
 Linear1 (4 -> 8) -> BN1 -> ReLU -> Linear2 (8 -> 8)
     -> BN2 -> ReLU -> Linear3 (8 -> 2) -> logits
```

Every layer computes \\(Y = XW^\top + b\\) with \\(W\\) stored as [out, in] (Appendix C). The float model holds 130 weights and biases plus 64 BN parameters (\\(\gamma\\), \\(\beta\\), running mean and running variance for 16 channels). The input features are preprocessed sensor readings clipped to [-2.3, 5.1], the Part I range, so the input boundary reproduces the parameters of Chapter 4. The data sets are synthetic: 64 calibration inputs, and 2000 held-out evaluation inputs that the calibration never sees. The deployment target uses the Part II contract of Chapter 7: UINT8 activations, INT8 symmetric per-channel weights with the restricted range [-127, 127], INT32 accumulators and INT32 biases.

### Step 1: Fold Batch Normalization (Chapter 10)

Chapter 10 showed that BN after a linear layer is a per-channel affine map and folds into the layer's weights and bias: with \\(s_n = \gamma_n / \sqrt{\sigma_n^2 + \epsilon}\\), row \\(n\\) becomes \\(s_n W_{n,:}\\) and the bias becomes \\((b_n - \mu_n)s_n + \beta_n\\). Folding comes first because calibration must observe the graph that will be deployed, the fuse-before-calibrate rule of Chapter 10. The PTQ pipeline of Chapter 13 orders its steps the same way.

Channel 1 of Linear1 is the channel this walkthrough traces through every step. Its float parameters are \\(w = [-0.502449, -0.124134, 0.589644, -0.521613]\\) and \\(b = -0.030718\\), and its BN parameters are \\(\gamma = 0.608455\\), \\(\beta = 0.133703\\), \\(\mu = -0.488024\\) and \\(\sigma^2 = 3.737327\\).

1. Factor: \\(s = 0.608455 / \sqrt{3.737327 + 10^{-5}} = 0.314737\\), with the BN epsilon \\(\epsilon = 10^{-5}\\).
2. Weights: \\(w^{\prime} = 0.314737\,w = [-0.158139, -0.039070, 0.185583, -0.164171]\\).
3. Bias: \\(b^{\prime} = (-0.030718 + 0.488024) \times 0.314737 + 0.133703 = 0.277634\\).

The folded model matches the original to \\(3 \times 10^{-15}\\) on all 2000 evaluation inputs, the floating-point rounding of the rewrite. After folding the model has 130 parameters, and BN has left the graph along with the tensors between each linear layer and its BN. The BN factors vary from 0.315 to 1.351 across the eight channels of Linear1 and from 0.470 to 2.831 across Linear2. That spread matters in Step 3.

### Step 2: Calibrate the Activation Boundaries (Chapter 12)

With ReLU fused into the requantization clamp (Chapter 9) and BN folded away, the deployed graph has four quantization points: the input quantization and three requantization boundaries, B1 after Linear1, B2 after Linear2 and B3 at the logits. Figure B.1 shows the domains.

<img src="diagrams/appB_fig_1.svg" alt="The deployed classifier graph with UINT8 and INT8 tensors, INT32 accumulators, requantization boundaries, and dequantized logits." style="width:100%; height:auto; display:block;" />
*Figure B.1 — The deployed classifier. Every tensor carries its type, scale and zero-point; BN has been folded and ReLU has become a clamp bound.*

A MinMax observer (Chapter 12) at each point records the extremes over the 64 calibration inputs, and the formulas of Chapter 4 turn each range into a scale and a zero-point. For an unsigned format, \\(S = (r_{\max} - r_{\min})/255\\) and \\(Z = \mathrm{round}(-r_{\min}/S)\\); for INT8, \\(Z = \mathrm{round}(-128 - r_{\min}/S)\\). Table B.1 records the resulting domains.

| Point | Observed range | Type | \\(S\\) | \\(Z\\) | Grid covers |
|---|---|---|---|---|---|
| \\(x\\) (input) | [-2.3, 5.1] | UINT8 | 0.0290196 | 79 | [-2.2925, 5.1075] |
| \\(h_1\\) (B1) | [0, 3.8964] | UINT8 | 0.0152799 | 0 | [0, 3.8964] |
| \\(h_2\\) (B2) | [0, 4.0191] | UINT8 | 0.0157612 | 0 | [0, 4.0191] |
| \\(y\\) (B3) | [-4.9052, 0.3470] | INT8 | 0.0205968 | 110 | [-4.9020, 0.3501] |

*Table B.1 — Calibrated activation domains in the classifier walkthrough.*

The two hidden tensors follow ReLU, so their ranges start at zero and their zero-points are 0, which spends every code on the values that occur. The input and the logits take both signs and need nonzero zero-points. The logit zero-point is \\(\mathrm{round}(-128 + 4.905168/0.0205968) = \mathrm{round}(110.15) = 110\\). The input grid is the Part I grid exactly: zero is code 79, and the grid ends half a step beyond each observed extreme because \\(Z\\) was rounded.

### Step 3: Quantize the Weights per Channel (Chapters 4, 5 and 12)

Each row of each folded weight matrix gets its own symmetric scale, \\(S_{w,n} = \max_k |W_{n,k}| / 127\\), and its codes \\(q = \mathrm{clamp}(\mathrm{round}(W_{n,k}/S_{w,n}), -127, 127)\\). These are the per-channel weight observers of Chapter 12 and the restricted symmetric range of Chapter 4, so every weight zero-point is 0. For channel 1 of Linear1 the absmax is 0.185583, so \\(S_{w,1} = 0.185583/127 = 0.00146128\\) and the codes are \\([-108, -27, 127, -112]\\).

Per-channel scales matter here because of folding. Chapter 10 showed that a positive BN factor multiplies a row's absmax, and therefore its scale, without changing its codes. The eight scales of Linear1 range from 0.001461 to 0.005278, a ratio of 3.6, so a single per-tensor scale would give the narrowest rows a step 3.6 times coarser than their own. Measured on the folded weights, per-channel quantization reaches a weight SQNR of 50.1 dB on Linear1 and 47.7 dB on Linear2, against 45.9 dB and 43.0 dB for per-tensor scales. Chapter 5 gives the general argument; the folded BN factors are the concrete cause in this model.

### Step 4: Quantize the Bias and Fold the Input Zero-Point (Chapter 7)

The accumulator of output channel \\(n\\) has scale \\(S_x S_{w,n}\\) and zero-point 0 (Chapter 7), so the bias is quantized to INT32 at that scale. The input zero-point \\(Z_x = 79\\) adds the correction term \\(-Z_x \sum_k q_{w,n,k}\\), which depends only on the weights; the weight zero-point is 0, so the activation-sum and constant terms vanish. The compiler adds the correction to the bias once, offline, and the kernel then runs a raw integer dot product that starts from the folded bias. For channel 1:

1. Accumulator scale: \\(S_{\text{acc},1} = 0.0290196 \times 0.00146128 = 4.24058 \times 10^{-5}\\).
2. Bias code: \\(b_q = \mathrm{round}(0.277634 / 4.24058 \times 10^{-5}) = 6547\\).
3. Weight-code sum: \\(\sum_k q_{w,1,k} = -108 - 27 + 127 - 112 = -120\\).
4. Folded bias: \\(b^{\prime} = 6547 - 79 \times (-120) = 6547 + 9480 = 16{,}027\\).

Linear2 and Linear3 read the ReLU outputs, whose zero-point is 0, so their biases need no fold: \\(b^{\prime} = b_q\\). The rounding error of an INT32 bias is at most half an accumulator step, a variance of at most \\(2 \times 10^{-9}\\) in Linear1, which is negligible next to every other source in this model.

### Step 5: Requantize with M and n (Chapter 9)

Boundary B1 converts each INT32 accumulator to UINT8 at \\(S_{h_1} = 0.0152799\\). Its real rescale factor is \\(m_n = S_x S_{w,n} / S_{h_1}\\), one per channel, between 0.00278 and 0.01002 for Linear1. Chapter 9 represents each factor as a Q31 multiplier \\(M\\) and a shift computed with `frexp`. For channel 1, \\(m_1 = 4.24058 \times 10^{-5} / 0.0152799 = 0.00277526 = 0.710467 \times 2^{-8}\\), so \\(M = \mathrm{round}(0.710467 \times 2^{31}) = 1{,}525{,}716{,}761\\) with exponent \\(-8\\), a total right shift of 39 bits. The relative error of \\(M \cdot 2^{-39}\\) against \\(m_1\\) is \\(1.9 \times 10^{-10}\\).

Now trace one evaluation input, \\(x = [1.3161, 0.766383, 2.483227, 0.25439]\\), through channel 1.

1. Quantize the input: \\(q_x = \mathrm{round}(x / 0.0290196) + 79 = [124, 105, 165, 88]\\).
2. Integer dot product: \\(124 \cdot (-108) + 105 \cdot (-27) + 165 \cdot 127 + 88 \cdot (-112) = -5128\\).
3. Accumulate from the folded bias: \\(A = 16{,}027 - 5128 = 10{,}899\\), which represents \\(10{,}899 \times 4.24058 \times 10^{-5} = 0.46218\\). The float pre-activation is 0.45865; the difference of 0.0035 is the input and weight rounding of Chapter 6.
4. SRDHM: \\(\mathrm{round}(10{,}899 \times 1{,}525{,}716{,}761 / 2^{31}) = \mathrm{round}(7743.38) = 7743\\).
5. Rounding right shift by 8: \\(7743 / 256 = 30.25 \to 30\\). The real-valued rescale \\(10{,}899 \times 0.00277526 = 30.2476\\) gives the same code.
6. Add \\(Z_{h_1} = 0\\) and clamp to [0, 255], the fused ReLU: code 30, which represents \\(30 \times 0.0152799 = 0.45840\\). The float \\(h_1\\) is 0.45865, an error of 0.00025.

Channel 0 of the same input shows the ReLU side: its accumulator is \\(-2219\\), the rescaled value is \\(-9.13\\), and the clamp sends it to code 0, exactly the float model's ReLU output. Boundaries B2 and B3 repeat the procedure with their own multipliers. At B3 the INT32 accumulators \\([-7604, -12{,}068]\\) leave as INT8 codes [70, 62], which dequantize to \\((70 - 110) \times 0.0205968 = -0.82387\\) and \\(-0.98865\\). The float logits are \\(-0.81406\\) and \\(-0.97639\\), so both models pick class 0.

Listing B.1 prepares the constants of one folded layer (Steps 3 to 5), and Listing B.2 runs the integer model. The names `S_x`, `Z_x`, `S_h1`, `S_h2`, `S_y` and `Z_y` hold the calibrated scales and zero-points from Step 2, at full precision; the rounded values quoted in the text would shift the multipliers in their last digits. Listing B.2 calls `mbqm`, a NumPy port of the C function `multiply_by_quantized_multiplier` from Listing 9.2 (SRDHM followed by the rounding right shift), applied elementwise to a column of accumulators. The port is defined only in the full code file, `code/appB/int8_classifier.py`, and follows the two rounding steps of Listing 9.2 exactly.

```python
import numpy as np


def prepare_layer(W, b, s_in, z_in, s_out):
    """INT8 weights, INT32 folded bias and per-channel (M, shift)."""
    s_w = np.abs(W).max(axis=1) / 127.0  # one scale per row
    qW = np.clip(np.round(W / s_w[:, None]), -127, 127).astype(np.int8)
    s_acc = s_in * s_w  # accumulator scale
    b_q = np.round(b / s_acc).astype(np.int64)  # INT32 bias
    b_fold = b_q - z_in * qW.astype(np.int64).sum(
        axis=1
    )  # input zero-point term
    assert np.all(np.abs(b_fold) < 2**31)
    table = [quantize_multiplier(m) for m in s_acc / s_out]  # Listing 9.1
    return qW, b_fold, table


qW1, bf1, T1 = prepare_layer(W1_fold, b1_fold, S_x, Z_x, S_h1)
qW2, bf2, T2 = prepare_layer(W2_fold, b2_fold, S_h1, 0, S_h2)
qW3, bf3, T3 = prepare_layer(W3, b3, S_h2, 0, S_y)
```

*Listing B.1 — Weight, bias and multiplier preparation for one folded linear layer. Full code: `code/appB/int8_classifier.py`.*

```python
def requant(acc, table, z_out, lo, hi):
    """Per-channel fixed-point rescale, zero-point, and clamp."""
    cols = [mbqm(acc[:, n], M, shift) for n, (M, shift) in enumerate(table)]
    return np.clip(np.stack(cols, axis=1) + z_out, lo, hi)


def int8_classifier(x):
    qx = np.clip(np.round(x / S_x) + Z_x, 0, 255).astype(
        np.int64
    )  # UINT8 input
    qh1 = requant(qx @ qW1.T.astype(np.int64) + bf1, T1, 0, 0, 255)  # B1, ReLU
    qh2 = requant(qh1 @ qW2.T.astype(np.int64) + bf2, T2, 0, 0, 255)  # B2, ReLU
    qy = requant(
        qh2 @ qW3.T.astype(np.int64) + bf3, T3, Z_y, -128, 127
    )  # B3, INT8
    return S_y * (qy - Z_y)  # logits
```

*Listing B.2 — The integer forward pass of the classifier. Full code: `code/appB/int8_classifier.py`.*

### Step 6: Predict and Measure the Error (Chapters 6, 9, 12 and 16)

A noise budget predicts the logit error before any measurement. Chapter 6 models each rounding as independent noise of variance \\(S^2/12\\), and weight rounding in row \\(n\\) of a layer adds variance \\(\frac{S_{w,n}^2}{12} \sum_k x_k^2\\) to output \\(n\\), the dot-product result of Chapter 6 written for one input. Each source then reaches the logits through the layers that follow it, multiplied by their gains (Chapter 9). Writing \\(v_i\\) for the variance a source adds at unit \\(i\\) and \\(g_i\\) for the gain from that unit to a logit, the predicted logit variance is

\\[
\sigma_y^2 \approx \sum_i g_i^2\, v_i .
\\]

The gains come from the folded float weights and each input's ReLU pattern. Hidden units that the ReLU zeroes contribute no rounding noise, because both models produce an exact zero there. Table B.2 summarizes the logit variance attributed to each quantization source, averaged over 2000 evaluation inputs and both logits.

| Source | Owning chapter | Variance at the logits |
|---|---|---|
| Input rounding, \\(S_x = 0.0290\\) | 4, 6 | \\(2.78 \times 10^{-5}\\) |
| Linear1 weight rounding | 5, 6 | \\(2.24 \times 10^{-5}\\) |
| B1 rounding, \\(S_{h_1} = 0.0153\\) | 9 | \\(2.03 \times 10^{-5}\\) |
| Linear2 weight rounding | 5, 6 | \\(1.51 \times 10^{-5}\\) |
| B2 rounding, \\(S_{h_2} = 0.0158\\) | 9 | \\(1.75 \times 10^{-5}\\) |
| Linear3 weight rounding | 5, 6 | \\(1.26 \times 10^{-5}\\) |
| B3 rounding, \\(S_y = 0.0206\\) | 9 | \\(3.54 \times 10^{-5}\\) |
| **Total** | | \\(1.51 \times 10^{-4}\\), \\(\sigma = 0.0123\\) |

*Table B.2 — Predicted logit-error variance by quantization source.*

Weight rounding supplies 33% of the predicted noise, so a budget that counts only the activation boundaries underestimates the error by half. The input boundary is the second-largest source: its step is the coarsest of the four activation steps, and its noise passes through all three layers.

Running the integer model of Listing B.2 and the float model on the same 2000 inputs gives the measurement. Chapter 6 defines SQNR as signal power over error power in decibels, and Chapter 16 uses it per boundary to localize error, so Table B.3 compares each quantized boundary with the float tensor at the same point.

| Point | SQNR | RMS error | Largest error |
|---|---|---|---|
| \\(h_1\\) (B1) | 41.5 dB | 0.0071 | 0.264 |
| \\(h_2\\) (B2) | 38.4 dB | 0.0086 | 0.149 |
| \\(y\\) (B3) | 36.8 dB | 0.0167 | 0.284 |

*Table B.3 — Measured error at the classifier's quantized boundaries.*

SQNR falls with depth, as Chapter 9's compounding predicts. The measured logit error variance is \\(2.80 \times 10^{-4}\\), almost twice the budget, and the largest errors are over twenty times the budget's \\(\sigma\\). Rounding errors cannot be that large. The range-exceedance test of Chapter 12 finds the cause: on the evaluation set, 0.60% of logit values fall outside the calibrated logit range, and 0.03% of \\(h_1\\) values exceed the \\(h_1\\) range. The 29 inputs (1.45%) that clip at any boundary have a logit error variance of \\(7.7 \times 10^{-3}\\). The other 1971 inputs have \\(1.71 \times 10^{-4}\\), 13% above the rounding budget, which is good agreement for a model that treats every source as independent. In the vocabulary of Chapter 16, B3 shows Tail Clipping: 64 calibration inputs did not reach the logit extremes that the evaluation data reaches, and the logit boundary fails Chapter 12's 0.1% exceedance threshold.

The remedy follows from the diagnosis. Keeping the MinMax observer at B3 running over 1024 further calibration inputs widens the logit range to [-4.9052, 0.6017], which gives \\(S_y = 0.0215955\\) and \\(Z_y = 99\\). The logit exceedance rate falls to 0.025%, the logit SQNR rises from 36.8 dB to 38.6 dB, and the error variance falls to \\(1.85 \times 10^{-4}\\), within 20% of the budget recomputed for the new step. Even before the remedy, the quantized logits have a cosine similarity of 0.9999 with the float logits, which shows why Chapter 6 calls cosine a pass/fail check and a poor ruler.

Top-1 agreement with the float model is 99.1% with the first calibration and 99.05% after the remedy. Every disagreement occurs on an input whose two float logits differ by less than 0.062, and 8.8% of the evaluation inputs have float logits within 0.07 of each other. Agreement therefore counts near-ties in the evaluation data, and SQNR is the measure that separates the two calibrations. On a real model, the task metric on a labeled validation set decides acceptance, as step 9 of the Chapter 13 pipeline prescribes.

### What the Walkthrough Composed

The model stores 112 INT8 weights and 18 INT32 biases, 184 bytes against 520 bytes for the 130 FP32 parameters, plus one multiplier and shift per output channel and four activation \\((S, Z)\\) pairs. Each step consumed the previous step's output: folding fixed the boundary set, calibration fixed the activation domains, per-channel scales absorbed the folded BN factors, the input zero-point disappeared into the bias, and requantization turned every scale into integer constants. The noise budget then predicted the rounding error to within 13%, and the gap between prediction and measurement located the one boundary whose range was wrong.

## Walkthrough 2: One Decoder Layer of an LLM

### The Layer and the Synthetic Data

The second walkthrough uses the Part IV running example of Chapter 17: a Llama-style decoder layer with hidden size 4096, 32 query heads and 8 KV heads of dimension 128, in a 32-layer model with a BF16 baseline. Two tensors of that layer carry the example. The query projection q_proj, with weight shape [4096, 4096], goes to W4A16. One KV head, which serves a group of four query heads under grouped-query attention (Chapter 22), goes to an FP8 KV cache. Figure B.2 places both in the layer.

<img src="diagrams/appB_fig_2.svg" alt="A Llama-style decoder layer showing W4A16 query-projection weights and an FP8 key-value cache." style="width:100%; height:auto; display:block;" />
*Figure B.2 — The quantized parts of the running layer in this walkthrough. Weights are INT4 in memory and FP16 in the multiply; the KV cache is FP8 in memory and dequantized inside the attention kernel.*

The data imitates the structure that Chapters 17 and 22 describe. The weights are zero-mean with standard deviation 0.02 and mildly heavy tails (a Student-t distribution). The q_proj inputs have a per-channel spread drawn from a log-normal distribution, and 16 of the 4096 input channels (0.39%) are salient: their mean magnitude ranges from 8.8 to 38.0, against 0.79 for the median channel, and each keeps a stable sign across tokens. Calibration uses 512 tokens; evaluation uses 512 different tokens.

### Step 1: W4A16 Round-to-Nearest at Group Size 128 (Chapters 17, 20 and 21)

W4A16, in the notation of Chapter 17, stores INT4 weights and keeps 16-bit floating-point activations. Chapter 20 fixed the symmetric INT4 convention: each group of \\(g = 128\\) consecutive input columns in a row gets \\(S = \max|w|/7\\), and the codes are \\(\mathrm{clamp}(\mathrm{round}(w/S), -7, 7)\\). Round-to-nearest (RTN), the baseline of Chapters 13 and 21, applies that rule to every group independently. A 4096-wide row has 32 groups, so q_proj carries 131,072 FP16 scales. Its storage falls from 32 MiB in FP16 to 8 MiB of packed codes plus 256 KiB of scales, 4.125 bits per weight.

RTN reaches a weight SQNR of 17.2 dB, and the layer output on the evaluation tokens has an SQNR of 17.2 dB as well. The two agree because RTN distributes the same error over every input channel. Decomposing the output error by input channel shows where it comes from: with the diagonal of \\(X^\top X\\) as the weight on each channel's error (Chapter 21), the 16 salient channels, 0.39% of the inputs, produce 72% of the output error power. Each of their weights has the same step as its neighbors, and the large activations multiply that error.

### Step 2: AWQ (Chapter 21)

AWQ multiplies column \\(k\\) of \\(W\\) by \\(s_k = \bar x_k^{\,\alpha}\\), where \\(\bar x_k\\) is the mean activation magnitude of channel \\(k\\) on the calibration tokens, and divides input channel \\(k\\) by the same factor. In exact arithmetic the layer is unchanged; after rounding, a salient column gets an effective step \\(S/s_k\\). The division folds into the RMSNorm weight \\(\gamma_1\\), shared with k_proj and v_proj, so it costs nothing at run time and adds no storage. This walkthrough searches \\(\alpha\\) for q_proj alone; a full implementation searches one \\(\alpha\\) for the three projections that share the input (Chapter 21).

The grid search over \\(\alpha \in \{0, 0.05, \dots, 0.95\\}\\) measures the output MSE on the calibration tokens. Table B.4 shows selected points.

| \\(\alpha\\) | Calibration output MSE / RTN |
|---:|---:|
| 0.0 (RTN) | 1.000 |
| 0.1 | 0.638 |
| 0.2 | 0.466 |
| 0.3 | **0.393** |
| 0.4 | 0.410 |
| 0.5 | 0.507 |
| 0.6 | 0.706 |
| 0.7 | 1.030 |
| 0.8 | 1.487 |
| 0.9 | 2.046 |

*Table B.4 — Calibration-token output MSE across selected AWQ exponents.*

The search selects \\(\alpha = 0.30\\). The error falls steeply up to that point and then rises, and from \\(\alpha = 0.7\\) on the scaled layer is worse than RTN. The rise is the group-max side effect of Chapter 21: as \\(s_k\\) grows, the scaled salient weight becomes the absmax of its group and coarsens every other weight in it. At \\(\alpha = 0.30\\) it already happens for 19% of the (row, salient column) pairs: in those groups the scaled salient weight sets the group step.

On the held-out evaluation tokens, the selected scaling gives:

| Metric | RTN | AWQ, \\(\alpha = 0.30\\) |
|---|---|---|
| Output MSE | 0.1458 | 0.0567 |
| Output SQNR | 17.2 dB | 21.3 dB |
| Weight SQNR | 17.2 dB | 16.3 dB |
| Mean effective step, salient columns | 0.00944 | 0.00418 |
| Mean effective step, other columns | 0.00943 | 0.01026 |

*Table B.5 — RTN and AWQ results on held-out q_proj tokens.*

AWQ cuts the output error by 61%, a gain of 4.1 dB, while the weights themselves end up farther from their float values. The factors on the salient channels lie between 1.42 and 2.20, so their effective step shrinks by a factor of 2.26 and their share of the error power falls to 13% of its RTN value. The other columns pay with a step 9% coarser and 2% more error power. The trade is favorable because the error that matters is the output error, the reconstruction objective of Chapter 21. Listing B.3 runs the comparison.

```python
def quant_g128(W, g=128):
    """Symmetric INT4 round-to-nearest, one scale per 128 columns."""
    Wg = W.reshape(W.shape[0], -1, g)
    S = np.abs(Wg).max(axis=-1, keepdims=True) / 7.0
    return (np.clip(np.round(Wg / S), -7, 7) * S).reshape(W.shape)


def awq_vs_rtn(W, X_cal, X_eval):
    """Return the chosen alpha and the held-out output MSE of RTN and AWQ."""
    xbar = np.abs(X_cal).mean(axis=0)  # per-channel saliency
    out_mse = lambda Wq, X: np.mean((X @ Wq.T - X @ W.T) ** 2)
    best = (
        out_mse(quant_g128(W), X_cal),
        0.0,
        np.ones_like(xbar),
    )  # alpha = 0 is RTN
    for alpha in np.arange(1, 20) / 20:
        s = xbar**alpha
        s = s / np.sqrt(s.max() * s.min())  # normalisation only
        mse = out_mse(quant_g128(W * s) / s, X_cal)
        if mse < best[0]:
            best = (mse, alpha, s)
    _, alpha, s = best
    return (
        alpha,
        out_mse(quant_g128(W), X_eval),
        out_mse(quant_g128(W * s) / s, X_eval),
    )
```

*Listing B.3 — RTN and AWQ on one W4A16 projection with group size 128. Full code: `code/appB/awq_vs_rtn_qproj.py`.*

GPTQ's blocked sweep updates one group at a time using calibration-input
covariance (Chapter 21). To keep this comparison small and reproducible,
Listing B.4 applies group-128 GPTQ to the first 512 input columns of the
synthetic q_proj, using the same 512 calibration and held-out tokens. Table
B.6 reports the result against RTN on that same slice; it is not a
whole-projection comparison with Table B.5.

```python
W, X_cal, X_eval = make_slice()
reference = X_eval @ W.T
rtn = quant_g128(W)
gptq = gptq_g128(W, X_cal)
rtn_mse = mse(reference, X_eval @ rtn.T)
gptq_mse = mse(reference, X_eval @ gptq.T)
print(f"RTN {rtn_mse:.8f}; GPTQ {gptq_mse:.8f}")
assert np.isclose(rtn_mse, 0.00548279, atol=1e-8)
assert np.isclose(gptq_mse, 0.01275713, atol=1e-8)
```

*Listing B.4 — Blocked GPTQ and RTN on a 512-column q_proj slice. Full code: `code/appB/gptq_qproj_slice.py`.*

| Method (512 input columns) | Held-out output MSE | Weight SQNR |
|---|---:|---:|
| RTN, group 128 | 0.00548279 | 17.16 dB |
| GPTQ, group 128, block 128 | 0.01275713 | 12.06 dB |

*Table B.6 — GPTQ and RTN on the same synthetic q_proj slice.*

Table B.6 shows why a method should be judged on held-out outputs, not
inferred from its name: GPTQ's reconstruction depends on the calibration
covariance and damping. The whole-layer RTN/AWQ measurements and this slice
experiment answer different questions.

### Step 2b: Quantize Projection Activations (Chapters 18 and 19)

Weight-only quantization leaves the projection input in floating point. This
step isolates the effect of quantizing that activation, with floating-point
weights and the same synthetic channel-outlier pattern. The q_proj uses
512 calibration tokens and 64 held-out tokens at width 4096; the SwiGLU
down_proj uses 512 calibration tokens and 64 held-out tokens at width 11008.
For both inputs, plain INT8 uses one symmetric scale per token. SmoothQuant
uses the channel magnitudes in the calibration set to scale activations and
inverse-scale the corresponding weights at \\(\alpha=0.5\\); randomized
Hadamard rotates both operands before per-token INT8; and E4M3 uses a
per-token scale based on the activation maximum. Each transformed layer
computes the same float reference before activation rounding.

Listing B.5 runs these four treatments and compares projection-output SQNR.
The Hadamard transform spreads the salient-channel amplitudes across
coordinates; the FP8 grid preserves more relative resolution than INT8.
The results in Table B.7 are illustrative for these seeded synthetic inputs,
not accuracy or performance claims about a deployed model.

```python
q_cal, q_eval, q_w, q_rng = make_projection(2026, 4096)
d_cal, d_eval, d_w, d_rng = make_projection(2306, 11008, positive=True)
q_scores = measure(q_cal, q_eval, q_w, q_rng)
d_scores = measure(d_cal, d_eval, d_w, d_rng)
for method in q_scores:
    print(
        f"{method:12s} q_proj {q_scores[method]:5.1f} dB  "
        f"down_proj {d_scores[method]:5.1f} dB"
    )
assert set(q_scores) == {"INT8", "SmoothQuant", "Hadamard", "FP8 E4M3"}
expected_q = [21.8, 21.9, 42.3, 33.4]
expected_d = [17.9, 17.3, 26.9, 32.9]
assert [round(q_scores[k], 1) for k in q_scores] == expected_q
assert [round(d_scores[k], 1) for k in d_scores] == expected_d
```

*Listing B.5 — Per-token activation quantization in q_proj and SwiGLU down_proj. Full code: `code/appB/activation_quantization.py`.*

| Treatment | q_proj output SQNR | down_proj output SQNR |
|---|---:|---:|
| Plain per-token INT8 | 21.8 dB | 17.9 dB |
| SmoothQuant, \\(\alpha=0.5\\), INT8 | 21.9 dB | 17.3 dB |
| Randomized Hadamard, INT8 | 42.3 dB | 26.9 dB |
| Per-token E4M3 | 33.4 dB | 32.9 dB |

*Table B.7 — Activation-only output SQNR for the seeded synthetic projections.*

The two projections respond differently to channel scaling. SmoothQuant
barely changes q_proj SQNR and lowers down_proj SQNR in this sample, while
the randomized Hadamard transform improves both. Per-token E4M3 also
outperforms plain INT8 in these runs. These results depend on the input
distribution, calibration sample, and weights; they illustrate the
measurement procedure rather than establish a general ranking.

### Step 3: FP8 E4M3 KV Cache for One Head (Chapters 19 and 22)

The KV cache of the running example costs \\(2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\\) bytes per token in BF16 (Chapter 22). One KV head holds 512 bytes per token, keys and values together, so a 4096-token context occupies 2 MiB for this head. An FP8 E4M3 cache halves every figure: 256 bytes per token for the head, 64 KiB per token for the model, and 32 GiB in place of 64 GiB for a batch of 16 sequences of 32,768 tokens. The scales add two FP32 values per layer, 256 bytes for the whole model.

Chapter 22's FP8 recipe uses static per-tensor scales from calibration, \\(s_K = \mathrm{amax}_K / 448\\) and \\(s_V = \mathrm{amax}_V / 448\\), where 448 is the largest finite E4M3 value (Chapter 19). The cache stores \\(\mathrm{fp8}(k/s_K)\\), and the attention kernel reads back \\(s_K \cdot \mathrm{fp8}(k/s_K)\\). The synthetic keys follow Chapter 22: four of the 128 key channels carry large values with a stable sign (means of 9.0, -7.5, 6.0 and -11.0), and the other channels have unit-scale noise. Calibration runs 16 prompts of 512 tokens and records \\(\mathrm{amax}_K = 18.25\\) and \\(\mathrm{amax}_V = 4.25\\), so \\(s_K = 18.25/448 = 0.040737\\) and \\(s_V = 0.0094866\\).

Two key entries show how the geometric FP8 grid treats different magnitudes. An ordinary entry \\(k = 0.6\\) maps to \\(0.6/0.040737 = 14.73\\), which lies in the binade [8, 16) where E4M3 steps by 1, so it is stored as 15.0 and read back as 0.6110 before the BF16 rounding of the read-back, an error of 0.011. A large-channel entry \\(k = -11.0\\) maps to \\(-270.0\\), in the binade [256, 448] where the step is 32, so it is stored as \\(-256\\) and read back as \\(-10.429\\), an error of 0.571. Both errors are below the E4M3 bound of \\(2^{-4}\\) of the value; the large channel's absolute error is 52 times larger because its value is.

On a 4096-token evaluation context, the keys stay inside the calibrated range (their amax is 16.875) and one value entry out of 524,288 saturates. The keys and values each reach an SQNR of 31.4 dB, with a median relative error of 2.2% per entry. Four query heads with 64 decode-step queries each then attend over the context, once with the BF16 cache and once with the FP8 cache. Table B.8 reports the attention errors.

| Metric | Value |
|---|---|
| Attention logit standard deviation | 1.878 |
| Logit error, RMS / largest | 0.054 / 0.315 |
| Attention KL (mean / max) | \\(1.5 \times 10^{-3}\\) / \\(7.3 \times 10^{-3}\\) |
| Attention output SQNR, K and V in FP8 | 24.0 dB |
| Attention output SQNR, only K in FP8 | 24.7 dB |
| Attention output SQNR, only V in FP8 | 31.6 dB |

*Table B.8 — Attention error with an FP8 E4M3 key/value cache.*

A logit error of 0.054 changes a token's unnormalized attention weight by about 5.5%, by the softmax sensitivity of Chapter 22. The four large key channels produce 72% of that logit error power, because the queries probe them and their absolute errors are the largest. The key error dominates the attention output: the output SQNR with FP8 keys alone is within 0.8 dB of the full FP8 cache, while FP8 values alone keep the output at 31.6 dB, the SQNR of the values themselves. Attention in this head is spread across many tokens (\\(\sum_t p_t^2 = 8.9 \times 10^{-4}\\)), so the value error and the value signal average down together, and the output keeps the SQNR of V. Raising \\(s_K\\) by 25% to leave headroom changes the output SQNR by 0.1 dB, the insensitivity to the exact scale that Chapter 19 described for a geometric grid. A static scale fails only when production keys exceed the calibrated amax by a wide margin, the Tail Clipping and Calibration Drift cases that Chapter 22's position-bucketed evaluation exposes and Chapter 24's diagnosis table maps to remedies. Listing B.6 shows the cast and the scaled cache.

```python
def e4m3(x):
    """Saturating cast to FP8 E4M3FN, round half to even."""
    a = np.abs(x)
    e = np.maximum(
        np.floor(np.log2(np.maximum(a, 2.0**-9))), -6
    )  # binade; subnormals use -6
    step = 2.0 ** (e - 3)  # 3 mantissa bits
    return np.sign(x) * np.minimum(np.round(a / step) * step, 448.0)


k_scale = np.abs(K_cal).max() / 448.0  # static, from calibration prompts
v_scale = np.abs(V_cal).max() / 448.0
K_hat = bf16(
    k_scale * e4m3(K / k_scale)
)  # what the attention kernel reads back
V_hat = bf16(v_scale * e4m3(V / v_scale))
logits = Q @ K.T / np.sqrt(128)  # BF16 cache
logits_fp8 = Q @ K_hat.T / np.sqrt(128)  # FP8 cache
```

*Listing B.6 — Static-scale FP8 E4M3 KV cache for one head, and the attention logits it produces. Full code: `code/appB/fp8_kv_head.py`.*

> **Note:** The NumPy cast in Listing B.6 matches PyTorch's `torch.float8_e4m3fn` conversion on every one of 200,000 test values in range. The helper `bf16`, defined in the full code file, rounds the dequantized cache to BF16 as the attention kernel reads it back. Use a library cast where one exists; the explicit version shows the binade-dependent step that produces the error pattern in this section.

## Summary

The classifier walkthrough ran the INT8 pipeline in the order of Chapter 13. BN folding removed two operators and fixed the boundary set; MinMax calibration gave UINT8 domains for the input and hidden tensors and an INT8 domain with zero-point 110 for the logits; per-channel weight scales absorbed the spread of the folded BN factors; the input zero-point moved into the INT32 bias, which became 16,027 for the traced channel; and a Q31 multiplier with a 39-bit shift turned accumulator 10,899 into code 30. A noise budget that includes the weight-rounding terms predicted the logit error to within 13% on unclipped inputs, and the remaining gap exposed Tail Clipping at the logit boundary, which a longer calibration run removed.

The LLM-layer walkthrough applied Part IV to one layer. W4A16 at group size 128 shrinks q_proj from 32 MiB to 8.25 MiB. With a few salient input channels, RTN loses most of its output fidelity on those channels, and AWQ's activation-aware scaling at \\(\alpha = 0.30\\) cut the output error by 61% while moving the weights farther from their float values. An FP8 E4M3 KV cache with static per-tensor scales halved the cache and kept the attention output at 24 dB SQNR in this synthetic head, with the key error, concentrated in the large key channels, as the main contributor.

Both walkthroughs follow the same discipline: predict the error from the formats and scales, measure it per tensor against the float reference, and treat a gap between the two as a diagnosis to pursue. Appendix C collects the notation used throughout.
