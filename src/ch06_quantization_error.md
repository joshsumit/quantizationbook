# Chapter 6: Quantization Error

This chapter quantifies rounding and clipping error, derives when the
additive-noise model applies, and follows error power through dot products
and layers. Worked examples compare error metrics and isolate dominant
sources.

## Error as a Function of the Input

The **quantization error** of a value is the difference between its reconstruction and the original,

\\[
\varepsilon = \hat r - r,
\\]

with \\(\hat r = S(q - Z)\\) as in Chapter 4. Quantization is deterministic: the same input always produces the same code and the same error. Plotted against the input, the error of a uniform quantizer is a sawtooth inside the range and a straight line outside it, as Figure 6.1 shows. Inside the range the error rises from \\(-S/2\\) to \\(+S/2\\) across each cell of the grid and jumps back at every rounding boundary. Beyond the range, where every input maps to the end code, the error grows in proportion to the distance from the grid's edge.

```text
 error eps = r_hat - r
     ^
+S/2 |   /|  /|  /|  /|  /|  /|  /|
     |  / | / | / | / | / | / | / |
   0 +-/--|/--|/--|/--|/--|/--|/--|-------------------------> r
     |/   |   |   |   |   |   |   |\
-S/2 |                             | \
     |                             |  \   clipping: error grows
     |<-------- rounding --------->|   \  with distance beyond r_max
     |      |eps| <= S/2           |    \
                                 r_max
```

*Figure 6.1 — Quantization error as a function of the input. Inside the range, rounding error forms a sawtooth bounded by half a step. Beyond the range, clipping error grows without bound.*

The error depends on where each value lies relative to the grid, so
neighbouring values can have very different errors and distinct values can
share a code (the many-to-one collapse of Chapter 4). Three sources account
for it. **Rounding error** affects values inside the range. **Clipping error**
affects values outside it. **Grid–distribution mismatch** describes how the
density of values across the grid affects total rounding error, even when no
values are clipped. It is a tensor-level property; the half-step rounding
bound still applies to each value.

## Rounding Error

A value inside the range lies between two neighbouring grid points and rounds to the nearer one, so its error is at most half a step:

\\[
\lvert \varepsilon \rvert \le \frac{S}{2}.
\\]

The bound holds for every value within half a step of the reconstructed range, which Chapter 4 showed can differ slightly from the requested one. For the running example, \\(S = 7.4/255 \approx 0.0290196\\) and the bound is 0.01451. The value 1.0 lies 34.459 steps above zero, rounds to 34 steps, takes code \\(34 + 79 = 113\\), and reconstructs as \\(34 S \approx 0.98667\\), an error of \\(-0.01333\\), close to the bound. The value 1.51 lies 0.03 steps from a grid point and has an error of only 0.00098.

A second grid shows the calculation on a range centered on zero. For UINT8
over \\([-1, 1]\\), \\(S = 2/255 \approx 0.0078431\\) and
\\(Z = \\mathrm{round}(127.5) = 128\\). The value 0.5023 lies
\\(0.5023/S \approx 64.04\\) steps above zero, takes code \\(64 + 128 = 192\\),
and reconstructs as \\(64 S \approx 0.50196\\), an error of \\(-0.00034\\)
against a bound of 0.0039. The half-step bound is the only guarantee
rounding offers. Adding bits, narrowing the range or narrowing the granules
of Chapter 5 shrinks the step.

## The Additive Noise Model

The sawtooth is deterministic, but across a tensor it behaves much like random noise. When values are spread over many grid steps and have no special alignment with the grid, the position of each value within its cell is effectively arbitrary, and the rounding errors are close to uniformly distributed over \\([-S/2, S/2]\\) and nearly uncorrelated with the values themselves. The **additive noise model** treats quantization as the addition of such noise, \\(\hat r = r + \varepsilon\\), with

\\[
\mathbb{E}[\varepsilon] = 0, \qquad \operatorname{Var}(\varepsilon) = \frac{S^2}{12}, \qquad \sigma_\varepsilon = \frac{S}{\sqrt{12}} \approx 0.289 S.
\\]

The variance follows by integrating the squared error over one cell:
\\(\\int_{-S/2}^{S/2} \\varepsilon^2\,d\\varepsilon/S = S^2/12\\). The model
turns the step into a prediction of error power. For an 8-bit grid over
\\([-1, 1]\\), \\(S = 2/255\\), the variance is \\(5.13 \times 10^{-6}\\) and
\\(\\sigma_\varepsilon \approx 0.00226\\). For a 4-bit grid over the same
interval, \\(S = 2/15\\), the variance is \\(1.48 \times 10^{-3}\\) and
\\(\\sigma_\varepsilon \approx 0.0385\\). The 4-bit noise standard deviation
is 17 times larger, the ratio of the step sizes from Chapter 3.

The model is an approximation. Widrow's quantizing theorems give conditions
for noise to behave as uniform error uncorrelated with the input. One
uniformity condition is that the source characteristic function vanish (or
be negligible) at every nonzero integer multiple of \\(2\pi/S\\); these are
harmonics, not frequencies beyond a cutoff. A tensor confined to one or two
steps has errors determined by its exact values. Quantization-aware training
(Chapter 14) can concentrate weights at particular positions within cells.
Clipped values add a separate error, and errors propagated between layers
need not be independent. At two bits with a symmetric \\(1.5\\sigma\\) range,
\\(S=1.5\\sigma\\) and \\(S^2/12=0.1875\\sigma^2\\); for a standard normal the
measured total MSE is about \\(0.213\\sigma^2\\), 14% above the rounding-only
prediction because of clipping and coarse-cell effects.

## Measuring Error: MSE, SQNR and Cosine Similarity

Three metrics summarize the error of a whole tensor. They are defined once here and used throughout the book, especially for the per-layer diagnosis of Chapter 16.

The **mean squared error** (MSE) is the average squared error over the elements of a tensor:

\\[
\mathrm{MSE} = \frac{1}{n} \sum_{i=1}^{n} (\hat r_i - r_i)^2.
\\]

It has the units of the data squared and is the quantity that the noise model predicts as \\(S^2/12\\). Its absolute value is hard to interpret without the scale of the data.

The **signal-to-quantization-noise ratio** (SQNR) normalizes the error power by the signal power and expresses the ratio in decibels:

\\[
\mathrm{SQNR} = 10 \log_{10} \frac{\sum_i r_i^2}{\sum_i (\hat r_i - r_i)^2} \ \text{dB}.
\\]

For zero-mean data the underlying linear ratio equals
\\((\sigma_r / \sigma_\varepsilon)^2\\), so SQNR in decibels is also
\\(20 \log_{10}(\sigma_r/\sigma_\varepsilon)\\). Every 10 dB is a factor of
10 in noise power and a factor of \\(\sqrt{10} \approx 3.16\\) in noise
amplitude. Because SQNR is scale-free, it compares tensors with very
different magnitudes, which makes it the standard per-layer metric. Each
extra bit roughly halves the step and quarters the noise power, adding
\\(20 \log_{10} 2 \approx 6.02\\) dB.

The **cosine similarity** between the original and reconstructed tensors, flattened to vectors, measures how well the direction of the tensor survives:

\\[
\cos(r, \hat r) = \frac{\sum_i r_i \hat r_i}{\lVert r \rVert \lVert \hat r \rVert}.
\\]

If \\(\hat r = r + \varepsilon\\) and \\(\varepsilon\\) is orthogonal to
\\(r\\), then \\(r \cdot \hat r = \lVert r\rVert^2\\) and
\\(\lVert\hat r\rVert^2 = \lVert r\rVert^2 + \lVert\varepsilon\rVert^2\\).
If \\(R=\\lVert r\\rVert^2/\\lVert\\varepsilon\\rVert^2\\), then

\\[
\\cos(r,\\hat r)=\\frac{1}{\\sqrt{1+1/R}}
=\\frac{1}{\\sqrt{1+10^{-\\mathrm{SQNR}_{\\mathrm{dB}}/10}}}.
\\]

An SQNR of 20 dB gives a cosine of 0.995, 30 dB gives 0.9995 and 40 dB
gives 0.99995. Cosine similarity compresses useful differences into the
last decimal places; SQNR spreads them over a readable scale.

A worked comparison applies all three. Take a signal with standard deviation 0.2, quantized on the 8-bit and 4-bit grids over \\([-1, 1]\\) from the previous section. With the predicted noise standard deviations 0.00226 and 0.0385,

\\[
\mathrm{SQNR_{8}} = 20 \log_{10} \frac{0.2}{0.00226} \approx 38.9 \text{ dB}, \qquad
\mathrm{SQNR_{4}} = 20 \log_{10} \frac{0.2}{0.0385} \approx 14.3 \text{ dB}.
\\]

The gap is \\(20 \log_{10} 17 \approx 24.6\\) dB, a factor of \\(17^2 = 289\\) in noise power and 17 in noise amplitude. At 8 bits the noise amplitude is about 1% of the signal's; at 4 bits it is about 19%. No single SQNR value separates acceptable from unacceptable for every model, because layers differ in how much downstream computation amplifies their errors; Chapter 16 uses SQNR comparatively, to find the layers whose error stands out.

Listing 6.1 implements the three metrics and checks the noise model against a measurement on a million Gaussian samples. The measured MSE is \\(5.12 \times 10^{-6}\\) at 8 bits and \\(1.483 \times 10^{-3}\\) at 4 bits, within 0.2% of the predictions, and the measured SQNRs are 38.9 dB and 14.3 dB, with cosine similarities of 0.99994 and 0.982.

```python
import numpy as np

def mse(r, r_hat):
    return np.mean((r_hat - r) ** 2)

def sqnr_db(r, r_hat):
    return 10 * np.log10(np.sum(r ** 2) / np.sum((r_hat - r) ** 2))

def cosine(r, r_hat):
    dot = np.dot(r.ravel(), r_hat.ravel())
    return dot / (np.linalg.norm(r) * np.linalg.norm(r_hat))

rng = np.random.default_rng(0)
r = rng.normal(0.0, 0.2, 1_000_000)             # signal, sigma = 0.2
for bits in (8, 4):
    L = 2 ** bits
    S = 2.0 / (L - 1)                           # grid over [-1, 1]
    Z = L // 2                                  # zero-point: zero on the grid
    q = np.clip(np.rint(r / S) + Z, 0, L - 1)
    r_hat = S * (q - Z)
    print(bits, f"mse={mse(r, r_hat):.3e}  model={S**2 / 12:.3e}  "
          f"sqnr={sqnr_db(r, r_hat):.1f} dB  cos={cosine(r, r_hat):.6f}")
```

*Listing 6.1 — MSE, SQNR and cosine similarity, with a measurement that confirms the \\(S^2/12\\) noise model. Full code: `code/ch06/error_metrics.py`.*

Listing 6.2 measures per-tensor and per-output-channel SQNR on a fixed-seed
PyTorch convolution weight tensor at INT8 and INT4. The layer is initialized
for this example and is not pretrained.

```python
import numpy as np
import torch

torch.manual_seed(0)
layer = torch.nn.Conv2d(3, 16, 3, bias=False)
W = layer.weight.detach().cpu().numpy()
for bits, qmax in ((8, 127), (4, 7)):
    scores = []
    for axis in (None, (1, 2, 3)):
        scale = np.max(np.abs(W), axis=axis, keepdims=axis is not None)
        scale = np.maximum(scale, 1e-12) / qmax
        q = np.clip(np.rint(W / scale), -qmax, qmax) * scale
        scores.append(10 * np.log10(np.sum(W**2) / np.sum((W - q)**2)))
    print(bits, f"per-tensor {scores[0]:.2f} dB, "
          f"per-channel {scores[1]:.2f} dB")
```

*Listing 6.2 — Per-tensor and per-channel SQNR for a convolution weight
tensor. Full code: `code/ch06/weight_sqnr.py`.*

This initialized tensor measures 48.0 dB per-tensor and 48.5 dB
per-channel at INT8; at INT4 it measures 22.7 and 23.2 dB. The modest gain
reflects this layer's similar channel ranges; a trained layer can differ.

## Clipping Error

A value beyond the range maps to the end code, and its error is the distance from the value to the reconstructed endpoint. The error has no bound: it grows one-for-one with the distance. In the running example, the reconstructed top of the grid is 5.10745. An input of 6.0 is reconstructed as 5.10745, an error of 0.89255, about 62 times the rounding bound of 0.01451; an input of 6.5 has an error of 1.39255, 96 times the bound. One clipped value can contribute more squared error than thousands of rounded ones.

Clipping and rounding trade against each other through the range. A narrower
range clips more values and shrinks the step for the others; a wider range
clips fewer and coarsens the step. For a standard normal variable \\(x\\)
quantized symmetrically over \\([-\alpha,\alpha]\\), let \\(Q(\alpha)\\) be
the upper-tail probability and \\(\phi(\alpha)\\) the normal density. The
clipping MSE is

\\[
\\mathbb{E}[(|x|-\alpha)^2;\ |x|>\alpha]
=2[(1+\alpha^2)Q(\alpha)-\alpha\phi(\alpha)].
\\]

At \\(\alpha=2\\), \\(Q=0.02275\\) and \\(\phi=0.05399\\), giving
\\(2[5(0.02275)-2(0.05399)]=0.0115\\). The rounding term is
\\(S^2/12\\) times the in-range probability, with \\(S=\alpha/q_{\max}\\).
Tables 6.1 and 6.2 compare both terms and the resulting SQNR for INT4 and
INT8, with \\(\alpha\\) measured in standard deviations.

| \\(\alpha/\sigma\\) | Round MSE | Clip MSE | SQNR |
|---|---:|---:|---:|
| 1.5 | 3.3e−3 | 4.6e−2 | 13.1 dB |
| 2.0 | 6.5e−3 | 1.2e−2 | 17.4 dB |
| 2.5 | 1.05e−2 | 2.4e−3 | 18.9 dB |
| 3.0 | 1.53e−2 | 4.1e−4 | 18.0 dB |
| 4.0 | 2.72e−2 | 6.2e−6 | 15.7 dB |
| 6.0 | 6.12e−2 | 1e−10 | 12.1 dB |
*Table 6.1 — Rounding, clipping and SQNR for INT4 quantization of a standard normal.*

| \\(\alpha/\sigma\\) | Round MSE | Clip MSE | SQNR |
|---|---:|---:|---:|
| 1.5 | 1.0e−5 | 4.6e−2 | 13.4 dB |
| 2.0 | 2.0e−5 | 1.2e−2 | 19.4 dB |
| 2.5 | 3.2e−5 | 2.4e−3 | 26.1 dB |
| 3.0 | 4.6e−5 | 4.1e−4 | 33.4 dB |
| 4.0 | 8.3e−5 | 6.2e−6 | 40.5 dB |
| 6.0 | 1.9e−4 | 1e−10 | 37.3 dB |
*Table 6.2 — Rounding, clipping and SQNR for INT8 quantization of a standard normal.*

Table 6.1 places the INT4 optimum near \\(2.5\sigma\\) (2.47\\(\sigma\\),
18.9 dB); clipping a visible fraction pays off because each step is coarse.
Table 6.2 places the INT8 optimum near \\(3.9\sigma\\) (40.5 dB), where little
is clipped. Setting the range to the largest observed value is the simplest
choice. The largest magnitude among a million standard normal samples is
about \\(4.9\sigma\\), varying by a few tenths; a range set there gives 39.1 dB
at 8 bits, about 1.5 dB below the optimum, and 13.9 dB at 4 bits, 5 dB below
it. Chapter 12 covers calibration methods that search for the
error-minimizing range.

Some real distributions have heavier tails than the normal distribution,
which pushes the clipping optimum outward. Whether clipping or a wider grid
is safer depends on how much the model relies on tail values; Chapter 17
examines transformer outliers.

## Grid–Distribution Mismatch

A uniform grid spends levels evenly, while tensor values often concentrate
near zero. For an illustrative million-value tensor, take 95% of values
evenly spaced in \\([-0.1,0.1]\\), with the other 5% split between \\(-1\\) and
1. On the symmetric INT8 grid over \\([-1,1]\\), the step is
\\(1/127 \approx 0.00787\\), so the dense interval spans about 25 steps. The
central values alone have 28.0 dB SQNR; the full tensor has 40.3 dB.

Fitting the grid to \\([-0.1,0.1]\\) raises the central values' SQNR to
48.1 dB, but clips the tails and reduces full-tensor SQNR to 1.2 dB. The
dense values gain about 20 dB while the rare tails dominate total error.
Chapter 3's range–resolution trade-off asks
how endpoints determine the step, often with one extreme setting the range.
Grid–distribution mismatch asks how the probability mass falls across the
levels, even when no values are clipped. Calibration searches the trade-off
(Chapter 12), finer granularity gives regions their own range (Chapter 5),
and non-uniform grids place more levels near dense regions (Chapter 3 and
NF4 in Chapter 20).

Listing 6.3 reproduces these measurements with a deterministic illustrative
tensor.

```python
center = np.linspace(-0.1, 0.1, 950_000, endpoint=False)
tails = np.repeat([-1.0, 1.0], 25_000)
x = np.concatenate((center, tails))

def symmetric_qdq(values, alpha):
    S = alpha / 127
    q = np.clip(np.rint(values / S), -127, 127)
    return S * q

wide, narrow = symmetric_qdq(x, 1), symmetric_qdq(x, 0.1)
print(f"full SQNR: {sqnr_db(x, wide):.1f} dB")
print(f"wide-grid center SQNR: {sqnr_db(center, wide[:950_000]):.1f} dB")
print(f"central SQNR: {sqnr_db(center, symmetric_qdq(center, 0.1)):.1f} dB")
print(f"clipped full SQNR: {sqnr_db(x, narrow):.1f} dB")
```

*Listing 6.3 — Measure grid–distribution mismatch and the cost of clipping
tails. Full code: `code/ch06/error_metrics.py`.*

## Error in Dot Products

A dot product's SQNR does not improve with its reduction length under the
independent-error model. Let \\(y=\sum_{k=1}^{K}w_kx_k\\). Assume the
\\((w_k,x_k)\\) pairs are independent across \\(k\\), weights have zero mean
and variance \\(\\sigma_w^2\\), the activation second moment is
\\(\\mathbb{E}[x^2]\\), and weights are independent of activations.
Assume also that weight errors \\(\\varepsilon_{w,k}\\) have zero mean,
variance \\(S_w^2/12\\), are mutually uncorrelated and uncorrelated with
weights, and are independent of activations. Then
\\(\delta y_w=\sum_k\varepsilon_{w,k}x_k\\), and

\\[
\\mathbb{E}[\delta y_w^2]
=K\\frac{S_w^2}{12}\\mathbb{E}[x^2], \qquad
\\mathbb{E}[y^2]
=K\\sigma_w^2\\mathbb{E}[x^2].
\\]

Both powers are proportional to \\(K\\), so the linear weight SQNR
\\(R_w=12\\sigma_w^2/S_w^2\\) is independent of \\(K\\). The independence
claim is about expected signal and error powers (or an aggregate over many
outputs), not every individual dot product. Errors across coordinates must
be uncorrelated and independent of the operands; correlated rounding or
structured inputs can break the result.

For quantized activations as well, write
\\(\\hat w=w+\\varepsilon_w\\) and \\(\\hat x=x+\\varepsilon_x\\). If both
errors are zero-mean, mutually independent, independent of the operands and
independent across coordinates, the weight, activation and product-error
powers add, giving

\\[
\\frac{1}{R_{out}}
=\\frac{1}{R_w}
+\\frac{1}{R_x}
+\\frac{1}{R_wR_x}.
\\]

Here \\(R_{out}\\), \\(R_w\\) and \\(R_x\\) are linear signal-to-error power
ratios, not decibels. At high ratios the product term is small, so their
reciprocals approximately add. An independent output requantization error
adds \\(1/R_q\\), where \\(R_q\\) is its signal-to-error ratio. Two 38.9 dB
errors predict 35.9 dB; including a third
equal-power requantization error predicts 34.1 dB. Chapter 9 applies this
composition across successive quantization boundaries.

Table 6.3 measures weight rounding alone on the INT8 grid over \\([-1,1]\\),
with \\(\\sigma_w=0.2\\) and \\(\\mathbb{E}[x^2]=1\\).

| Dot-product length \\(K\\) | Error standard deviation | Signal standard deviation | Output SQNR |
|---|---|---|---|
| 1 | 0.0023 | 0.2 | 38.9 dB |
| 64 | 0.018 | 1.6 | 38.9 dB |
| 512 | 0.051 | 4.5 | 38.9 dB |
| 4,096 | 0.145 | 12.8 | 38.9 dB |
*Table 6.3 — Expected signal and error scales versus dot-product length.*

Table 6.3 shows that absolute error grows as \\(\\sqrt{K}\\), from 0.0023 to
0.145, while signal power grows at the same rate as error power. A simulation
with Gaussian weights and activations gives 38.9 to 39.2 dB across lengths;
finite samples vary around the K-independent prediction. Width affects
individual outputs through correlation and cancellation.

The first is **correlated error**. If the errors share a sign, their sum grows in proportion to \\(K\\). A biased rounding mode produces exactly this. Replace round-to-nearest with floor, which errs by \\(-S/2\\) on average, and
feed nonnegative ReLU activations with mean \\(\\sqrt{2/\pi}\\approx0.80\\).
The output acquires a negative bias of magnitude \\(K(S/2)(0.80)\\): 0.20
at \\(K=64\\), 1.6 at \\(K=512\\), and 12.8 at \\(K=4096\\), as large as the
signal itself. The simulated SQNR falls from about 39 dB to 33.1, 18.1, 9.4
and 0.2 dB at \\(K=1,64,512,4096\\), respectively. A zero-point off by one
code creates the same kind of systematic error.

The second is **cancellation**. If positive and negative products nearly
cancel, an individual output can be much smaller than its typical value while
its error stays near the ensemble scale. At \\(K=512\\), the error standard
deviation is 0.051; an output of 0.1 against a typical signal scale of 4.5
has about 5.8 dB SQNR. The expected SQNR across outputs remains near 38.9 dB,
but that single near-zero output is poorly preserved.

## Error Across Layers

A quantized network adds error at every quantization point, and each layer
passes on the error it receives. Layer \\(\ell+1\\) transforms the error from
layer \\(\ell\\) along with the signal, then adds its own rounding error when
its output is quantized. Figure 6.2 shows this propagation.

```text
 layer 1:  x --[quantize: +e1]--> int matmul --[convert to 8 bits: +d1]--> y1
                                                                               |
 layer 2:  y1 = signal + e1' + d1  --[quantize]--> matmul --[convert: +d2]--> y2
                                                                               |
 layer 3:  y2 = signal + e1'' + d1' + d2 + ...                                 v
           each layer transforms the errors it receives and adds its own
```

*Figure 6.2 — Error propagation across layers. Primes mark errors transformed by later layers. Each quantization point adds new error; earlier errors are carried forward, amplified or attenuated by the layers in between.*

An early error passes through more downstream operators, but that alone does
not make the first layer most sensitive. Each layer transforms error according
to its input distribution and local gain; normalization can rescale it.
First layers see the external input distribution, while last-layer errors
have no downstream layers to transform them. A small channel count or coarse
per-tensor grid can also leave little resolution. Errors at successive
quantization points add in power when the transformed errors are uncorrelated,
so end-to-end SQNR declines as boundaries accumulate.
Chapter 9 quantifies that compounding; Chapters 13 and 15 examine layer
sensitivity and mixed precision.

Tensor SQNR does not determine task loss. At a stationary point of the loss,
a small weight perturbation has the second-order approximation
\\(\\Delta L\\approx\\tfrac12\\Delta w^\\top H\\Delta w\\), where \\(H\\) is
the Hessian of loss with respect to the weights. Equal-MSE perturbations can
therefore have different effects on loss. AdaRound optimizes layer
reconstruction error (Chapter 13), HAWQ uses Hessian sensitivity (Chapter
15), and GPTQ uses second-order loss information (Chapter 21).

## Arithmetic Error Sources

Integer kernels add error when they encode biases, accumulate products and
convert results back to a tensor's scale. Table 6.4 maps these mechanisms to
their full treatments.

| Source | Effect | Chapter |
|---|---|---|
| Bias quantization | INT32 rounding at the accumulator scale | 7 |
| Accumulator overflow | Wraparound or saturation | 7 |
| Requantization rounding | Output-grid error bounded by \\(S_y/2\\) | 9 |
| Fixed-point multiplier | Approximation of the real rescale factor | 9 |
| Rounding-mode mismatch | Different code at a tie | 9 |
| Scale mismatch at merges | Extra rounding or lost branch resolution | 9 |
*Table 6.4 — Representation and integer-arithmetic error mechanisms.*

Overflow can silently produce a value with the wrong sign; Chapter 7 sizes
accumulators to prevent it. A graph calibrated before fusion can also differ
from the graph deployed; Chapter 10 analyzes that mismatch.

## Summary

Quantization error \\(\\varepsilon=\\hat r-r\\) is bounded by \\(S/2\\) for
in-range values and grows beyond the clipped range. Rounding, clipping and
grid–distribution mismatch have distinct causes. Under the quantizing-noise
conditions, in-range error has variance \\(S^2/12\\); clipping, coarse grids
and grid-aligned values require separate analysis.

MSE measures error power, SQNR expresses it relative to the signal in decibels, and cosine similarity measures direction with little resolution near 1. On grids over \\([-1, 1]\\) and a signal of standard deviation 0.2, INT8 achieves 38.9 dB and INT4 14.3 dB, a gap of 24.6 dB or 289 times the noise power. Clipping trades against rounding: for Gaussian data the error-minimizing range is near \\(2.5\sigma\\) at 4 bits and \\(3.9\sigma\\) at 8 bits, and setting the range to the observed maximum costs about 5 dB at 4 bits and about 1.5 dB at 8.

For independent rounding errors and operands, dot-product signal and error
powers both grow as \\(K\\), so predicted SQNR is independent of reduction
length. Correlated errors grow coherently, and cancellation exposes
individual outputs near zero. Across layers, errors transform and accumulate
at quantization points; Table 6.4 previews the additional arithmetic
mechanisms. Chapter 7 begins Part II with integer multiply-accumulate and its
accumulator.

## Further Reading

- Bennett, W. R. (1948). *Spectra of Quantized Signals*. Bell System Technical Journal, 27(3).
- Widrow, B., and Kollár, I. (2008). *Quantization Noise: Roundoff Error in Digital Computation, Signal Processing, Control, and Communications*. Cambridge University Press.
- Banner, R., Nahshan, Y., Soudry, D. (2019). *Post Training 4-bit Quantization of Convolutional Networks for Rapid-Deployment*. NeurIPS.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
