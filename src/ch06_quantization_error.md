# Chapter 6: Quantization Error

This chapter examines the errors introduced by quantization. It quantifies rounding and clipping error, derives when the additive-noise model applies, and follows error power through dot products and network layers. Worked examples compare error metrics and identify the dominant sources of error.

## Error as a Function of the Input

The quantization error of a value is the difference between its reconstructed value and the original,

\\[
\\varepsilon = \\hat r - r,
\\]

where \\(\hat r = S(q - Z)\\) as defined in Chapter 4.

Quantization is deterministic: the same input always produces the same code and the same error. When plotted against the input, the error of a uniform quantizer forms a sawtooth pattern inside the quantization range and a straight line outside it, as Figure 6.1 shows.

Inside the quantization range, the error varies from approximately \\(-S/2\\) to \\(+S/2\\) within each quantization interval, then jumps back at the next rounding boundary. Beyond the range, every input maps to the nearest endpoint, so the error grows in proportion to the distance from that endpoint.

<img src="diagrams/ch06_fig_1.svg" alt="Quantization error sawtooth inside the quantization range and growing clipping error beyond it." style="width:100%; height:auto; display:block;" />

*Figure 6.1 — Quantization error as a function of the input. Inside the quantization range, rounding error forms a sawtooth bounded by half a step. Beyond the range, clipping error grows without bound.*

The error depends on where each value falls relative to the quantization grid. Consequently, neighbouring values can have very different errors, while distinct values can share the same quantization level, as discussed in Chapter 4.

Three sources account for quantization error:

* **Rounding error** affects values inside the quantization range. It arises because an input is replaced by the nearest quantization level.
* **Clipping error** affects values outside the quantization range. It arises because an input beyond an endpoint is mapped to that endpoint.
* **Grid–distribution mismatch** describes how the distribution of values across the quantization intervals affects total rounding error, even when no values are clipped. It is a tensor-level property; the half-step rounding bound still applies to each individual value.


## The Additive Noise Model

Quantization is deterministic: the same input always produces the same error. Yet, when we look at thousands of values in a tensor, their rounding errors can behave much like random noise.

Consider a quantization grid with a step size of \\(S=1\\). Each input is rounded to its nearest integer. The following examples show how the input values determine the rounding errors:

Example 1: Values spread across the quantization intervals

```text
Quantization grid:

       0           1           2           3
       |-----------|-----------|-----------|
         x     x       x   x       x     x

Input values:
       0.2   0.7   1.3 1.6   2.2   2.8

Reconstructed values:
       0     1     1   2     2     3

Rounding errors (reconstructed - original):
      -0.2  +0.3  -0.3 +0.4  -0.2  +0.2
```

The errors differ from one value to another. Some are negative, some are positive, and their positions within the quantization intervals determine their magnitudes. If values are spread across many intervals without systematically favouring particular positions, the errors can be approximately uniform between \\(-S/2\\) and \\(+S/2\\).

Example 2: Values concentrated at the same position

```text
Quantization grid:

       0           1           2           3
       |-----------|-----------|-----------|
         x           x           x
         x           x           x
         x           x           x

Input values:
       0.2, 1.2, 2.2, 0.2, 1.2, 2.2

Reconstructed values:
       0, 1, 2, 0, 1, 2

Rounding errors:
      -0.2, -0.2, -0.2, -0.2, -0.2, -0.2
```

Here, every input occupies the same relative position within its quantization interval. Every value therefore produces the same error. The errors are not random-looking, and they have a nonzero mean.

These examples illustrate an important distinction: **quantization error is always determined by the input, but its statistical behaviour depends on how the input values are distributed relative to the quantization grid.**

When values are spread across many quantization intervals without consistently favouring particular positions within those intervals, their rounding errors can be approximately uniformly distributed between \\(-S/2\\) and \\(+S/2\\). Positive and negative errors tend to balance each other, giving an average error close to zero. The errors also tend to have little correlation with the original input values.

This observation leads to the additive noise model. Instead of treating quantization as a rounding operation, we can model it as adding an error term to the original value:

\\[ \hat r = r + \varepsilon, \\]

where \\(\varepsilon\\) represents the quantization error.

Under this model, the quantization error has an expected value of zero:

\\[ \mathbb{E}[\varepsilon] = 0. \\]

Its variance is:

\\[ \operatorname{Var}(\varepsilon) = \frac{S^2}{12}. \\]

The corresponding standard deviation is:

\\[ \sigma_\varepsilon = \frac{S}{\sqrt{12}} \approx 0.289S. \\]

Assuming that every error between \\(-S/2\\) and \\(+S/2\\) is equally likely, the variance is the average squared error over this interval:

\\[ \operatorname{Var}(\varepsilon) = \frac{1}{S} \int_{-S/2}^{S/2} \varepsilon^2\,d\varepsilon = \frac{S^2}{12}. \\]

Because the interval is symmetric, the integral is \\(2(S/2)^3/3 = S^3/12\\). Dividing by the interval width \\(S\\) gives \\(S^2/12\\).

This result is useful because it lets us estimate the average squared rounding error directly from the quantization step size, without measuring every individual error.

The variance formula gives us a way to predict quantization error from the step size alone. But what does this prediction mean in practice? To see how the number of bits affects error, let us compare two quantization grids covering exactly the same numerical range: one using 8 bits and the other using 4 bits. This comparison will show how reducing the number of available codes increases the step size and, consequently, the expected quantization error.

## Comparing 8-bit and 4-bit Quantization

Consider an 8-bit quantization grid over \\([-1,1]\\). It provides 256 possible codes, giving a step size of:

\\[ S = \frac{2}{255} \approx 0.007843. \\]

The predicted error variance is:

\\[ \operatorname{Var}(\varepsilon) = \frac{S^2}{12} \approx 5.13 \times 10^{-6}. \\]

Taking the square root gives the error standard deviation:

\\[ \sigma_\varepsilon = \frac{S}{\sqrt{12}} \approx 0.00226. \\]

Now consider a 4-bit grid over the same range. It provides only 16 possible codes, so its step size is:

\\[ S = \frac{2}{15} \approx 0.13333. \\]

Its predicted error variance and standard deviation are:

\\[ \operatorname{Var}(\varepsilon) = \frac{S^2}{12} \approx 1.48 \times 10^{-3}, \\]

\\[ \sigma_\varepsilon = \frac{S}{\sqrt{12}} \approx 0.0385. \\]

The comparison is straightforward:

| Measurement | INT8 | INT4 |
|---|---:|---:|
| Number of codes | 256 | 16 |
| Step size | 0.007843 | 0.13333 |
| Error variance | \\(5.13 \times 10^{-6}\\) | \\(1.48 \times 10^{-3}\\) |
| Error standard deviation | 0.00226 | 0.0385 |

The INT4 grid has a step size 17 times larger than the INT8 grid. Its error standard deviation is also 17 times larger, while its error variance is 289 times larger.

This illustrates two important relationships:

\\[ \sigma_\varepsilon \propto S, \qquad \operatorname{Var}(\varepsilon) \propto S^2. \\]

In other words, doubling the quantization step doubles the expected error standard deviation and quadruples the error variance. This is why reducing the number of quantization bits can significantly increase quantization error.

## When the Additive Noise Model Is Less Accurate

The additive noise model is an approximation, not a guarantee. Widrow's quantization theorems establish mathematical conditions under which quantization error behaves like uniform noise that is uncorrelated with the input.

One condition for uniform error distribution is that the characteristic function of the input distribution vanish, or become negligible, at every nonzero integer multiple of \\(2\pi/S\\). These points are harmonics of the quantization step, not frequencies above a cutoff.

For the additive noise model to be a reasonable approximation, input values should be spread across many quantization intervals rather than repeatedly falling at similar positions within those intervals. This allows positive and negative rounding errors to balance each other, making the average error close to zero and the error distribution approximately uniform. When values repeatedly occupy similar positions, rounding errors can become biased or correlated with the input, making the model less accurate.

Several situations can violate these assumptions:

- Values concentrated in a few intervals: If a tensor contains values in only one or two quantization intervals, their errors depend strongly on their exact positions. The errors may not average to zero.
- Quantization-aware training: Training can cause weights to concentrate at particular positions within quantization intervals (Chapter 14).
- Clipping: Values outside the quantization range introduce additional error that the rounding-only model does not capture.
- Error propagation: Errors passed through successive network layers need not remain independent.

A particularly important example occurs at very low bit widths.

Consider a two-bit symmetric quantizer using the restricted code range \\(q\in\{-1,0,1\}\\) and a clipping range of \\([-1.5\sigma,1.5\sigma]\\), where \\(\sigma\\) is the standard deviation of a standard normal input. Since the largest code magnitude is \\(q_{\max}=1\\), its step size is:

\\[ S = 1.5\sigma. \\]

The additive noise model predicts a rounding error variance of:

\\[ \frac{S^2}{12} = \frac{(1.5\sigma)^2}{12} = 0.1875\sigma^2. \\]

For this low-bit quantizer, the measured total MSE for a standard normal input is approximately \\(0.213\sigma^2\\). This is about 14% higher than the rounding-only prediction because the total error also includes clipping and the effects of coarse quantization intervals.

At such low bit widths, the assumptions behind the additive noise model become less accurate.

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

## Measuring Error: MSE, SQNR and Cosine Similarity

Three metrics provide a compact way to measure the error across an entire tensor: mean squared error (MSE), signal-to-quantization-noise ratio (SQNR), and cosine similarity. We define them here and use them throughout the book, particularly for the per-layer error analysis in Chapter 16.

The **mean squared error (MSE)** measures the average squared difference between the original and reconstructed tensor elements:

\\[
\mathrm{MSE} = \frac{1}{n} \sum_{i=1}^{n} (\hat r_i - r_i)^2.
\\]

MSE has the units of the data squared. Under the uniform quantization noise model, its expected value is \\(S^2/12\\). However, its absolute value is difficult to interpret without knowing the scale of the original data.



The **signal-to-quantization-noise ratio (SQNR)** measures how much power the original signal has compared with the power of the error introduced during quantization. Here, the original signal refers to the input values before quantization, while the quantization error is the difference between the quantized values and the original input values. It expresses this ratio in decibels (dB):

\\[ \mathrm{SQNR} = 10 \log_{10} \frac{\sum_i r_i^2}{\sum_i (\hat r_i - r_i)^2} \ \text{dB}. \\]

where \\(r_i\\) is the original input value, \\(\hat r_i\\) is its reconstructed value, and \\(\hat r_i-r_i\\) is the quantization error.

For zero-mean data, the corresponding linear ratio can also be expressed using standard deviations:

\\[ \left(\frac{\sigma_r}{\sigma_\varepsilon}\right)^2, \\]

where \\(\sigma_r\\) is the standard deviation of the original input signal and \\(\sigma_\varepsilon\\) is the standard deviation of the quantization error. Therefore, SQNR in decibels can equivalently be written as

\\[ 20 \log_{10}(\sigma_r/\sigma_\varepsilon). \\]

A higher SQNR indicates that the original signal power is much greater than the quantization error power, meaning that quantization introduces relatively less noise.

An increase of 10 dB corresponds to a tenfold reduction in noise power and approximately a 3.16-fold reduction in noise amplitude, assuming the signal power remains constant.

Because SQNR is independent of the overall signal scale, it allows meaningful comparisons between tensors with very different magnitudes. This makes it a useful standard metric for per-layer error analysis.

Each additional quantization bit approximately halves the quantization step size and reduces the quantization noise power by a factor of four, assuming uniform quantization under ideal conditions. Consequently, each extra bit adds approximately

\\[ 20 \log_{10} 2 \approx 6.02 \text{ dB} \\]

to the SQNR.

The **cosine similarity** between the original and reconstructed tensors measures how well their directions are preserved. Both tensors are first flattened into vectors:

\\[
\cos(r, \hat r) = \frac{\sum_i r_i \hat r_i}{\lVert r \rVert \lVert \hat r \rVert}.
\\]

A value close to 1 indicates that the reconstructed tensor has nearly the same direction as the original. However, cosine similarity does not directly measure the magnitude of the reconstruction error.

To understand its relationship with SQNR, consider the case where

\\[
\hat r = r + \varepsilon
\\]

and the quantization error \\(\varepsilon\\) is orthogonal to the original signal \\(r\\). In this case,

\\[
r \cdot \hat r = \lVert r\rVert^2
\\]

and

\\[
\lVert\hat r\rVert^2 = \lVert r\rVert^2 + \lVert\varepsilon\rVert^2.
\\]

Define the signal-to-noise power ratio as

\\[
R=\lVert r\rVert^2/\lVert\varepsilon\rVert^2.
\\]

The cosine similarity then becomes

\\[
\cos(r,\hat r)=\frac{1}{\sqrt{1+1/R}}=\frac{1}{\sqrt{1+10^{-\mathrm{SQNR}_{\mathrm{dB}}/10}}}.
\\]

This relationship shows why cosine similarity becomes less useful for distinguishing high-quality reconstructions. For example:

- An SQNR of 20 dB corresponds to a cosine similarity of approximately 0.995.
- An SQNR of 30 dB corresponds to approximately 0.9995.
- An SQNR of 40 dB corresponds to approximately 0.99995.

As SQNR increases, cosine similarity approaches 1, compressing meaningful differences into the final decimal places. SQNR provides a more readable scale for comparing reconstruction quality.

A worked example illustrates how all three metrics describe the same quantization error. Consider a signal with a standard deviation of 0.2, quantized using the 8-bit and 4-bit grids over \\([-1, 1]\\), as in the previous section. The predicted quantization noise standard deviations are 0.00226 and 0.0385, respectively.

The corresponding SQNR values are

\\[
\mathrm{SQNR_{8}} = 20 \log_{10} \frac{0.2}{0.00226} \approx 38.9 \text{ dB}, \qquad
\mathrm{SQNR_{4}} = 20 \log_{10} \frac{0.2}{0.0385} \approx 14.3 \text{ dB}.
\\]

The difference is approximately

\\[
20 \log_{10} 17 \approx 24.6 \text{ dB}.
\\]

This represents a factor of \\(17^2 = 289\\) in noise power and a factor of 17 in noise amplitude. At 8 bits, the noise amplitude is approximately 1% of the signal's standard deviation. At 4 bits, it is approximately 19%.

There is no universal SQNR threshold that separates acceptable from unacceptable quantization. Different layers respond differently to quantization error because subsequent computations can amplify or suppress that error. Chapter 16 therefore uses SQNR primarily as a comparative diagnostic metric to identify layers with unusually high quantization error.

Listing 6.1 implements all three metrics and compares the measured quantization noise against the theoretical noise model using one million Gaussian samples. The measured MSE is \\(5.12 \times 10^{-6}\\) at 8 bits and \\(1.483 \times 10^{-3}\\) at 4 bits. Both measurements are within 0.2% of the theoretical predictions. The measured SQNR values are 38.9 dB and 14.3 dB, while the corresponding cosine similarities are 0.99994 and 0.982.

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

Listing 6.2 extends the analysis to convolution weights. It measures both per-tensor and per-output-channel SQNR for a PyTorch convolution weight tensor using INT8 and INT4 quantization. The layer is initialized specifically for this example; it does not contain pretrained weights.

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

*Listing 6.2 — Per-tensor and per-channel SQNR for a convolution weight tensor. Full code: `code/ch06/weight_sqnr.py`.*

For this initialized tensor, INT8 quantization produces an SQNR of 48.0 dB with per-tensor scaling and 48.5 dB with per-channel scaling. At INT4, the corresponding values are 22.7 dB and 23.2 dB.

The improvement from per-channel scaling is modest because the output channels in this example have similar value ranges. A trained layer may have more variation across channels and therefore show a larger difference between the two approaches.


## Clipping Error

**Clipping error occurs when an input value falls outside the representable range of a quantizer.** Unlike rounding error, which occurs when an in-range value is mapped to the nearest quantization level, clipping forces an out-of-range value to the nearest endpoint of the quantization grid. As a result, the reconstructed value cannot accurately represent the original input.

For example, suppose the largest representable value in a quantization grid is 5.10745. Any input greater than this value is mapped to 5.10745. The clipping error is the difference between the original input and its reconstructed value:

\\[
e_{\mathrm{clip}} = x-\hat{x}
\\]

where \\(x\\) is the original input value and \\(\\hat{x}\\) is its reconstructed value.

In the running example, an input of 6.0 is reconstructed as 5.10745, producing an error of

\\[
6.0-5.10745=0.89255.
\\]

The running INT8 grid spans 7.4 units across 255 intervals, so its step size is \\(S=7.4/255\approx0.0290196\\). Rounding error is bounded by half a step:

\\[
\lvert e_{\mathrm{round}}\rvert \le \frac{S}{2} = \frac{7.4}{2\cdot255} \approx 0.01451.
\\]

The clipping error above is approximately 62 times this maximum rounding-error bound. Similarly, an input of 6.5 produces an error of

\\[
6.5-5.10745=1.39255,
\\]

which is approximately 96 times the rounding error bound.

**Rounding error is bounded, whereas clipping error is unbounded.** Once an input exceeds the representable range, every additional increase in its magnitude produces an equal increase in clipping error. Consequently, even a small number of clipped values can contribute more total squared error than thousands of values affected by ordinary rounding.

### The Trade-off Between Clipping Error and Rounding Error

The quantization range determines how much error comes from clipping and how much comes from rounding. Choosing this range involves a trade-off:

- **Narrower range:** The quantization grid covers a smaller interval, so the spacing between quantization levels becomes smaller. This reduces rounding error for values within the range, but more input values fall outside the range and become clipped.
- **Wider range:** The quantization grid covers a larger interval, so the spacing between quantization levels becomes larger. This increases rounding error for in-range values, but fewer input values are clipped.

Therefore, the best quantization range is not necessarily the range that includes every input value. Instead, it is the range that minimizes the combined error from rounding and clipping.

### Quantifying Clipping Error for a Normal Distribution

To understand this trade-off mathematically, consider a standard normal random variable \\(x\\), with mean zero and standard deviation one:

\\[
x \\sim \\mathcal{N}(0,1).
\\]

Suppose we quantize this variable symmetrically over the range \\([ -\\alpha,\\alpha ]\\), where \\(\\alpha\\) determines the clipping threshold in standard deviation units.

For example:

- \\(\\alpha=2\\) means the quantization range extends from \\(-2\\sigma\\) to \\(+2\\sigma\\).
- \\(\\alpha=3\\) means the range extends from \\(-3\\sigma\\) to \\(+3\\sigma\\).
- \\(\\alpha=4\\) means the range extends from \\(-4\\sigma\\) to \\(+4\\sigma\\).

Any value with magnitude greater than \\(\\alpha\\) is clipped to the corresponding endpoint, either \\(-\\alpha\\) or \\(+\\alpha\\).

The clipping error for an individual value is therefore

\\[
e_{\\mathrm{clip}} =
\\begin{cases}
0, & |x|\\leq\\alpha,\\\\
|x|-\\alpha, & |x|>\\alpha.
\\end{cases}
\\]

Since quantization error is commonly evaluated using mean squared error (MSE), we calculate the expected squared clipping error over all values outside the quantization range:

\\[
\\mathbb{E}[(|x|-\\alpha)^2;\\ |x|>\\alpha]
=2[(1+\\alpha^2)Q(\\alpha)-\\alpha\\phi(\\alpha)].
\\]

Here:

- \\(Q(\\alpha)\\) is the upper-tail probability of the standard normal distribution, representing the probability that a value exceeds \\(\\alpha\\).
- \\(\\phi(\\alpha)\\) is the standard normal probability density function evaluated at \\(\\alpha\\).
- The factor of 2 accounts for clipping in both tails of the symmetric distribution.

The equation calculates the average squared error contributed by all values outside the quantization range.

**Example: Clipping at \\(\\alpha=2\\)**

For a standard normal distribution, the probability of exceeding \\(2\\sigma\\) on the positive side is

\\[
Q(2)=0.02275,
\\]

and the probability density at that point is

\\[
\\phi(2)=0.05399.
\\]

Substituting these values into the clipping MSE equation gives

\\[
\\begin{aligned}
\\mathrm{MSE}_{\\mathrm{clip}}
&=2[(1+2^2)(0.02275)-2(0.05399)]\\\\
&=2[5(0.02275)-2(0.05399)]\\\\
&\\approx 0.0115.
\\end{aligned}
\\]

Thus, clipping values outside the range \\([-2,2]\\) contributes approximately 0.0115 to the total mean squared error.

### Quantifying Rounding Error

Clipping is only one part of the total quantization error. Values that fall inside the representable range are still affected by rounding because they must be mapped to discrete quantization levels.

For a uniform quantizer, assuming the rounding error is approximately uniformly distributed between \\(-S/2\\) and \\(+S/2\\), the rounding MSE is

\\[
\\mathrm{MSE}_{\\mathrm{round}}
=\\frac{S^2}{12}P(|x|\\leq\\alpha),
\\]

where \\(S\\) is the quantization step size and \\(P(|x|\\leq\\alpha)\\) is the probability that an input value falls inside the quantization range.

The step size is

\\[
S=\\frac{\\alpha}{q_{\\max}},
\\]

where \\(q_{\\max}\\) is the largest positive integer quantization level.

The factor \\(S^2/12\\) represents the average squared rounding error for a uniform error distribution. Multiplying it by the in-range probability accounts for the fact that rounding error occurs only for values inside the quantization range.

The total quantization MSE is the sum of the rounding and clipping contributions:

\\[
\\mathrm{MSE}_{\\mathrm{total}}
=\\mathrm{MSE}_{\\mathrm{round}}
+\\mathrm{MSE}_{\\mathrm{clip}}.
\\]

Since the standard normal distribution has unit variance, its signal power is one. Therefore, the corresponding SQNR is

\\[
\\mathrm{SQNR}
=10\\log_{10}\\left(
\\frac{1}{\\mathrm{MSE}_{\\mathrm{total}}}
\\right).
\\]

### Comparing INT4 and INT8 Quantization

The following tables show how the clipping range affects rounding MSE, clipping MSE, and the resulting SQNR for INT4 and INT8 quantization of a standard normal distribution. Here, \\(\\alpha\\) is expressed in standard deviation units.

| \\(\\alpha/\\sigma\\) | Round MSE | Clip MSE | SQNR |
|---|---:|---:|---:|
| 1.5 | 3.3e−3 | 4.6e−2 | 13.1 dB |
| 2.0 | 6.5e−3 | 1.2e−2 | 17.4 dB |
| 2.5 | 1.05e−2 | 2.4e−3 | 18.9 dB |
| 3.0 | 1.53e−2 | 4.1e−4 | 18.0 dB |
| 4.0 | 2.72e−2 | 6.2e−6 | 15.7 dB |
| 6.0 | 6.12e−2 | 1e−10 | 12.1 dB |

*Table 6.1 — Rounding, clipping and SQNR for INT4 quantization of a standard normal distribution.*

| \\(\\alpha/\\sigma\\) | Round MSE | Clip MSE | SQNR |
|---|---:|---:|---:|
| 1.5 | 1.0e−5 | 4.6e−2 | 13.4 dB |
| 2.0 | 2.0e−5 | 1.2e−2 | 19.4 dB |
| 2.5 | 3.2e−5 | 2.4e−3 | 26.1 dB |
| 3.0 | 4.6e−5 | 4.1e−4 | 33.4 dB |
| 4.0 | 8.3e−5 | 6.2e−6 | 40.5 dB |
| 6.0 | 1.9e−4 | 1e−10 | 37.3 dB |

*Table 6.2 — Rounding, clipping and SQNR for INT8 quantization of a standard normal distribution.*

### Finding the Optimal Quantization Range

The tables demonstrate that the optimal clipping range depends on the available number of quantization bits.

**For INT4 quantization**, the highest SQNR is approximately 18.9 dB at \\(\\alpha=2.5\\sigma\\) (the optimum is approximately \\(2.47\\sigma\\)). This relatively narrow range is beneficial because INT4 provides only a small number of quantization levels. Keeping the range narrow reduces the spacing between levels and therefore reduces rounding error. Although more values are clipped, the reduction in rounding error compensates for the additional clipping error.

**For INT8 quantization**, the highest SQNR is approximately 40.5 dB at \\(\\alpha=4\\sigma\\) (the optimum is approximately \\(3.9\\sigma\\)). INT8 provides many more quantization levels, allowing a wider range without introducing excessive rounding error. Consequently, it is preferable to include more of the distribution and avoid clipping most of its values.

These results illustrate an important principle: **lower-bit quantization generally benefits from a narrower range, while higher-bit quantization can use a wider range to preserve more of the input distribution.**

### Why Using the Maximum Observed Value Is Not Always Optimal

A simple approach to selecting the quantization range is to use the largest absolute value observed in the calibration dataset. This ensures that no observed value is clipped.

However, this approach does not necessarily minimize quantization error. A single unusually large value can force the quantizer to use a wider range, increasing the spacing between quantization levels and introducing additional rounding error for the majority of smaller values.

For example, the largest absolute value among one million samples from a standard normal distribution is typically around \\(4.9\\sigma\\), although the exact value varies between samples.

Setting the quantization range to this observed maximum produces approximately:

- **39.1 dB SQNR for INT8**, around 1.5 dB below its optimal value.
- **13.9 dB SQNR for INT4**, around 5 dB below its optimal value.

This demonstrates why simply including every observed value is not always the best strategy. A slightly narrower range may produce better overall accuracy by accepting a small amount of clipping in exchange for substantially lower rounding error.

Chapter 12 examines calibration methods that systematically search for a quantization range that minimizes the total quantization error.

### Practical Considerations: Real-World Distributions

The preceding analysis assumes that the input values follow a standard normal distribution. However, real neural network activations and weights do not always follow a normal distribution.

Some distributions have heavier tails, meaning that unusually large positive or negative values occur more frequently than they would under a normal distribution. In such cases, clipping these values can introduce more error, potentially shifting the optimal quantization range outward.

The best clipping threshold also depends on how important these extreme values are to the model's output. Even if outliers are rare, they may have a significant influence on the model's predictions.

Therefore, choosing a quantization range requires balancing the reduction in rounding error against the potential loss of information caused by clipping. Chapter 17 examines this issue further in the context of outliers in transformer models.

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

<img src="diagrams/ch06_fig_2.svg" alt="Quantization and conversion errors propagating and accumulating across three network layers." style="width:100%; height:auto; display:block;" />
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
