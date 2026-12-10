# Chapter 6: Quantization Error

Chapters 3 to 5 built the representation of a quantized tensor: a uniform grid, an affine mapping with a scale and a zero-point, and a granularity that decides how many scales the tensor carries. Along the way, errors appeared in every example: a value rounded to the nearest grid point, a value beyond the range saturated at its edge, a row of small weights squeezed onto a handful of codes. This chapter treats those errors as the subject.

The chapter defines quantization error and separates its three sources: rounding, clipping and the mismatch between a uniform grid and a non-uniform distribution of values. It develops the additive-noise model that predicts rounding error from the step size alone, defines the three metrics used throughout the book (mean squared error, signal-to-quantization-noise ratio and cosine similarity), quantifies the balance between rounding and clipping, and follows error through a dot product and across layers. It closes with a map of the additional errors that integer arithmetic introduces, each of which Part II treats in its own chapter. Afterwards you will be able to predict the error of a quantizer from its parameters, measure it on real tensors, and name the source that dominates.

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

The error therefore depends on where each value lies relative to the grid, which is why two neighbouring values can have very different errors and two distinct values can share a code (the many-to-one collapse of Chapter 4). Three sources account for it. **Rounding error** affects values inside the range. **Clipping error** affects values outside it. **Grid–distribution mismatch** is a property of a whole tensor: it describes how the tensor's total rounding error depends on where its values fall relative to the grid's levels. It is rounding error viewed at the level of the distribution, and it has remedies of its own, so it earns its own name. The sections below take them in turn.

## Rounding Error

A value inside the range lies between two neighbouring grid points and rounds to the nearer one, so its error is at most half a step:

\\[
\lvert \varepsilon \rvert \le \frac{S}{2}.
\\]

The bound holds for every value within half a step of the reconstructed range, which Chapter 4 showed can differ slightly from the requested one. For the running example, \\(S = 7.4/255 \approx 0.0290196\\) and the bound is 0.01451. The value 1.0 lies 34.459 steps above zero, rounds to 34 steps, takes code \\(34 + 79 = 113\\), and reconstructs as \\(34 S \approx 0.98667\\), an error of \\(-0.01333\\), close to the bound. The value 1.51 lies 0.03 steps from a grid point and has an error of only 0.00098.

A second grid shows the same calculation on a range centred on zero. For UINT8 over \\([-1, 1]\\), \\(S = 2/255 \approx 0.0078431\\) and \\(Z = \mathrm{round}(127.5) = 128\\). The value 0.5023 lies \\(0.5023/S \approx 64.04\\) steps above zero, takes code \\(64 + 128 = 192\\), and reconstructs as \\(64 S \approx 0.50196\\), an error of \\(-0.00034\\) against a bound of 0.0039. Every calculation in the book uses this zero-point form of the mapping; the endpoint-anchored form \\(r_{\min} + qS\\), which Chapter 4 showed misses zero, would place the same code at a different real value. The half-step bound is the only guarantee rounding offers, and it shrinks only with the step: by adding bits, narrowing the range, or narrowing the granule (Chapter 5).

## The Additive Noise Model

The sawtooth is deterministic, but across a tensor it behaves much like random noise. When values are spread over many grid steps and have no special alignment with the grid, the position of each value within its cell is effectively arbitrary, and the rounding errors are close to uniformly distributed over \\([-S/2, S/2]\\) and nearly uncorrelated with the values themselves. The **additive noise model** treats quantization as the addition of such noise, \\(\hat r = r + \varepsilon\\), with

\\[
\mathbb{E}[\varepsilon] = 0, \qquad \operatorname{Var}(\varepsilon) = \frac{S^2}{12}, \qquad \sigma_\varepsilon = \frac{S}{\sqrt{12}} \approx 0.289 S.
\\]

The variance is that of a uniform distribution of width \\(S\\). The model turns a single parameter, the step size, into a prediction of the error power. For an 8-bit grid over \\([-1, 1]\\), \\(S = 2/255\\), the variance is \\(5.13 \times 10^{-6}\\) and \\(\sigma_\varepsilon \approx 0.00226\\). For a 4-bit grid over the same interval, \\(S = 2/15\\), the variance is \\(1.48 \times 10^{-3}\\) and \\(\sigma_\varepsilon \approx 0.0385\\). The 4-bit noise standard deviation is 17 times larger, the ratio of the step sizes from Chapter 3.

The model is an approximation, and it fails in identifiable situations. It requires values to span many steps: a tensor whose values fall within one or two steps of zero has errors dictated by its exact values, which \\(S^2/12\\) does not capture. It assumes that values fall at arbitrary positions within their cells. Quantization-aware training (Chapter 14) breaks that assumption, because it trains the weights together with their quantizer and leaves many of them concentrated at particular positions relative to the grid, for example near the rounding boundaries between two codes. It covers rounding only; clipped values have errors of their own. It assumes the rounding mode is unbiased, which RNE is and truncation is not. And it treats errors of different values as independent, which fails once errors from one layer feed the next. Within those limits it predicts measured error well, as the next section shows.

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

For zero-mean data the ratio equals \\((\sigma_r / \sigma_\varepsilon)^2\\), so the SQNR is also \\(20 \log_{10}(\sigma_r/\sigma_\varepsilon)\\). Every 10 dB is a factor of 10 in noise power and a factor of \\(\sqrt{10} \approx 3.16\\) in noise amplitude. Because SQNR is scale-free, it compares tensors with very different magnitudes, which makes it the standard per-layer metric. Each extra bit roughly halves the step and quarters the noise power, adding \\(20 \log_{10} 2 \approx 6.02\\) dB.

The **cosine similarity** between the original and reconstructed tensors, flattened to vectors, measures how well the direction of the tensor survives:

\\[
\cos(r, \hat r) = \frac{\sum_i r_i \hat r_i}{\lVert r \rVert \lVert \hat r \rVert}.
\\]

When the error is uncorrelated with the signal, cosine and SQNR are tied: \\(\cos \approx 1 / \sqrt{1 + 10^{-\mathrm{SQNR}/10}}\\). An SQNR of 20 dB gives a cosine of 0.995, 30 dB gives 0.9995 and 40 dB gives 0.99995. Cosine similarity therefore compresses the useful range into the last few decimal places, which makes it a good pass/fail check and a poor ruler; SQNR spreads the same information over a readable scale.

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
    return np.dot(r.ravel(), r_hat.ravel()) / (np.linalg.norm(r) * np.linalg.norm(r_hat))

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

## Clipping Error

A value beyond the range maps to the end code, and its error is the distance from the value to the reconstructed endpoint. The error has no bound: it grows one-for-one with the distance. In the running example, the reconstructed top of the grid is 5.10745. An input of 6.0 is reconstructed as 5.10745, an error of 0.89255, about 62 times the rounding bound of 0.01451; an input of 6.5 has an error of 1.39255, 96 times the bound. One clipped value can contribute more squared error than thousands of rounded ones.

Clipping and rounding trade against each other through the range. A narrower range clips more values and shrinks the step for all the others; a wider range clips fewer and coarsens the step. The total error of a tensor is the sum of the two contributions, and for a given distribution there is a range that minimizes it. For data with a standard normal distribution quantized symmetrically over \\([-\alpha, \alpha]\\), the MSE splits into a rounding term, \\(S^2/12\\) times the fraction of values inside the range with \\(S = \alpha / q_{\max}\\), and a clipping term, the expected squared excess of the values beyond \\(\pm\alpha\\). The table evaluates both for INT4 and INT8, with \\(\alpha\\) in units of the standard deviation \\(\sigma\\).

| Clipping threshold \\(\alpha\\) | INT4 rounding MSE | INT4 clipping MSE | INT4 SQNR | INT8 rounding MSE | INT8 clipping MSE | INT8 SQNR |
|---|---|---|---|---|---|---|
| \\(1.5\sigma\\) | \\(3.3 \times 10^{-3}\\) | \\(4.6 \times 10^{-2}\\) | 13.1 dB | \\(1.0 \times 10^{-5}\\) | \\(4.6 \times 10^{-2}\\) | 13.4 dB |
| \\(2.0\sigma\\) | \\(6.5 \times 10^{-3}\\) | \\(1.2 \times 10^{-2}\\) | 17.4 dB | \\(2.0 \times 10^{-5}\\) | \\(1.2 \times 10^{-2}\\) | 19.4 dB |
| \\(2.5\sigma\\) | \\(1.05 \times 10^{-2}\\) | \\(2.4 \times 10^{-3}\\) | 18.9 dB | \\(3.2 \times 10^{-5}\\) | \\(2.4 \times 10^{-3}\\) | 26.1 dB |
| \\(3.0\sigma\\) | \\(1.53 \times 10^{-2}\\) | \\(4.1 \times 10^{-4}\\) | 18.0 dB | \\(4.6 \times 10^{-5}\\) | \\(4.1 \times 10^{-4}\\) | 33.4 dB |
| \\(4.0\sigma\\) | \\(2.72 \times 10^{-2}\\) | \\(6.2 \times 10^{-6}\\) | 15.7 dB | \\(8.3 \times 10^{-5}\\) | \\(6.2 \times 10^{-6}\\) | 40.5 dB |
| \\(6.0\sigma\\) | \\(6.12 \times 10^{-2}\\) | \\(1 \times 10^{-10}\\) | 12.1 dB | \\(1.9 \times 10^{-4}\\) | \\(1 \times 10^{-10}\\) | 37.3 dB |

The table shows that the best range depends strongly on the bit width. At 4 bits the optimum lies near \\(2.5\sigma\\) (2.47\\(\sigma\\), 18.9 dB), and clipping a visible fraction of the distribution pays off because each step is so coarse. At 8 bits the optimum moves out to about \\(3.9\sigma\\) (40.5 dB), where almost nothing is clipped. Setting the range to the largest observed value is the simplest choice, and its cost also depends on the bit width. The largest magnitude among a million standard normal samples is about \\(4.9\sigma\\), varying by a few tenths from sample to sample; a range set there gives 39.1 dB at 8 bits, about 1.5 dB below the optimum, and 13.9 dB at 4 bits, 5 dB below it. Calibration methods that search for the error-minimizing range, introduced in Chapter 12, exist because of this gap.

Real distributions have heavier tails than the normal distribution, which pushes the optimum outward and makes the cost of a single outlier worse. The two regimes still look the same: a few large values either set the range and coarsen every step, or are clipped and carry large individual errors. Which choice hurts less depends on how much the model relies on the large values, and in transformers it relies on them heavily (Chapter 17).

## Grid–Distribution Mismatch

A uniform grid spends its levels evenly across the range, while most tensors concentrate their values near zero and leave the tails sparse. Even when nothing is clipped and every value obeys the rounding bound, the levels can sit mostly where the data is not. Consider an activation tensor whose values lie in \\([-1, 1]\\) with 95% of them inside \\([-0.1, 0.1]\\). An 8-bit grid over \\([-1, 1]\\) has a step of 0.0078, so the dense interval, 0.2 wide, contains about \\(0.2 / 0.0078 \approx 26\\) levels. Ninety-five percent of the values share 26 of the 256 levels, while the remaining 230 levels serve 5% of the values.

This **grid–distribution mismatch** is rounding error viewed at the level of the distribution: each value still has an error of at most \\(S/2\\), but \\(S\\) was set by the sparse tails, so the dense centre sees a coarse grid relative to its own spread. Measured as SQNR, the tensor scores far below what an 8-bit grid fitted to its centre would achieve. Several remedies apply, and the rest of the book develops them. Clipping the tails narrows the range (the previous section and Chapter 12). Finer granularity gives each region of the tensor its own range (Chapter 5). Non-uniform grids place more levels near zero (Chapter 3, and NF4 in Chapter 20). Transformations reshape the distribution before quantization, for example by smoothing or rotating outliers away (Chapter 18).

## Error in Dot Products

A layer's output is a dot product of many quantized values, and the question is how their individual errors combine. Take \\(y = \sum_{k=1}^{K} w_k x_k\\) with quantized weights \\(\hat w_k = w_k + \varepsilon_k\\), and assume the weights are zero-mean with \\(\mathbb{E}[w^2] = \sigma_w^2\\), the activations have \\(\mathbb{E}[x^2]\\), and the rounding errors follow the noise model and are independent of everything else. The output error is \\(\sum_k \varepsilon_k x_k\\), and its variance and the signal's variance are

\\[
\operatorname{Var}(y_{\text{error}}) = K \frac{S^2}{12} \mathbb{E}[x^2], \qquad \operatorname{Var}(y) = K \sigma_w^2 \mathbb{E}[x^2].
\\]

Both grow linearly in \\(K\\), so their ratio does not depend on \\(K\\): the output SQNR equals the SQNR of the weights themselves, \\(10 \log_{10}(12 \sigma_w^2 / S^2)\\). Activation errors add a symmetric term with the roles of \\(w\\) and \\(x\\) swapped, and the same conclusion holds for it. The table follows weight rounding alone on the 8-bit grid over \\([-1, 1]\\), with \\(\sigma_w = 0.2\\) and \\(\mathbb{E}[x^2] = 1\\).

| Dot-product length \\(K\\) | Error standard deviation | Signal standard deviation | Output SQNR |
|---|---|---|---|
| 1 | 0.0023 | 0.2 | 38.9 dB |
| 64 | 0.018 | 1.6 | 38.9 dB |
| 512 | 0.051 | 4.5 | 38.9 dB |
| 4,096 | 0.145 | 12.8 | 38.9 dB |

The absolute error grows as \\(\sqrt{K}\\), from 0.0023 to 0.145, but the output grows at the same rate, so relative fidelity is unchanged. A simulation with Gaussian weights and activations gives 38.9 to 39.2 dB at every length. Wide layers therefore tolerate unbiased rounding noise as well as narrow ones do. Width matters through two other effects.

The first is **correlated error**. If the errors share a sign, their sum grows in proportion to \\(K\\). A biased rounding mode produces exactly this. Replace round-to-nearest in the example with floor, which errs by \\(-S/2\\) on average, and feed non-negative activations such as ReLU outputs, with mean \\(\sqrt{2/\pi} \approx 0.80\\) for a half-normal distribution. The output then acquires a negative bias of magnitude \\(K (S/2) (0.80)\\): 0.20 at \\(K = 64\\), 1.6 at \\(K = 512\\), and 12.8 at \\(K = 4096\\), as large as the signal itself. The output SQNR collapses from 39 dB to about 0 dB. A zero-point off by one code, or a zero that is not exactly representable, produces the same kind of systematic error, which is why Chapters 2 and 4 insisted on an unbiased rounding mode and exact zero.

The second is **cancellation**. The model assumed that the signal adds up incoherently, like the noise. When the true output is much smaller than that, because positive and negative products cancel, the error keeps its size and the output SQNR falls. Outputs near zero in a layer that normally produces large values are the cases most exposed.

## Error Across Layers

A quantized network adds error at every point where a tensor is quantized, and each layer passes on the error it receives. The input to layer \\(\ell + 1\\) is the output of layer \\(\ell\\), which already contains the propagated error of all earlier layers; layer \\(\ell + 1\\) transforms that error along with the signal, then adds its own rounding error when its output is quantized again. Figure 6.2 traces the process.

```text
 layer 1:  x --[quantize: +e1]--> integer matmul --[convert to 8 bits: +d1]--> y1
                                                                               |
 layer 2:  y1 = signal + e1' + d1  --[quantize]--> matmul --[convert: +d2]--> y2
                                                                               |
 layer 3:  y2 = signal + e1'' + d1' + d2 + ...                                 v
           each layer transforms the errors it receives and adds its own
```

*Figure 6.2 — Error propagation across layers. Primes mark errors transformed by later layers. Each quantization point adds new error; earlier errors are carried forward, amplified or attenuated by the layers in between.*

Three properties of this process recur throughout the book. Errors introduced early pass through more downstream layers than errors introduced late, so early layers often show greater sensitivity. Layers transform errors as they transform signals, so a layer with large gain amplifies incoming error and normalization layers rescale it. And when the errors at successive quantization points are independent, their powers add, so the end-to-end SQNR falls as the number of quantization points grows, even if each point on its own looks harmless. Chapter 9 quantifies this compounding with a numeric example, after Part II has introduced the conversion step labelled \\(d\\) in the figure; Chapter 13 shows why first and last layers are often kept in higher precision; and Chapter 15 measures per-layer sensitivity directly.

## Arithmetic Error Sources

Everything so far concerns representation error: the cost of storing a real value as a code. An integer layer also performs arithmetic on codes, and that arithmetic introduces errors of its own. Each appears where a value is converted between numeric types or squeezed into a finite register. The table maps them to the chapters of Part II that analyse them.

| Source | Where it arises | Character | Chapter |
|---|---|---|---|
| Bias quantization | The bias is stored as an INT32 code at the accumulator's scale | Tiny rounding error per output channel | 7 |
| Accumulator overflow | Sums of products exceed the accumulator's range | Wraparound: large, sign-flipping, silent | 7 |
| Requantization rounding | The INT32 accumulator is converted back to an 8-bit output code | Rounding error on the output grid, \\(S_y/2\\) bound | 9 |
| Fixed-point multiplier error | The real rescale factor is approximated by an integer multiplier and a shift | Small relative error in every output | 9 |
| Rounding-mode mismatch | Runtimes break ties in integer rounding differently | Bit-level differences between platforms, occasionally biased | 9 |
| Scale mismatch at merges | Two branches with different scales meet at an add or concatenation | Extra rounding, or lost resolution in one branch | 9 |

Most of these errors are small rounding errors that the noise model describes well. Overflow is the exception. It produces no infinity and no NaN, only a wrong number of the wrong sign, and Chapter 7 shows how to size accumulators so that it cannot happen. Mismatches between how a model was calibrated and how it is executed, such as an unfused graph during calibration and a fused one at deployment, are a further source; Chapter 10 treats them.

## Summary

Quantization error \\(\varepsilon = \hat r - r\\) is a deterministic function of the input: a sawtooth bounded by \\(S/2\\) inside the range, and an unbounded line outside it. Rounding error affects in-range values; clipping error affects values beyond the range; grid–distribution mismatch describes a grid whose levels sit mostly where the data is sparse. Across a tensor, rounding behaves like additive uniform noise with variance \\(S^2/12\\), a model that fails for values spanning few steps, values clustered on the grid, clipped values and biased rounding.

MSE measures error power, SQNR expresses it relative to the signal in decibels, and cosine similarity measures direction with little resolution near 1. On grids over \\([-1, 1]\\) and a signal of standard deviation 0.2, INT8 achieves 38.9 dB and INT4 14.3 dB, a gap of 24.6 dB or 289 times the noise power. Clipping trades against rounding: for Gaussian data the error-minimizing range is near \\(2.5\sigma\\) at 4 bits and \\(3.9\sigma\\) at 8 bits, and setting the range to the observed maximum costs about 5 dB at 4 bits and about 1.5 dB at 8.

In a dot product, unbiased rounding noise and signal both grow as \\(\sqrt{K}\\), so output SQNR is independent of width; biased errors grow as \\(K\\) and can overwhelm the signal, and cancellation exposes small outputs. Across layers, errors are transformed and accumulated at every quantization point. Integer arithmetic adds its own errors in bias quantization, overflow, requantization, multiplier approximation, rounding-mode differences and merges. Part II follows those errors into the integer machinery, starting in Chapter 7 with the multiply-accumulate operation and the accumulator that holds its result.

## Further Reading

- Bennett, W. R. (1948). *Spectra of Quantized Signals*. Bell System Technical Journal, 27(3).
- Widrow, B., and Kollár, I. (2008). *Quantization Noise: Roundoff Error in Digital Computation, Signal Processing, Control, and Communications*. Cambridge University Press.
- Banner, R., Nahshan, Y., Soudry, D. (2019). *Post Training 4-bit Quantization of Convolutional Networks for Rapid-Deployment*. NeurIPS.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
