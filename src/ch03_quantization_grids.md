## Chapter 3: Quantization Grids: Range, Resolution, and Clipping

Chapter 2 contrasted floating-point formats with integer formats. Floating-point formats keep relative precision steady across many orders of magnitude. Integer formats provide a fixed set of evenly spaced codes. An 8-bit format has 256 codes, and a 4-bit format has 16.

An integer format gives a fixed count of codes, such as `0` through `255` for `UINT8`. Those codes have no physical units until tied to numbers from a model, such as weights or activations. Choosing the numerical range those codes cover is the first step in building a quantizer.

This chapter turns integer codes into a **quantization grid**. A grid is a finite set of real values—one per code—laid across a chosen interval. The chapter explains why an 8-bit grid has 255 steps for its 256 codes. It also shows how range and resolution trade off, when values clip or call for non-uniform grids, and how scalar and vector quantization compare at the same bit rate.

By the end of the chapter, the grid provides a basis for four tasks. Computing step size is the first. Predicting how one large value degrades resolution is the second. Comparing quantizers by signal-to-quantization-noise ratio (SQNR) is the third. Explaining why integer kernels use uniform grids is the fourth.

### From Codes to a Grid

An integer format fixes how many codes are available. It does not fix what those codes represent. For example, the 256 codes of `UINT8` can stand for 256 evenly spaced values in \\([-1, 1]\\), \\([-10, 10]\\), or \\([0, 6]\\).

Designing a uniform quantizer therefore starts with two choices. First, pick the integer format to set the number of codes. Second, pick the real interval \\([r_{\min}, r_{\max}]\\) those codes cover. Chapter 4 uses these two choices to compute the mapping parameters. Once the mapping is defined, individual values can be quantized and reconstructed.

A **quantization grid** is the resulting set of representable real values. Quantization picks the nearest grid point for a real input and stores its integer code. Reconstruction reads the stored code and returns the real value for that code.

Consider an unsigned two-bit format. It has four codes: `0`, `1`, `2`, and `3`. Suppose a uniform grid covers \\([0, 0.75]\\). Placing the outer points at the endpoints and spacing the four points `0.25` apart gives:

| Integer code | Associated real value |
|---:|---:|
| `0` | `0.00` |
| `1` | `0.25` |
| `2` | `0.50` |
| `3` | `0.75` |

The right-hand column is the quantization grid. Written as a column or list, it shows the exact set of real values the quantizer can return. Plotted along a real number line, those same real values appear as points spaced `0.25` apart, with each integer code acting as a label for its point.

<img src="diagrams/ch03_fig_0.svg" alt="Real number line from 0.00 to 0.75 showing four grid points labeled with 2-bit codes 0 through 3 and steps of 0.25.">

*Figure 3.0 — The 2-bit quantization grid on [0.00, 0.75]. The axis holds real numbers; the codes index those points.*

For an input of `0.32`, the nearest grid point is `0.25`, so quantization stores code `1`. Reconstruction reads code `1` and returns `0.25`.

For an input of `0.30`, quantization also picks `0.25` and stores code `1`. Both inputs reconstruct to the same value. The stored code cannot distinguish between them.

Throughout Part I, \\(r\\) denotes a real value and \\(q\\) denotes an integer code. The symbols \\(q_{\min}\\) and \\(q_{\max}\\) denote the smallest and largest codes the format allows. For `UINT8`, those bounds are `0` and `255`. For `INT8`, they are `−128` and `127`.

In the two-bit example, \\(q_{\min} = 0\\) and \\(q_{\max} = 3\\). The chosen real interval has endpoints \\(r_{\min} = 0\\) and \\(r_{\max} = 0.75\\). Appendix C collects these symbols.

The spacing of `0.25` comes from dividing the interval width by the number of gaps between the four grid points.

### Codes and Steps

A grid of \\(L\\) points has \\(L - 1\\) gaps between them. This is the fence-post rule.

When the first point sits at \\(r_{\min}\\) and the last sits at \\(r_{\max}\\), the grid is **endpoint-aligned**. The distance between neighboring points is the **step size**:

\\[
\Delta = \frac{r_{\max} - r_{\min}}{L - 1} = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}.
\\]

For an 8-bit format, \\(L = 256\\) and the denominator is 255.

Dividing by 256 instead is a common off-by-one error. That mistake produces a step slightly too small. As a result, the top code lands one step short of \\(r_{\max}\\), and values near the top of the range clip.

Consider the earlier four-point grid over \\([0, 0.75]\\) with \\(L = 4\\) codes. The interval width is \\(0.75 - 0 = 0.75\\). Dividing that width by \\(L - 1 = 3\\) gives a step of `0.25`, reaching `0.75` at code `3`. Dividing that width by \\(L = 4\\) instead gives a step of `0.1875`, so the top code lands at `0.5625` and values above `0.5625` clip early.

Figure 3.1 shows the rule for a 3-bit grid. Eight codes divide the interval into seven steps.

<img src="diagrams/ch03_fig_1.svg" alt="Eight equally spaced codes divide the real interval into seven equal steps.">

*Figure 3.1 — Codes versus steps. A grid with \\(L\\) codes divides its interval into \\(L - 1\\) equal steps; for 8 bits that is 255.*

The step size sets the grid's **resolution**. Two real values closer together than one step can land on the same grid point and become indistinguishable.

Chapter 4 uses this step size as the **scale** \\(S\\) in the affine mapping. Chapter 6 shows that typical quantization error grows in proportion to the step size.

### The Range–Resolution Trade-Off

Real numbers from a model need enough precision to keep predictions accurate, while small bit widths save memory and compute. Because bit width fixes the number of codes, changing the chosen real range \\([r_{\min}, r_{\max}]\\) is the only way to change the step size, which determines how closely the codes can represent real values. With a fixed code budget, precision and range pull against each other. Widening the range spreads the same codes over a larger span and makes every step larger, so real values must be represented by codes that are farther apart, reducing precision. Narrowing the range packs the codes more tightly and makes every step smaller, allowing real values to be represented more closely but values outside the range are left out.

This tension is the **range–resolution trade-off**. It is also called the range–precision trade-off. Nearly every technique in this book is a way of managing it.

Step sizes across three ranges on 8-bit and 4-bit grids make the trade-off concrete.

| Range \\([r_{\min}, r_{\max}]\\) | Span width | Step size \\(\Delta\\) (8 bits, 255 steps) | Step size (4 bits, 15 steps) |
|---|---:|---:|---:|
| \\([-0.5, 0.5]\\) | 1 | \\(1/255 \approx 0.003922\\) | \\(1/15 \approx 0.06667\\) |
| \\([-1, 1]\\) | 2 | \\(2/255 \approx 0.007843\\) | \\(2/15 \approx 0.13333\\) |
| \\([-10, 10]\\) | 20 | \\(20/255 \approx 0.078431\\) | \\(20/15 \approx 1.33333\\) |

*Table 3.1 — Step sizes for representative 8-bit and 4-bit ranges.*

Table 3.1 shows two independent levers. Across rows, step size grows in proportion to the span width. The range \\([-10, 10]\\) has a step ten times coarser than \\([-1, 1]\\).

Across columns, bit width sets how finely a given span is divided. Dropping from 8 bits to 4 bits multiplies the step size by \\(255/15 = 17\\).

Figure 3.2 shows how this trade-off interacts with the shape of a typical tensor. Most values cluster near zero, while thin tails stretch outward.

<img src="diagrams/ch03_fig_2.svg" alt="A bell-shaped value distribution compared with wide, tight and narrow quantization ranges and their step sizes.">

*Figure 3.2 — The range–resolution trade-off. A wider range covers the tails but gives the dense center few levels. A narrower range resolves the center finely and clips the tails.*

The trade-off becomes sharp when a tensor holds a few values far larger than the rest. Suppose almost every value in an activation tensor lies in \\([-2, 2]\\), while one value reaches `20`.

An 8-bit grid over \\([-20, 20]\\) has a step size of \\(40/255 \approx 0.157\\). A grid over \\([-2, 2]\\) has a step size of \\(4/255 \approx 0.0157\\).

Covering that single large value makes the step ten times coarser for every other value in the tensor. Most grid points sit in empty regions. The values carrying the signal share a small number of levels.

Large language models show this exact pattern in their activations. Part IV focuses largely on handling it.

### Clipping and Saturation

Choosing a range narrower than the data leaves some inputs outside the grid. A quantizer maps those out-of-range values to the nearest endpoint. Values above \\(r_{\max}\\) become \\(r_{\max}\\), and values below \\(r_{\min}\\) become \\(r_{\min}\\). This is **clipping**.

Clipping discards magnitude beyond the range. On a grid over \\([-1, 1]\\), an input of `1.5` stores the top code and reconstructs as `1.0`. An input of `10.0` also reconstructs as `1.0`. The code cannot tell a mild overshoot from a severe spike. The information about how far beyond the range a value lay is lost.

In integer terms, clipping is **quantization saturation**. The computed code clamps to \\([q_{\min}, q_{\max}]\\) before storage. Chapter 2 showed why clamping must happen before converting to an integer type. A raw cast of an out-of-range float can wrap or produce an unrelated code.

Two saturation mechanisms act at different stages:

* **Quantization saturation** clamps a real input to the grid before storing the integer code.
* **Arithmetic saturation** clamps an overflowing integer instruction result after compute.

Chapter 6 measures clipping error. Chapters 7 and 11 cover arithmetic overflow.

Clipping is often a deliberate trade-off. Accepting a large error on a few extreme values gives a smaller step size—and therefore lower rounding error—for every value inside the range. Whether that trade helps depends on how many values clip, how far past the boundary they reach, and how sensitive the model is to losing them. Chapter 6 balances clipping error against rounding error to pick a range that minimizes total error for a given distribution.

### Choosing the Range

Every quantized tensor needs a chosen range \\([r_{\min}, r_{\max}]\\). The method for picking that range depends on what kind of tensor it is.

Weights are fixed after training. Their range can come straight from the tensor itself—using its minimum and maximum, its largest magnitude, or a deliberately narrower range that clips a few extreme weights.

Some activations have fixed structural bounds. A ReLU6 output stays in \\([0, 6]\\), a sigmoid stays in \\([0, 1]\\), and a tanh stays in \\([-1, 1]\\). Those known bounds can serve directly as the range.

Most activation ranges depend on the input data and must be estimated:

* **Calibration** runs representative inputs through the model and records activation statistics to choose a range. Chapter 12 covers calibration observers, which collect those statistics.
* **Dynamic quantization** measures activation ranges at run time for each input, as Chapter 15 explains.

Each method produces an interval \\([r_{\min}, r_{\max}]\\). The rest of Part I treats that interval as already chosen and builds the grid and mapping around it.

### Zero on an Endpoint-Aligned Grid

An endpoint-aligned grid places its lowest code at the user-chosen minimum \\(r_{\min}\\) and its highest code at the user-chosen maximum \\(r_{\max}\\). These endpoints define the grid boundaries—they do not have to match the minimum and maximum values present in the input tensor. Whether real zero lands on a grid point depends on where the chosen \\([r_{\min}, r_{\max}]\\) sits and how many steps divide it.

Suppose a tensor contains values starting at `0.00` (such as post-ReLU activations), and the chosen range is a 4-code grid over \\([0.00, 0.75]\\). With 3 steps, \\(\Delta = 0.25\\), placing grid points at `0.00`, `0.25`, `0.50`, and `0.75`. Figure 3.4 shows this grid: real zero sits right on the first grid point, code `0`.

<img src="diagrams/ch03_fig_4.svg" alt="Real number line showing a user-chosen grid on [0.00, 0.75] where code 0 aligns exactly with real 0.00.">

*Figure 3.4 — User-chosen range \\([0.00, 0.75]\\) with 4 codes. Real `0.00` lands directly on code `0`.*

Now suppose we keep the same input data starting at `0.00`, but choose a shifted endpoint-aligned range \\([0.10, 0.85]\\) with the same 4 codes and \\(\Delta = 0.25\\). Code `0` still aligns with \\(r_{\min}\\) (`0.10`) and code `3` still aligns with \\(r_{\max}\\) (`0.85`), but the grid points move to `0.10`, `0.35`, `0.60`, and `0.85`. As shown in Figure 3.5, real zero falls outside the chosen range. Every input value in \\([0.00, 0.10)\\)—including `0.00` itself—clips to the bottom endpoint `0.10` (code `0`), so no code represents `0.0` exactly.

<img src="diagrams/ch03_fig_5.svg" alt="Real number line showing a user-chosen grid on [0.10, 0.85] where values below 0.10, including real 0.00, are clipped to code 0.">

*Figure 3.5 — User-chosen range \\([0.10, 0.85]\\) with 4 codes. Real `0.00` sits outside the chosen grid and clips to `0.10` (code `0`).*

Even on a symmetric chosen range like \\([-1, 1]\\), whether zero hits a grid point depends on the number of codes. With an odd number of codes—say 5 codes across 4 steps—\\(\Delta = 0.50\\) and the points are `-1.00`, `-0.50`, `0.00`, `0.50`, and `1.00`. Code `2` hits `0.00` with zero rounding error.

With an even number of codes—say 4 codes across 3 steps—\\(\Delta = 2/3 \approx 0.667\\) and the points are `-1.00`, `-0.333`, `0.333`, and `1.00`. No point lands on `0.00`.

Exact representation of zero matters in neural networks:

* **Padding and zero-initialized buffers** use `0.0` as a neutral background value. If no code maps to `0.0`, padding introduces a small bias or rounding error.
* **Sparse activations** (such as post-ReLU tensors) contain many exact zeros. Representing `0.0` cleanly avoids distorting sparse regions.
* **Integer matrix multiplication** often relies on an exact zero point so zero-valued activations or weights do not add spurious offset terms.

Chapter 4 formalizes the **zero-point** parameter that tracks how integer codes align with real zero.

### Uniform and Non-Uniform Grids

Every grid in this chapter so far has been **uniform**: one step size across the entire chosen range. A **non-uniform** grid varies its step size across the range, placing smaller steps where values are dense or accuracy matters most and larger steps where values are sparse or magnitudes grow large.

Different non-uniform grids construct those uneven levels in distinct ways:

* **Logarithmic grids** use powers of two. On a 3-bit grid over \\([0, 1]\\), the eight levels might be \\(0, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1\\).
* **Codebook grids** store an arbitrary list of levels learned from data, such as levels found by k-means clustering on a weight tensor.
* **NF4** (Chapter 20) places its 16 levels at equal-probability quantiles of a normal distribution, giving finer spacing near zero where bell-shaped weights cluster and wider spacing in the tails.
* **Floating-point formats** are non-uniform grids too. Within each exponent (power-of-two) window, the mantissa bits divide the interval uniformly, and spacing doubles across successive exponent windows—giving finer steps near zero and coarse steps at large magnitudes (as in FP8 formats such as E4M3 and E5M2).

Figure 3.3 contrasts a uniform grid with a logarithmic 3-bit grid on \\([0, 1]\\).

<img src="diagrams/ch03_fig_3.svg" alt="Uniform and logarithmic 3-bit grids on zero to one, showing logarithmic levels clustered near zero.">

*Figure 3.3 — Uniform and logarithmic 3-bit grids on \\([0, 1]\\). The logarithmic grid resolves small values finely and large values coarsely.*

Non-uniform grids can fit bell-shaped and heavy-tailed distributions better than uniform grids of the same code count. That tighter fit reduces rounding error in dense regions, but it adds cost.

Uniform grids simplify arithmetic. Each value is an integer times a constant, so a dot product can run on integer multiply-accumulate hardware and apply a floating-point scale afterward. Non-uniform levels require a lookup or conversion before multiplication. That extra work fits storage-focused methods such as weight-only quantization (Chapter 20), whereas integer kernels in Parts I and II rely on uniform grids. Chapter 5 examines non-uniform quantization formats and trade-offs in full detail.

Listing 3.1 builds uniform and logarithmic grids and quantizes values onto any sorted grid by nearest-level search, saturating values beyond the ends. Running it on a 4-bit uniform grid over \\([-1.0, 1.0]\\) shows that `0.0` has no exact level and that values above `1.0` saturate at the top entry.


```python
import numpy as np

def uniform_grid(r_min, r_max, bits):
    L = 2 ** bits                        # number of codes
    return np.linspace(r_min, r_max, L)  # L levels, L - 1 equal steps

def log2_grid(bits):                     # zero plus powers of two up to 1
    return np.concatenate(([0.0], 2.0 ** -np.arange(2 ** bits - 2, -1, -1)))

def snap(x, grid):
    """Nearest-level quantization onto an arbitrary sorted grid.
    Values beyond the ends saturate at grid[0] or grid[-1] (clipping)."""
    x = np.clip(x, grid[0], grid[-1])
    code = np.abs(x[..., None] - grid).argmin(axis=-1)
    return code, grid[code]

g = uniform_grid(-1.0, 1.0, 4)
print(snap(np.array([0.0, 0.31, 1.5]), g))
# codes [7, 10, 15] -> levels [-0.0667, 0.3333, 1.0]: 0.0 is a tie;
# argmin keeps the lower level, and 1.5 saturates at the top.
```

*Listing 3.1 — Building uniform and logarithmic grids and snapping values to the nearest level with saturation. Full code: `code/ch03/grids.py`.*

### Scalar and Vector Quantization

Scalar quantization assigns one code to each scalar value. Vector quantization groups \\(d\\) values into a vector and assigns one code from a codebook of \\(d\\)-dimensional entries. With \\(b\\) bits per value, a \\(2^{bd}\\)-entry codebook uses \\(bd\\) bits per vector—still \\(b\\) bits per value—and lets levels capture joint correlations across coordinates rather than treating each coordinate independently.

For a Gaussian source with variance \\(\sigma^2\\), the rate-distortion bound sets a lower floor on mean-squared error at rate \\(R\\) bits per value:

$$D(R) = \sigma^2 2^{-2R}$$

At 4 bits per value, this gives a bound of \\(10\log_{10}(2^8) \approx 24.1\\) dB SQNR. High-rate vector quantizers can gain up to `1.53` dB from more efficient cell shapes, with additional shape gain when the codebook matches the source distribution (Gray and Neuhoff, 1998).

Listing 3.2 compares a uniform INT4 grid, a 16-level Lloyd–Max scalar codebook, and a 256-entry 2-D k-means codebook on pairs of Gaussian weights at 4 bits per weight. Because codebook lookup and storage add overhead—and dequantized entries still require floating-point multiplication—vector quantization targets storage compression rather than integer MAC execution. On the synthetic sample, the uniform INT4 grid reaches `19.2` dB, the scalar codebook reaches `20.18` dB, and the 2-D codebook reaches `20.99` dB, all below the `24.08`-dB Gaussian rate-distortion bound. Listing 3.2 runs the three quantizers on the same seeded Gaussian sample and checks their SQNR against the rate-distortion bound.

```python
pairs = weights.reshape(-1, 2)
codebook, indices = kmeans(pairs, 256, 60, rng)
vector_sqnr = sqnr_db(pairs, codebook[indices])
levels, scalar_indices = lloyd_max_1d(weights, 16, 300)
scalar_sqnr = sqnr_db(weights, levels[scalar_indices])
print(f"scalar {scalar_sqnr:.2f} dB, vector {vector_sqnr:.2f} dB")
assert abs(scalar_sqnr - 20.2) < 0.1
assert abs(vector_sqnr - 21.0) < 0.15
```

*Listing 3.2 — Comparing scalar and 2-D vector quantization at four bits per weight. Full code: `code/ch03/vector_quant.py`.*

### Summary

A quantization grid is a finite set of real values indexed by integer codes. Picking a grid means choosing a bit width (which sets the number of codes) and a real range \\([r_{\min}, r_{\max}]\\) (which sets the span width and, for a uniform grid, the step size \\(\Delta\\)).

* **Range vs. resolution:** A wider range avoids clipping extreme values but makes every step coarser, increasing rounding error across the range. A narrower range refines steps where values cluster but clips values outside the boundaries.
* **Clipping and saturation:** Out-of-range inputs clamp to the nearest grid endpoint before integer conversion (quantization saturation), distinct from post-compute integer clamping (arithmetic saturation).
* **Choosing a range:** Ranges can come from fixed tensor bounds, structural bounds (such as ReLU6 or tanh), offline calibration on representative data, or dynamic run-time measurement.
* **Zero alignment:** Endpoint alignment fixes boundary codes to \\(r_{\min}\\) and \\(r_{\max}\\), not to real `0.0`. Shifting the range or using an even number of symmetric codes can push `0.0` off the grid, introducing bias on padding, sparse activations, and zero-skipping paths.
* **Uniform vs. non-uniform grids:** Uniform grids use a constant step size \\(\Delta\\) that fits integer multiply-accumulate hardware cleanly, while non-uniform grids (logarithmic, codebook, NF4, or floating-point) vary spacing to match skewed or heavy-tailed distributions at the cost of extra lookup or conversion work.

Chapter 4 turns this real-valued grid and range into the formal affine quantization mapping: scale, zero-point, quantization, and dequantization.

### Further Reading

- Gray, R. M., Neuhoff, D. L. (1998). *Quantization*. IEEE Transactions on Information Theory, 44(6).
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
- Gholami, A., et al. (2021). *A Survey of Quantization Methods for Efficient Neural Network Inference*. In *Low-Power Computer Vision* (arXiv:2103.13630).
- Han, S., Mao, H., Dally, W. J. (2016). *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding*. ICLR.
- Miyashita, D., Lee, E. H., Murmann, B. (2016). *Convolutional Neural Networks using Logarithmic Data Representation*. arXiv:1603.01025.
- Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS. (Introduces NF4.)