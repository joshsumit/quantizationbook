# Chapter 3: Quantization Grids: Range, Resolution, and Clipping

Chapter 2 described the two families of formats that quantization connects. Floating-point formats spread their values across many orders of magnitude with nearly constant relative precision. Integer formats provide a fixed number of evenly spaced codes, 256 for 8 bits and 16 for 4 bits, with no notion of what real values those codes stand for. Quantization must attach real values to the codes, and the first decision it faces is which stretch of the real line the codes should cover.

This chapter turns integer codes into a **quantization grid**: a finite set of real values, one per code, laid across a chosen interval. It explains why an 8-bit grid has 255 steps for its 256 codes, develops the range-resolution trade-off, introduces clipping and non-uniform grids, and compares scalar with vector quantization at the same bit rate. By the end you will be able to compute a uniform grid's step size, predict how one large value degrades resolution, compare quantizers by SQNR, and explain why integer kernels use uniform grids.

## From Codes to a Grid

An integer format fixes how many codes are available. Which real values those codes represent is a separate choice: the 256 codes of UINT8 could stand for 256 evenly spaced points in \\([-1, 1]\\), in \\([-10, 10]\\) or in \\([0, 6]\\). Designing a quantizer therefore proceeds in a fixed order. First choose the integer format, which sets the number of codes. Then choose the real interval \\([r_{\min}, r_{\max}]\\) the codes will cover. Only then can the parameters that map between the two be computed, which Chapter 4 does, and only after that can individual values be quantized and reconstructed.

A **quantization grid** is the resulting set of representable real values. Every real input is replaced by one of the grid's values, and every code in storage names one of them. Throughout Part I the symbol \\(r\\) denotes a real value, \\(q\\) an integer code, and \\(q_{\min}\\) and \\(q_{\max}\\) the smallest and largest codes the format allows, for example 0 and 255 for UINT8 or −128 and 127 for INT8. Appendix C collects these symbols.

## Codes and Steps

A grid of \\(L\\) points has \\(L - 1\\) gaps between them, the fence-post rule. When the first point sits at \\(r_{\min}\\) and the last at \\(r_{\max}\\), the grid is **endpoint-aligned**, and the distance between neighboring points, the **step size**, is

\\[
\Delta = \frac{r_{\max} - r_{\min}}{L - 1} = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}.
\\]

For an 8-bit format, \\(L = 256\\) and the denominator is 255. Dividing by 256 instead is a common off-by-one error: it produces a step slightly too small, so the top code lands one step short of \\(r_{\max}\\) and values near the top of the range are clipped. Figure 3.1 shows the rule for a 3-bit grid, where 8 codes create 7 steps.

```text
 codes:     0       1       2       3       4       5       6       7
            |-------|-------|-------|-------|-------|-------|-------|
 real:    r_min                                                   r_max
                          7 steps of size (r_max - r_min) / 7
```

*Figure 3.1 — Codes versus steps. A grid with \\(L\\) codes divides its interval into \\(L - 1\\) equal steps; for 8 bits that is 255.*

The step size is the grid's **resolution**: two real values closer together than one step can land on the same grid point and become indistinguishable. Chapter 4 renames the step size the **scale** \\(S\\) when it becomes a parameter of the affine mapping, and Chapter 6 shows that the typical error of a quantized value is proportional to it.

## The Range–Resolution Trade-Off

The number of codes is fixed by the bit width, so the only way to change the step size is to change the interval. Widening the interval spreads the same codes more thinly and makes every step larger. Narrowing it packs them more tightly and makes every step smaller, at the cost of leaving values outside the interval unrepresented. This is the **range–resolution trade-off** (also called the range–precision trade-off), and nearly every technique in this book is a way of managing it.

The step sizes of three intervals on 8-bit and 4-bit grids make the trade-off concrete.

| Interval | Width | Step size \\(\Delta\\) (8 bits, 255 steps) | Step size (4 bits, 15 steps) |
|---|---|---|---|
| \\([-0.5, 0.5]\\) | 1 | \\(1/255 \approx 0.003922\\) | \\(1/15 \approx 0.06667\\) |
| \\([-1, 1]\\) | 2 | \\(2/255 \approx 0.007843\\) | \\(2/15 \approx 0.13333\\) |
| \\([-10, 10]\\) | 20 | \\(20/255 \approx 0.078431\\) | \\(20/15 \approx 1.33333\\) |

*Table 3.1 — Step sizes for representative 8-bit and 4-bit intervals.*

Table 3.1 shows two independent levers. Across rows, the step grows in
proportion to interval width: \\([-10,10]\\) has a step ten times coarser than
\\([-1,1]\\). Across columns, bit width sets how finely a given width is
divided. Going from 8 to 4 bits multiplies the step by \\(255/15=17\\).

Figure 3.2 shows how the trade-off interacts with the shape of a typical tensor, whose values cluster near zero with thin tails.

```text
 value distribution:              ____/\____
                             ____/          \____
                     _______/                    \_______
               ...--'                                    '--...

 wide range    |      |      |      |      |      |      |      |
 [-10, 10]     coarse steps; every value inside the range

 tight range        |  |  |  |  |  |  |  |  |  |  |  |  |
 [-1, 1]            fine steps; tails beyond +-1 are clipped

 narrow range             | | | | | | | | | | | | |
 [-0.5, 0.5]              very fine steps; much of the tensor is clipped
```

*Figure 3.2 — The range–resolution trade-off. A wider range covers the tails but gives the dense center of the distribution few levels; a narrower range resolves the center finely and clips the tails.*

The trade-off becomes acute when a tensor contains a few values far larger than the rest. Suppose almost every value of an activation tensor lies within \\([-2, 2]\\), but one value reaches 20. An 8-bit grid over \\([-20, 20]\\) has a step of \\(40/255 \approx 0.157\\), while a grid over \\([-2, 2]\\) has a step of \\(4/255 \approx 0.0157\\). Covering the single large value makes the step ten times coarser for every other value in the tensor. Most of the grid's codes then sit in regions where no data lives, and the values that carry the signal share a handful of levels. Large language models exhibit exactly this pattern in their activations, and Part IV is largely about defeating it.

## Clipping and Saturation

Choosing a range narrower than the data means some inputs fall outside the grid. A quantizer maps such values to the nearest endpoint: anything above \\(r_{\max}\\) becomes \\(r_{\max}\\), and anything below \\(r_{\min}\\) becomes \\(r_{\min}\\). This is **clipping**. On a grid over \\([-1, 1]\\), an input of 1.5 is stored as the top code and read back as 1.0, and an input of 10.0 is read back as 1.0 as well. The information about how far beyond the range a value lay is lost.

In integer terms, clipping is **quantization saturation**: the computed code is
clamped to \\([q_{\min}, q_{\max}]\\) before it is stored. Chapter 2 showed why
the clamp must happen before conversion to an integer type, since a raw cast
of an out-of-range value can produce an unrelated code.

Arithmetic saturation, defined in Chapter 2, clamps an overflowing integer
instruction result; quantization saturation clamps a real input to the grid.
Chapter 6 measures clipping error, and Chapters 7 and 11 cover arithmetic
overflow.

Clipping is often a deliberate choice. Accepting a large error on a few extreme values buys a finer step, and therefore a smaller error, for all the others. Whether the trade pays off depends on how many values are clipped, by how much, and how sensitive the model is to them. Chapter 6 quantifies clipping error against rounding error and finds the range that minimizes their sum for a given distribution.

## Choosing the Range

Every quantized tensor needs its interval chosen by some procedure, and the procedures differ by tensor type. Weights are known after training, so their range can be read directly from the tensor: its minimum and maximum, its largest magnitude, or a deliberately narrower interval that clips a few extreme weights. Some activations have ranges fixed by the network's structure. A ReLU6 output lies in \\([0, 6]\\), a sigmoid in \\([0, 1]\\) and a tanh in \\([-1, 1]\\), and those bounds can be used directly.

Most activation ranges depend on the input and must be estimated. **Calibration**
runs representative inputs through the model and records activation statistics
to choose a range. Chapter 12 covers calibration observers, code that records
those statistics. Dynamic quantization measures activation ranges at run time
for each input (Chapter 15). Each procedure produces an interval
\\([r_{\min}, r_{\max}]\\), which the rest of Part I takes as given.

## Zero on an Endpoint-Aligned Grid

An endpoint-aligned grid places its points at \\(r_{\min}, r_{\min} + \Delta, r_{\min} + 2\Delta, \ldots, r_{\max}\\). Nothing in that construction guarantees that the real value 0 is one of them. A 4-bit grid over \\([-1, 1]\\) shows the problem. It has 16 points and 15 steps of \\(2/15 \approx 0.1333\\):

\\[
-1.0000,\ -0.8667,\ -0.7333,\ -0.6000,\ -0.4667,\ -0.3333,\ -0.2000,\ -0.0667,\ 0.0667,\ 0.2000,\ 0.3333,\ 0.4667,\ 0.6000,\ 0.7333,\ 0.8667,\ 1.0000.
\\]

An even number of evenly spaced points with symmetric endpoints puts zero exactly halfway between the two central points, \\(-0.0667\\) and \\(0.0667\\). Zero is not representable on this grid. In general, an endpoint-aligned grid contains zero only when \\(-r_{\min}/\Delta\\) happens to be an integer. For the activation range \\([-2.3, 5.1]\\) used as Part I's running example, the 8-bit step is \\(7.4/255 \approx 0.0290196\\) and \\(2.3 / 0.0290196 \approx 79.26\\), so zero again falls between grid points.

Zero has a special status in a neural network. Padding inserts it, ReLU produces it in bulk, sparse weights are made of it, and an error in its representation is repeated at every position where it occurs. Chapter 4 resolves the problem by shifting the grid slightly so that zero lands exactly on a code, the role of the zero-point.

## Uniform and Non-Uniform Grids

Every grid in this chapter so far has been **uniform**: one step size across the whole interval. A **non-uniform** grid varies its spacing, placing more levels where values are dense and fewer where they are sparse. A logarithmic grid uses powers of two, so that the eight levels of a 3-bit grid on \\([0, 1]\\) might be \\(0, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1\\). A codebook grid stores an arbitrary list of levels learned from the data, for example by k-means clustering of a weight tensor. The NF4 format of Chapter 20 places its 16 levels at quantiles of a normal distribution. Floating-point formats are non-uniform grids too: FP8 is uniform within each power-of-two window and doubles its spacing from one window to the next.

Figure 3.3 compares a uniform grid with a logarithmic grid.

```text
 uniform, 3 bits on [0, 1]:
   0      1/7     2/7     3/7     4/7     5/7     6/7      1
   |-------|-------|-------|-------|-------|-------|-------|

 logarithmic, 3 bits on [0, 1]:
   0                                                        1
   ||||  |      |              |                            |
   0, 1/64, 1/32, 1/16, 1/8,   1/4,          1/2,           1
```

*Figure 3.3 — Uniform and logarithmic 3-bit grids on \\([0, 1]\\). The logarithmic grid resolves small values finely and large values coarsely.*

Non-uniform grids can fit bell-shaped and heavy-tailed distributions better
than uniform grids of the same size. Uniform grids simplify arithmetic: each
value is an integer times a constant, so a dot product can use integer
multiply-accumulate hardware and apply a floating-point scale afterward.
Non-uniform levels require a lookup or conversion before multiplication. That
cost suits storage-focused methods such as weight-only quantization
(Chapter 20); integer kernels in Parts I and II use uniform grids.

### Scalar and Vector Quantization

Scalar quantization assigns one code to each value. Vector quantization groups
\\(d\\) values and assigns a code from a codebook. With \\(b\\) bits per value,
a \\(2^{bd}\\)-entry codebook uses \\(bd\\) bits per vector, or \\(b\\) bits per
value. Its levels can match joint data patterns instead of assigning an
independent level to each coordinate.

For a Gaussian source with variance \\(\sigma^2\\), the rate-distortion bound
states that mean-squared error at rate \\(R\\) bits per value cannot fall below
\\(D(R)=\sigma^2 2^{-2R}\\). At four bits per value, this gives a lower bound
of \\(10\log_{10}(2^8) \approx 24.1\\) dB SQNR. High-rate vector quantizers
can also gain up to 1.53 dB from more efficient cell shapes, with additional
shape gain when the codebook matches the source distribution (Gray and
Neuhoff, 1998).

Listing 3.2 compares a uniform INT4 grid, a non-uniform 16-level scalar
codebook and a 256-entry codebook for pairs of Gaussian weights. Vector
lookup and codebook storage cost more than a uniform scalar grid, and the
decoded values still require floating-point multiplication; vector
quantization therefore targets storage compression, not integer MAC
execution. On the synthetic sample, the uniform INT4 grid reaches 19.2 dB,
the scalar codebook 20.18 dB, and the 2-D codebook 20.99 dB, below the
24.08-dB Gaussian rate-distortion bound.

Listing 3.1 builds both kinds of grid and quantizes values onto any sorted grid by nearest-level search, saturating values beyond the ends. On the 4-bit uniform grid it confirms that 0.0 has no exact representation.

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

*Listing 3.1 — Building uniform and logarithmic grids and snapping values to
the nearest level with saturation. Full code: `code/ch03/grids.py`.*

Listing 3.2 runs the three quantizers on the same seeded Gaussian sample and
checks their SQNR against the rate-distortion bound.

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

*Listing 3.2 — Comparing scalar and 2-D vector quantization at four bits per
weight. Full code: `code/ch03/vector_quant.py`.*

## Summary

A quantization grid assigns one real value to each code of an integer format. The format fixes the number of codes; choosing the real interval is a separate decision that must come first. An endpoint-aligned grid with \\(L\\) codes has \\(L - 1\\) steps, so an 8-bit grid divides its interval by 255, and the step size measures its resolution.

With the number of codes fixed, range and resolution trade against each other: a wider interval coarsens every step, a narrower one leaves values outside the grid. Values outside the interval are clipped, saturating at the nearest endpoint, which costs a large error on a few values in exchange for a finer step on the rest. A single outlier can force a range that leaves the typical values only a few levels. Ranges come from the weights themselves, from structural bounds, from calibration, or from measurement at run time.

Endpoint-aligned grids in general miss the value zero, and non-uniform grids fit data better but break the integer arithmetic that makes quantized inference fast. Chapter 4 keeps the grid uniform, adds an integer offset that places zero exactly on a code, and writes the result as the affine mapping used by every integer inference runtime.

## Further Reading

- Gray, R. M., Neuhoff, D. L. (1998). *Quantization*. IEEE Transactions on Information Theory, 44(6).
- Han, S., Mao, H., Dally, W. J. (2016). *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding*. ICLR.
- Miyashita, D., Lee, E. H., Murmann, B. (2016). *Convolutional Neural Networks using Logarithmic Data Representation*. arXiv:1603.01025.
- Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS. (Introduces NF4.)
