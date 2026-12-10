# Chapter 4: The Affine Mapping: Scale and Zero-Point

Chapter 3 laid integer codes onto the real line as a uniform grid. It showed that the step size of the grid trades range against resolution, that values outside the grid are clipped, and that an endpoint-aligned grid in general misses the value zero. It left one piece missing: a formula that maps real values to codes and back,
with parameters a runtime can store and apply.

The **affine mapping** describes a uniform grid with two parameters, a
real-valued **scale** and an integer **zero-point**, and defines quantization
and dequantization in terms of them. This chapter derives both parameters
from a range, follows the Part I example through exact-zero and
asymmetric/symmetric mappings, and reads those parameters from a saved ONNX
model.

## Scale and Zero-Point

The **scale** \\(S\\) is the real-valued width of one step of the grid, the step size \\(\Delta\\) of Chapter 3 under its usual name. Given a real interval \\([r_{\min}, r_{\max}]\\) and an integer range \\([q_{\min}, q_{\max}]\\),

\\[
S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}.
\\]

The scale fixes grid spacing; the **zero-point** \\(Z\\) fixes its position by
naming the integer code for real zero. Codes above \\(Z\\) represent positive
values and codes below it represent negative ones, each one step of size
\\(S\\) from its neighbors.

To derive \\(Z\\), require that the lower end of the range map to the lowest code. If real \\(r\\) maps to code \\(r/S + Z\\) before rounding, then \\(q_{\min} = r_{\min}/S + Z\\), so

\\[
Z = \mathrm{round}\left(q_{\min} - \frac{r_{\min}}{S}\right).
\\]

Rounding \\(Z\\) to an integer places zero exactly on the grid and can shift
each endpoint by up to half a step. The interval must contain zero, so
implementations extend it with
\\(r_{\min} \leftarrow \min(r_{\min},0)\\) and
\\(r_{\max} \leftarrow \max(r_{\max},0)\\). A tensor whose values all lie in
\\([0.5,3]\\) is therefore quantized over \\([0,3]\\). Implementations also
clamp \\(Z\\) to \\([q_{\min},q_{\max}]\\) so it is a valid code. With
\\(q_{\min}=0\\), as for unsigned formats, the formula reduces to
\\(Z=\\mathrm{round}(-r_{\min}/S)\\); the general form handles signed codes.

## Quantize and Dequantize

With \\(S\\) and \\(Z\\) fixed, **quantization** maps a real value to a code:

\\[
q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{r}{S}\right) + Z,\ q_{\min},\ q_{\max}\right).
\\]

Read from the inside out, \\(r/S\\) measures how many steps \\(r\\) lies from zero, rounding picks the nearest whole step, adding \\(Z\\) moves the count to the code that represents zero, and the clamp saturates codes that fall outside the format. The clamp follows the convention \\(\mathrm{clamp}(x, a, b) = \min(\max(x, a), b)\\), with the value first and the bounds after it, and \\(\mathrm{round}\\) is round half to even (Chapter 2). These conventions hold throughout the book and are recorded in Appendix C.

**Dequantization** maps a code back to a real value:

\\[
\hat r = S(q - Z).
\\]

The result \\(\hat r\\) is the **reconstructed value**. The set of all reconstructed values, \\(S(q - Z)\\) for every code from \\(q_{\min}\\) to \\(q_{\max}\\), is the quantization grid of Chapter 3. The mapping is called **affine** because \\(\hat r\\) is a linear function of \\(q\\) plus a constant offset, \\(Sq - SZ\\). When \\(Z = 0\\) the offset disappears and the mapping is purely linear.

Quantization is **many-to-one**. Every real value within half a step of a grid point maps to that grid point's code, so an entire interval of width \\(S\\) collapses onto one code, and dequantization returns the same \\(\hat r\\) for all of them. The difference between values inside that interval is lost permanently; no later computation can recover it from the codes. Chapter 6 measures the resulting error.

## The Running Example: [−2.3, 5.1] in UINT8

Part I follows one activation tensor whose observed range is \\([-2.3, 5.1]\\), quantized to UINT8 with \\(q_{\min} = 0\\) and \\(q_{\max} = 255\\). The parameters are

\\[
S = \frac{5.1 - (-2.3)}{255 - 0} = \frac{7.4}{255} \approx 0.0290196, \qquad
Z = \mathrm{round}\left(0 - \frac{-2.3}{0.0290196}\right) = \mathrm{round}(79.257) = 79.
\\]

Figure 4.1 shows the resulting mapping: code 79 stands for zero, 79 codes below it cover the negative part of the range and 176 codes above it cover the positive part.

```text
 real r:      -2.2925            0.0                                 5.1075
                 |                |                                    |
 code q:        [0] ----------> [79] -------------------------------> [255]
                 |<- 79 steps ->|<------------- 176 steps ------------>|
               q_min             Z                                   q_max
```

*Figure 4.1 — The affine mapping for the running example, \\(S \approx 0.0290196\\) and \\(Z = 79\\). The reconstructed endpoints differ slightly from the requested range \\([-2.3, 5.1]\\).*

Quantizing and dequantizing a few values shows each part of the formula at work.

| Real value \\(r\\) | \\(r / S\\) | Code \\(q\\) | Reconstructed \\(\hat r\\) | \\(\lvert \hat r - r \rvert\\) | What happens |
|---|---|---|---|---|---|
| 0.0 | 0 | 79 | 0.0 | 0 | Zero maps exactly to \\(Z\\) |
| 3.7 | 127.5 | 207 | 3.71451 | 0.01451 | A tie in exact arithmetic, see the note below |
| −2.3 | −79.257 | 0 | −2.29255 | 0.00745 | Lower endpoint, shifted |
| 5.1 | 175.743 | 255 | 5.10745 | 0.00745 | Upper endpoint, shifted |
| 6.0 | 206.757 | 255 (clamped from 286) | 5.10745 | 0.89255 | Clipped |
| 1.50 | 51.689 | 131 | 1.50902 | 0.00902 | Rounded up |
| 1.51 | 52.034 | 131 | 1.50902 | 0.00098 | Same code as 1.50 |
*Table 4.1 — Quantizing and reconstructing values on the running UINT8 grid.*

Table 4.1 shows the endpoint shift, clipping and many-to-one mapping. The two
in-range endpoint errors are equal, 0.00745, because rounding \\(Z\\) from
79.257 to 79 shifts the grid by \\(0.257\\) steps. The reconstructed grid
covers \\([-2.29255, 5.10745]\\), not the requested \\([-2.3, 5.1]\\); the
shift is at most half a step. The value 6.0 saturates at code 255 with an
error about sixty times the largest in-range error. Values 1.50 and 1.51
share a code.

> **Note:** \\(3.7/S\\) is an exact tie in real arithmetic. Floating-point
> computation can move the quotient across 127.5 depending on how \\(S\\) is
> computed, so rounding mode and the last bit of \\(S\\) can make two
> implementations disagree on a few codes.

Listing 4.1 implements the parameter computation and both directions of the mapping, and reproduces the codes in the table.

```python
import numpy as np

def affine_qparams(r_min, r_max, q_min=0, q_max=255):
    r_min, r_max = min(r_min, 0.0), max(r_max, 0.0)    # range must contain 0
    S = (r_max - r_min) / (q_max - q_min)
    Z = int(np.clip(np.rint(q_min - r_min / S), q_min, q_max))
    return S, Z

def symmetric_qparams(r_min, r_max, q_max=127):
    alpha = max(abs(r_min), abs(r_max))                # largest magnitude
    return alpha / q_max, 0

def quantize(r, S, Z, q_min, q_max):
    return np.clip(np.rint(r / S) + Z, q_min, q_max).astype(np.int32)

def dequantize(q, S, Z):
    return S * (q.astype(np.float64) - Z)

S, Z = affine_qparams(-2.3, 5.1)                       # 0.0290196, 79
r = np.array([0.0, 3.7, -2.3, 5.1, 6.0, 1.50, 1.51])
q = quantize(r, S, Z, 0, 255)                          # running example codes
print(q, dequantize(q, S, Z))
```

*Listing 4.1 — Affine and symmetric quantization parameters, quantize and dequantize. The full file adds input validation, the degenerate all-zero range and the full-range symmetric variant. Full code: `code/ch04/affine_quant.py`.*

## Exact Zero

The running example mapped 0.0 to code 79 and reconstructed it as exactly
0.0. For any positive \\(S\\) and integer \\(Z\\) inside the code range,

\\[
r = 0 \ \Longrightarrow\ q = \mathrm{round}(0/S) + Z = Z \ \Longrightarrow\ \hat r = S(Z - Z) = 0.
\\]

This chain is the **exact-zero invariant**: real zero quantizes to the zero-point, and the zero-point dequantizes to real zero, with no error. It holds because \\(Z\\) was rounded to an integer when the parameters were computed, which moved the whole grid by a fraction of a step so that one grid point lands on zero. The endpoint shift of the previous section is the visible side of the same adjustment.

Networks produce and consume zero in padding, ReLU outputs, masks and
buffers. A convolution pads its input with zeros at the borders, and a
quantized convolution pads with the code for zero. Suppose the running
example's grid were left endpoint-aligned at \\(-2.3+kS\\). The nearest point
to zero would be \\(-2.3+79S\approx-0.00745\\), and each padded position would
contribute \\(-0.00745\\) times its weight. At a corner of a 3×3 convolution
with 64 input channels, 5 × 64 = 320 taps are padded. The resulting error
repeats along image borders; with the zero-point, padding contributes
exactly nothing.

ReLU outputs zero for every negative input; in the quantized domain it
becomes \\(\\max(q,Z)\\), an exact integer operation because zero is a code.
Pruned weights, attention masks and zero-initialized buffers rely on the same
invariant. Padding with code \\(Z\\) likewise adds no contribution after the
zero-point correction.

The invariant guarantees exactly one thing: zero itself is represented
without error. Nearby values still round to neighboring codes, and the
reconstructed endpoints move by up to half a step. The endpoint-anchored
mapping \\(\\hat r=r_{\min}+qS\\) keeps endpoints exact but can miss zero. On a
UINT8 grid over \\([-1,1]\\), its nearest points to zero are
\\(\\pm0.0039\\).

## Asymmetric and Symmetric Quantization

The zero-point formula allows \\(Z\\) to be any code. Restricting it gives two families of mapping with different strengths.

### Asymmetric Quantization

**Asymmetric** (or affine) quantization lets \\(Z\\) take whatever value the range dictates, so the grid can sit off-center and fit a lopsided range closely. The running example is asymmetric: 79 codes cover the negative part of \\([-2.3, 5.1]\\) and 176 cover the positive part, in proportion to their lengths. The case that motivates asymmetric quantization most strongly is a ReLU output, whose range is \\([0, r_{\max}]\\). On UINT8 the formula gives \\(Z = 0\\) and all 256 codes cover non-negative values; a ReLU6 output, for example, gets \\(S = 6/255 \approx 0.0235\\).

Asymmetric quantization works equally well with signed codes. For the range \\([-3, 2]\\) on INT8, \\(S = 5/255 \approx 0.0196\\) and

\\[
Z = \mathrm{round}\left(-128 - \frac{-3}{5/255}\right) = \mathrm{round}(-128 + 153) = 25,
\\]

so code 25 represents zero, 153 codes cover \\([-3, 0)\\) and 102 codes cover \\((0, 2]\\).

### Symmetric Quantization

**Symmetric** quantization centers the grid on zero. It takes the largest magnitude in the range, \\(\alpha = \max(\lvert r_{\min} \rvert, \lvert r_{\max} \rvert)\\), quantizes over \\([-\alpha, \alpha]\\), and on a signed format fixes \\(Z = 0\\). In Part I, \\(\alpha\\) always denotes such a range magnitude; Appendix C lists the other meanings the symbol takes in later chapters. The common convention uses the **restricted range** \\([-127, 127]\\) for INT8 and sets

\\[
S = \frac{\alpha}{127}, \qquad Z = 0.
\\]

Restricting the range gives up code −128 so that the grid is exactly symmetric: every representable value has a representable negation, and the largest magnitude \\(\alpha\\) maps to \\(\pm 127\\). It also removes the largest product of two INT8 codes, \\((-128) \times (-128) = 16{,}384\\); two such products sum to 32,768, one past the INT16 maximum, which breaks kernels that add pairs of products in 16-bit registers, a corner case Chapter 7 examines. Some frameworks instead use the full range \\([-128, 127]\\) with \\(S = 2\alpha/255\\), which gains a fraction of a percent in resolution and loses exact symmetry. For INT4 the restricted range is \\([-7, 7]\\) with \\(S = \alpha/7\\).

With \\(Z = 0\\), quantization reduces to \\(q = \mathrm{clamp}(\mathrm{round}(r/S), -127, 127)\\) and dequantization to \\(\hat r = Sq\\), a pure scaling. The general zero-point formula agrees: with \\(q_{\min} = -127\\) and \\(S = \alpha/127\\), it gives \\(Z = \mathrm{round}(-127 + \alpha/S) = 0\\).

### Signedness and Symmetry Are Separate Choices

Two decisions are easy to conflate. The first is **signedness**: which integers the codes denote, \\([0, 255]\\) for UINT8 or \\([-128, 127]\\) for INT8. Both offer 256 codes. The second is **symmetry**: whether the real-valued grid is centered on zero. Signed codes pair naturally with symmetric grids because \\(Z = 0\\) then sits in the middle of the code range, and unsigned codes pair naturally with non-negative data because \\(Z = 0\\) then sits at the bottom. Neither pairing is required.

The INT8 example over \\([-3, 2]\\) was asymmetric with signed codes. A
symmetric grid on unsigned codes is also possible: for \\([-5.1, 5.1]\\) on
UINT8, \\(S = 10.2/255 = 0.04\\), so code 128 represents zero and the grid is
centered on it. The quotient \\(5.1/0.04\\) is an exact tie in real arithmetic;
in FP64 it can land just below or above 127.5 depending on how \\(S\\) is
computed. Frameworks that require symmetric UINT8 set \\(Z = 128\\) directly.
Symmetric quantization places \\(Z\\) at the center of the code range: 0 for
signed formats and 128 for UINT8. Some hardware supports only unsigned or
only signed operands, and toolchains convert between the two by adding or
subtracting 128 from both codes and zero-points, leaving reconstructed values
unchanged.

### Comparing the Two on the Running Example

For the running example, symmetric quantization sets \\(\alpha = 5.1\\) and \\(S = 5.1/127 \approx 0.0401575\\), about 1.38 times the asymmetric step of 0.0290196. The grid now spans \\([-5.1, 5.1]\\), but no data lies below −2.3. The codes from −127 to −58, 70 of the 255 in use, cover \\([-5.1, -2.3)\\) and never occur, so about 27% of the grid is spent on empty range.

| Real value | Asymmetric reconstruction | Error | Symmetric reconstruction | Error |
|---|---|---|---|---|
| 0.5 | code 96, 0.49333 | 0.00667 | code 12, 0.48189 | 0.01811 |
| 1.5 | code 131, 1.50902 | 0.00902 | code 37, 1.48583 | 0.01417 |
| 3.0 | code 182, 2.98902 | 0.01098 | code 75, 3.01181 | 0.01181 |
*Table 4.2 — Asymmetric and symmetric reconstructions on three values.*

Table 4.2 shows smaller asymmetric errors for these values: nearly three times
smaller for 0.5 and 7% smaller for 3.0. Individual errors depend on each
value's position relative to the nearest grid point, so three values cannot
establish which scheme is more accurate. The systematic difference is the
step size: Chapter 6 shows typical rounding error scales with the step, and
the symmetric step here is 1.38 times larger. For a range nearly symmetric
about zero, the two schemes have nearly equal steps.

### Why W8A8 Weights Are Symmetric

In integer W8A8 kernels, symmetric weights simplify the arithmetic. A linear
layer computes dot products of weights and activations, and with dequantized
operands each dot product is

\\[
\sum_{k} \hat w_k \hat x_k = S_w S_x \sum_{k} (q_{w,k} - Z_w)(q_{x,k} - Z_x),
\\]

where the subscripts \\(w\\) and \\(x\\) mark the weight and activation
parameters. Expanding the product gives

\\[
\\sum_k q_{w,k}q_{x,k}
- Z_x\\sum_k q_{w,k}
- Z_w\\sum_k q_{x,k}
+ K Z_w Z_x.
\\]

When \\(Z_w = 0\\), the last two terms vanish. The remaining
\\(-Z_x \sum_k q_{w,k}\\) depends only on the weights, so preparation can
precompute it per output channel and fold it into the bias. Chapter 7 shows
that the bias is stored in the accumulator's integer units, at scale
\\(S_w S_x\\), and derives the full kernel calculation. For weight-only
kernels dequantize in floating point; a nonzero weight zero-point adds a
small per-group correction, typically one FMA, without an
activation-dependent reduction (Chapter 20).

When \\(Z_w \ne 0\\), the term \\(Z_w \sum_k q_{x,k}\\) depends on the activations and must be computed at run time. Its arithmetic cost is modest: the sum of activation codes is computed once per input row and shared by every output channel, so it adds \\(K\\) additions per row against the \\(K \times N\\) multiply-accumulates of a layer with \\(K\\) inputs and \\(N\\) outputs, plus one multiply-add per output. For a 4096 × 4096 layer that is about 0.05% more arithmetic. The larger cost is structural. The kernel needs an extra reduction pass over the activations and an extra term in its epilogue, the code that finishes each output after the main loop (Chapter 10), and the fast paths of many libraries and accelerators are written for \\(Z_w = 0\\) only.

Weights also fit symmetric grids naturally. Trained weight tensors are roughly centered on zero, so \\(\lvert r_{\min} \rvert\\) and \\(r_{\max}\\) are close and the symmetric grid wastes little range. Activations are often lopsided, as ReLU outputs are, so asymmetric grids suit them better. The resulting pairing, symmetric weights with asymmetric activations, is the most common configuration in integer inference. Some stacks choose symmetric activations as well, accepting a coarser activation grid in exchange for a kernel with no correction terms at all.

| Toolchain (default INT8 path) | Activations | Weights |
|---|---|---|
| PyTorch eager/FX, x86 and Arm backends | UINT8, asymmetric | INT8, symmetric |
| TensorFlow Lite / LiteRT | INT8, asymmetric | INT8, symmetric, restricted range [−127, 127] |
| ONNX Runtime static quantization | INT8, asymmetric by default, configurable | INT8, symmetric, per-tensor unless per-channel is requested |
| TensorRT | INT8, symmetric | INT8, symmetric |
| vLLM W8A8 INT8 | INT8, symmetric by default (asymmetric optional) | INT8, symmetric |
*Table 4.3 — Common INT8 activation and weight conventions.*

Table 4.3 compares default schemes of widely used toolchains; versions change
defaults, so check the documentation for the version in use. TensorRT and
vLLM quantize activations symmetrically, which simplifies their kernels;
PyTorch, TensorFlow Lite and ONNX Runtime keep asymmetric activations.
Appendix A profiles these tools further.

## Quantization Parameters Are a Contract

Once \\(S\\) and \\(Z\\) are chosen for a tensor, they become part of its type.
The scale is stored as a floating-point number, the zero-point as an integer
of the same type as the codes, and both travel with the tensor in the model
file: ONNX attaches them to `QuantizeLinear` and `DequantizeLinear` nodes,
TensorFlow Lite stores them in each tensor's quantization field, and compilers
carry them in the intermediate representation (IR, Chapter 8) type of each
value. Every kernel that reads the tensor interprets its codes through these
numbers.

The parameters form a contract. A kernel that reads code 200 under the wrong
zero-point, or applies a neighboring tensor's scale, produces plausible but
incorrect values without raising an error. A convolution whose output has
scale \\(S_y\\) and zero-point \\(Z_y\\) must convert its internal results to
that grid before writing, the requantization step of Chapter 9.

An ONNX quantize/dequantize (Q/DQ) graph stores these values as initializer
tensors referenced by `QuantizeLinear` and `DequantizeLinear` nodes. Listing
4.2 reads those initializers from a saved model. The same function accepts a
path to a deployed model; the included demo builds a small example and reads
its serialized parameters back.

```python
rows = read_qparams(model)
for op, tensor, scale, zero, dtype, axis in rows:
    print(f"{op}: {tensor} S={np.array2string(scale, precision=7)} "
          f"Z={np.array2string(zero)}")
    axis_name = axis if axis is not None else "per-tensor"
    print(f"  dtype={dtype} axis={axis_name}")
```

*Listing 4.2 — Read scales, zero-points, dtypes and axes from an ONNX Q/DQ
model. Full code: `code/ch04/read_qparams.py`.*

For the included example, the activation node reports
`S=0.0290196`, `Z=79`, UINT8, per-tensor; the weight node reports four
INT8 scales, zero-points of 0, and axis 0. The activation grid reconstructs
the interval \\([-2.2925, 5.1075]\\). The node's tensor name and axis identify
where each parameter contract applies.

In **static quantization**, activation parameters are fixed before deployment,
typically from calibration (Chapter 12), and compiled into the model. In
**dynamic quantization**, the runtime computes activation parameters from
each input's observed range, at the cost of a reduction per tensor (Chapter
15). Weight parameters stay fixed because deployed weights do not change.
Either way, a quantized tensor carries codes and the contract for reading
them.

## Summary

The affine mapping uses scale \\(S=(r_{\max}-r_{\min})/(q_{\max}-q_{\min})\\)
and zero-point \\(Z=\\mathrm{round}(q_{\min}-r_{\min}/S)\\), with the range
extended to include zero. Quantization clamps \\(\\mathrm{round}(r/S)+Z\\) to
the code range; dequantization computes \\(\\hat r=S(q-Z)\\). For the running
example \\([-2.3,5.1]\\) on UINT8, \\(S\\approx0.0290196\\), \\(Z=79\\), and the
reconstructed range is \\([-2.29255,5.10745]\\).

Rounding \\(Z\\) to an integer guarantees the exact-zero invariant: real zero maps to code \\(Z\\) and back to exactly zero. Zero-padding, ReLU, sparsity and masking all depend on it, and the endpoint shift is its cost. Asymmetric quantization lets \\(Z\\) float to fit lopsided ranges; symmetric quantization fixes the grid's center at zero, with \\(S = \alpha/127\\) on the restricted INT8 range, or \\(Z = 128\\) on UINT8. Signedness and symmetry are independent choices.

In integer W8A8 kernels, symmetric weights remove the
activation-dependent correction term from dot products. The parameters are a
contract shared by every consumer, fixed ahead of time in static quantization
and computed per input in dynamic quantization. Chapter 5 applies multiple
scale and zero-point pairs to channels, tokens and groups.

## Further Reading

- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Wu, H., Judd, P., Zhang, X., Isaev, M., Micikevicius, P. (2020). *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*. arXiv:2004.09602.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
- ONNX. (2026). *QuantizeLinear and DequantizeLinear Operator Specifications,
  Opset 28*. Documentation.
