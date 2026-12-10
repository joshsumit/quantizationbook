# Chapter 4: The Affine Mapping: Scale and Zero-Point

Chapter 3 laid integer codes onto the real line as a uniform grid. It showed that the step size of the grid trades range against resolution, that values outside the grid are clipped, and that an endpoint-aligned grid in general misses the value zero. It left one piece missing: a formula, a rule that turns any real value into a code, and any code back into a real value, using a small number of parameters that a runtime can store and apply.

This chapter supplies that rule. The **affine mapping** describes a uniform grid with two parameters, a real-valued **scale** and an integer **zero-point**, and defines quantization and dequantization in terms of them. The chapter derives both parameters from a chosen range, works through the running example of Part I, explains why real zero must map exactly onto a code, and compares the asymmetric and symmetric variants of the mapping that deployed systems use, including why weights are almost always symmetric. It closes by treating the parameters as a contract between the producer of a quantized tensor and every kernel that consumes it. Afterwards you will be able to compute scale and zero-point for any range and integer format, quantize and dequantize by hand, and read the quantization parameters of a deployed model.

## Scale and Zero-Point

The **scale** \\(S\\) is the real-valued width of one step of the grid, the step size \\(\Delta\\) of Chapter 3 under its usual name. Given a real interval \\([r_{\min}, r_{\max}]\\) and an integer range \\([q_{\min}, q_{\max}]\\),

\\[
S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}.
\\]

The scale fixes the spacing of the grid but not its position. A grid with a given step could start anywhere on the real line. The **zero-point** \\(Z\\) fixes the position by naming the integer code that represents real zero. Codes above \\(Z\\) represent positive values and codes below it represent negative ones, each code one step of size \\(S\\) from its neighbours.

To derive \\(Z\\), require that the lower end of the range map to the lowest code. If real \\(r\\) maps to code \\(r/S + Z\\) before rounding, then \\(q_{\min} = r_{\min}/S + Z\\), so

\\[
Z = \mathrm{round}\left(q_{\min} - \frac{r_{\min}}{S}\right).
\\]

The rounding makes \\(Z\\) an integer, which is what places zero exactly on the grid; the next sections show what that costs and what it buys. Two safeguards complete the definition. The interval must contain zero, so implementations first extend it with \\(r_{\min} \leftarrow \min(r_{\min}, 0)\\) and \\(r_{\max} \leftarrow \max(r_{\max}, 0)\\). A tensor whose values all lie in \\([0.5, 3]\\) is therefore quantized over \\([0, 3]\\). And \\(Z\\) is clamped to \\([q_{\min}, q_{\max}]\\) so that it is itself a valid code. With \\(q_{\min} = 0\\), as for unsigned formats, the formula reduces to \\(Z = \mathrm{round}(-r_{\min}/S)\\); the general form is needed for signed formats.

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

The table illustrates three effects. First, the two in-range errors at the endpoints are equal, 0.00745, because rounding \\(Z\\) from 79.257 to 79 shifted the entire grid by \\(0.257\\) steps. The reconstructed grid covers \\([-2.29255, 5.10745]\\) where \\([-2.3, 5.1]\\) was requested. This **endpoint shift** is the price of placing zero exactly on a code, and it is never larger than half a step. Second, 6.0 lies outside the range and saturates at code 255, with an error about sixty times the largest possible in-range error of half a step. Third, 1.50 and 1.51 share a code, the many-to-one collapse in action.

> **Note:** The quotient \\(3.7 / S\\) equals exactly 127.5 in real arithmetic. In FP64 it evaluates to exactly 127.5 when \\(S\\) is computed as 7.4/255, and round half to even sends it to the even neighbour 128; a quantizer that rounded ties downward would produce code 206. Computed as (5.1 − (−2.3))/255, as Listing 4.1 does, \\(S\\) differs in its last bit and the quotient becomes 127.50000000000001, which rounds to 128 under any mode, as does the FP32 value 127.50001. Exact ties in \\(r/S\\) are sensitive to the rounding mode and to the last bit of \\(S\\), which is one reason two implementations of the same quantizer can disagree on a handful of codes.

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
    return alpha / q_max, 0                            # codes in [-q_max, q_max]

def quantize(r, S, Z, q_min, q_max):
    return np.clip(np.rint(r / S) + Z, q_min, q_max).astype(np.int32)

def dequantize(q, S, Z):
    return S * (q.astype(np.float64) - Z)

S, Z = affine_qparams(-2.3, 5.1)                       # 0.0290196, 79
r = np.array([0.0, 3.7, -2.3, 5.1, 6.0, 1.50, 1.51])
q = quantize(r, S, Z, 0, 255)                          # [79 207 0 255 255 131 131]
print(q, dequantize(q, S, Z))
```

*Listing 4.1 — Affine and symmetric quantization parameters, quantize and dequantize. The full file adds input validation, the degenerate all-zero range and the full-range symmetric variant. Full code: `code/ch04/affine_quant.py`.*

## Exact Zero

The running example mapped 0.0 to code 79 and reconstructed it as exactly 0.0. The invariant follows from the construction. For any \\(S\\) and any integer \\(Z\\) inside the code range,

\\[
r = 0 \ \Longrightarrow\ q = \mathrm{round}(0/S) + Z = Z \ \Longrightarrow\ \hat r = S(Z - Z) = 0.
\\]

This chain is the **exact-zero invariant**: real zero quantizes to the zero-point, and the zero-point dequantizes to real zero, with no error. It holds because \\(Z\\) was rounded to an integer when the parameters were computed, which moved the whole grid by a fraction of a step so that one grid point lands on zero. The endpoint shift of the previous section is the visible side of the same adjustment.

Zero deserves this guarantee because neural networks produce and consume it in bulk, and an error in zero repeats wherever zero appears. Zero-padding is the clearest case. A convolution pads its input with zeros at the borders, and a quantized convolution pads with the code that represents zero. Suppose the grid of the running example were left endpoint-aligned, at \\(-2.3 + kS\\). The point nearest zero would then be \\(-2.3 + 79S \approx -0.00745\\), and every padded position would contribute \\(-0.00745\\) times its weight to the output. For a 3×3 convolution with 64 input channels, a corner output position has 5 × 64 = 320 padded taps. The error is identical for every input image and concentrated along the borders, a systematic distortion that the network never saw in training. With the zero-point, padding contributes exactly nothing.

The same reasoning covers the other places zero carries meaning. ReLU outputs zero for every negative input; in the quantized domain it becomes \\(\max(q, Z)\\), an exact integer operation only if zero is a code. Pruned weights, attention masks and zero-initialised buffers all rely on zero staying zero. The invariant also simplifies integer kernels: a zero activation contributes nothing to a sum once the zero-point is accounted for, so kernels can skip or pad freely.

The invariant guarantees exactly one thing: that zero itself is represented without error. Values near zero still round to neighbouring codes like any others, and the reconstructed endpoints move by up to half a step. Some older descriptions of quantization use a different form of the mapping, \\(\hat r = r_{\min} + qS\\), which keeps the endpoints exact and gives up exact zero. On a UINT8 grid over \\([-1, 1]\\) that form has no point at zero; its two nearest points are \\(\pm 0.0039\\). Every modern runtime uses the zero-point form.

## Asymmetric and Symmetric Quantization

The zero-point formula allows \\(Z\\) to be any code. Restricting it gives two families of mapping with different strengths.

### Asymmetric Quantization

**Asymmetric** (or affine) quantization lets \\(Z\\) take whatever value the range dictates, so the grid can sit off-centre and fit a lopsided range closely. The running example is asymmetric: 79 codes cover the negative part of \\([-2.3, 5.1]\\) and 176 cover the positive part, in proportion to their lengths. The case that motivates asymmetric quantization most strongly is a ReLU output, whose range is \\([0, r_{\max}]\\). On UINT8 the formula gives \\(Z = 0\\) and all 256 codes cover non-negative values; a ReLU6 output, for example, gets \\(S = 6/255 \approx 0.0235\\).

Asymmetric quantization works equally well with signed codes. For the range \\([-3, 2]\\) on INT8, \\(S = 5/255 \approx 0.0196\\) and

\\[
Z = \mathrm{round}\left(-128 - \frac{-3}{5/255}\right) = \mathrm{round}(-128 + 153) = 25,
\\]

so code 25 represents zero, 153 codes cover \\([-3, 0)\\) and 102 codes cover \\((0, 2]\\).

### Symmetric Quantization

**Symmetric** quantization centres the grid on zero. It takes the largest magnitude in the range, \\(\alpha = \max(\lvert r_{\min} \rvert, \lvert r_{\max} \rvert)\\), quantizes over \\([-\alpha, \alpha]\\), and on a signed format fixes \\(Z = 0\\). In Part I, \\(\alpha\\) always denotes such a range magnitude; Appendix C lists the other meanings the symbol takes in later chapters. The common convention uses the **restricted range** \\([-127, 127]\\) for INT8 and sets

\\[
S = \frac{\alpha}{127}, \qquad Z = 0.
\\]

Restricting the range gives up code −128 so that the grid is exactly symmetric: every representable value has a representable negation, and the largest magnitude \\(\alpha\\) maps to \\(\pm 127\\). It also removes the largest product of two INT8 codes, \\((-128) \times (-128) = 16{,}384\\); two such products sum to 32,768, one past the INT16 maximum, which breaks kernels that add pairs of products in 16-bit registers, a corner case Chapter 7 examines. Some frameworks instead use the full range \\([-128, 127]\\) with \\(S = 2\alpha/255\\), which gains a fraction of a percent in resolution and loses exact symmetry. For INT4 the restricted range is \\([-7, 7]\\) with \\(S = \alpha/7\\).

With \\(Z = 0\\), quantization reduces to \\(q = \mathrm{clamp}(\mathrm{round}(r/S), -127, 127)\\) and dequantization to \\(\hat r = Sq\\), a pure scaling. The general zero-point formula agrees: with \\(q_{\min} = -127\\) and \\(S = \alpha/127\\), it gives \\(Z = \mathrm{round}(-127 + \alpha/S) = 0\\).

### Signedness and Symmetry Are Separate Choices

Two decisions are easy to conflate. The first is **signedness**: which integers the codes denote, \\([0, 255]\\) for UINT8 or \\([-128, 127]\\) for INT8. Both offer 256 codes. The second is **symmetry**: whether the real-valued grid is centred on zero. Signed codes pair naturally with symmetric grids because \\(Z = 0\\) then sits in the middle of the code range, and unsigned codes pair naturally with non-negative data because \\(Z = 0\\) then sits at the bottom. Neither pairing is required.

The INT8 example over \\([-3, 2]\\) was asymmetric with signed codes. A symmetric grid on unsigned codes is also possible: for \\([-5.1, 5.1]\\) on UINT8, \\(S = 10.2/255 = 0.04\\) and \\(Z = \mathrm{round}(5.1/0.04) = \mathrm{round}(127.5) = 128\\), so code 128 represents zero and the grid is centred on it. The quotient here is an exact tie, and round half to even resolves it to 128; frameworks that offer symmetric UINT8 set \\(Z = 128\\) directly and do not depend on the tie. Symmetric quantization therefore means \\(Z\\) sits at the centre of the code range: 0 for signed formats and 128 for UINT8. Some hardware supports only unsigned or only signed operands, and toolchains convert between the two by adding or subtracting 128 from both the codes and the zero-point, which leaves every reconstructed value unchanged.

### Comparing the Two on the Running Example

For the running example, symmetric quantization sets \\(\alpha = 5.1\\) and \\(S = 5.1/127 \approx 0.0401575\\), about 1.38 times the asymmetric step of 0.0290196. The grid now spans \\([-5.1, 5.1]\\), but no data lies below −2.3. The codes from −127 to −58, 70 of the 255 in use, cover \\([-5.1, -2.3)\\) and never occur, so about 27% of the grid is spent on empty range.

| Real value | Asymmetric code | Asymmetric \\(\hat r\\) | Error | Symmetric code | Symmetric \\(\hat r\\) | Error |
|---|---|---|---|---|---|---|
| 0.5 | 96 | 0.49333 | 0.00667 | 12 | 0.48189 | 0.01811 |
| 1.5 | 131 | 1.50902 | 0.00902 | 37 | 1.48583 | 0.01417 |
| 3.0 | 182 | 2.98902 | 0.01098 | 75 | 3.01181 | 0.01181 |

On these three values the asymmetric errors are smaller, but by varying margins: nearly a factor of three for 0.5 and only 7% for 3.0. Individual errors depend on where each value happens to fall relative to the nearest grid point, so three values cannot establish which scheme is more accurate, and different values could reverse any single comparison. What holds systematically is the step size. Chapter 6 shows that the typical rounding error of in-range values is proportional to the step, so across many values the symmetric grid's error is about 1.38 times larger for this range. For a range that is already nearly symmetric about zero, the two schemes give almost the same step and the difference vanishes.

### Why Weights Are Symmetric

Symmetric quantization would be a poor choice if resolution were the only concern. Its advantage lies in the arithmetic. A linear layer computes dot products of weights and activations, and with dequantized operands each dot product is

\\[
\sum_{k} \hat w_k \hat x_k = S_w S_x \sum_{k} (q_{w,k} - Z_w)(q_{x,k} - Z_x),
\\]

where the subscripts \\(w\\) and \\(x\\) mark the weight and activation parameters. Expanding the product inside the sum yields the integer dot product of the codes plus three terms involving the zero-points. Chapter 7 derives all four terms and shows how kernels compute them; the point here is which of them survive. When \\(Z_w = 0\\), two correction terms vanish and only \\(Z_x \sum_k q_{w,k}\\) remains. That sum depends only on the weights, so it is computed once per output channel when the model is prepared and folded into the bias, and the runtime kernel computes a pure integer dot product.

When \\(Z_w \ne 0\\), the term \\(Z_w \sum_k q_{x,k}\\) depends on the activations and must be computed at run time. Its arithmetic cost is modest: the sum of activation codes is computed once per input row and shared by every output channel, so it adds \\(K\\) additions per row against the \\(K \times N\\) multiply-accumulates of a layer with \\(K\\) inputs and \\(N\\) outputs, plus one multiply-add per output. For a 4096 × 4096 layer that is about 0.05% more arithmetic. The larger cost is structural. The kernel needs an extra reduction pass over the activations and an extra term in its epilogue, the code that finishes each output after the main loop (Chapter 10), and the fast paths of many libraries and accelerators are written for \\(Z_w = 0\\) only.

Weights also fit symmetric grids naturally. Trained weight tensors are roughly centred on zero, so \\(\lvert r_{\min} \rvert\\) and \\(r_{\max}\\) are close and the symmetric grid wastes little range. Activations are often lopsided, as ReLU outputs are, so asymmetric grids suit them better. The resulting pairing, symmetric weights with asymmetric activations, is the most common configuration in integer inference. Some stacks choose symmetric activations as well, accepting a coarser activation grid in exchange for a kernel with no correction terms at all.

| Toolchain (default INT8 path) | Activations | Weights |
|---|---|---|
| PyTorch eager/FX, x86 and ARM backends | UINT8, asymmetric | INT8, symmetric |
| TensorFlow Lite / LiteRT | INT8, asymmetric | INT8, symmetric, restricted range [−127, 127] |
| ONNX Runtime static quantization | INT8, asymmetric by default, configurable | INT8, symmetric, per-tensor unless per-channel is requested |
| TensorRT | INT8, symmetric | INT8, symmetric |
| vLLM W8A8 INT8 | INT8, symmetric by default (asymmetric optional) | INT8, symmetric |

The table lists the default schemes of widely used toolchains as of this writing; versions change defaults, so check the documentation of the version in use. TensorRT and vLLM quantize activations symmetrically, which simplifies their kernels; PyTorch, TensorFlow Lite and ONNX Runtime keep asymmetric activations. Appendix A profiles these tools further.

## Quantization Parameters Are a Contract

Once \\(S\\) and \\(Z\\) are chosen for a tensor, they become part of its type. The scale is stored as a floating-point number, the zero-point as an integer of the same type as the codes, and both travel with the tensor in the model file: ONNX attaches them to `QuantizeLinear` and `DequantizeLinear` nodes, TensorFlow Lite stores them in each tensor's quantization field, and compilers carry them in the IR type of every value (Chapter 8). Every kernel that reads the tensor interprets its codes through exactly these numbers.

That makes the parameters a contract. A kernel that reads code 200 under the wrong zero-point, or applies the scale of a neighbouring tensor, produces numbers that look plausible and are wrong, with no error raised. The parameters also bind the producer: a convolution whose output is declared to have scale \\(S_y\\) and zero-point \\(Z_y\\) must convert its internal results to that grid before writing, which is the requantization step of Chapter 9.

When the parameters are fixed matters as much as their values. In **static quantization**, the scale and zero-point of every activation are fixed before deployment, typically from calibration (Chapter 12), and compiled into the model. In **dynamic quantization**, activation parameters are computed at run time from each input's observed range, at the cost of a reduction pass per tensor; Chapter 15 covers it. Weight parameters are fixed in both cases, because weights do not change after deployment. Either way, a tensor in a quantized model carries codes plus a contract for reading them.

## Summary

The affine mapping represents a uniform grid with a scale \\(S = (r_{\max} - r_{\min})/(q_{\max} - q_{\min})\\) and an integer zero-point \\(Z = \mathrm{round}(q_{\min} - r_{\min}/S)\\), computed from a range that is first extended to contain zero. Quantization is \\(q = \mathrm{clamp}(\mathrm{round}(r/S) + Z, q_{\min}, q_{\max})\\) and dequantization is \\(\hat r = S(q - Z)\\). The mapping is many-to-one. For the running example \\([-2.3, 5.1]\\) on UINT8, \\(S \approx 0.0290196\\), \\(Z = 79\\), and the reconstructed range shifts slightly to \\([-2.29255, 5.10745]\\).

Rounding \\(Z\\) to an integer guarantees the exact-zero invariant: real zero maps to code \\(Z\\) and back to exactly zero. Zero-padding, ReLU, sparsity and masking all depend on it, and the endpoint shift is its cost. Asymmetric quantization lets \\(Z\\) float to fit lopsided ranges; symmetric quantization fixes the grid's centre at zero, with \\(S = \alpha/127\\) on the restricted INT8 range, or \\(Z = 128\\) on UINT8. Signedness and symmetry are independent choices.

Symmetric weights remove the activation-dependent correction term from integer dot products, which is why most toolchains pair symmetric weights with asymmetric activations and some use symmetric activations too. The parameters, once chosen, are a contract that every consumer of the tensor depends on, fixed ahead of time in static quantization and computed per input in dynamic quantization. So far every tensor has had a single scale and zero-point. Chapter 5 asks how many parameter pairs a tensor should carry, and shows that giving each channel, token or group its own scale is the most effective tool for the range–resolution trade-off.

## Further Reading

- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- Wu, H., Judd, P., Zhang, X., Isaev, M., Micikevicius, P. (2020). *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*. arXiv:2004.09602.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
- ONNX. *QuantizeLinear and DequantizeLinear Operator Specifications*.
