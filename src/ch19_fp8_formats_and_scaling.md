# Chapter 19: FP8 Formats and Scaling

Chapter 18 reshaped the tensors of a transformer layer so that they fit a uniform integer grid: SmoothQuant moved outlier range into the weights, and rotations spread it across channels. This chapter takes the other route and changes the grid. An 8-bit floating-point format spends its 256 codes geometrically, with a fixed number of codes per power of two, so a value of 0.01 and a value of 60 in the same tensor both receive about the same relative precision. Heavy-tailed activations, which defeat per-tensor INT8, become manageable without any transformation of the model.

FP8 is still quantization. Its grid is finite and its range is bounded, so every FP8 tensor needs a scale, chosen with the same care as an INT8 scale, and most of the engineering effort around FP8 is in that choice. Chapter 2 introduced the sign, exponent and mantissa fields and previewed FP8 in one paragraph. This chapter defines the two FP8 encodings exactly, including the two incompatible variants of each that ship in hardware, compares FP8 and INT8 on the same tensors, and then develops the scaling recipes: per-tensor amax scaling, delayed and current scaling, per-row and block-wise scales, and the microscaling formats MXFP8, MXFP4 and NVFP4. It ends with casting and rounding rules, FP8 inference and FP8 training. After this chapter you can encode and decode FP8 by hand, choose a scaling granularity for a given tensor, and read an FP8 checkpoint's scale metadata correctly.

## The FP8 Formats

An FP8 value packs a sign bit, an exponent field of \\(E\\) bits and a mantissa field of \\(M\\) bits into one byte, with \\(1 + E + M = 8\\). As in Chapter 2, the exponent selects a power-of-two interval (a binade) and the mantissa selects one of \\(2^M\\) evenly spaced points inside it. Two splits are standard: **E4M3** (4 exponent bits, 3 mantissa bits) and **E5M2** (5 and 2). The Open Compute Project (OCP) published both in its 8-bit floating-point specification (OFP8), which grew out of a joint NVIDIA, Arm and Intel proposal, and NVIDIA's Ada, Hopper and Blackwell GPUs implement that specification.

### E4M3

E4M3 uses an exponent bias of 7. For sign \\(s\\), exponent field \\(e\\) and mantissa field \\(m\\) (an integer from 0 to 7), the value is

\\[
v = \begin{cases} (-1)^s \cdot 2^{e-7} \cdot \left(1 + \dfrac{m}{8}\right) & 1 \le e \le 15 \text{ (normal)} \\\\ (-1)^s \cdot 2^{-6} \cdot \dfrac{m}{8} & e = 0 \text{ (subnormal)} \end{cases}
\\]

E4M3 departs from the IEEE 754 pattern in one respect. IEEE formats reserve the whole top exponent for infinity and NaN. E4M3 reserves only the single pattern \\(e = 15, m = 7\\) (bits S.1111.111) for NaN, has no infinity, and uses the rest of the top binade for ordinary numbers. The largest finite value is therefore \\(e = 15, m = 6\\):

\\[
v_{\max} = 2^{15-7} \cdot \left(1 + \tfrac{6}{8}\right) = 2^8 \cdot 1.75 = 448 .
\\]

The smallest normal value is \\(2^{-6} = 0.015625\\), and the smallest subnormal is \\(2^{-6} \cdot \tfrac18 = 2^{-9} \approx 0.00195\\). Of the 256 bit patterns, 2 are NaN (positive and negative), leaving **254 finite codes**. Two of those are +0 and −0, so E4M3 represents 253 distinct real values. This variant is named **E4M3FN** in software (for "finite", meaning no infinity), for example `torch.float8_e4m3fn`.

### E5M2

E5M2 uses a bias of 15 and follows IEEE 754 conventions exactly: it is the top byte of an FP16 number. The exponent pattern 11111 is reserved, with mantissa 00 meaning ±infinity and the three other mantissas meaning NaN. The largest finite value is \\(2^{30-15} \cdot 1.75 = 57{,}344\\), the smallest normal value is \\(2^{-14}\\), and the smallest subnormal is \\(2^{-16} \approx 1.5 \times 10^{-5}\\). Reserving 2 infinities and 6 NaN patterns leaves **248 finite codes**. E5M2 trades one bit of precision for a maximum 128 times larger and a smallest subnormal 128 times smaller than E4M3's, which suits gradients.

### E4M3FN and E4M3FNUZ

A second FP8 family exists in shipping hardware. Graphcore proposed it, and AMD's MI300 accelerators implement it. Its variants are called **FNUZ**: finite, with no negative zero. The bit pattern 0x80, which would be −0, is the only NaN. No code is reserved for infinity, and the exponent bias is one larger than in the OCP formats. The table compares all four formats; the values were enumerated programmatically from the bit definitions.

| Property | E4M3FN (OCP, NVIDIA) | E4M3FNUZ (AMD MI300, Graphcore) | E5M2 (OCP, NVIDIA) | E5M2FNUZ (AMD MI300, Graphcore) |
|---|---|---|---|---|
| Exponent bias | 7 | 8 | 15 | 16 |
| Infinity | none | none | ±∞ (S.11111.00) | none |
| NaN encodings | S.1111.111 (2 codes) | 0x80 only | S.11111.01/10/11 (6 codes) | 0x80 only |
| Negative zero | yes | no | yes | no |
| Largest finite value | 448 | 240 | 57,344 | 57,344 |
| Smallest normal | \\(2^{-6}\\) | \\(2^{-7}\\) | \\(2^{-14}\\) | \\(2^{-15}\\) |
| Smallest subnormal | \\(2^{-9}\\) | \\(2^{-10}\\) | \\(2^{-16}\\) | \\(2^{-17}\\) |
| Finite codes | 254 | 255 | 248 | 255 |
| PyTorch dtype | `float8_e4m3fn` | `float8_e4m3fnuz` | `float8_e5m2` | `float8_e5m2fnuz` |

The table shows that the E4M3 variants differ in range by almost a factor of two. Because the FNUZ bias is one larger, any E4M3FN bit pattern reinterpreted as E4M3FNUZ decodes to exactly half its value, except for the patterns that have no counterpart. Runtimes that load an FN checkpoint on MI300 use this: they reinterpret the weight bytes, replace 0x80 (−0 in FN, NaN in FNUZ) by 0x00, and double every scale. A value of 448 in FN becomes 224 in FNUZ, within its range. The reverse direction needs care: the FNUZ codes with \\(e = 15, m = 7\\) (magnitude 240 in FNUZ) are NaN patterns in FN and must be re-encoded. A compiler or runtime that assumes the wrong maximum (448 against 240) computes scales that overflow or waste a binade. AMD's newer CDNA 4 accelerators (MI350 series) implement the OCP formats. Intel's Gaudi 2 has a third E4M3 behaviour: it reserves the whole top exponent for special values, as IEEE formats do, which limits E4M3 to ±240 with the OCP bias; Gaudi 3 uses the top binade for normal numbers and reaches ±448.

> **Note:** The OCP Microscaling (MX) specification, covered in Section "Microscaling: MXFP8, MXFP6 and MXFP4", uses the same OCP E4M3 and E5M2 element encodings and adds shared block scales on top of them.

### The Shape of the Grid

Each binade of E4M3 holds 8 values, so the step size doubles at every power of two. The table lists representative binades.

| Exponent field \\(e\\) | Value range | Step |
|---|---|---|
| 0 (subnormal) | [0, 0.0156) | 0.00195 |
| 1 | [0.0156, 0.0313) | 0.00195 |
| 4 | [0.125, 0.25) | 0.0156 |
| 5 | [0.25, 0.5) | 0.0313 |
| 7 | [1, 2) | 0.125 |
| 10 | [8, 16) | 1 |
| 12 | [32, 64) | 4 |
| 15 | [256, 448] | 32 |

Inside a binade the spacing is uniform; across binades it is geometric. The relative rounding error of a normal value is therefore at most half a step divided by the bottom of the binade, \\(2^{-4} = 6.25\\%\\), for every magnitude from 0.0156 to 448. For E5M2 the bound is \\(2^{-3} = 12.5\\%\\). Some worked points: 1.0625 is not an E4M3 value (the neighbours of 1.0 are 0.9375 and 1.125); 0.91 rounds to 0.9375; 0.352 lies in [0.25, 0.5) with step 0.03125 and rounds to 0.34375, an error of 0.00825.

```text
 INT8, absmax 3.5, step 0.0276 (uniform)
 |||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||
 E4M3, scale 1/128, max 3.5 (8 points per binade: steps 0.25, 0.125, 0.0625, ...)
 ||||||||||||| ||| ||| |  |  | | |  |  | |    |    |    |    |    |    |
 +---------+---------+---------+---------+---------+---------+---------+
 0        0.5       1.0       1.5       2.0       2.5       3.0       3.5
```

*Figure 19.1 — Code positions of INT8 and of E4M3 scaled to the same maximum, one character per 0.05. E4M3 is denser below 0.5 (95 positive codes lie below 0.25 and merge into the solid bar) and sparser above 2.*

Listing 19.1 decodes and encodes E4M3FN at the bit level. The encoder rounds to nearest with ties to even and either saturates at ±448 or follows the OCP non-saturating rule, under which any value that rounds beyond 448 becomes NaN. It agrees bit for bit with PyTorch's `float8_e4m3fn` conversion on every value up to 464, including all grid points and all midpoints between them.

```python
import numpy as np

def e4m3_decode(b):
    b = np.asarray(b, dtype=np.uint8).astype(np.int32)
    s, e, m = b >> 7, (b >> 3) & 0xF, b & 0x7
    v = np.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * 2.0**(e - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)        # S.1111.111 = NaN
    return np.where(s == 1, -v, v)

_VALS = e4m3_decode(np.arange(127, dtype=np.uint8))       # codes 0..126, ascending

def e4m3_encode(x, saturate=True):
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 448.0) if saturate else np.abs(x)
    i = np.clip(np.searchsorted(_VALS, a), 1, 126)
    lo, hi = _VALS[i - 1], _VALS[i]
    up = (a - lo > hi - a) | ((a - lo == hi - a) & (i % 2 == 0))   # ties to even
    code = np.where(up, i, i - 1).astype(np.uint8)
    code = np.where(a > 464.0, 0x7F, code)                 # rounds past 448 -> NaN
    code = np.where(np.isnan(a), 0x7F, code)               # NaN stays NaN
    return code | (np.signbit(x).astype(np.uint8) << 7)
```

*Listing 19.1 — Bit-level E4M3FN decode and round-to-nearest-even encode. Full code: `code/ch19/fp8_e4m3.py`.*

## FP8 and INT8 on the Same Tensor

The geometric grid wins or loses depending on the tensor's shape. Consider a 16-element activation slice with fifteen values in \\([-1.1, 1.1]\\) and one outlier of 60.0 (illustrative):

\\[
X = [0.12, -0.34, 0.08, 0.91, -0.22, 0.45, -0.67, 1.03, 0.15, -0.28, 0.53, -0.11, 0.77, -0.39, 0.62, 60.0].
\\]

Quantize it per tensor in two ways, each scaled so the absmax lands on the top code: symmetric INT8 with \\(S = 60/127 = 0.472\\), and E4M3 with scale \\(60/448 = 0.134\\) (the scale computation is the subject of the next section). The table shows a selection.

| Value | INT8 reconstruction (error) | E4M3 reconstruction (error) |
|---|---|---|
| 0.12 | 0.000 (0.120) | 0.117 (0.003) |
| −0.34 | −0.472 (0.132) | −0.335 (0.005) |
| 0.08 | 0.000 (0.080) | 0.084 (0.004) |
| 0.91 | 0.945 (0.035) | 0.938 (0.028) |
| −0.67 | −0.472 (0.198) | −0.670 (0.000) |
| 1.03 | 0.945 (0.085) | 1.004 (0.026) |
| 60.0 | 60.000 (0.000) | 60.000 (0.000) |

Over the fifteen ordinary values the mean absolute error is 0.120 for INT8 and 0.011 for E4M3. The reason is visible in the code counts: INT8 has 5 codes inside \\([-1.1, 1.1]\\) (−2 to 2), while the scaled E4M3 grid has 161 of its 253 values there. The outlier stretches the INT8 grid uniformly and the E4M3 grid only by adding binades at the top.

The comparison reverses for compact tensors. Near its maximum, E4M3 has a step of 32 out of 448, or \\(1/14\\) of the absmax, while INT8 has \\(1/127\\). A tensor whose values fill its range evenly is better served by INT8. The table measures this with the SQNR metric of Chapter 6 on four synthetic distributions of one million values each (illustrative), all with per-tensor absmax scaling.

| Distribution | absmax / std | INT8 SQNR | E4M3 SQNR |
|---|---|---|---|
| Uniform on [−1, 1] | 1.7 | 48.1 dB | 31.9 dB |
| Gaussian | 5.4 | 38.3 dB | 31.5 dB |
| Student-t, 3 degrees of freedom | 92 | 13.6 dB | 31.6 dB |
| Gaussian with 0.1% outliers at 30× | 70 | 15.9 dB | 31.6 dB |

E4M3's SQNR is almost constant at about 31.6 dB, because its relative error does not depend on where a value sits in the range. INT8's SQNR depends on the ratio of absmax to typical value and falls by about 6 dB for every doubling of that ratio. INT8 wins on bounded and Gaussian tensors, which includes most weights and post-ReLU CNN activations; E4M3 wins on heavy-tailed tensors such as raw transformer activations. Both formats need native hardware: an INT8 unit cannot execute FP8 arithmetic, and the reverse holds as well (Chapter 11).

## Scaling FP8 Tensors

### The Scale Factor

FP8 has a fixed range, ±448 for E4M3, and values outside it overflow. It also has a fixed bottom, \\(2^{-9}\\), below which values flush to zero, and between \\(2^{-9}\\) and \\(2^{-6}\\) its subnormals carry fewer significant bits. A tensor whose values are around \\(10^{-3}\\), such as many gradients, loses most of its precision cast directly, and a tensor with values in the thousands overflows. A **scale** maps the tensor into the format's useful range:

\\[
x_{\text{fp8}} = \mathrm{cast}\!\left(\frac{x}{s}\right), \qquad \hat x = s \cdot x_{\text{fp8}}, \qquad s = \frac{\mathrm{amax}(x)}{448} .
\\]

This is absmax scaling from Chapter 5 with 448 in place of 127: the largest magnitude lands on the largest finite code. For E5M2 the divisor is 57,344. There is no zero-point; FP8 is symmetric by construction. In the matrix multiplication \\(Y = XW^\top\\) with per-tensor scales \\(s_x\\) and \\(s_w\\), the tensor core multiplies the FP8 operands, accumulates in higher precision, and the epilogue multiplies by \\(s_x s_w\\), exactly as in the INT8 case of Chapter 10. Libraries store either \\(s\\) (the dequantization scale, as here) or \\(1/s\\); a checkpoint's metadata says which, and mixing them up produces outputs off by a factor of \\(s^2\\).

Because the FP8 grid is geometric, the exact value of \\(s\\) matters less than in INT8. Doubling \\(s\\) shifts every value down one binade, costs at most one binade at the bottom of the range, and leaves the relative step of every other value unchanged. In INT8 the same change doubles the step of every value. What matters is that the tensor's dynamic range, the ratio of its largest to its smallest important value, fits inside the format's: \\(448 / 2^{-6} \approx 28{,}700\\) for E4M3 normals and \\(57{,}344 / 2^{-14} \approx 9.4 \times 10^8\\) for E5M2. When a tensor's dynamic range exceeds the format's, a single scale cannot serve it, and the granularity must become finer.

Scales are either **static**, calibrated offline as in Chapter 12 and stored with the model, or **dynamic**, computed from the tensor at runtime as in Chapter 15. FP8 inference typically uses static per-tensor scales for weights and either static or dynamic scales for activations.

### Delayed and Current Scaling

Dynamic scaling needs the amax of a tensor before it can cast the tensor, which requires an extra pass over the data: a reduction to find the amax, then the scaled cast. Training frameworks introduced two ways to manage this cost.

**Current scaling** pays it. The kernel that produces the tensor, or a separate reduction, computes the amax of the current tensor, and the cast uses it. The scale is always correct, and the extra memory pass costs time, especially for large activations.

**Delayed scaling** avoids it. Each FP8 tensor keeps a short history of the amax values observed in previous iterations. The scale for the current iteration comes from that history (typically its maximum), and the amax of the current tensor is recorded as a by-product of the cast for use in later iterations. The cast and the amax reduction then fuse into one pass. The risk is that the current tensor exceeds the history. With a history maximum of 40, the scale is \\(40/448 = 0.0893\\). A new value of 55 maps to \\(55/0.0893 = 616\\), beyond 448; a saturating cast clamps it to 448 and reconstructs 40.0, and a non-saturating cast produces NaN. NVIDIA's Transformer Engine introduced delayed scaling for Hopper training and has since added current-scaling and block-scaling recipes; training stacks that need robustness to sudden activation spikes prefer current scaling.

### Granularity: Per-Tensor, Per-Row and Block-Wise

The granularities of Chapter 5 apply to FP8 unchanged. **Per-tensor** scaling is the cheapest and the default on Hopper. **Per-row** scaling uses one scale per token for activations and one per output channel for weights; both follow the axis rule of Chapter 5, factor out of the GEMM and are applied in the epilogue as an outer product, exactly as for INT8. Per-row FP8 is a common W8A8-FP8 inference configuration.

**Block-wise** scaling goes further and assigns scales to tiles along the summation axis. DeepSeek-V3, trained in FP8, scaled activations in 1×128 tiles (one scale per token per 128 channels) and weights in 128×128 blocks. The axis rule of Chapter 5 states that a scale which varies along the summation index cannot be factored out of a dot product. Block scaling sidesteps this by giving every 128-wide block of the summation its own partial accumulation: the kernel computes the FP8 partial product of one block, multiplies it by the product of the activation tile scale and the weight block scale, and adds it to an FP32 accumulator. The epilogue no longer applies the scales; the main loop does, once per block. The extra multiply per block is cheap, and the tile structure matches how GEMM kernels already stage data in 128-wide pieces.

Block scaling also addresses a precision problem in the accumulator. On Hopper, the FP8 tensor-core accumulator keeps only about 14 bits of precision, fewer than FP32, so long dot products lose low-order bits of the partial sum. DeepSeek-V3 promotes each block's partial sum into a full FP32 register on the CUDA cores every 128 elements of the reduction, which bounds the error, and the block scales are applied during that promotion at no extra cost. Listing 19.2 implements per-tensor and block-wise E4M3 scaling with one function.

```python
import torch
E4M3_MAX = 448.0

def quantize_fp8(x, block=None, eps=1e-12):
    """Return (xq, scale) with x ~= xq.float() * scale, broadcast per tile.
    block=None: one scale per tensor; block=(br, bc): one scale per tile,
    e.g. (1, 128) for activations and (128, 128) for weights."""
    R, C = x.shape
    br, bc = block or (R, C)
    t = x.float().reshape(R // br, br, C // bc, bc)    # requires R % br == C % bc == 0
    amax = t.abs().amax(dim=(1, 3), keepdim=True)
    scale = (amax / E4M3_MAX).clamp(min=eps)
    xq = (t / scale).clamp(-E4M3_MAX, E4M3_MAX)        # saturate: a plain cast gives NaN
    return xq.to(torch.float8_e4m3fn).reshape(R, C), scale.reshape(R // br, C // bc)

def dequantize_fp8(xq, scale):
    R, C = xq.shape
    nr, nc = scale.shape
    t = xq.float().reshape(nr, R // nr, nc, C // nc) * scale[:, None, :, None]
    return t.reshape(R, C)
```

*Listing 19.2 — Per-tensor and block-wise E4M3 quantization with saturating cast. Full code: `code/ch19/fp8_scaling.py`.*

### Microscaling: MXFP8, MXFP6 and MXFP4

The OCP **Microscaling (MX)** specification standardizes block scaling at a much finer granularity and puts it into the data format. An MX block holds 32 elements and one shared scale. The scale is an **E8M0** value: 8 exponent bits, no sign and no mantissa, so it encodes only powers of two from \\(2^{-127}\\) to \\(2^{127}\\) (bias 127, with 0xFF reserved for NaN). Multiplying by a power of two is an exponent addition, which keeps the hardware simple. The element types define the format names:

- **MXFP8**: E4M3 or E5M2 elements, 8.25 bits per element including the shared scale;
- **MXFP6**: E3M2 or E2M3 elements, 6.25 bits per element;
- **MXFP4**: E2M1 elements, 4.25 bits per element;
- **MXINT8**: 8-bit integer elements.

The FP4 element E2M1 has only eight magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Its dynamic range, 6/0.5 = 12, is so small that per-tensor scaling cannot work; only a scale per small block makes FP4 usable. The specification sets the block scale from the block's amax and the largest exponent of the element type (\\(e_{\max} = 2\\) for E2M1, because \\(6 = 1.5 \cdot 2^2\\)):

\\[
X = 2^{\lfloor \log_2 \mathrm{amax} \rfloor - e_{\max}} .
\\]

The power-of-two constraint makes the fit coarse. Take an 8-element excerpt of a block (illustrative): \\([0.12, -0.5, 2.3, 7.5, -1.1, 0.03, 3.9, -6.2]\\). The amax 7.5 gives \\(\lfloor \log_2 7.5\rfloor = 2\\) and \\(X = 2^0 = 1\\). Divided by 1 and rounded to E2M1, the block becomes \\([0, -0.5, 2, 6, -1, 0, 4, -6]\\). The value 7.5 exceeds the element maximum of 6 and is clipped to 6, an error of 1.5. The mean squared error over the eight values is 0.302. Because \\(X\\) can only be a power of two, a block's amax lands anywhere between \\(4X\\) and \\(8X\\): values between \\(6X\\) and \\(8X\\) clip, and a block whose amax is just above \\(4X\\) leaves the top element value 6 unused. Some implementations round the exponent up instead, which avoids clipping and gives up resolution.

### NVFP4

NVIDIA's Blackwell GPUs add **NVFP4**, a variant designed to fit block scales more tightly. It uses the same E2M1 elements, blocks of 16 elements, and an E4M3 block scale in place of E8M0, so the scale has three mantissa bits and can match the block's amax closely. A second, per-tensor FP32 scale brings the whole tensor into the range of the E4M3 block scales: with a tensor amax \\(A\\), the global scale is \\(A/(6 \cdot 448)\\), and each block's E4M3 scale is its own amax divided by 6, expressed in units of the global scale. Storage is 4.5 bits per element.

On the same excerpt the block scale is \\(7.5/6 = 1.25\\), exactly representable in E4M3. The scaled values \\([0.096, -0.4, 1.84, 6.0, -0.88, 0.024, 3.12, -4.96]\\) round to \\([0, -0.5, 2, 6, -1, 0, 3, -4]\\) and reconstruct to \\([0, -0.625, 2.5, 7.5, -1.25, 0, 3.75, -5.0]\\). The outlier 7.5 is now exact, and the mean squared error falls to 0.194. The largest remaining error, 1.2 on −6.2, comes from the E2M1 gap between 4 and 6, which is 2.5 wide at this scale. With so few levels per element, the tight scale and the smaller block are worth their extra 0.25 bits per element. Blackwell tensor cores execute MXFP8, MXFP6, MXFP4 and NVFP4 natively, applying the block scales inside the matrix instruction.

## Casting and Rounding

### Saturating and Non-Saturating Casts

The OCP specification defines two overflow behaviours for conversion to FP8. A **saturating** cast clamps any value beyond the largest finite number to ±448 (E4M3) or ±57,344 (E5M2). A **non-saturating** cast turns such values into NaN for E4M3 and into infinity for E5M2. Saturation keeps a training step or an inference request alive after an unexpected spike, at the cost of a large error on that value; non-saturation makes the overflow visible.

Different software layers choose differently, so the behaviour must be checked. PyTorch's `.to(torch.float8_e4m3fn)` is non-saturating: values that round beyond 448 become NaN (500.0 and −600.0 both do), and `.to(torch.float8_e5m2)` turns 70,000 into infinity. Quantization libraries therefore clamp before casting, as Listing 19.2 does. CUDA's conversion intrinsics take an explicit saturation argument, and tensor-core epilogues that write FP8 outputs usually saturate. A NaN that appears in an FP8 model and nowhere in its BF16 counterpart is almost always an unclamped cast after a scale that was too small, the Numerical Overflow pattern of Chapter 16.

### Round-to-Nearest and Stochastic Rounding

Casts to FP8 round to nearest with ties to even, the IEEE default from Chapter 2. For inference that is correct: it minimises the error of each value. For training, round-to-nearest has a bias problem at low precision. A weight update or gradient contribution smaller than half a step is rounded away every time, no matter how often it recurs, so small but consistent signals vanish. **Stochastic rounding** rounds up with probability equal to the fractional distance to the upper neighbour, so the expected value of the rounded number equals the input exactly. Over many steps the small contributions accumulate correctly on average. Stochastic rounding costs a random number per element and adds variance, so it is used where bias matters most: gradient casts in FP8 and FP4 training (NVFP4 training recipes apply it to gradients) and low-precision optimizer states. Forward-pass activations and weights use round-to-nearest.

## FP8 in Inference

FP8 inference on Hopper-class and newer GPUs is usually **W8A8-FP8**: E4M3 weights with per-tensor or per-output-channel scales computed offline, and E4M3 activations with static per-tensor scales from calibration or dynamic per-token scales. Because the format absorbs heavy tails, FP8 W8A8 on a model of the running example's class typically needs neither SmoothQuant nor rotation and stays close to BF16 accuracy, which is why it has become the default high-throughput serving configuration on hardware that supports it. Its benefit is the same as INT8 W8A8: prefill arithmetic runs at twice the BF16 tensor-core rate, and weight bytes halve.

Attention can use FP8 as well. FlashAttention-3 runs \\(QK^\top\\) and \\(PV\\) in FP8 with block scales on \\(Q\\), \\(K\\) and \\(V\\), keeps the softmax in FP32, and casts the probabilities \\(P\\) to FP8 for the second product; the geometric grid keeps the small probabilities that Chapter 17 showed UINT8 losing. It also applies a Hadamard rotation to \\(Q\\) and \\(K\\) to reduce the error of the FP8 casts, the technique of Chapter 18. The KV cache is commonly stored in E4M3 with per-tensor `k_scale` and `v_scale` factors per layer; Chapter 22 covers how those scales are calibrated.

## FP8 Training

FP8 training applies FP8 to the three GEMMs of each linear layer: the forward product, the gradient with respect to the input, and the gradient with respect to the weight. The recipe that Transformer Engine introduced on Hopper uses E4M3 for forward-pass tensors (weights and activations) and E5M2 for gradients, which span a wider range. Every FP8 tensor carries its own per-tensor scale from amax, managed by delayed or current scaling. These per-tensor scales replace the dynamic loss scaling of FP16 mixed-precision training: each tensor is moved into range individually, so no global loss multiplier is needed. DeepSeek-V3 showed a second recipe: E4M3 for all tensors, including gradients, made possible by the 1×128 and 128×128 block scales, which handle the gradients' dynamic range locally.

Several parts of the computation stay in higher precision. The **master weights**, the copy of the parameters that the optimizer updates, remain FP32, because individual updates are far smaller than one FP8 or BF16 step and would round away. The optimizer states (Adam's first and second moments) remain FP32 or BF16. GEMM outputs are written in BF16, and the accumulation inside each GEMM is promoted to FP32 as described for DeepSeek-V3. Normalization, softmax, the loss and the residual additions run in BF16 or FP32.

These choices set the real savings. With Adam in BF16 mixed precision, each parameter costs about 16 bytes (2 for BF16 weights, 2 for gradients, 4 for FP32 master weights and 8 for two FP32 moments), and FP8 training leaves those bytes unchanged; implementations often add a 1-byte FP8 weight copy. FP8 training therefore does not halve training memory. It speeds up the GEMMs, roughly doubling their throughput over BF16 on the same tensor cores, and it reduces the memory of activations saved for the backward pass when those are stored in FP8. Blackwell extends the same structure to MXFP8 block scaling and to NVFP4 training, where stochastic rounding of gradients and Hadamard rotations of the weight-gradient inputs become necessary.

## Hardware Support

FP8 requires native support in the matrix units; the formats are not emulated efficiently on INT8 or BF16 hardware. The table summarises current support.

| Platform | FP8 formats | Block-scaled formats |
|---|---|---|
| NVIDIA Ada (L4, L40S) and Hopper (H100, H200) | E4M3FN, E5M2 | software block scaling (per-block multiply in the main loop) |
| NVIDIA Blackwell (B200, GB200, RTX 50 series) | E4M3FN, E5M2 | MXFP8, MXFP6, MXFP4, NVFP4 in hardware |
| AMD Instinct MI300 series (CDNA 3) | E4M3FNUZ, E5M2FNUZ | software |
| AMD Instinct MI350 series (CDNA 4) | E4M3FN, E5M2 (OCP) | MXFP8, MXFP6, MXFP4 |
| Intel Gaudi 2 | E4M3 (range ±240), E5M2 | software |
| Intel Gaudi 3 | E4M3 (range ±448), E5M2 | software |

The table shows that FP8 is a GPU and data-centre accelerator feature in 2026. Edge NPUs and mobile SoCs remain INT8- and INT4-centric, so models aimed at both settings need an FP8 path and an integer path. The FN/FNUZ split, and Gaudi 2's narrower E4M3 range, matter whenever a checkpoint moves between vendors or generations: the scales must be recomputed for the target's largest finite value.

## Summary

FP8 packs sign, exponent and mantissa into one byte. E4M3FN (bias 7) reserves only S.1111.111 for NaN, has no infinity, reaches \\(448 = 1.75 \cdot 2^8\\), and has 254 finite codes; E5M2 (bias 15) follows IEEE conventions, reaches 57,344, and has 248 finite codes. The FNUZ variants used by AMD MI300 and Graphcore have bias 8 and 16, a single NaN at 0x80, no negative zero and 255 finite codes; E4M3FNUZ tops out at 240, and an FN byte reinterpreted as FNUZ decodes to half its value. E4M3 holds 8 values per binade, which gives a constant relative error of at most 6.25% and an SQNR of about 31.6 dB on any distribution that fits its range, against INT8's absmax-dependent SQNR. INT8 is better for bounded and Gaussian tensors, and E4M3 for heavy-tailed ones.

Every FP8 tensor still needs a scale, \\(s = \mathrm{amax}/448\\) for E4M3. Delayed scaling reuses an amax history to fuse the amax reduction into the cast and risks overflow on spikes; current scaling computes the amax first. Per-row scales factor into the GEMM epilogue, and block scales along the summation axis (1×128 activations, 128×128 weights) are applied per block in the main loop, which also allows FP32 promotion of partial sums. The MX formats fix 32-element blocks with power-of-two E8M0 scales (MXFP8, MXFP6, MXFP4); NVFP4 uses 16-element blocks with E4M3 scales and a per-tensor FP32 scale, fitting the block amax more tightly. Casts must saturate explicitly where the software does not, inference rounds to nearest even, and training uses stochastic rounding for gradients at low precision. FP8 training keeps master weights and optimizer states in FP32, so it speeds up GEMMs and shrinks saved activations without halving total memory.

Chapters 17 to 19 have dealt with the activations, which make weight-and-activation quantization hard. For decode, where the bottleneck is the bytes of weights read per token, a simpler scheme avoids activation quantization altogether: keep activations in BF16 and store only the weights in 4 bits. Chapter 20 develops this weight-only quantization, the group-wise scales that make 4-bit weights accurate, and the kernels that dequantize them on the fly.

## Further Reading

- Micikevicius, P., et al. (2022). *FP8 Formats for Deep Learning*.
- Open Compute Project (2023). *OCP 8-bit Floating Point Specification (OFP8)*. Revision 1.0.
- Open Compute Project (2023). *OCP Microscaling Formats (MX) Specification*. Version 1.0.
- Rouhani, B. D., et al. (2023). *Microscaling Data Formats for Deep Learning*.
- Noune, B., et al. (2022). *8-bit Numerical Formats for Deep Neural Networks*. (The FNUZ proposal.)
- DeepSeek-AI (2024). *DeepSeek-V3 Technical Report*. (Fine-grained FP8 training.)
- Shah, J., et al. (2024). *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*.
- NVIDIA. *Transformer Engine*. Transformer Engine documentation. (FP8 and block-scaling recipes.)
