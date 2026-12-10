# Chapter 19: FP8 Formats and Scaling

Chapter 18 reshaped activation ranges; FP8 changes the quantization grid. Its codes are spaced geometrically, so small and large values in one tensor can retain similar relative precision. FP8 still has finite range and needs explicit scale metadata, so loading a checkpoint requires understanding both the element encoding and the scale convention.

The chapter distinguishes E4M3FN, E4M3FNUZ, E5M2 and E5M2FNUZ, then derives per-tensor, row-wise, delayed and block scaling. Worked examples show how FP8 and INT8 behave on the same tensors, how MXFP4 and NVFP4 store their scales, and how to inspect a checkpoint without guessing whether its metadata stores a scale or its reciprocal.

## The FP8 Formats

An FP8 value packs a sign bit, an exponent field of \\(E\\) bits and a mantissa field of \\(M\\) bits into one byte, with \\(1 + E + M = 8\\). As in Chapter 2, the exponent selects a power-of-two interval (a binade) and the mantissa selects one of \\(2^M\\) evenly spaced points inside it. Two splits are standard: **E4M3** (4 exponent bits, 3 mantissa bits) and **E5M2** (5 and 2). The Open Compute Project (OCP) defines both in its 8-bit floating-point specification (OFP8). Vendor libraries and devices can expose different variants or conversion behavior, so the declared dtype remains part of a checkpoint's interpretation.

### E4M3

E4M3 uses an exponent bias of 7. For sign bit \\(\\sigma\\), exponent field \\(e\\) and mantissa field \\(m\\) (an integer from 0 to 7), the value is

\\[
v = \begin{cases} (-1)^{\sigma} \cdot 2^{e-7} \cdot \left(1 + \dfrac{m}{8}\right) & 1 \le e \le 15 \text{ (normal)} \\\\ (-1)^{\sigma} \cdot 2^{-6} \cdot \dfrac{m}{8} & e = 0 \text{ (subnormal)} \end{cases}
\\]

E4M3 departs from the IEEE 754 pattern in one respect. IEEE formats reserve the whole top exponent for infinity and NaN. E4M3 reserves only the single pattern \\(e = 15, m = 7\\) (bits S.1111.111) for NaN, has no infinity, and uses the rest of the top binade for ordinary numbers. The largest finite value is therefore \\(e = 15, m = 6\\):

\\[
v_{\max} = 2^{15-7} \cdot \left(1 + \tfrac{6}{8}\right) = 2^8 \cdot 1.75 = 448 .
\\]

The smallest normal value is \\(2^{-6} = 0.015625\\), and the smallest subnormal is \\(2^{-6} \cdot \tfrac18 = 2^{-9} \approx 0.00195\\). Of the 256 bit patterns, 2 are NaN (positive and negative), leaving **254 finite codes**. Two of those are +0 and −0, so E4M3 represents 253 distinct real values. This variant is named **E4M3FN** in software (for "finite", meaning no infinity), for example `torch.float8_e4m3fn`.

### E5M2

E5M2 uses a bias of 15 and follows IEEE 754 conventions exactly: it is the top byte of an FP16 number. The exponent pattern 11111 is reserved, with mantissa 00 meaning ±infinity and the three other mantissas meaning NaN. The largest finite value is \\(2^{30-15} \cdot 1.75 = 57{,}344\\), the smallest normal value is \\(2^{-14}\\), and the smallest subnormal is \\(2^{-16} \approx 1.5 \times 10^{-5}\\). Reserving 2 infinities and 6 NaN patterns leaves **248 finite codes**. E5M2 trades one bit of precision for a maximum 128 times larger and a smallest subnormal 128 times smaller than E4M3's; that range helps represent gradients that span several orders of magnitude within a tensor.

### E4M3FN and E4M3FNUZ

A second FP8 family exists in shipping hardware. Graphcore proposed it, and AMD's MI300 accelerators implement it. Its variants are called **FNUZ**: finite, with no negative zero. The bit pattern 0x80, which would be −0, is the only NaN. No code is reserved for infinity, and the exponent bias is one larger than in the OCP formats. Table 19.1 compares all four encodings; the values follow from their bit definitions.

| Property | E4M3FN | E4M3FNUZ | E5M2 | E5M2FNUZ |
|---|---|---|---|---|
| Specification / common implementation | OCP / NVIDIA | FNUZ / AMD MI300 | OCP / NVIDIA | FNUZ / AMD MI300 |
| Exponent bias | 7 | 8 | 15 | 16 |
| Infinity | none | none | ±∞ | none |
| NaN encodings | two top patterns | 0x80 only | six top patterns | 0x80 only |
| Negative zero | yes | no | yes | no |
| Largest finite value | 448 | 240 | 57,344 | 57,344 |
| Smallest normal | \\(2^{-6}\\) | \\(2^{-7}\\) | \\(2^{-14}\\) | \\(2^{-15}\\) |
| Smallest subnormal | \\(2^{-9}\\) | \\(2^{-10}\\) | \\(2^{-16}\\) | \\(2^{-17}\\) |
| Finite codes | 254 | 255 | 248 | 255 |
| PyTorch dtype | `float8_e4m3fn` | `float8_e4m3fnuz` | `float8_e5m2` | `float8_e5m2fnuz` |
*Table 19.1 — Exponent, special-value and range differences among FP8 encodings.*

Table 19.1 shows that the E4M3 variants differ in range by almost a factor of two. Because the FNUZ bias is one larger, an ordinary E4M3FN bit pattern reinterpreted as E4M3FNUZ decodes to half its former value; special encodings need explicit conversion. For example, 448 in E4M3FN becomes 224 under the FNUZ interpretation. The FNUZ maximum, 240, uses a bit pattern reserved for NaN in E4M3FN. A checkpoint converter must re-encode such values and adjust the scale to preserve reconstructed values. AMD documents OCP FP8 on CDNA 4; Intel's Gaudi inference documentation exposes configurable FP8 exponent bias. The device name alone therefore does not identify a checkpoint's exact cast or scale convention.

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
*Table 19.2 — Representative E4M3FN binades and step sizes.*

Table 19.2 lists the local spacing. Inside a binade the spacing is uniform; across binades it is geometric. The relative rounding error of a normal value is therefore at most half a step divided by the bottom of the binade, \\(2^{-4} = 6.25\\%\\), for every magnitude from 0.0156 to 448. For E5M2 the bound is \\(2^{-3} = 12.5\\%\\). Some worked points: 1.0625 is not an E4M3 value (the neighbors of 1.0 are 0.9375 and 1.125); 0.91 rounds to 0.9375; 0.352 lies in [0.25, 0.5) with step 0.03125 and rounds to 0.34375, an error of 0.00825.

Figure 19.1 visualizes the denser low-magnitude code spacing of scaled E4M3 against INT8.

```text
 INT8, absmax 3.5, step 0.0276 (uniform)
 |||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||
 E4M3, scale 1/128, max 3.5 (8 points per binade: steps 0.25, 0.125, 0.0625, ...)
 ||||||||||||| ||| ||| |  |  | | |  |  | |    |    |    |    |    |    |
 +---------+---------+---------+---------+---------+---------+---------+
 0        0.5       1.0       1.5       2.0       2.5       3.0       3.5
```

*Figure 19.1 — Code positions of INT8 and E4M3 scaled so 448 maps to 3.5 (scale \\(3.5/448=1/128\\)); one character per 0.05. E4M3 is denser below 0.5 (95 positive codes lie below 0.25 and merge into the solid bar) and sparser above 2.*

Listing 19.1 decodes and encodes E4M3FN at the bit level. The encoder rounds to nearest with ties to even and either saturates at ±448 or follows the OCP non-saturating rule, under which any value that rounds beyond 448 becomes NaN. It agrees bit for bit with PyTorch's `float8_e4m3fn` conversion on every value up to 464, including all grid points and all midpoints between them.

```python
import numpy as np

def e4m3_decode(b):
    b = np.asarray(b, dtype=np.uint8).astype(np.int32)
    sign, e, m = b >> 7, (b >> 3) & 0xF, b & 0x7
    v = np.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * 2.0**(e - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)        # S.1111.111 = NaN
    return np.where(sign == 1, -v, v)

_VALS = e4m3_decode(np.arange(127, dtype=np.uint8))  # codes 0..126, ascending

def e4m3_encode(x, saturate=True):
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 448.0) if saturate else np.abs(x)
    i = np.clip(np.searchsorted(_VALS, a), 1, 126)
    lo, hi = _VALS[i - 1], _VALS[i]
    up = ((a - lo > hi - a)
          | ((a - lo == hi - a) & (i % 2 == 0)))  # ties to even
    code = np.where(up, i, i - 1).astype(np.uint8)
    code = np.where(a > 464.0, 0x7F, code)  # rounds past 448 -> NaN
    code = np.where(np.isnan(a), 0x7F, code)               # NaN stays NaN
    return code | (np.signbit(x).astype(np.uint8) << 7)
```

*Listing 19.1 — Bit-level E4M3FN decode and round-to-nearest-even encode. Full code: `code/ch19/fp8_e4m3.py`.*

## FP8 and INT8 on the Same Tensor

The geometric grid wins or loses depending on the tensor's shape. Consider a 16-element activation slice with fifteen values in \\([-1.1, 1.1]\\) and one outlier of 60.0 (illustrative):

\\[
X = [0.12, -0.34, 0.08, 0.91, -0.22, 0.45, -0.67, 1.03, 0.15, -0.28, 0.53, -0.11, 0.77, -0.39, 0.62, 60.0].
\\]

Quantize it per tensor in two ways, each scaled so the absmax lands on the top code: symmetric INT8 with \\(S = 60/127 = 0.472\\), and E4M3 with \\(S = 60/448 = 0.134\\). Table 19.3 lists representative reconstructions.

| Value | INT8 reconstruction (error) | E4M3 reconstruction (error) |
|---|---|---|
| 0.12 | 0.000 (0.120) | 0.117 (0.003) |
| −0.34 | −0.472 (0.132) | −0.335 (0.005) |
| 0.08 | 0.000 (0.080) | 0.084 (0.004) |
| 0.91 | 0.945 (0.035) | 0.938 (0.028) |
| −0.67 | −0.472 (0.198) | −0.670 (0.000) |
| 1.03 | 0.945 (0.085) | 1.004 (0.026) |
| 60.0 | 60.000 (0.000) | 60.000 (0.000) |
*Table 19.3 — INT8 and E4M3 reconstruction for a tensor with one outlier.*

Table 19.3 gives mean absolute error of 0.120 for INT8 and 0.011 for E4M3 over the fifteen ordinary values. INT8 has 5 codes inside \\([-1.1, 1.1]\\) (−2 to 2), while the scaled E4M3 grid has 161 of its 253 values there. The outlier stretches the INT8 grid uniformly and the E4M3 grid only by adding binades at the top.

The comparison reverses for compact tensors. Near its maximum, E4M3 has a step of 32 out of 448, or \\(1/14\\) of the absmax, while INT8 has \\(1/127\\). A tensor whose values fill its range evenly is better served by INT8. Table 19.4 measures this with the SQNR metric of Chapter 6 on four synthetic distributions of one million values each (illustrative), all with per-tensor absmax scaling.

| Distribution | absmax / std | INT8 SQNR | E4M3 SQNR |
|---|---|---|---|
| Uniform on [−1, 1] | 1.7 | 48.1 dB | 31.9 dB |
| Gaussian | 5.4 | 38.3 dB | 31.5 dB |
| Student-t, 3 degrees of freedom | 92 | 13.6 dB | 31.6 dB |
| Gaussian with 0.1% outliers at 30× | 70 | 15.9 dB | 31.6 dB |
*Table 19.4 — SQNR on four illustrative activation distributions.*

For a value uniform within one E4M3 binade \\([a,2a]\\), with step \\(\\Delta=a/8\\), the signal power is \\(E[x^2]=7a^2/3\\) and the uniform rounding-noise model gives \\(E[e^2]=\\Delta^2/12=a^2/768\\). The resulting estimate is \\(10\\log_{10}(1792)=32.5\\) dB. The sampled distributions in Table 19.4 span binades and produce 31.5–31.9 dB. INT8's SQNR depends on absmax relative to typical values and falls as outliers widen its uniform grid. Table 19.4 shows INT8 ahead on bounded and Gaussian samples and E4M3 ahead on heavy-tailed samples. Execution uses the matrix instructions exposed by the target accelerator and its software stack (Chapter 11).

Accuracy is only one part of the format choice. A gate-count model by van Baalen et al. (2023), using gate count as a proxy for area and power, estimates 53% higher cost for FP8 E4M3 than INT8 with fixed-precision accumulation and 183% higher cost with an FP32 accumulator. These are design estimates, not measurements of commercial accelerator area or energy; a target with native FP8 matrix units can have a different balance.

## Scaling FP8 Tensors

### The Scale Factor

FP8 has a fixed range, ±448 for E4M3, and values outside it overflow. Its smallest positive subnormal is \\(2^{-9}\\); values below half that spacing round to zero, and subnormals carry fewer significant bits than normal values. A tensor whose gradients span several orders of magnitude may lose precision when cast directly, while a tensor with values in the thousands overflows. A **scale** maps the tensor into the format's useful range:

\\[
x_{\text{fp8}} = \mathrm{cast}\!\left(\frac{x}{S}\right), \qquad
\hat x = S \cdot x_{\text{fp8}}, \qquad
S = \frac{\mathrm{amax}(x)}{448} .
\\]

This is absmax scaling from Chapter 5 with 448 in place of 127: the largest magnitude lands on the largest finite code. For E5M2 the divisor is 57,344. There is no zero-point; FP8 is symmetric by construction. In the matrix multiplication \\(Y = XW^\top\\) with per-tensor scales \\(S_x\\) and \\(S_w\\), the matrix unit multiplies the FP8 operands, accumulates in higher precision, and the epilogue multiplies by \\(S_xS_w\\), as in Chapter 10. A checkpoint may store the dequantization scale \\(S\\), its reciprocal \\(1/S\\), or a format-specific block scale. A key name alone does not establish which convention it uses; the inspection procedure below tests the two interpretations when a reference tensor is available.

Because the FP8 grid is geometric, the exact value of \\(S\\) matters less than in INT8. Doubling \\(S\\) shifts every value down one binade, costs at most one binade at the bottom of the range, and leaves the relative step of every other value unchanged. In INT8 the same change doubles the step of every value. What matters is that the tensor's dynamic range, the ratio of its largest to its smallest important value, fits inside the format's: \\(448 / 2^{-6} = 28{,}672\\) for E4M3 normals and \\(57{,}344 / 2^{-14} \\approx 9.4 \times 10^8\\) for E5M2. When a tensor's dynamic range exceeds the format's, a single scale cannot serve it, and the granularity must become finer.

### Reading FP8 Checkpoint Scales

Checkpoint exporters use different names and shapes for equivalent metadata. A weight may be stored as `float8_e4m3fn` with a scalar `weight_scale`, a row scale shaped \\([N,1]\\), or a block-scale tensor. `input_scale` commonly describes a calibrated activation scale. `k_scale` and `v_scale` may describe KV-cache quantization. The tensor shape and exporter configuration determine whether a scale is shared per tensor, per row, or per block.

The suffix `_inv` is not reliable proof that a field contains a reciprocal; converters can preserve a source name while changing the convention. With a BF16 reference, compare the two candidate reconstructions, \\(W_8 S\\) and \\(W_8/S\\), by relative error. Listing 19.3 performs this check on a synthetic checkpoint-shaped tensor. Without a trusted reference or exporter documentation, report the convention as unknown and do not infer it from magnitudes alone.

```python
scale = weight_scale.reshape(-1, 1)
decoded = weight_fp8.float()
candidate_scale = decoded * scale
candidate_inverse = decoded / scale
err_scale = (candidate_scale - weight_bf16).norm()
err_inverse = (candidate_inverse - weight_bf16).norm()
chosen = candidate_scale if err_scale < err_inverse else candidate_inverse
print(f"relative errors: {err_scale / weight_bf16.norm():.3e}, "
      f"{err_inverse / weight_bf16.norm():.3e}")
assert torch.allclose(chosen, weight_bf16.float(), atol=0.01)
```

*Listing 19.3 — Test scale and reciprocal interpretations against a reference. Full code: `code/ch19/fp8_checkpoint_scales.py`.*

Scales are either **static**, calibrated offline as in Chapter 12 and stored with the model, or **dynamic**, computed from the tensor at runtime as in Chapter 15. The chosen granularity and scale convention are part of the checkpoint or runtime contract.

For a weight tensor with a trusted BF16 copy, the practical decision rule is to decode the FP8 codes, try both multiply and divide interpretations using the stored scale shape, and select only the candidate that reproduces the reference within expected quantization error. Confirm the declared FP8 variant as well: E4M3FN and E4M3FNUZ use the same bit layout but different exponent biases and maxima. Without a reference or exporter specification, the safe result is “scale convention unknown.”

### Delayed and Current Scaling

Dynamic scaling needs the amax of a tensor before it can cast the tensor, which requires an extra pass over the data: a reduction to find the amax, then the scaled cast. Training frameworks introduced two ways to manage this cost.

**Current scaling** computes the amax of the current tensor before casting. This avoids reliance on an earlier iteration's range; a separate reduction can add a memory pass, especially for large activations.

**Delayed scaling** uses a short history of amax values from previous iterations. The next cast uses the history maximum, while the current amax is recorded during conversion. If the history maximum is 40, then \\(S=40/448=0.0893\\). A new value of 55 maps to \\(55/0.0893=616\\), beyond 448; a saturating cast reconstructs 40.0, and a non-saturating cast produces NaN. Delayed scaling avoids a separate amax pass but can clip a sudden increase. Transformer Engine documents delayed and current scaling recipes.

### Granularity: Per-Tensor, Per-Row and Block-Wise

The granularities of Chapter 5 apply to FP8 unchanged. **Per-tensor** scaling uses one scale for a tensor. **Per-row** scaling uses one scale per token for activations and one per output channel for weights; both follow the axis rule of Chapter 5, factor out of the GEMM and are applied in the epilogue as an outer product, exactly as for INT8.

**Block-wise** scaling assigns scales to tiles along the summation axis. The DeepSeek-V3 report describes 1×128 activation tiles and 128×128 weight blocks. A scale that varies along the reduction index cannot leave the dot product as one uniformly scaled accumulator. The kernel instead forms a partial product for each reduction block, multiplies it by the two block scales, and adds it to the output accumulator. The epilogue applies no single scale for those blocks; the main loop combines each partial sum with its scale product.

Block scaling also gives a kernel an opportunity to accumulate partial sums in a wider type. The exact accumulation type and promotion schedule are kernel-specific. Listing 19.2 implements per-tensor and block-wise E4M3 scaling with one function.

```python
import torch
E4M3_MAX = 448.0

def quantize_fp8(x, block=None, eps=1e-12):
    """Return (xq, scale) with x ~= xq.float() * scale, broadcast per tile.
    block=None: one scale per tensor; block=(br, bc): one scale per tile,
    e.g. (1, 128) for activations and (128, 128) for weights."""
    R, C = x.shape
    br, bc = block or (R, C)
    # Requires R % br == C % bc == 0.
    t = x.float().reshape(R // br, br, C // bc, bc)
    amax = t.abs().amax(dim=(1, 3), keepdim=True)
    scale = (amax / E4M3_MAX).clamp(min=eps)
    # Saturate: a plain cast gives NaN.
    xq = (t / scale).clamp(-E4M3_MAX, E4M3_MAX)
    xq = xq.to(torch.float8_e4m3fn).reshape(R, C)
    scale = scale.reshape(R // br, C // bc)
    return xq, scale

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
X_{\mathrm{E8M0}}
= 2^{\lfloor \log_2 \mathrm{amax} \rfloor - e_{\max}} .
\\]

The power-of-two constraint makes the fit coarse. Take an 8-element excerpt of a block (illustrative): \\([0.12, -0.5, 2.3, 7.5, -1.1, 0.03, 3.9, -6.2]\\). The amax 7.5 gives \\(\lfloor \log_2 7.5\rfloor = 2\\) and \\(X_{\mathrm{E8M0}}=2^0=1\\). Divided by 1 and rounded to E2M1, the block becomes \\([0, -0.5, 2, 6, -1, 0, 4, -6]\\). The value 7.5 exceeds the element maximum of 6 and is clipped to 6, an error of 1.5. The mean squared error over the eight values is 0.302. Because \\(X_{\mathrm{E8M0}}\\) can only be a power of two, the block amax lies between \\(4X_{\mathrm{E8M0}}\\) and \\(8X_{\mathrm{E8M0}}\\): values above \\(6X_{\mathrm{E8M0}}\\) clip, while values just above \\(4X_{\mathrm{E8M0}}\\) leave the top element value 6 unused.

### NVFP4

NVFP4 uses the same E2M1 elements as MXFP4 but a different scale hierarchy. It groups 16 elements, stores each local scale in unsigned E4M3 (UE4M3), and applies one global FP32 scale to the tensor. MXFP4 groups 32 elements and stores a power-of-two E8M0 scale. NVFP4 spends 4.5 bits per element rather than MXFP4's 4.25, trading storage for a finer local scale. At inference, a static calibrated global activation scale avoids a separate dynamic amax reduction; a runtime that chooses current dynamic scaling must pay for that reduction.

To show both NVFP4 scales, let the tensor amax be \\(A=30\\) and let one block's amax be 7.5. The global scale is \\(S_{\mathrm{global}}=30/(6\\cdot448)=0.01116\\). The block scale stored in UE4M3 is \\(S_{\mathrm{blk}}=(7.5/6)/S_{\mathrm{global}}=112\\), exactly representable. The effective block scale is \\(S_{\mathrm{blk}}S_{\mathrm{global}}=1.25\\), so the scaled values \\([0.096, -0.4, 1.84, 6.0, -0.88, 0.024, 3.12, -4.96]\\) round to \\([0, -0.5, 2, 6, -1, 0, 3, -4]\\) and reconstruct to \\([0, -0.625, 2.5, 7.5, -1.25, 0, 3.75, -5.0]\\). The outlier is exact; the mean squared error for the excerpt is 0.194 versus 0.302 for the MXFP4 example.

The local MSE does not predict model accuracy by itself. Table 19.5 reports the MR-GPTQ authors' released Platinum-bench averages for Llama-3.1-8B-Instruct.

| Weight format and recipe | Platinum-bench average recovery |
|---|---:|
| MXFP4, MR-GPTQ | 92.14% |
| NVFP4, MR-GPTQ | 96.29% |
*Table 19.5 — One model-level comparison of MXFP4 and NVFP4 weight quantization.*

The table compares the same model family and named recipe; both values are averages over the model cards' stated Platinum-bench subset and vLLM-generated outputs. They are setup-specific results, not a ranking of every inference workload (Castro et al., 2025).

Rotation changes which values share a local scale. A full hidden-dimension transform can move one outlier across many 16-element NVFP4 blocks, changing each block's amax even though the tensor-wide maximum is unchanged. Block-aligned or block-diagonal rotations keep the boundaries fixed and can reduce within-block outliers; apply the rotation before calculating UE4M3 or E8M0 scales. MR-GPTQ evaluates block rotations for MXFP4, while its FP4 comparisons also show that a full rotation does not automatically improve every block-scaled recipe (Castro et al., 2025). The scale hierarchy and rotation must therefore be evaluated as one quantization method.

## Casting and Rounding

### Saturating and Non-Saturating Casts

The OCP specification defines two overflow behaviors for conversion to FP8. A **saturating** cast clamps any value beyond the largest finite number to ±448 (E4M3) or ±57,344 (E5M2). A **non-saturating** cast turns such values into NaN for E4M3 and into infinity for E5M2. Saturation keeps a training step or an inference request alive after an unexpected spike, at the cost of a large error on that value; non-saturation makes the overflow visible.

Conversion behavior belongs to the library or instruction. PyTorch's `.to(torch.float8_e4m3fn)` is non-saturating: values that round beyond 448 become NaN (500.0 and −600.0 both do), and `.to(torch.float8_e5m2)` turns 70,000 into infinity. Quantization libraries therefore clamp before casting, as Listing 19.2 does. CUDA conversion intrinsics take an explicit saturation argument. A NaN that appears in an FP8 model and nowhere in its BF16 counterpart often signals an unclamped cast after a scale that was too small, the Numerical Overflow pattern of Chapter 16.

### Round-to-Nearest and Stochastic Rounding

Casts to FP8 round to nearest with ties to even, the IEEE default from Chapter 2. For inference that is correct: it minimises the error of each value. For training, round-to-nearest has a bias problem at low precision. A weight update or gradient contribution smaller than half a step is rounded away every time, no matter how often it recurs, so small but consistent signals vanish. **Stochastic rounding** rounds up with probability equal to the fractional distance to the upper neighbour, so the expected value of the rounded number equals the input exactly. Over many steps the small contributions accumulate correctly on average. Stochastic rounding costs a random number per element and adds variance, so it is used where bias matters most: gradient casts in FP8 and FP4 training (NVFP4 training recipes apply it to gradients) and low-precision optimizer states. Forward-pass activations and weights use round-to-nearest.

## FP8 in Inference

FP8 inference can use W8A8-FP8: E4M3 weights with per-tensor or per-output-channel scales and E4M3 activations with static or dynamic scales. Some published recipes leave selected layers or operations in higher precision, so reports should identify such exclusions instead of relying on the W8A8 label alone. FP8 often represents heavy-tailed activations more accurately than per-tensor INT8, but the measured quality and speed depend on scale granularity, kernels, and model.

Attention can use FP8 as well. FlashAttention-3 runs \\(QK^\top\\) and \\(PV\\) in FP8 with block scales on \\(Q\\), \\(K\\) and \\(V\\), keeps the softmax in FP32, and casts the probabilities \\(P\\) to FP8 for the second product; the geometric grid keeps the small probabilities that Chapter 17 showed UINT8 losing. It also applies a Hadamard rotation to \\(Q\\) and \\(K\\) to reduce the error of the FP8 casts, the technique of Chapter 18. The KV cache is commonly stored in E4M3 with per-tensor `k_scale` and `v_scale` factors per layer; Chapter 22 covers how those scales are calibrated.

## FP8 Training

FP8 training applies FP8 to the three GEMMs of each linear layer: the forward product, the gradient with respect to the input, and the gradient with respect to the weight. Transformer Engine documents E4M3 for forward tensors and E5M2 for gradients, which need a wider range. Each FP8 tensor has its own amax-derived scale managed by delayed or current scaling. These local scales address tensor range without a single loss multiplier, though a training recipe can still use loss scaling for other numerical reasons. DeepSeek-V3 describes E4M3 with 1×128 activation tiles and 128×128 weight blocks.

Several parts of the computation stay in higher precision. The **master weights**, the copy of the parameters that the optimizer updates, often remain FP32 because individual updates can be smaller than one low-precision step. Adam's first and second moments are two running averages per parameter; recipes commonly keep these optimizer states in FP32 or BF16. GEMM outputs, accumulation, normalization, softmax, loss and residual additions use types selected by the training recipe.

The byte count depends on which copies the recipe retains. For example, a mixed-precision setup with BF16 weights and gradients, FP32 master weights and two FP32 Adam moments uses 16 bytes per parameter before activation storage. FP8 training can reduce saved-activation bytes and change GEMM throughput, but it does not halve this parameter-state total when those copies remain. Backward GEMMs also impose layout costs: Hopper's FP8 training path needs columnwise operands for some gradient products, and Transformer Engine documents a physical transpose for those layouts. A framework can cache the second layout, which uses more memory, or create it during backward, which adds conversion work; other architectures can differ (NVIDIA, 2026).

One released Llama-3.1-405B FP8 recipe quantizes linear operators in transformer blocks and excludes `lm_head`. Reported W8A8 quality and speed therefore apply to the named layer set, not automatically to every operation in the model (Neural Magic, 2024).

## FP4 and MX Training

FP4 training needs recipe changes because E2M1 has only seven nonzero magnitudes and each shared scale governs a small group. NVFP4 recipes pair the format with methods that preserve consistency across forward and backward passes and limit quantization bias. Table 19.6 maps several published recipe choices to the problem they address; none is a format-level requirement for every training run.

| Recipe choice | Failure it addresses |
|---|---|
| 16×16 weight scales | Reuses the same quantized block for forward and transposed backward products |
| 1×16 activation and gradient scales | Fits local range without one scale spanning the full reduction |
| Random Hadamard transforms on weight-gradient inputs | Spreads outliers before the FP4 cast |
| Stochastic rounding for gradients | Reduces systematic rounding bias on small updates |
| Round-to-nearest-even for weights and activations | Avoids adding stochastic noise to forward values |
| Selective BF16 layers | Keeps numerically sensitive parts out of the lowest-precision path |
*Table 19.6 — NVFP4 training choices and the errors they target.*

The NVIDIA NVFP4 pretraining report describes 2-D 16×16 weight scaling, 1×16 activation and gradient groups, Hadamard transforms for weight-gradient inputs, stochastic gradient rounding for gradients, round-to-nearest for forward weights and activations, and selected higher-precision layers (NVIDIA, 2025). A later study compares recipes that retain the final 15% of layers in BF16 with recipes that quantize all layers; that percentage is a tested configuration, not a universal prescription (Agrusa et al., 2026). Quartet demonstrates a separate MXFP4 pretraining path with its own training and scaling method (Castro et al., 2025). FP4 training results therefore describe a complete recipe, not just an element format.

MXFP8 extends the same OCP microscaling principle to 8-bit elements: each 32-element block has an E8M0 power-of-two scale. DeepSeek-V3 uses 1×128 activation and 128×128 weight scales; MXFP8 has a different block length, scale representation and data layout. On Blackwell, native MXFP8 matrix instructions consume the standardized 32-element format, which can simplify kernels and provide finer local range tracking than a 128-element activation group. It does not make MXFP8 a drop-in replacement for every model's FP8 recipe: calibration, accumulation and training stability still require validation (DeepSeek-AI, 2024; NVIDIA, 2026; OCP, 2023).

## Hardware Support

Table 19.7 gives examples of documented FP8 and microscaling support. Exact format variants and supported operations depend on device generation, libraries, and software version (NVIDIA, 2026; AMD, 2026; Intel, 2026; Google, 2026; AWS, 2025).

| Platform | Documented FP8 support | Documented microscaling support |
|---|---|---|
| NVIDIA Ada / Hopper | E4M3, E5M2 | Framework-dependent block scaling |
| NVIDIA Blackwell | E4M3, E5M2 | MXFP8, MXFP6, MXFP4, NVFP4 |
| AMD CDNA 3 (MI300 family) | E4M3FNUZ, E5M2FNUZ | Framework-dependent |
| AMD CDNA 4 (MI350 family) | OCP FP8 | MXFP8, MXFP6, MXFP4 |
| Intel Gaudi 2 and 3 | FP8 inference documented | Runtime-dependent |
| Google TPU7x (Ironwood) | FP8 documented | Check device/runtime documentation |
| AWS Trainium2 | FP8 E4/E5 documented | Check device/runtime documentation |
| AWS Trainium3 | FP8, MXFP8 and MXFP4 documented | MXFP8, MXFP4 |
*Table 19.7 — Examples of vendor-documented low-precision support.*

Table 19.7 includes TPU and Trainium, so FP8 support is not limited to GPUs. The FN/FNUZ split means a checkpoint must be decoded according to its declared element type; scales may need conversion when the target format has a different range. Mobile and edge support must be checked against the target runtime rather than inferred from data-center devices.

## Summary

FP8 packs sign, exponent and mantissa into one byte. E4M3FN (bias 7) reserves the two sign variants of S.1111.111 for NaN, has no infinity, reaches \\(448 = 1.75 \cdot 2^8\\), and has 254 finite codes; E5M2 (bias 15) follows IEEE conventions, reaches 57,344, and has 248 finite codes. The FNUZ variants have biases 8 and 16, use 0x80 for NaN, have no negative zero and have 255 finite codes; E4M3FNUZ tops out at 240. Reinterpreting an ordinary FN bit pattern as FNUZ halves its value, so a converter must preserve reconstructed values by adjusting scales and re-encoding special cases. E4M3 has at most 6.25% relative rounding error for normal values; the illustrative samples in Table 19.4 show near-constant SQNR across their distributions, while INT8 performs better on the bounded and Gaussian samples and E4M3 on the heavy-tailed samples.

Every FP8 tensor needs a scale, \\(S=\\mathrm{amax}/448\\) for E4M3. Delayed scaling reuses an amax history and can clip sudden spikes; current scaling measures the current tensor. Block scales along the reduction axis are applied to each partial product. MX uses 32-element blocks with E8M0 scales; NVFP4 uses 16-element blocks with UE4M3 scales and a global FP32 scale. Checkpoint scale names do not guarantee scale semantics, so compare decoded weights with a trusted reference or follow the exporter documentation. FP4 training also depends on scaling, rotation, rounding and high-precision choices.

Chapters 17 to 19 have dealt with the activations, which make weight-and-activation quantization hard. For decode, where the bottleneck is the bytes of weights read per token, a simpler scheme avoids activation quantization altogether: keep activations in BF16 and store only the weights in 4 bits. Chapter 20 develops this weight-only quantization, the group-wise scales that make 4-bit weights accurate, and the kernels that dequantize them on the fly.

## Further Reading

- Micikevicius, P., et al. (2022). *FP8 Formats for Deep Learning*. arXiv:2209.05433.
- Open Compute Project. (2023). *OCP 8-bit Floating Point Specification (OFP8), Revision 1.0*. Specification.
- Open Compute Project. (2023). *OCP Microscaling Formats (MX) Specification, Version 1.0*. Specification.
- Rouhani, B. D., et al. (2023). *Microscaling Data Formats for Deep Learning*. arXiv:2310.10537.
- Noune, B., et al. (2022). *8-bit Numerical Formats for Deep Neural Networks*. arXiv:2206.02915.
- van Baalen, M., et al. (2023). *FP8 versus INT8 for Efficient Deep Learning Inference*. arXiv:2303.17951.
- DeepSeek-AI. (2024). *DeepSeek-V3 Technical Report*. arXiv:2412.19437.
- Shah, J., et al. (2024). *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. arXiv:2407.08608.
- NVIDIA et al. (2025). *Pretraining Large Language Models with NVFP4*. arXiv:2509.25149.
- NVIDIA. (2025). *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference*. Technical documentation.
- Castro, R., et al. (2025). *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization*. arXiv:2509.23202.
- Castro, R., et al. (2025). *Quartet: Native FP4 Training Can Be Optimal for Large Language Models*. NeurIPS.
- Agrusa, A., et al. (2026). *What Matters for NVFP4 Training? A Comparative Study of Low-Precision Pretraining Recipes*. arXiv:2610.24343.
- Neural Magic. (2024). *Meta-Llama-3.1-405B-Instruct-FP8*. Hugging Face model card.
- NVIDIA. (2026). *Transformer Engine Documentation, Version 2.19*. Documentation.
- NVIDIA. (2026). *Model Quantization: Turn FP8 Checkpoints into High-Performance Inference Engines with NVIDIA TensorRT*. NVIDIA Developer Technical Blog.
- AMD. (2026). *Instinct MI350 Series Microarchitecture*. ROCm Documentation.
- AMD. (2025). *Data Types and Precision Support*. ROCm Documentation.
- Intel. (2026). *Run Inference Using FP8*. Gaudi Documentation, Version 1.24.2.
- Google. (2026). *TPU7x (Ironwood) Performance Optimizations*. Google Cloud Documentation.
- AWS. (2026). *Trainium2 Architecture Guide for NKI*. AWS Neuron Documentation.
- AWS. (2025). *Announcing Amazon EC2 Trn3 UltraServers for Faster, Lower-Cost Generative AI Training*. AWS News.
