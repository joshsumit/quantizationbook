# Chapter 20: Weight-Only and Group-Wise Quantization

Chapters 17 through 19 dealt with the activation side of a transformer: outlier channels, the SmoothQuant and rotation transforms that tame them, and the FP8 formats that give activations a floating-point grid. Chapter 1 showed the other half of the problem. During decode at batch size 1, every generated token streams the full set of weights from memory, and weight bytes dominate the time per token. Shrinking those bytes speeds up decode directly, even when the activations stay in FP16 or BF16.

This chapter covers the formats that do this. It defines weight-only quantization and the regime in which it pays off, fixes one INT4 convention for the rest of the book, and applies the group-wise granularity of Chapter 5 to 4-bit weights. It then follows the weights into the kernel: how two codes share a byte, how mixed-input GEMM kernels such as Marlin dequantize inside the matrix multiply, and why a dequantization step outside the kernel erases the gain. The chapter ends with NF4, a non-uniform 4-bit grid, and with double quantization of the scales. After reading it you will be able to compute the storage cost of any group-wise format, predict when a W4A16 kernel is memory-bound, and quantize and pack a weight matrix yourself.

## Weight-Only Quantization

Weight-only quantization stores the weights of a linear layer in a low-precision integer format and keeps the activations in floating point. In the WxAy notation of Chapter 17, the two common configurations are W8A16 (INT8 weights, FP16 or BF16 activations) and W4A16 (INT4 weights). The kernel loads the packed integer weights, converts them to FP16 inside registers, and performs an ordinary FP16 matrix multiply with FP32 accumulation. The output is an FP16 tensor, so the next layer receives exactly the kind of input it would receive in the unquantized model.

```text
 HBM                        registers / shared memory            tensor cores
+-------------------+       +-----------------------------+      +----------------+
| packed INT4 W     | ----> | unpack nibbles              |      |                |
| (0.5 byte/weight) |       | q -> FP16, multiply by S_g  | ---> | FP16 x FP16    |
| FP16 scales S_g   | ----> | (zero-point if asymmetric)  |      | FP32 accumulate| --> FP16 Y
+-------------------+       +-----------------------------+      +----------------+
 FP16 activations X  ------------------------------------------------>
```

*Figure 20.1 — Data flow of a fused W4A16 linear layer. Only the packed weights and their scales cross the memory bus in compressed form; dequantization happens on chip.*

Because the activations never leave floating point, a weight-only layer has no requantization boundary. The integer accumulator, the fixed-point multiplier and the output zero-point of Part II do not exist on this path. The only quantization error is the fixed difference between each weight and its stored code. That error is deterministic: it is fixed when the checkpoint is written and is independent of the data that flows through at run time. Calibration data plays a role only when an algorithm uses it to choose better codes, which is the subject of Chapter 21.

### When Weight-Only Pays Off

Chapter 1 introduced the roofline model: a kernel is memory-bound when its arithmetic intensity, in FLOPs per byte moved, falls below the ridge point of the hardware. For a linear layer with \\(T\\) tokens, \\(N\\) output features and \\(K\\) input features, the multiply costs \\(2TNK\\) FLOPs (one MAC counts as two operations). If weight traffic dominates, an FP16 weight matrix moves \\(2NK\\) bytes, so the intensity is \\(T\\) FLOPs per byte. With INT4 weights the same layer moves \\(NK/2\\) bytes and the intensity rises to \\(4T\\).

Use the H100-class accelerator of Chapter 1: 3.35 TB/s of memory bandwidth and about 990 TFLOP/s of dense FP16 tensor-core throughput, for a ridge point of about 295 FLOPs per byte. An FP16 linear layer becomes compute-bound at about \\(T = 295\\) tokens. A W4A16 layer reaches the ridge at about \\(T = 74\\) tokens, because each weight byte now feeds four times as many FLOPs. Below that point W4A16 runs up to about four times faster than FP16. Above it, both kernels are limited by the same tensor-core throughput, and W4A16 only adds dequantization work.

| Regime | Example | Effect of W4A16 |
|---|---|---|
| Memory-bound, \\(T\\) well below the INT4 ridge | Decode at batch 1–32 | Kernel time falls by up to about 3.9× (bytes ratio including scales) |
| Between the INT4 and FP16 ridge points | Decode at batch 128 | Partial gain; the INT4 kernel turns compute-bound first |
| Compute-bound | Prefill of a long prompt, large-batch serving | No speedup; footprint shrinks, dequantization adds work |

The table explains why weight-only quantization dominates single-user LLM serving and appears rarely in vision inference, where convolutions at moderate batch are already compute-bound. In the compute-bound rows the full-integer or FP8 paths of Chapters 13 and 19 are the tools that raise throughput, because they speed up the multiply itself.

## The INT4 Grid

A 4-bit integer has 16 codes. The book uses one symmetric and one asymmetric INT4 convention from here on. Both follow the affine mapping of Chapter 4.

**Symmetric INT4.** For a group of weights with largest magnitude \\(\alpha = \max |w|\\) (the absmax of Chapter 5),

\\[
S = \frac{\alpha}{7}, \qquad q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{w}{S}\right), -7, 7\right), \qquad \hat w = S\,q .
\\]

The zero-point is 0. The codes in use run from −7 to 7, so the largest weight maps exactly to ±7. Code −8 stays representable in storage but receives no value under this scale, which mirrors the restricted INT8 range [−127, 127] of Chapter 4.

**Asymmetric INT4.** For a group with minimum \\(w_{\min}\\) and maximum \\(w_{\max}\\), the codes are unsigned (UINT4, 0 to 15):

\\[
S = \frac{w_{\max} - w_{\min}}{15}, \qquad Z = \mathrm{round}\left(-\frac{w_{\min}}{S}\right), \qquad q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{w}{S}\right) + Z, 0, 15\right), \qquad \hat w = S\,(q - Z).
\\]

The asymmetric grid spends all 16 codes on the observed interval, which helps when a group is skewed to one side of zero. It costs one zero-point per group. Some formats, and the KV caches of Chapter 22, store a floating-point offset \\(m = w_{\min}\\) in place of the integer zero-point and reconstruct \\(\hat w = m + S\,q\\). The two forms describe the same grid up to the rounding of \\(Z\\); the float-offset form also works when the interval does not contain zero.

> **Note:** Checkpoint toolkits differ in how they store symmetric INT4. Several GPTQ implementations store symmetric weights as UINT4 with a fixed zero-point of 8 and a scale of \\(2\alpha/15\\). That grid has a different step and clips the largest positive weight to \\(7 \cdot 2\alpha/15 \approx 0.93\alpha\\). Check the convention before converting a checkpoint between runtimes.

### Why Per-Channel INT4 Is Too Coarse

Per-channel INT8 weights (Chapter 5) work well for most layers. With the same absmax, the INT4 step is \\(127/7 \approx 18.1\\) times wider than the INT8 step. Under the \\(S^2/12\\) noise model of Chapter 6, the noise power grows by the square of that ratio, about 329×, and the signal-to-quantization-noise ratio drops by about 25.2 dB. A single row of a transformer weight matrix spans 4096 input channels, and a handful of large weights in that row set the absmax for all of them. Per-channel INT4 therefore leaves most weights on only a few codes. Group-wise scales restore the lost resolution.

## Group-Wise Quantization

Chapter 5 defined per-group granularity: each run of \\(g\\) consecutive elements along one axis gets its own scale. For a weight matrix \\(W\\) of shape [out, in], groups run along the input dimension of each row, so every output channel has \\(\text{in}/g\\) scales. With \\(g = 128\\), a 4096-wide row splits into 32 groups, and the 4096 × 4096 query projection of the running example carries \\(4096 \times 32 = 131{,}072\\) scales.

### Worked Example: Local Range Versus Global Range

This example shows how much resolution a group scale recovers for a typical weight. Consider row 0 of the illustrative query projection, and two of its groups (0-based group indices, \\(g = 128\\)):

- group 0, columns 0–127, with weights in [−0.12, 0.15];
- group 17, columns 2176–2303, with weights in [−0.48, 0.47].

Assume the whole matrix has absmax 0.52 and range [−0.52, 0.50]. Quantize the weight \\(w = 0.05\\) under each scale.

| Scale source | Convention | \\(S\\) | Code | \\(\hat w\\) | Error |
|---|---|---|---|---|---|
| Group 0 | symmetric | 0.15/7 = 0.021429 | 2 | 0.042857 | 0.007143 |
| Group 0 | asymmetric (Z = 7) | 0.27/15 = 0.018000 | 10 | 0.054000 | 0.004000 |
| Group 17 | symmetric | 0.48/7 = 0.068571 | 1 | 0.068571 | 0.018571 |
| Group 17 | asymmetric (Z = 8) | 0.95/15 = 0.063333 | 9 | 0.063333 | 0.013333 |
| Whole tensor | symmetric | 0.52/7 = 0.074286 | 1 | 0.074286 | 0.024286 |

For group 0, the asymmetric code is \\(\mathrm{round}(0.05/0.018) + 7 = 3 + 7 = 10\\), and \\(\hat w = 0.018 \times (10 - 7) = 0.054\\). The tensor-wide scale gives an error 3.4 times larger than group 0's own symmetric scale. The distribution of codes tells the same story. Under the tensor-wide step of 0.0743, group 0's interval [−0.12, 0.15] maps to codes −2 through 2, so its 128 weights share five values. Under its own step of 0.0214, the same interval spans codes −6 through 7, fourteen values. The asymmetric grid does slightly better again for group 0 because its range is skewed toward positive values. The lesson: the group scale tracks the local range, and a narrow group keeps its resolution even when another region of the same row is wide.

### Metadata Cost

Every group stores at least one FP16 scale, and asymmetric groups add a zero-point. The cost per weight is the metadata bits divided by \\(g\\). Most GPU formats pack zero-points as INT4, so an asymmetric group costs 16 + 4 = 20 metadata bits.

| Group size \\(g\\) | Scales for 4096 × 4096 | Scale bytes | Overhead vs packed INT4 | Bits/weight, symmetric | Bits/weight, asymmetric |
|---|---|---|---|---|---|
| 32 | 524,288 | 1 MiB | 12.5% | 4.500 | 4.625 |
| 64 | 262,144 | 512 KiB | 6.25% | 4.250 | 4.313 |
| 128 | 131,072 | 256 KiB | 3.125% | 4.125 | 4.156 |
| 256 | 65,536 | 128 KiB | 1.56% | 4.063 | 4.078 |
| 4096 (per-channel) | 4,096 | 8 KiB | 0.1% | 4.004 | 4.005 |

The packed INT4 weights of this matrix occupy 8 MiB (8,388,608 bytes); FP16 would need 32 MiB. Group size 128 adds 256 KiB of scales, about 3% of the INT4 payload, and has become the common default for 4-bit LLM weights. Group size 32 costs half a bit per weight in scales alone and is used for 3-bit formats and for small models whose rows have high local variance. The accuracy gain from shrinking \\(g\\) flattens quickly below 64, while the metadata keeps growing linearly in \\(1/g\\), so the choice of group size is a measured trade-off for each model.

### Double Quantization

When the group size falls to 64 or below, the scales themselves become a noticeable part of the footprint. Double quantization quantizes the scales. QLoRA introduced it for NF4 weights with blocks of 64: each block's FP32 absmax constant costs \\(32/64 = 0.5\\) bits per weight. Quantizing those constants to 8 bits, with one FP32 second-level scale per 256 first-level constants, reduces the cost to

\\[
\frac{8}{64} + \frac{32}{64 \times 256} \approx 0.127 \text{ bits per weight},
\\]

a saving of about 0.373 bits per weight, or about 3 GB on a 65B-parameter model. The second-level quantization adds a negligible error because the scales vary smoothly across blocks. The llama.cpp K-quant formats described in Appendix A apply the same idea with 6-bit sub-block scales inside 256-weight super-blocks.

## Packing INT4 Weights

Memory and instruction sets address bytes, so two 4-bit codes share one byte. The usual convention stores element \\(2i\\) in the low nibble and element \\(2i + 1\\) in the high nibble, and a 32-bit word holds eight codes. Signed codes are stored as 4-bit two's complement; the kernel restores the sign by shifting the nibble to the top of a wider register and shifting it back arithmetically, or equivalently by subtracting 16 from any nibble above 7.

```text
 codes along a row:   q0   q1   q2   q3   q4   q5   q6   q7
 byte k  = (q_{2k+1} << 4) | (q_{2k} & 0xF)

 32-bit word (natural order):    [q7 q6 | q5 q4 | q3 q2 | q1 q0]   bits 31..0
 32-bit word (interleaved):      [q7 q5 q3 q1 | q6 q4 q2 q0]       one mask -> four even codes
```

*Figure 20.2 — Nibble packing. The natural order follows the tensor layout; an interleaved order lets one mask-and-shift extract several codes that the tensor-core fragment needs together.*

Listing 20.1 quantizes a weight matrix group-wise with the symmetric convention and packs pairs of codes into bytes. The matching unpack routine sign-extends each nibble and multiplies by the group scale.

```python
def quantize_pack_int4(W, g=128):
    """Symmetric group-wise INT4: S = absmax/7 per group of g input columns."""
    out_f, in_f = W.shape
    Wg = W.reshape(out_f, in_f // g, g)                # [out, groups, g]
    S = np.abs(Wg).max(axis=-1, keepdims=True) / 7.0   # one scale per group
    S = np.where(S == 0, 1.0, S)
    q = np.clip(np.round(Wg / S), -7, 7).astype(np.int8).reshape(out_f, in_f)
    nib = (q & 0x0F).astype(np.uint8)                  # two's-complement nibble
    packed = nib[:, 0::2] | (nib[:, 1::2] << 4)        # even col -> low nibble
    return packed, S.squeeze(-1).astype(np.float16)

def unpack_dequant_int4(packed, S, g=128):
    lo = (packed & 0x0F).astype(np.int8)
    hi = (packed >> 4).astype(np.int8)
    q = np.empty((packed.shape[0], packed.shape[1] * 2), np.int8)
    q[:, 0::2], q[:, 1::2] = lo, hi
    q = np.where(q > 7, q - 16, q)                     # sign-extend 4 -> 8 bits
    return q.reshape(q.shape[0], -1, g) * S[..., None].astype(np.float32)
```

*Listing 20.1 — Group-wise symmetric INT4 quantization with nibble packing and unpacking. Full code: `code/ch20/groupwise_int4.py`.*

GPU kernels avoid a separate integer-to-float conversion instruction per element. A common trick, used in FasterTransformer and Marlin, exploits the FP16 bit layout of Chapter 2. The FP16 pattern 0x6400 encodes 1024.0, and at that exponent one unit in the last place equals 1. OR-ing a 4-bit unsigned code \\(u\\) into the low mantissa bits produces the FP16 value \\(1024 + u\\) with a single logic operation. Subtracting 1032 then yields \\(u - 8\\), the signed code for UINT4 storage with a zero-point of 8. With an interleaved nibble order, one 32-bit logic instruction converts two codes at once into an FP16 pair. Chapter 11 described the unpack cost in instruction terms; this layout trick is how production kernels keep it to a few operations per weight.

Packing happens once, offline. The packer also reorders the matrix into the tile layout the kernel consumes, so that each thread issues wide, aligned loads and the unpacked values land directly in the registers of a tensor-core fragment. This is the weight pre-packing of Chapter 11 applied to INT4. A consequence for deployment is that two INT4 checkpoints with identical codes can be incompatible: GPTQ-style checkpoints pack eight codes into an INT32 along the input dimension, AWQ-style checkpoints pack along the output dimension with a different nibble order, and kernel-specific formats such as Marlin's add a further permutation. Appendix A lists the formats.

## Mixed-Input GEMM Kernels

A mixed-input GEMM multiplies operands of different types, here FP16 activations and INT4 weights, inside one kernel. The kernel pipelines three stages for each tile of the weight matrix: an asynchronous copy of packed weights and scales from global memory into shared memory, an unpack-and-scale step into registers, and FP16 tensor-core MMA instructions that accumulate in FP32. While the tensor cores work on tile \\(t\\), the copy engine fetches tile \\(t + 2\\) or later, so the memory system stays busy and the dequantization arithmetic hides under the memory time.

Marlin is the reference design for this kernel on NVIDIA Ampere-class GPUs. Its authors measure close to the ideal speedup, about 3.9× over FP16 on large matrices, for batch sizes up to about 16 to 32 tokens, which covers most interactive decode. Its main techniques are deep asynchronous pipelining of weight loads, an offline weight permutation that turns every load into a 16-byte vector access matching the MMA fragment layout, the FP16 bit trick for dequantization, group scales applied in FP16 after the integer-to-float step, and a work partition that keeps all streaming multiprocessors busy even for thin matrices. Later kernels apply the same pattern to newer tensor-core instructions, for example Machete on Hopper in vLLM and the CUTLASS-based weight-only kernels in TensorRT-LLM.

Listing 20.2 shows the inner loop of a fused W4A16 matrix-vector product in C-like pseudocode. The weight bytes are read exactly once, and each dequantized value lives only in a register.

```c
/* y[n] = sum_k x[k] * w[n][k]; w stored as packed INT4, one FP16 scale per group. */
void w4a16_gemv(const uint8_t *wq, const half *scales, const half *x,
                half *y, int N, int K, int g) {
    for (int n = 0; n < N; n++) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < K; k0 += g) {
            float s = (float)scales[n * (K / g) + k0 / g];
            float part = 0.0f;
            for (int k = k0; k < k0 + g; k += 2) {
                uint8_t b = wq[(n * K + k) / 2];
                int lo = (int)(b & 0xF);  lo = lo > 7 ? lo - 16 : lo;
                int hi = (int)(b >> 4);   hi = hi > 7 ? hi - 16 : hi;
                part += lo * (float)x[k] + hi * (float)x[k + 1];
            }
            acc += s * part;          /* scale applied once per group */
        }
        y[n] = (half)acc;
    }
}
```

*Listing 20.2 — Fused W4A16 matrix-vector product with the group scale factored out of the inner loop. Full code: `code/ch20/w4a16_gemv.c`.*

### Worked Example: Fused Versus Unfused Dequantization

This example measures what fusion buys for one decode step of the 4096 × 4096 query projection at batch 1. Use the H100-class accelerator from earlier, with 3.35 TB/s of bandwidth, and assume, as an illustrative figure, that its vector units execute \\(40 \times 10^{12}\\) simple integer or FP16 operations per second. Activation traffic (8 KiB in, 8 KiB out) is negligible and is ignored.

The FP16 baseline reads 33,554,432 bytes of weights, which takes 10.0 µs. The 33.6 MFLOPs of the product take about 0.03 µs at tensor-core rate, so the kernel is memory-bound and its time is about 10.0 µs.

The fused W4A16 kernel reads 8,388,608 bytes of packed weights plus 262,144 bytes of scales, 8,650,752 bytes in total, which takes 2.58 µs. Dequantization costs about four operations per weight (mask or shift, the FP16 bit trick, subtract, scale), or 67.1 million operations, which take 1.68 µs on the vector units. The pipeline overlaps this work with the memory stream, so the kernel runs in about 2.6 µs, 3.9 times faster than FP16.

An unfused implementation runs a separate dequantization kernel that reads the 8.65 MB of packed data and writes a 33.55 MB FP16 copy of the weights, then calls the FP16 matrix-vector kernel, which reads that copy back. Total traffic is 75.8 MB and the time is about 22.6 µs, 2.3 times slower than the FP16 baseline.

The lesson is that a weight-only format delivers its bandwidth gain only when dequantization happens on chip inside the consuming kernel. Chapter 16 named the failure **Dequantization Overhead**: the unpack and convert work, or the extra memory traffic it causes, eats the bandwidth saved. It appears in four situations: an unfused dequantization step as in this example; hardware with weak vector units relative to bandwidth, such as some NPUs and mobile GPUs, where the 1.68 µs of conversion grows beyond the 2.58 µs of memory time; very small groups, which add scale loads and multiplies; and batch sizes past the INT4 ridge point, where the kernel is compute-bound and the conversion work is pure overhead. The diagnostic is the achieved bandwidth of the kernel, bytes moved divided by kernel time, compared with the device peak. A memory-bound W4A16 kernel that reaches less than about 70–80% of peak bandwidth is spending its time on something other than loading weights.

## NF4 and Lookup-Table Dequantization

Chapter 3 introduced non-uniform grids, which place more levels where values are dense. Trained weights within a block follow an approximately zero-centred, bell-shaped distribution, so a grid that crowds levels near zero matches them better than uniform spacing. NormalFloat4 (NF4), introduced with QLoRA, uses levels placed at quantiles of a standard normal distribution, normalized to [−1, 1]:

\\[
\{-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0\}.
\\]

The grid has seven negative levels, an exact zero, and eight positive levels, so zero is representable and both ±1 endpoints exist. Each block of 64 weights stores one absmax constant \\(\alpha\\). Quantization divides each weight by \\(\alpha\\) and picks the nearest level; dequantization looks up the level and multiplies by \\(\alpha\\). For a block with \\(\alpha = 0.12\\), the weight 0.05 normalizes to 0.4167. The nearest level is 0.4407 (code 12), so \\(\hat w = 0.4407 \times 0.12 = 0.05288\\), an error of 0.0029.

An illustrative simulation shows where NF4 stands among 4-bit options. Draw 100,000 blocks of 64 values from a standard normal distribution and quantize each block three ways. NF4 with absmax scaling reaches an SQNR of 20.7 dB, symmetric INT4 with \\(S = \alpha/7\\) reaches 19.4 dB, and asymmetric INT4 with a per-block minimum and maximum reaches 20.8 dB. NF4 gains about 1.4 dB over symmetric INT4 at the same metadata cost; asymmetric INT4 matches it by spending a second value per block. Real weight blocks have heavier tails than a normal distribution, which narrows NF4's advantage further.

Listing 20.3 shows the NF4 quantizer and its lookup-table dequantizer.

```python
NF4 = np.array([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0],
               dtype=np.float32)

def nf4_quantize(w, block=64):
    wb = w.reshape(-1, block)
    absmax = np.abs(wb).max(axis=1, keepdims=True)         # one scale per block
    idx = np.abs(wb[..., None] / absmax[..., None] - NF4).argmin(-1)
    return idx.astype(np.uint8), absmax.astype(np.float32)

def nf4_dequantize(idx, absmax):
    return NF4[idx] * absmax                               # table lookup, then scale
```

*Listing 20.3 — NF4 block quantization and lookup-table dequantization. Full code: `code/ch20/nf4_dequant.py`.*

The lookup replaces the integer-to-float conversion. On GPUs the 16-entry table sits in registers or shared memory and costs about as much as the bit trick. On hardware without fast indexed access the lookup becomes the bottleneck. NF4 codes have no integer arithmetic meaning, so NF4 is always a weight-only, dequantize-then-multiply format. Its main use is QLoRA fine-tuning, where the frozen base model sits in NF4 with double-quantized scales while low-rank adapters train in BF16. For serving, the INT4 formats with mixed-input kernels run faster on most GPUs.

## Error Behaviour of Weight-Only Models

The error of a weight-only layer is the product of fixed weight errors and live activations. For output channel \\(n\\), the error is \\(\sum_k (\hat w_{nk} - w_{nk})\,x_k\\). A small weight error on an input channel that carries large activations contributes more than a large weight error on a quiet channel. Chapter 17 showed that LLM activations have a few channels with systematically large magnitudes, so the weights in those input columns deserve the finest representation. Round-to-nearest with group scales treats every weight the same and ignores this.

In practice, W8A16 with per-channel scales is close to lossless for 7B-class models and larger. W4A16 with \\(g = 128\\) and round-to-nearest costs a small, model-dependent increase in perplexity, and the loss grows quickly at 3 bits or for small models. Two layers deserve separate treatment: the token embedding and the output projection (the LM head), which deployments often keep at 8 or 16 bits, an instance of the Concentrated Sensitivity pattern of Chapter 16. The rest of the error is what output-aware rounding attacks.

## Summary

Weight-only quantization stores weights as INT8 or INT4 codes and keeps activations and accumulation in floating point. It removes every requantization boundary, leaves a fixed weight-representation error, and pays off when the layer is memory-bound. For a linear layer the arithmetic intensity rises from \\(T\\) to \\(4T\\) FLOPs per byte at INT4, so W4A16 kernels speed up decode at small batch and turn compute-bound at about a quarter of the batch size that FP16 needs.

The book's INT4 convention is symmetric with \\(S = \alpha/7\\) and codes in [−7, 7], or asymmetric UINT4 with \\(S = (w_{\max} - w_{\min})/15\\) and an integer zero-point. Per-channel INT4 is too coarse for transformer rows, so the scales are group-wise; group size 128 costs about an eighth of a bit per weight and restores most of the lost resolution. Double quantization compresses the scales when groups are small. NF4 replaces the uniform grid with normal quantiles and a lookup table, gaining about 1.4 dB over symmetric INT4 on Gaussian blocks.

The format pays off only inside a fused kernel. Packing places two codes per byte in a layout the kernel can unpack with a few logic operations, and mixed-input GEMM kernels such as Marlin overlap that unpacking with the weight stream. Unfused dequantization multiplies memory traffic and runs slower than FP16. The remaining weakness is round-to-nearest itself, which treats every weight equally even though some input channels amplify errors far more than others. Chapter 21 replaces it with rounding that minimizes the error of the layer's output.

## Further Reading

- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. (NF4 and double quantization.)
- Frantar, E., Castro, R. L., Chen, J., Hoefler, T., Alistarh, D. (2025). *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. PPoPP 2025 (arXiv 2024).
- Dettmers, T., Zettlemoyer, L. (2023). *The Case for 4-bit Precision: k-bit Inference Scaling Laws*. (Group size versus accuracy across bit widths.)
