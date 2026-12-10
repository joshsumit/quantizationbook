# Chapter 20: Weight-Only and Group-Wise Quantization

Chapters 17 through 19 dealt with the activation side of a transformer: outlier channels, the SmoothQuant and rotation transforms that tame them, and the FP8 formats that give activations a floating-point grid. Chapter 1 showed the other half of the problem. During decode at batch size 1, every generated token streams the full set of weights from memory, and weight bytes dominate the time per token. Shrinking those bytes speeds up decode directly, even when the activations stay in FP16 or BF16.

This chapter covers the formats that do this. It defines weight-only quantization and the regime in which it pays off, fixes one INT4 convention for the rest of the book, and applies the group-wise granularity of Chapter 5 to 4-bit weights. It then follows the weights into the kernel: how two codes share a byte, how mixed-input GEMM kernels such as Marlin dequantize inside the matrix multiply, and why a dequantization step outside the kernel erases the gain. The later sections compare NF4 with packed floating-point formats, explain W4A8 and QServe, and show how QLoRA trains adapters on an NF4 base. After reading it you will be able to compute the storage cost of any group-wise format, predict when a W4A16 kernel is memory-bound, and quantize and pack a weight matrix yourself.

## Weight-Only Quantization

Weight-only quantization stores the weights of a linear layer in a low-precision integer format and keeps the activations in floating point. In the WxAy notation of Chapter 17, the two common configurations are W8A16 (INT8 weights, FP16 or BF16 activations) and W4A16 (INT4 weights). The kernel loads the packed integer weights, converts them to FP16 inside registers, and performs an ordinary FP16 matrix multiply with FP32 accumulation. The output is an FP16 tensor, so the next layer receives exactly the kind of input it would receive in the unquantized model.

The fused path in Figure 20.1 keeps the compressed weights in memory and reconstructs
their floating-point values on chip.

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

Use the H100-class accelerator of Chapter 1: 3.35 TB/s of memory bandwidth and about 990 TFLOP/s of dense FP16 tensor-core throughput, for a ridge point of about 295 FLOPs per byte. An FP16 linear layer becomes compute-bound at about \\(T = 295\\) tokens. A W4A16 layer reaches the ridge at about \\(T = 74\\) tokens, because each weight byte now feeds four times as many FLOPs. Below that point, the ideal bandwidth-bound ratio approaches four; actual speedup depends on conversion cost and kernel utilization. Above it, both kernels are limited by the same tensor-core throughput, and W4A16 only adds dequantization work.

| Regime | Example | Effect of W4A16 |
|---|---|---|
| Memory-bound, \\(T\\) well below the INT4 ridge | Decode at batch 1–32 | Ideal byte-ratio ceiling approaches 3.9×; conversion and utilization reduce it |
| Between the INT4 and FP16 ridge points | Decode at batch 128 | Partial gain; the INT4 kernel turns compute-bound first |
| Compute-bound | Prefill of a long prompt, large-batch serving | No speedup; footprint shrinks, dequantization adds work |

*Table 20.1 — Weight-only traffic regimes as token batch size grows.*

Table 20.1 summarizes the batch regimes: W4A16 saves weight traffic while the layer is memory-bound; after it reaches the ridge, reducing arithmetic precision can raise compute throughput.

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

Per-channel INT8 weights (Chapter 5) work well for most layers. With the same absmax, the INT4 step is \\(127/7 \approx 18.1\\) times wider than the INT8 step. Under the \\(S^2/12\\) noise model of Chapter 6, the noise power grows by the square of that ratio, about 329×, and the signal-to-quantization-noise ratio drops by about 25.2 dB. A single row of a transformer weight matrix spans 4096 input channels, and a handful of large weights in that row set the absmax for all of them. For a Gaussian row of 4096 weights, the expected absmax is about \\(3.7\\sigma\\), so the per-row INT4 step is about \\(0.53\\sigma\\). The central \\(\\pm1\\sigma\\), containing about 68% of the values, rounds to codes −2 through 2. Group-wise scales restore resolution by fitting smaller ranges along the row.

## Group-Wise Quantization

Chapter 5 defined per-group granularity: each run of \\(g\\) consecutive elements along one axis gets its own scale. For a weight matrix \\(W\\) of shape [out, in], groups run along the input dimension of each row, so every output channel has \\(\text{in}/g\\) scales. With \\(g = 128\\), a 4096-wide row splits into 32 groups, and the 4096 × 4096 query projection of the running example carries \\(4096 \times 32 = 131{,}072\\) scales.

### Worked Example: Local Range Versus Global Range

This example shows how much resolution a group scale recovers for a typical weight. Consider row 0 of the illustrative query projection, and two of its groups (0-based group indices, \\(g = 128\\)). The comparison includes the per-row scale, the usual alternative to group scales.

- group 0, columns 0–127, with weights in [−0.12, 0.15];
- group 17, columns 2176–2303, with weights in [−0.48, 0.47].

Assume the whole matrix has absmax 0.52 and range [−0.52, 0.50], and row 0 has absmax 0.48. Quantize the weight \\(w = 0.05\\) under each scale.

| Scale source | Convention | \\(S\\) | Code | \\(\hat w\\) | Error |
|---|---|---|---|---|---|
| Group 0 | symmetric | 0.15/7 = 0.021429 | 2 | 0.042857 | 0.007143 |
| Group 0 | asymmetric (Z = 7) | 0.27/15 = 0.018000 | 10 | 0.054000 | 0.004000 |
| Group 17 | symmetric | 0.48/7 = 0.068571 | 1 | 0.068571 | 0.018571 |
| Group 17 | asymmetric (Z = 8) | 0.95/15 = 0.063333 | 9 | 0.063333 | 0.013333 |
| Row 0 per-channel | symmetric | 0.48/7 = 0.068571 | 1 | 0.068571 | 0.018571 |
| Whole tensor | symmetric | 0.52/7 = 0.074286 | 1 | 0.074286 | 0.024286 |

*Table 20.2 — Quantization error for one weight under group, per-row and tensor-wide scales.*

Table 20.2 compares the per-group scale with the per-row and tensor-wide alternatives. For group 0, the asymmetric code is \\(\mathrm{round}(0.05/0.018) + 7 = 3 + 7 = 10\\), and \\(\hat w = 0.018 \times (10 - 7) = 0.054\\). The per-row symmetric scale gives an error 2.6 times larger than group 0's own symmetric scale; the tensor-wide scale gives an error 3.4 times larger. Under the tensor-wide step of 0.0743, group 0's interval [−0.12, 0.15] maps to codes −2 through 2, so its 128 weights share five values. Under its own step of 0.0214, the same interval spans codes −6 through 7, fourteen values. The asymmetric grid does slightly better again for group 0 because its range is skewed toward positive values.

### Metadata Cost

Every group stores at least one FP16 scale, and asymmetric groups add a zero-point. The cost per weight is the metadata bits divided by \\(g\\). Most GPU formats pack zero-points as INT4, so an asymmetric group costs 16 + 4 = 20 metadata bits.

| Group size \\(g\\) | Scales for 4096 × 4096 | Scale bytes | Overhead vs packed INT4 | Bits/weight, symmetric | Bits/weight, asymmetric |
|---|---|---|---|---|---|
| 32 | 524,288 | 1 MiB | 12.5% | 4.500 | 4.625 |
| 64 | 262,144 | 512 KiB | 6.25% | 4.250 | 4.313 |
| 128 | 131,072 | 256 KiB | 3.125% | 4.125 | 4.156 |
| 256 | 65,536 | 128 KiB | 1.56% | 4.063 | 4.078 |
| 4096 (per-channel) | 4,096 | 8 KiB | 0.1% | 4.004 | 4.005 |

*Table 20.3 — Scale metadata and effective storage for a 4096 × 4096 matrix.*

Table 20.3 shows the metadata trade-off as group size changes. The packed INT4 weights of this matrix occupy 8 MiB (8,388,608 bytes); FP16 would need 32 MiB. Group size 128 adds 256 KiB of scales, about 3% of the INT4 payload. Smaller groups increase local resolution and scale traffic; the accuracy change must be measured for each model and calibration procedure.

### Double Quantization

When the group size falls to 64 or below, the scales themselves become a noticeable part of the footprint. Double quantization quantizes the scales. QLoRA introduced it for NF4 weights with blocks of 64: each block's FP32 absmax constant costs \\(32/64 = 0.5\\) bits per weight. Quantizing those constants to 8 bits, with one FP32 second-level scale per 256 first-level constants, reduces the cost to

\\[
\frac{8}{64} + \frac{32}{64 \times 256} \approx 0.127 \text{ bits per weight},
\\]

a saving of about 0.373 bits per weight, or about 3 GB on a 65B-parameter model. The second-level quantization adds a negligible error because the scales vary smoothly across blocks. The llama.cpp K-quant formats described in Appendix A apply the same idea with 6-bit sub-block scales inside 256-weight super-blocks.

## Packing INT4 Weights

Memory and instruction sets address bytes, so two 4-bit codes share one byte. The usual convention stores element \\(2i\\) in the low nibble and element \\(2i + 1\\) in the high nibble, and a 32-bit word holds eight codes. Signed codes are stored as 4-bit two's complement; the kernel restores the sign by shifting the nibble to the top of a wider register and shifting it back arithmetically, or equivalently by subtracting 16 from any nibble above 7.

Figure 20.2 traces a two-code word through the conversion used by the
kernel:

```text
signed INT4 codes: q0 = 3, q1 = −5
two's-complement nibbles:  0x3, 0xB
offset-8 codes:            u0 = 11, u1 = 3
packed word:               w = 0x0003000B
mask low nibble of each halfword:
  w & 0x000F000F = 0x0003000B
insert FP16 bias:           | 0x64006400 = 0x6403640B
FP16 lanes (low, high):      [1035, 1027]
subtract 1032 from each:     [3, −5] = [u0 − 8, u1 − 8]
```

*Figure 20.2 — Two packed codes through the FP16 magic-number conversion.*

Listing 20.1 quantizes a weight matrix group-wise with the symmetric convention and packs pairs of codes into bytes. The matching unpack routine sign-extends each nibble and multiplies by the group scale. The excerpt imports NumPy and matches the full runnable file.

```python
import numpy as np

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

In Figure 20.2 the FP16 pattern 0x6400 represents 1024.0, where one unit
in the last place equals 1. Combining it with an unsigned nibble \\(u\\)
produces \\(1024+u\\); subtracting the FP16 value 1032 yields \\(u-8\\).
A symmetric two's-complement nibble \\(q\\in[-8,7]\\) becomes offset-8
unsigned \\(u=q\\mathbin{\\mathrm{XOR}}8\\) before conversion. In the example,
\\(q_0=3\\) and \\(q_1=-5\\) are stored as 0x3 and 0xB, then XORed with 8 to
form 11 and 3. The 32-bit word 0x0003000B yields FP16 lanes 1035 and 1027;
subtracting 1032 gives 3 and −5. The kernel's `lop3` instruction evaluates
a three-input Boolean truth table per bit. Marlin uses it to combine the
mask and FP16 bias as
\\((w\\mathbin{\\&}0x000F000F)\\mathbin{|}0x64006400\\). A second mask extracts
the other two codes in the packed word. The pre-permuted layout places each
code in the lane and register slot expected by the tensor-core fragment.

Listing 20.4 emulates the two-lane mask-and-bias conversion and verifies all
256 pairs of signed INT4 codes.

```python
import numpy as np

def decode_pair(word):
    word = np.uint32(word)
    bits = (word & np.uint32(0x000F000F)) | np.uint32(0x64006400)
    pair = np.array([bits], dtype=np.uint32).view(np.float16)
    return pair - np.float16(1032)

def pack_pair(q0, q1):
    u0, u1 = (q0 & 15) ^ 8, (q1 & 15) ^ 8
    return (u1 << 16) | u0

word = pack_pair(3, -5)
assert word == 0x0003000B
assert np.array_equal(decode_pair(word), [3.0, -5.0])
```

*Listing 20.4 — CPU emulation of the two-code FP16 conversion. Full code: `code/ch20/lop3_dequant.py`.*

Packing happens once, offline. In Marlin's Ampere kernel, each thread's
16-byte asynchronous load supplies 32 INT4 values, and the unpack step
places the resulting FP16 values in the register layout consumed across
the MMA K-steps. This mapping avoids per-element gathers and shuffles. It
is the weight pre-packing of Chapter 11 applied to INT4. Two INT4
checkpoints with identical codes can still be incompatible: GPTQ-style
checkpoints pack along the input dimension, AWQ-style checkpoints use a
different nibble order, and kernel-specific formats such as Marlin's add
another permutation. Appendix A lists these formats.

## Mixed-Input GEMM Kernels

A mixed-input GEMM multiplies operands of different types, here FP16 activations and INT4 weights, inside one kernel. The memory path follows the GPU hierarchy from Chapter 11: HBM (global memory) feeds software-managed shared memory on each streaming multiprocessor (SM), which stages tiles before threads load values into registers. An SM schedules warps and owns its shared-memory pool and register file. A warp is a group of 32 threads; an MMA is a tensor-core matrix multiply-accumulate on a small tile, and its register-distributed inputs and accumulators are called fragments.

For each K tile, a kernel overlaps asynchronous copies of packed weights and scales with unpacking, scaling, and matrix multiplication. A two-to-four-stage pipeline keeps multiple K tiles in flight; with three stages, loading tile t+2 can begin before tile t finishes its MMA. On Ampere, `mma.sync.m16n8k16` assigns one 16×8×16 operation to a warp. `ldmatrix` loads shared-memory subtiles into the lane/register arrangement used by an MMA fragment. A CTA (thread block) owns a larger output tile and several warps cooperate on its N dimension; each warp keeps its output fragment in registers while the K loop advances.

The inner loop can be read as `cp.async(tile[t+2]) → wait(tile[t]) → lop3_unpack(B) → scale(B, S_g) → mma.sync.m16n8k16(A, B, C)`. A barrier releases each consumed shared-memory stage before the next tile reuses it.

Marlin's published results report up to about 3.9× speedup over FP16 on an NVIDIA A10 for large matrices and batch sizes up to roughly 16–32. This is a result for the paper's tested hardware, shapes, and implementation, not a general speed guarantee. The documented kernel behavior includes asynchronous copies, layout-aware prepacking, register dequantization, and work partitioning to keep SMs occupied. Later kernels, including Machete in vLLM, target different GPU generations and layouts; their results require separate measurements.

### Anatomy of a Mixed-Input GEMM

The tile hierarchy explains why packing is part of the kernel design. Consider an illustrative CTA output tile of \\(M_t=16\\), \\(N_t=64\\), and a reduction tile of \\(K_t=128\\), with group size \\(g=128\\). Eight warps each own a 16×8 output slice. Each warp performs eight \\(m16n8k16\\) MMA steps to cover the 128-element reduction. In the B operand, a 128-bit load holds 32 INT4 values for one thread. Those values provide the eight successive four-value B fragments that thread supplies to the warp's K steps. A pre-permuted checkpoint places them in the lane/register order expected by the MMA instructions, avoiding per-value gather or shuffle operations.

After unpacking, the kernel applies the group scale in FP16 before the MMA. With \\(g=128\\) and \\(K_t=128\\), one scale covers each output row's B fragment for the K tile. The scale is reused across the fragments for that group, while scale values and dequantized operands remain live in registers. This reuse saves repeated scale traffic; the registers holding scales and partial fragments still contribute to register pressure.

The pipeline depth trades latency hiding against shared-memory use. For the illustrative tile above, each stage contains \\(16\\times128\\times2=4096\\) bytes of FP16 activations, \\(64\\times128/2=4096\\) bytes of packed INT4 weights, and \\(64\\times2=128\\) bytes of FP16 scales: 8,320 bytes total. Three stages require 24,960 bytes (24.375 KiB), before alignment, barriers, and any extra buffers. A deeper pipeline can have more loads in flight, but consumes more shared memory and can leave fewer CTAs resident on an SM. The actual stage count and occupancy depend on the target GPU and tile configuration.

Batch-one decode has a short M dimension, so an ordinary M-by-N grid may launch too few CTAs to occupy all SMs. Split-K partitions the reduction dimension among CTAs and combines their partial sums; stream-K distributes K work units across CTAs to fill otherwise idle execution slots. Both schedules add partial-sum handling, and split-K changes floating-point summation order. Chapter 16 discusses the resulting reproducibility trade-off. Marlin's stripe scheduler is one documented approach to balancing work across SMs while limiting cross-CTA reductions.

Hopper changes the matrix instruction interface. `wgmma.mma_async` is a warpgroup operation: 128 threads cooperate, and its common descriptor path reads operand B from shared memory while the accumulator remains in registers. An Ampere-style kernel that dequantizes B into per-thread registers must therefore stage the converted tile into shared memory for that path; alternative operand-source paths are instruction- and datatype-specific. This extra staging changes the balance between registers, shared memory, and asynchronous matrix operations. The exact schedule belongs to the kernel implementation, not to the W4A16 format itself.

Listing 20.2 shows the inner loop of a fused W4A16 matrix-vector product in C-like pseudocode. The weight bytes are read exactly once, and each dequantized value lives only in a register.

```c
/*
 * y[n] = sum_k x[k] * w[n][k];
 * w is packed INT4 with one FP16 scale per group.
 */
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

## W4A8 and QServe

W4A8 stores weights in INT4 and quantizes activations to 8 bits, so both
operands can use an integer matrix multiply. QServe's QoQ method first
quantizes each output channel's weights to INT8 with a protected range
\\([-119,119]\\), then quantizes each group of those INT8 values to UINT4.
For each group, an integer step \\(s_g\\) and zero-point \\(z_g\\) reconstruct
the INT8-domain weight as
\\[
\\hat q^{(0)}_w = q^{(4)}_w s_g - z_g s_g .
\\]
The protected range leaves room for this reconstruction to stay in INT8.
Keeping the scale and zero-point product in the integer domain lets the
kernel unpack INT4 values, multiply by \\(s_g\\), and subtract the
precomputed \\(z_gs_g\\) correction before the INT8 tensor-core multiply.
The per-channel scale from the first quantization level is applied at the
corresponding scale boundary. This progressive quantization avoids a
floating-point dequantization of every weight in the main multiply.
QServe combines this W4A8 path with a four-bit KV cache in its W4A8KV4
system; Chapter 22 covers KV-cache quantization.

The name W4A8 specifies bit widths; the activation format still needs to be
stated. QoQ uses INT8 activations. A separate Hopper implementation uses
FP8 activations and converts unpacked weights into the operand format its
WGMMA kernel accepts; its scaling and conversion path differs from QoQ.
The format label alone does not establish which kernel path or performance
to expect. Lin et al. describe QoQ and QServe's integer path; the Hopper
FP8 path is documented separately by Cohere.

### Worked Example: Fused Versus Unfused Dequantization

This illustrative calculation estimates fusion's effect for one decode step of the 4096 × 4096 query projection at batch 1. Use the H100-class accelerator from earlier, with 3.35 TB/s of bandwidth, and assume its vector units execute \\(40 \times 10^{12}\\) simple integer or FP16 operations per second. Activation traffic (8 KiB in, 8 KiB out) is negligible and is ignored. The resulting times are roofline estimates, not measured kernel benchmarks; cache behavior, kernel efficiency, and scheduling change realized latency.

The FP16 baseline reads 33,554,432 bytes of weights, which takes 10.0 µs. The 33.6 MFLOPs of the product take about 0.03 µs at tensor-core rate, so the kernel is memory-bound and its time is about 10.0 µs.

The fused W4A16 kernel reads 8,388,608 bytes of packed weights plus 262,144 bytes of scales, 8,650,752 bytes in total, which takes 2.58 µs. Dequantization costs about four operations per weight (mask or shift, the FP16 bit trick, subtract, scale), or 67.1 million operations, which take 1.68 µs on the vector units. The pipeline overlaps this work with the memory stream, so the kernel runs in about 2.6 µs, 3.9 times faster than FP16.

An unfused implementation runs a separate dequantization kernel that reads the 8.65 MB of packed data and writes a 33.55 MB FP16 copy of the weights, then calls the FP16 matrix-vector kernel, which reads that copy back. Total traffic is 75.8 MB and the time is about 22.6 µs, 2.3 times slower than the FP16 baseline.

A weight-only format delivers its bandwidth gain when dequantization stays on chip inside the consuming kernel. Chapter 16 named the failure **Dequantization Overhead**: the unpack and convert work, or the extra memory traffic it causes, eats the bandwidth saved. It appears in four situations: an unfused dequantization step as in this example; hardware with weak vector units relative to bandwidth, such as some NPUs and mobile GPUs, where the 1.68 µs of conversion grows beyond the 2.58 µs of memory time; small groups, which add scale loads and multiplies; and batch sizes past the INT4 ridge point, where the kernel is compute-bound and the conversion work is pure overhead. The diagnostic is achieved bandwidth—bytes moved divided by kernel time—compared with the device peak. A gap from peak bandwidth motivates inspection of unpack instructions, scale loads, occupancy, and launch overhead; the gap alone does not identify a cause.

## NF4 and Lookup-Table Dequantization

Chapter 3 introduced non-uniform grids, which place more levels where values are dense. Trained weights within a block follow an approximately zero-centered, bell-shaped distribution, so a grid that crowds levels near zero matches them better than uniform spacing. NormalFloat4 (NF4), introduced with QLoRA, uses levels placed at quantiles of a standard normal distribution, normalized to [−1, 1]:

\\[
\{-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0\}.
\\]

The codebook levels are normal-distribution quantiles arranged on each side of an exact zero, then normalized so the endpoints are −1 and 1. This gives seven negative levels and eight positive levels. Each block of 64 weights stores one absmax constant \\(\alpha\\). Quantization divides each weight by \\(\alpha\\) and picks the nearest level; dequantization looks up the level and multiplies by \\(\alpha\\). For a block with \\(\alpha = 0.12\\), the weight 0.05 normalizes to 0.4167. The nearest level is 0.4407 (code 12), so \\(\hat w = 0.4407 \times 0.12 = 0.05288\\), an error of 0.0029.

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
    # Table lookup, then scale.
    return NF4[idx] * absmax
```

*Listing 20.3 — NF4 block quantization and lookup-table dequantization. Full code: `code/ch20/nf4_dequant.py`.*

The lookup replaces integer-to-float conversion. On GPUs the 16-entry table sits in registers or shared memory; its cost depends on the kernel's lookup and data-movement path. NF4 codes have no integer arithmetic meaning, so the kernel reconstructs floating-point weights before multiplication.

## QLoRA: Adapting an NF4 Base

QLoRA fine-tunes a frozen, quantized base model by backpropagating gradients through its NF4 weights into trainable low-rank adapters. An adapter adds a low-rank update \\(\\Delta W = BA\\) to a frozen matrix \\(W\\); its rank is much smaller than the input and output dimensions. The base weights are dequantized for the forward and backward matrix multiplies, while gradients update the adapter parameters. QLoRA's double-quantized scales reduce the base-weight metadata described earlier; its paged optimizer addresses memory spikes during training.

The training checkpoint and serving checkpoint can differ. Serving may keep the NF4 base and apply the adapter as a separate low-rank branch, or merge the update into the base and quantize the merged matrix for a fused low-bit kernel. Merging and requantizing changes the represented weights, so evaluate the final deployed checkpoint after that conversion. LoftQ initializes the quantized weights and adapter together to reduce their initial mismatch; QA-LoRA modifies the group-wise adaptation so the merged result remains quantized. These methods change the training or conversion procedure; they do not make a separately quantized serving artifact numerically identical to the training model.

## Other Packed Weight Formats

The packed layout in this chapter also applies to floating-point 4-bit formats. MXFP4 and NVFP4 use block scales whose formats and scaling rules are defined in Chapter 19; kernels must unpack both the four-bit values and their associated scale metadata. OpenAI's gpt-oss models provide a deployed example: their MoE linear projection weights use MXFP4. Three-bit weights have a less regular boundary: ten codes occupy 30 bits of a 32-bit word, or implementations can split code bits into planes. Either layout needs extra shifts and masks when a code crosses a word boundary. The bit width alone therefore does not predict the unpack cost.

## Published W4 Evaluation

Table 20.4 reproduces one published comparison for LLaMA3-8B with 4-bit weights, 16-bit activations, and group size 128. The study calibrated with 128 WikiText2 sequences of length 2048 and reports WikiText2 perplexity and zero-shot PIQA accuracy. These numbers characterize that study's model, calibration, and evaluation setup; they are not a general ranking of the algorithms.

| Method | WikiText2 perplexity ↓ | PIQA accuracy ↑ |
|---|---:|---:|
| RTN | 8.5 | 76.6% |
| GPTQ | 6.5 | 78.4% |
| AWQ | 6.6 | 79.1% |

*Table 20.4 — Published LLaMA3-8B W4A16 results at group size 128.*

Huang et al.'s LLaMA3-8B results show that code-selection method changes perplexity and task accuracy at the same nominal bit width and group size. The reported values have no confidence intervals in the source table, so the small AWQ–GPTQ difference on PIQA should not be read as a statistically established advantage. Kumar et al.'s precision scaling study separately finds that post-training quantization degradation rises with more pretraining data; this scaling result describes a trend across studied models, not a guarantee for every model family.

## Embeddings and the LM Head

The input embedding table is accessed by token ID, so a decode step reads only the selected rows. For a 128,256-token vocabulary and hidden width 4096, BF16 storage is \\(128{,}256\\times4096\\times2=1{,}050{,}673{,}152\\) bytes, about 1.05 GB. Quantizing the table reduces checkpoint and memory-capacity cost; it does not save the same per-token bandwidth as quantizing a dense layer that streams every weight each step. Per-row scales let each token vector use its own range.

The LM head maps the final hidden state to vocabulary logits, which feed the next-token sampler directly. Its quantization error can change the relative ordering of close logits. A tied embedding and LM head share one weight matrix, so deployment must choose a representation that satisfies the stricter output-projection requirement. A conservative choice is to retain a tied matrix in higher precision; when the tensors are separate, per-row embedding quantization and per-output-channel or group-128 head quantization are reasonable candidates for evaluation.

Measure head sensitivity on the target model by recording the FP16 logits for a fixed calibration set, quantizing only the head at INT8 and then INT4 group-128, and reporting mean KL divergence from the reference distribution alongside token-rank changes. The cited LLaMA3 comparison quantizes transformer weights as a whole and does not isolate the head, so it supplies no model-specific head-only KL value. The measurement requires the checkpoint and evaluation prompts; a synthetic value would not substitute for it.

## Error Behavior of Weight-Only Models

The error of a weight-only layer is the product of fixed weight errors and live activations. For output channel \\(n\\), the error is \\(\sum_k (\hat w_{nk} - w_{nk})\,x_k\\). A small weight error on an input channel that carries large activations contributes more than a large weight error on a quiet channel. Chapter 17 showed that LLM activations have a few channels with systematically large magnitudes, so the weights in those input columns deserve the finest representation. Round-to-nearest with group scales treats every weight the same and ignores this.

Perplexity and task accuracy depend on the model, calibration set, and code-selection method, as Table 20.4 illustrates. The embedding and LM head have different traffic and error paths, so they need separate measurements. Chapter 21 describes output-aware rounding, which uses layer responses to choose codes.

## Summary

Weight-only quantization stores weights as INT8 or INT4 codes and keeps activations and accumulation in floating point. It removes every requantization boundary, leaves a fixed weight-representation error, and pays off when the layer is memory-bound. For a linear layer the ideal arithmetic intensity rises from \\(T\\) to \\(4T\\) FLOPs per byte at INT4, moving the compute-bound threshold to about a quarter of the FP16 batch size.

The book's INT4 convention is symmetric with \\(S = \alpha/7\\) and codes in [−7, 7], or asymmetric UINT4 with \\(S = (w_{\max} - w_{\min})/15\\) and an integer zero-point. Per-channel INT4 is too coarse for transformer rows, so the scales are group-wise; group size 128 adds one eighth of a bit per weight in FP16 scales. Double quantization compresses the scales when groups are small. NF4 replaces the uniform grid with normal quantiles and a lookup table, gaining about 1.4 dB over symmetric INT4 on Gaussian blocks.

Mixed-input kernels fuse unpacking with matrix multiplication; the illustrative unfused path moves more bytes than the FP16 baseline. W4A8 adds quantized activations, while QLoRA trains low-rank adapters on an NF4 base. The remaining weakness of round-to-nearest is its equal treatment of weights whose input channels contribute different amounts of output error. Chapter 21 replaces it with rounding that minimizes the error of the layer's output.

## Further Reading

- Cohere. (2026). *Production-Ready W4A8: vLLM Integration Explained*. Engineering Blog.
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
- Dettmers, T., Zettlemoyer, L. (2023). *The Case for 4-bit Precision: k-bit Inference Scaling Laws*. ICML.
- Frantar, E., Castro, R. L., Chen, J., Hoefler, T., Alistarh, D. (2025). *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. PPoPP.
- Huang, W., Ma, X., Qin, H., Zheng, X., Lv, C., Chen, H., Luo, J., Qi, X., Liu, X., Magno, M. (2024). *How Good Are Low-bit Quantized LLaMA3 Models? An Empirical Study*. arXiv:2404.14047.
- Kumar, T., Ankner, Z., Spector, B. F., Bordelon, B., Muennighoff, N., Paul, M., Pehlevan, C., Ré, C., Raghunathan, A. (2024). *Scaling Laws for Precision*. arXiv:2411.04330.
- Li, Y., Yu, Y., Liang, C., He, P., Karampatziakis, N., Chen, W., Zhao, T. (2024). *LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models*. ICLR.
- Lin, Y., Tang, H., Yang, S., Zhang, Z., Xiao, G., Gan, C., Han, S. (2025). *QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving*. MLSys.
- NVIDIA. (2026). *Warpgroup MMA Programming Guide*. CUTLASS Documentation.
- OpenAI. (2025). *gpt-oss Model Card*. Documentation.
- vLLM Project. (2026). *Machete*. vLLM 0.14.0 Documentation.
- Xu, Y., Xie, L., Gu, X., Chen, X., Chang, H., Zhang, H., Chen, Z., Zhang, X., Tian, Q. (2024). *QA-LoRA: Quantization-Aware Low-Rank Adaptation of Large Language Models*. ICLR.
