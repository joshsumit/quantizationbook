# Chapter 11: Hardware Execution Constraints

Chapters 7 through 10 built integer inference from the arithmetic up: INT32 accumulation with folded zero-points, a graph of domains and boundaries, fixed-point requantization, and fusion that moves requantization into the GEMM epilogue. All of it assumed that the target can execute the operations efficiently. Whether it can depends on the instructions the hardware provides, the operators and types its software stack implements, and the memory layouts its kernels expect.

This chapter maps the earlier mechanisms onto real hardware. It describes the integer dot-product instructions on x86, Arm and NVIDIA GPUs, including the saturation behaviour that one of them imposes. It covers narrow formats, weight pre-packing, the capability envelope that decides which operators run natively, the cost of falling back to float, the cost of precision boundaries in mixed-precision graphs, and layout and alignment. It ends with the symptoms each constraint produces. Afterwards you can read a target's specification, predict which parts of a quantized model will run fast, and recognise the signatures of the slow parts.

## From Integer Datapaths to Instructions

An 8-bit integer multiplier needs a small fraction of the area and energy of an FP32 multiplier, because it has no exponent alignment, normalisation or rounding logic (Chapter 1 gave the energy figures). Hardware designers spend that saving on width: one instruction performs many 8-bit multiplies and adds their products into wider accumulators. Every such instruction has a fixed shape, defined by the operand types it accepts, how many products it sums into each accumulator, the accumulator width, and whether it saturates. A quantized kernel's job is to map the GEMM of Chapter 7 onto that shape.

The table summarises the instructions this chapter discusses. MACs are counted per instruction, and one MAC is two operations (Appendix C).

| Target | Instruction | Operands | MACs per instruction | Accumulator | Overflow behaviour |
|---|---|---|---|---|---|
| x86 AVX2 / AVX-512BW | `vpmaddubsw` | UINT8 × INT8 pairs | 32 / 64 (into INT16) | INT16 | saturates |
| x86 AVX-512 VNNI | `vpdpbusd` | UINT8 × INT8, groups of 4 | 64 | INT32 | wraps |
| Arm Armv8.2+ dot product | `SDOT` / `UDOT` | INT8 × INT8 or UINT8 × UINT8, groups of 4 | 16 | INT32 | wraps |
| Arm I8MM | `SMMLA`, `USDOT` | 2×8 by 8×2 matrix; mixed sign | 32 | INT32 | wraps |
| NVIDIA Pascal (sm_61) and later | `dp4a` | INT8 or UINT8, groups of 4 | 4 per thread | INT32 | wraps |
| NVIDIA Ampere tensor core | `mma.sync` m16n8k32 | INT8 or UINT8 | 4,096 per warp | INT32 | wraps |

The table shows that operand signedness, group size and overflow behaviour all vary. These properties decide which activation type a kernel prefers, how it packs weights, and whether its results can differ from the exact integer arithmetic of Chapter 7.

### x86: vpmaddubsw and VNNI

Before VNNI, x86 kernels used a three-instruction sequence. `vpmaddubsw` multiplies unsigned bytes from one operand by signed bytes from the other and adds adjacent pairs of products into 16-bit lanes with signed saturation. `vpmaddwd` against a vector of ones widens pairs of those 16-bit sums to 32 bits, and `vpaddd` adds them to the accumulator. The weak point is the first step. Chapter 7 showed that two UINT8 × INT8 products can sum to 64,770, far above the INT16 maximum of 32,767. When that happens, `vpmaddubsw` silently returns 32,767 and the dot product is wrong.

PyTorch's x86 backend addresses this with its `reduce_range` option, which quantizes activations to 7 bits, [0, 127]. Two products of at most \\(127 \times 127\\) sum to 32,258, and \\(2 \times 127 \times (-128) = -32{,}512\\), so both fit in INT16. The price is half the activation codes, one bit of resolution. Restricting the weights to a smaller range gives the same guarantee at the cost of weight resolution.

```python
import numpy as np

def vpmaddubsw(a_u8, b_s8):
    """Emulate one int16 lane: a0*b0 + a1*b1 with signed saturation to int16."""
    s = int(a_u8[0]) * int(b_s8[0]) + int(a_u8[1]) * int(b_s8[1])
    return max(-32768, min(32767, s)), s

def vpdpbusd(acc_s32, a_u8, b_s8):
    """Emulate one int32 lane of VNNI: acc + sum of four u8*s8 products, no saturation."""
    return acc_s32 + sum(int(a) * int(b) for a, b in zip(a_u8, b_s8))

print(vpmaddubsw([255, 255], [127, 127]))       # (32767, 64770): saturated
print(vpmaddubsw([127, 127], [127, 127]))       # (32258, 32258): 7-bit activations fit
print(vpmaddubsw([255, 255], [-128, -128]))     # (-32768, -65280): saturated
print(vpdpbusd(0, [255] * 4, [127] * 4))        # 129540: exact in INT32
```

*Listing 11.1 — Emulating the INT16 saturation of `vpmaddubsw` and the exact INT32 accumulation of `vpdpbusd`. Full code: `code/ch11/x86_int8_lanes.py`.*

AVX-512 VNNI, introduced with Intel's Cascade Lake processors and later offered in a 256-bit form as AVX-VNNI, replaces the sequence with one instruction. `vpdpbusd` multiplies four unsigned bytes by four signed bytes and adds all four products directly to a 32-bit lane, with no 16-bit intermediate. A 512-bit register holds 16 lanes, so one instruction performs 64 MACs, and the accumulation is exact up to the INT32 limits of Chapter 7. A saturating variant, `vpdpbusds`, exists for code that wants saturation. Newer Intel cores add the AVX-VNNI-INT8 extension, whose 128- and 256-bit `vpdpbssd` multiplies signed bytes by signed bytes.

The instruction is asymmetric: the first multiplicand is unsigned and the second is signed. UINT8 activations and INT8 weights, the running example's layout, map onto it directly. For INT8 activations, kernels add 128 to every activation code, which maps [-128, 127] onto [0, 255], and subtract the resulting \\(128 \sum_k q_{w,n,k}\\) from each output. That correction depends only on the weights, so it folds into the bias exactly as the zero-point term did in Chapter 7. oneDNN calls this the signed-input compensation. Intel's AMX extension, available from Sapphire Rapids onward, goes further with tile registers and a `TDPBUSD` instruction that multiplies whole tiles of the same operand types.

The kernel below computes 16 output channels for one row with VNNI intrinsics. It broadcasts four activation bytes to all lanes and multiplies them by four weights from each of 16 channels, which requires the weights in the packed layout of Listing 11.4.

```c
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

/* 16 output channels of y = x . W^T for one token, AVX-512 VNNI.
   x: UINT8 [K], Wp: packed INT8 [K/4][16][4] (Listing 11.4), K % 4 == 0.
   bias_fold[16] holds b_q - Z_x * w_sum (Chapter 7). */
void dot16_vnni(const uint8_t *x, const int8_t *Wp, const int32_t *bias_fold,
                int32_t *y, int K) {
    __m512i acc = _mm512_loadu_si512(bias_fold);
    for (int k = 0; k < K; k += 4) {
        int32_t x4;
        memcpy(&x4, x + k, 4);                          /* 4 activations, one dword */
        __m512i a = _mm512_set1_epi32(x4);             /* broadcast to 16 lanes */
        __m512i b = _mm512_loadu_si512(Wp + k * 16);   /* 16 channels x 4 weights */
        acc = _mm512_dpbusd_epi32(acc, a, b);          /* acc += sum of 4 u8*s8 */
    }
    _mm512_storeu_si512(y, acc);
}
```

*Listing 11.2 — An AVX-512 VNNI inner loop for 16 output channels. Full code: `code/ch11/dot16_vnni.c`.*

### Arm: SDOT and SMMLA

Arm added integer dot-product instructions in Armv8.2-A as an optional feature, made mandatory from Armv8.4-A. `SDOT` multiplies groups of four signed bytes and adds each group's sum to a 32-bit lane, and `UDOT` does the same for unsigned bytes. A 128-bit NEON register holds four lanes, so one instruction performs 16 MACs. Both operands must have the same signedness, so kernels either use INT8 activations or apply a compensation term like the VNNI one. The I8MM extension, optional from Armv8.2-A and mandatory from Armv8.6-A, adds `USDOT` for mixed signedness and `SMMLA`, which multiplies a 2×8 matrix of bytes by an 8×2 matrix and accumulates a 2×2 block of INT32 results. `SMMLA` performs 32 MACs per instruction, twice the work of `SDOT`, and reuses each loaded operand twice, so kernels pack their weights into 2×8 blocks to use it. The SVE and SME extensions provide scalable-vector and matrix-tile versions of the same operations.

### NVIDIA GPUs: dp4a and Tensor Cores

NVIDIA GPUs from compute capability 6.1 (Pascal) onward provide `dp4a`, which computes a four-way INT8 dot product and adds it to an INT32 value in a single instruction per thread. Tensor cores, available for integer types from the Turing generation onward, operate at warp level on whole matrix fragments. On Ampere, an `mma.sync` instruction with shape m16n8k32 multiplies a 16×32 INT8 tile by a 32×8 tile and accumulates a 16×8 INT32 tile: 4,096 MACs per instruction. Turing, Ampere and Ada Lovelace tensor cores also accept INT4 operands, with twice the reduction depth per instruction. Ada Lovelace adds FP8 to its tensor cores. Hopper's warpgroup instructions (`wgmma`) accept INT8 and FP8 and have no INT4 type, and Hopper's datasheets list no INT4 throughput. Blackwell adds 4-bit and 6-bit floating-point formats. Tensor-core kernels load fragments in layouts that the instructions define, which is another form of the packing discussed later in this chapter.

## Narrow Formats: INT4 and FP8

Most hardware has no native INT4 multiply. The exceptions are the INT4 tensor-core paths of Turing, Ampere and Ada Lovelace GPUs and some NPUs. Everywhere else, an INT4 weight must be unpacked before it can be used. Two weights share a byte, so each needs a shift or mask to extract it, a sign extension, a conversion to the compute type and a multiply by its scale. The byte 0xB3, for example, holds the low nibble 3 and the high nibble 0xB, which is -5 in 4-bit two's complement.

```c
#include <stdint.h>
/* Unpack 2*n signed INT4 weights (two per byte, low nibble first) and dequantize
   with one scale per group of 128. Each weight costs a shift or mask, a sign
   extension, a convert and a multiply before any FMA can use it. */
void unpack_int4_dequant(const uint8_t *packed, const float *group_scale,
                         float *w, int n) {
    for (int i = 0; i < n; ++i) {
        uint8_t byte = packed[i];
        int8_t lo = (int8_t)(byte << 4) >> 4;          /* sign-extend low nibble */
        int8_t hi = (int8_t)byte >> 4;                 /* arithmetic shift: high nibble */
        float s = group_scale[(2 * i) / 128];
        w[2 * i]     = s * (float)lo;
        w[2 * i + 1] = s * (float)hi;
    }
}
```

*Listing 11.3 — Unpacking and dequantizing INT4 weights with one scale per group (Chapter 5). Full code: `code/ch11/unpack_int4.c`.*

That work is several instructions per weight, and it runs before any multiply-accumulate. When a layer is memory-bound, as in single-row decoding (Chapter 1), the ALUs are idle while waiting for weights, and the unpacking fits in that idle time; INT4 weights then deliver close to their 4× bandwidth saving over FP16. When the layer is compute-bound, the unpacking competes with the arithmetic and the saving shrinks or disappears. Chapter 20 develops the kernels that interleave unpacking with tensor-core matrix multiplies.

FP8 is a hardware capability in the same sense. NVIDIA Ada Lovelace, Hopper and Blackwell GPUs, AMD Instinct MI300-series and later accelerators, and Intel Gaudi 2 and 3 execute FP8 matrix multiplies natively, and targets without FP8 units must convert FP8 to a wider type first. Chapter 19 covers the FP8 formats and how their scales are chosen.

## Weight Pre-Packing

The VNNI kernel in Listing 11.2 loads 64 bytes of weights per instruction: four consecutive reduction elements for each of 16 output channels. The weights are stored as [out, in] (Appendix C), where those 64 bytes are scattered across 16 rows. **Weight pre-packing** reorders the weight tensor once, when the model is loaded or compiled, into the order the instruction consumes. For VNNI, the packed shape is [N/16, K/4, 16, 4]. For `SMMLA` it is blocks of 2×8, and for tensor cores it is the fragment layout of the chosen instruction shape. Packing pads each dimension to a multiple of its block size with zero weights, which contribute nothing to the dot product.

The packing pass is also where the compiler finishes the constant arithmetic of Chapters 7 and 9. It computes the per-channel weight sums, folds the activation zero-point and any signed-input compensation into the bias, and stores the per-channel multipliers and shifts next to the packed weights. After packing, a quantized layer consists of one packed weight buffer and a few small per-channel vectors, and the kernel does no setup at inference time. ONNX Runtime, oneDNN and XNNPACK all pre-pack; the cost is load time and, if the original layout is kept for other uses, a second copy of the weights.

```python
import numpy as np

def pack_vnni(W, n_block=16, k_block=4):
    """W: int8 [N, K] (row = output channel). Returns [N/16, K/4, 16, 4] so that one
    64-byte load feeds vpdpbusd: 16 output channels x 4 consecutive k values."""
    N, K = W.shape
    Np = -(-N // n_block) * n_block                    # pad N and K up to the block size
    Kp = -(-K // k_block) * k_block
    Wp = np.zeros((Np, Kp), dtype=np.int8)             # padded weights are zero
    Wp[:N, :K] = W
    packed = Wp.reshape(Np // n_block, n_block, Kp // k_block, k_block)
    packed = np.ascontiguousarray(packed.transpose(0, 2, 1, 3))
    w_sum = Wp.astype(np.int32).sum(axis=1)            # per-channel sum: Z_x and +128 terms
    return packed, w_sum

W = np.arange(-64, 64, dtype=np.int8).reshape(16, 8)
packed, w_sum = pack_vnni(W)
print(packed.shape, packed[0, 0, :2])                 # (1, 2, 16, 4) first two channels
```

*Listing 11.4 — Pre-packing INT8 weights for VNNI and computing per-channel weight sums. Full code: `code/ch11/pack_weights_vnni.py`.*

## The Capability Envelope

A quantized model runs fast only where the target supports exactly what the model asks for. The set of supported combinations is the target's **capability envelope**: the operators it implements in integer arithmetic, the types for each operator's inputs and outputs, the granularities its kernels accept, the layouts they expect, and the fusion recipes it recognises. A typical INT8 envelope includes convolution, matrix multiplication, elementwise add, ReLU, pooling and concatenation, all with per-channel weights and per-tensor activations. Layer normalization, GELU, softmax and newer attention variants, the transformer operators of Chapter 17, are often outside it, or inside it only for particular shapes.

Toolchains publish their envelopes as operator support tables: the TFLite delegate support lists, the Qualcomm QNN operator definitions, the TensorRT support matrix, and the per-provider capability checks in ONNX Runtime. A runtime uses the envelope to partition the graph. Each maximal subgraph that the accelerator supports becomes one partition, and the operators between partitions run on a fallback device, usually the CPU in float. Granularity is part of the envelope too. A target that supports only per-tensor weight scales forces one scale on every channel, so the channel with the widest range sets the step size for all the others, with the resolution loss Chapter 5 described. A target that supports only symmetric activations forces \\(Z = 0\\) and wastes half the codes of a post-ReLU tensor.

## Fallback and Its Cost

When an operator lies outside the envelope, the runtime either rejects the model or **falls back**: it dequantizes the operator's inputs to float, runs a float kernel, and quantizes the outputs back to the integer domain. Each fallback adds a dequantize and a quantize boundary, materialises float tensors that are two or four times larger than their 8-bit forms, and splits a fusion chain.

For a [1, 256, 56, 56] tensor, the INT8 form occupies 0.80 MB and the FP32 form 3.21 MB. A native INT8 elementwise operator reads and writes the INT8 tensor, moving 1.61 MB, about 1.8 µs at 900 GB/s. The fallback sequence reads 0.80 MB and writes 3.21 MB to dequantize, reads and writes 3.21 MB for the float operator, and reads 3.21 MB and writes 0.80 MB to quantize again: 14.45 MB, about 16 µs, nine times the native cost. When the fallback runs on a different processor from the accelerator, the tensors also cross between devices, and the transfer and synchronisation often cost more than the computation. A model with a handful of fallback operators per layer can therefore run slower than the same model entirely in float, because the float model has no conversions at all. Always check where the runtime placed each operator before interpreting a latency number.

## Precision Boundaries in Mixed-Precision Graphs

Some models keep sensitive layers in FP16 and run the rest in INT8, a configuration called mixed precision that Chapter 15 develops. Every transition between an INT8 region and an FP16 region is a precision boundary, implemented by a dequantize or quantize operation. Each costs a conversion, doubles the bytes on the FP16 side, and limits fusion, because most fused kernels expect one type throughout.

The cost depends more on the number of transitions than on the number of FP16 layers. A contiguous FP16 region has two boundaries however many layers it contains, while alternating INT8 and FP16 layers creates two boundaries per FP16 layer. Kernels can absorb the conversions: an INT8 GEMM can dequantize its output in the epilogue and store FP16 directly, and an FP16 consumer can quantize in its output stage. Place boundaries where a kernel can absorb them in this way, and group sensitive layers into contiguous regions where the model allows it.

## Layout and Alignment

Quantization changes how many values fit in one memory transaction. A 256-bit load fetches 32 INT8 values or 8 FP32 values, so an INT8 kernel feeds its arithmetic units four times as many operands per load. That advantage depends on the data being laid out the way the instructions consume it. For convolutions on CPUs and NPUs, the preferred layout is usually NHWC, with channels contiguous in memory, because the dot product runs along the channel dimension and the dot-product instructions consume consecutive bytes. Many NPUs and DSPs go further and use blocked layouts such as NC/4HW4, which interleave four channels in each 32-bit word, or nChw16c on x86.

Blocked layouts and tiled matrix units require dimensions to be multiples of the block size. A channel count that is not a multiple of 4, 16 or 32 is padded, and a weight matrix with 513 rows padded to 544, the next multiple of 32, carries 6.0% extra memory and bandwidth. Dimensions that cannot be padded send execution to a remainder path, which on some targets is scalar code with a fraction of the vector throughput. Layout conversions between NCHW and NHWC at partition edges cost a full pass over the tensor each time. Choose model dimensions that are multiples of the target's block size, and keep each partition in one layout.

## Hardware Constraints and Their Symptoms

Each constraint in this chapter produces a recognisable symptom. Chapter 16 gives these failure patterns their names and a diagnostic procedure; the table here records the mechanisms and the first check for each.

| Constraint | Mechanism | What you observe | First check |
|---|---|---|---|
| Operator outside the envelope | dequantize → float op → quantize | quantized model no faster, or slower, than float | per-operator placement in the runtime profile |
| Missing fusion recipe | extra boundaries and tensor passes | many small kernels; small accuracy loss at merges | optimized graph: count Q, DQ and requantize nodes |
| Accumulator too narrow | wraparound or saturation | large errors at specific outputs; no NaN or Inf | worst-case bound \\(K \cdot \max\lvert q_x \rvert \cdot \max\lvert q_w \rvert\\); compare against an INT64 reference |
| INT16 saturation in `vpmaddubsw` | pairs of products clamp to 32,767 | small systematic errors for large activations | backend `reduce_range` setting; VNNI availability |
| Misaligned dimensions | padding or remainder path | INT8 throughput close to FP16 | dimensions against the block size |
| Per-tensor weights forced | one scale for all channels | accuracy loss concentrated in narrow-range channels | per-channel weight ranges |

Integer overflow deserves emphasis because its symptom is easy to misread. Integer arithmetic has no NaN or infinity: an overflowing INT32 accumulator wraps to a value of the wrong sign or magnitude, and a saturating instruction returns its maximum. Neither raises a flag. A NaN in a quantized model's output therefore comes from a float part of the graph, such as a fallback operator or a dequantized output fed to a float operation. Detect integer overflow by bounding the accumulator analytically or by recomputing a layer with 64-bit accumulation and comparing.

Before tuning any quantization parameter on a new target, compare the model against the target's envelope. The checklist below covers the properties that this chapter showed to matter.

1. Integer kernel coverage: convolution, matrix multiplication, elementwise operations, pooling, normalization and activations.
2. Supported types per operator: INT8, UINT8, INT16, INT4, FP8, FP16, BF16.
3. Supported granularities: per-tensor, per-channel, per-group, and whether activations may be asymmetric.
4. Fusion recipes: Conv or Linear with BN folding, activation, residual add.
5. Dot-product instruction and accumulator behaviour, including any INT16 intermediate that saturates.
6. Layout and alignment requirements: NHWC or blocked layouts, channel multiples, tile sizes.
7. Requantization pipeline and rounding mode, for bit-exact validation (Chapter 9).

## Summary

Integer dot-product instructions differ in operand signedness, group size, accumulator width and overflow behaviour. On x86, `vpmaddubsw` saturates sums of two UINT8 × INT8 products at INT16, which PyTorch avoids with 7-bit activations, while VNNI's `vpdpbusd` accumulates four products exactly into INT32 and favours UINT8 activations with INT8 weights. Arm provides `SDOT` and the matrix instruction `SMMLA`, and NVIDIA GPUs provide `dp4a` and integer tensor cores. INT4 weights need unpacking on most targets, which pays off when the layer is memory-bound, and FP8 is available only on recent accelerators.

Kernels need their weights pre-packed into the instruction's layout, and the packing pass finishes the constant folding of Chapters 7 and 9. The capability envelope determines which operators run natively. Operators outside it fall back to float at roughly nine times the memory traffic of a native INT8 operator, before any device transfer. Mixed-precision graphs pay per precision transition, so contiguous regions are cheaper than alternating layers. Layouts and alignment decide whether the theoretical INT8 throughput appears. Integer overflow wraps or saturates silently and never produces NaN.

Part II has now described how a quantized model executes, given its scales and zero-points. Part III turns to where those parameters come from, starting with Chapter 12, which chooses activation ranges by observing the fused graph on calibration data.

## Further Reading

- Intel. *Intel 64 and IA-32 Architectures Software Developer's Manual* and *Intel Intrinsics Guide*. (`VPMADDUBSW`, `VPDPBUSD`, AMX `TDPBUSD`.)
- Arm. *Arm Architecture Reference Manual for A-profile Architecture*. (`SDOT`, `UDOT`, `USDOT`, `SMMLA`.)
- NVIDIA. *PTX ISA* and *CUDA C++ Programming Guide*. NVIDIA documentation. (`dp4a`, `mma`, `wgmma`.)
- Khudia, D., et al. (2021). *FBGEMM: Enabling High-Performance Low-Precision Deep Learning Inference*. arXiv:2101.05615.
- oneDNN. *Int8 Computation Aspects*. oneDNN documentation. (Signed-input compensation and 7-bit activations.)
- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
