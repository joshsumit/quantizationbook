# Chapter 11: Hardware Execution Constraints

Chapters 7 through 10 established INT32 accumulation, quantization domains,
fixed-point requantization and epilogue fusion. Those mechanisms produce fast
inference only when a target implements the required operations, types and
layouts.

Instruction shapes, memory reuse and backend support determine where a
quantized graph runs natively and where it converts to floating point. The
worked support-table example estimates that conversion traffic, and the
microkernel shows why reusing packed weights across rows improves data
movement per MAC.

## From Integer Datapaths to Instructions

An 8-bit integer multiplier needs a small fraction of the area and energy of an FP32 multiplier, because it has no exponent alignment, normalization or rounding logic (Chapter 1 gave the energy figures). Hardware designers spend that saving on width: one instruction performs many 8-bit multiplies and adds their products into wider accumulators. Every such instruction has a fixed shape, defined by the operand types it accepts, how many products it sums into each accumulator, the accumulator width, and whether it saturates. A quantized kernel's job is to map the GEMM of Chapter 7 onto that shape.

For the graphics processing unit (GPU) terminology used in this chapter, a
**streaming multiprocessor
(SM)** is a GPU execution unit that schedules thread groups and provides
registers and on-chip storage. A **warp** is a group of 32 threads in NVIDIA's
CUDA programming model, scheduled together; each thread keeps separate
register state and can take different branches. **Shared memory** is
programmer-managed on-chip storage
shared by threads in a block, commonly used to stage matrix tiles. A **Tensor
Core** is a matrix multiply-accumulate unit. **MMA** means matrix
multiply-accumulate, \\(D = AB + C\\); a **fragment** is a tile distributed
across the participating threads' registers or shared-memory operands. On
Hopper, **`wgmma`** is the warpgroup matrix-multiply-accumulate instruction
family: four warps cooperate on an asynchronous matrix operation. An
**asynchronous copy** transfers a tile from global memory to shared memory
while threads issue other work; a barrier or wait must complete before the
tile is consumed.

Table 11.1 compares instruction operand shapes, result counts and overflow
behavior. One MAC counts as two operations (Appendix C); the counts are per
instruction unless marked per lane or thread.

| Target | Instruction | Operands | MACs per issue | Accumulator | Overflow behavior |
|---|---|---|---|---|---|
| x86 AVX2 / AVX-512BW | `vpmaddubsw` | UINT8 × INT8 pairs | 32 / 64 (into INT16) | INT16 | saturates |
| x86 AVX-512 Vector Neural Network Instructions (VNNI) | `vpdpbusd` | UINT8 × INT8, groups of 4 | 64 | INT32 | wraps |
| Arm Armv8.2+ dot product | `SDOT` / `UDOT` | INT8 × INT8 or UINT8 × UINT8, groups of 4 | 16 | INT32 | wraps |
| Arm I8MM (8-bit Integer Matrix Multiply) | `USDOT` | mixed-sign groups of 4 | 16 | INT32 | wraps |
| Arm I8MM | `SMMLA` | 2×8 by 8×2 byte matrices | 32 | INT32 | wraps |
| NVIDIA Pascal and later | `dp4a` | INT8 or UINT8, groups of 4 | 4 per thread | INT32 | wraps |
| NVIDIA Ampere Tensor Core | `mma.sync` m16n8k32 | INT8 or UINT8 | 4,096 per warp | INT32 | wraps |
| Qualcomm Hexagon Vector eXtensions (HVX) | `vrmpy` | four UINT8 products per word lane | 4 per lane | INT32 | fits without overflow |

*Table 11.1 — Integer dot-product instruction shapes and accumulator behavior.*

Table 11.1 shows that operand signedness, group size and overflow behavior
vary by instruction. Those properties determine activation encoding, weight
packing and whether a kernel matches the integer arithmetic of Chapter 7.

Instruction availability follows processor and GPU generations. Table 11.2
records the relevant introduction points; it distinguishes documented
integer paths from floating-point formats.

| Family | Available from | Documented path |
|---|---|---|
| x86 AVX2 / AVX-512BW | Processors with the respective ISA extensions | pairwise UINT8 × INT8 → INT16 |
| x86 VNNI | Intel Cascade Lake; narrower AVX-VNNI forms on later CPUs | UINT8 × INT8 → INT32 |
| x86 AVX-VNNI-INT8 | Later Intel client CPUs | signed INT8 × INT8 → INT32 |
| x86 AMX-INT8 (Advanced Matrix Extensions) | Intel Sapphire Rapids | tiled UINT8 × INT8 → INT32 |
| Arm dot product | Armv8.2-A optional; mandatory from Armv8.4-A | SDOT, UDOT |
| Arm I8MM | Armv8.2-A optional; mandatory from Armv8.6-A | USDOT, SMMLA |
| NVIDIA `dp4a` | Pascal, compute capability 6.1 | four-way INT8/UINT8 dot product |
| NVIDIA integer Tensor Cores | Turing, Ampere and Ada | INT8; INT4 documented on these generations |
| NVIDIA FP8 Tensor Cores | Ada, Hopper and Blackwell | FP8; Hopper adds `wgmma` |
| NVIDIA Blackwell | Blackwell | FP8 and FP4 formats (Chapter 19) |
| Qualcomm Hexagon | HVX; V81 documents HMX (Hexagon Matrix eXtension) | HVX byte dot products; HMX matrix instructions |

*Table 11.2 — Selected integer and low-precision instruction availability.*

Table 11.2 places ISA and accelerator availability alongside the instruction
semantics; actual support still depends on the device SKU and software stack.

### x86: vpmaddubsw and VNNI

Before VNNI, x86 kernels used a three-instruction sequence. `vpmaddubsw` multiplies unsigned bytes from one operand by signed bytes from the other and adds adjacent pairs of products into 16-bit lanes with signed saturation. `vpmaddwd` against a vector of ones widens pairs of those 16-bit sums to 32 bits, and `vpaddd` adds them to the accumulator. The weak point is the first step. Chapter 7 showed that two UINT8 × INT8 products can sum to 64,770, far above the INT16 maximum of 32,767. When that happens, `vpmaddubsw` silently returns 32,767 and the dot product is wrong.

PyTorch's x86 backend addresses this with its `reduce_range` option (PyTorch,
2026), which quantizes activations to 7 bits, [0, 127]. Two products of at most
\\(127 \times 127\\) sum to 32,258, and \\(2 \times 127 \times (-128) =
-32{,}512\\), so both fit in INT16. The price is half the activation codes,
one bit of resolution. Restricting the weights to a smaller range gives the
same guarantee at the cost of weight resolution.

```python
import numpy as np

def vpmaddubsw(a_u8, b_s8):
    """Emulate one int16 lane: a0*b0 + a1*b1 with signed saturation to int16."""
    s = int(a_u8[0]) * int(b_s8[0]) + int(a_u8[1]) * int(b_s8[1])
    return max(-32768, min(32767, s)), s

def vpdpbusd(acc_s32, a_u8, b_s8):
    """Emulate one VNNI INT32 lane: acc plus four u8*s8 products."""
    return acc_s32 + sum(int(a) * int(b) for a, b in zip(a_u8, b_s8))

print(vpmaddubsw([255, 255], [127, 127]))       # (32767, 64770): saturated
print(vpmaddubsw([127, 127], [127, 127]))       # (32258, 32258): 7-bit fits
print(vpmaddubsw([255, 255], [-128, -128]))     # (-32768, -65280): saturated
print(vpdpbusd(0, [255] * 4, [127] * 4))        # 129540: exact in INT32
```

*Listing 11.1 — Emulating the INT16 saturation of `vpmaddubsw` and the exact INT32 accumulation of `vpdpbusd`. Full code: `code/ch11/x86_int8_lanes.py`.*

Listing 11.1 also sweeps 2,000 seeded, random \\(K=64\\) dot products. With
full-range UINT8 activations and INT8 weights, 67.8% differ from the exact
result; the median absolute error over all trials is 2,488 accumulator units,
and the median among nonzero errors is 5,335. Restricting activations to
[0, 127] removes these pair-saturation errors.

VNNI replaces the three-instruction sequence with one instruction.
`vpdpbusd` multiplies four unsigned bytes by four signed bytes and adds all
four products directly to a 32-bit lane, with no 16-bit intermediate. A
512-bit register holds 16 lanes, so one instruction performs 64 MACs, and the
accumulation is exact up to the INT32 limits of Chapter 7. A saturating
variant, `vpdpbusds`, exists for code that wants saturation. The signed-byte
`vpdpbssd` form is available in AVX-VNNI-INT8 implementations (Table 11.2).

The instruction is asymmetric: the first multiplicand is unsigned and the
second is signed. UINT8 activations and INT8 weights map onto it directly. For
INT8 activations, kernels add 128 to each activation code, mapping [-128, 127]
onto [0, 255], and subtract \\(128 \sum_k q_{w,n,k}\\) from each output. That
weight-dependent correction folds into the bias as in Chapter 7; oneDNN calls
it signed-input compensation. Intel Advanced Matrix Extensions (AMX) use tile registers and
`TDPBUSD`, a tile dot-product instruction, to multiply whole tiles of the
same operand types (Table 11.2).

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
        memcpy(&x4, x + k, 4);                 /* four activations, one dword */
        __m512i a = _mm512_set1_epi32(x4);    /* broadcast to 16 lanes */
        __m512i b = _mm512_loadu_si512(Wp + k * 16);
        acc = _mm512_dpbusd_epi32(acc, a, b); /* four u8*s8 products per lane */
    }
    _mm512_storeu_si512(y, acc);
}
```

*Listing 11.2 — An AVX-512 VNNI inner loop for 16 output channels. Full code: `code/ch11/dot16_vnni.c`.*

### Arm: SDOT and SMMLA

Arm's `SDOT` multiplies groups of four signed bytes and adds each group's sum
to a 32-bit lane; `UDOT` does the same for unsigned bytes. A 128-bit NEON
register holds four lanes, so one instruction performs 16 MACs. Both operands
must have the same signedness, so kernels either use INT8 activations or apply
a compensation term like VNNI. Arm's 8-bit Integer Matrix Multiply (I8MM)
extension adds `USDOT` for mixed signedness and
`SMMLA`, which multiplies a 2×8 byte matrix by an 8×2 byte matrix and
accumulates a 2×2 block of INT32 results. `SMMLA` performs 32 MACs and reuses
each loaded operand; kernels pack weights into 2×8 blocks. Arm's Scalable
Vector Extension (SVE) and Scalable Matrix Extension (SME) provide scalable
vector and matrix-tile versions of related operations.

### NVIDIA GPUs: dp4a and Tensor Cores

NVIDIA's `dp4a` computes a four-way INT8 dot product and adds it to INT32
per thread. Tensor Core instructions operate on matrix fragments distributed
across warps. On Ampere, `mma.sync` with shape m16n8k32 multiplies a 16×32
INT8 tile by a 32×8 tile and accumulates a 16×8 INT32 tile: 4,096 MACs per
instruction. Hopper's `wgmma` performs warpgroup matrix operations with INT8
and FP8 operands. Table 11.2 lists the supported generations without
extrapolating throughput from system-level datasheets.

## Narrow Formats: INT4 and FP8

Most hardware has no native INT4 multiply. The exceptions are the INT4 tensor-core paths of Turing, Ampere and Ada Lovelace GPUs and some NPUs. Everywhere else, an INT4 weight must be unpacked before it can be used. Two weights share a byte, so each needs a shift or mask to extract it, a sign extension, a conversion to the compute type and a multiply by its scale. The byte 0xB3, for example, holds the low nibble 3 and the high nibble 0xB, which is -5 in 4-bit two's complement.

```c
#include <stdint.h>
/* Unpack signed INT4 weights (two per byte, low nibble first) and dequantize
   with one scale per group of 128. Each weight costs a shift or mask, a sign
   extension, a convert and a multiply before any FMA can use it. */
void unpack_int4_dequant(const uint8_t *packed, const float *group_scale,
                         float *w, int n) {
    for (int i = 0; i < n; ++i) {
        uint8_t byte = packed[i];
        int8_t lo = (int8_t)(byte << 4) >> 4; /* sign-extend low nibble */
        int8_t hi = (int8_t)byte >> 4; /* sign-extend high nibble */
        float s = group_scale[(2 * i) / 128];
        w[2 * i]     = s * (float)lo;
        w[2 * i + 1] = s * (float)hi;
    }
}
```

*Listing 11.3 — Unpacking and dequantizing INT4 weights with one scale per group (Chapter 5). Full code: `code/ch11/unpack_int4.c`.*

Listing 11.3 extracts and sign-extends each packed nibble before applying its
group scale.

That work is several instructions per weight, and it runs before any multiply-accumulate. When a layer is memory-bound, as in single-row decoding (Chapter 1), the ALUs are idle while waiting for weights, and the unpacking fits in that idle time; INT4 weights then deliver close to their 4× bandwidth saving over FP16. When the layer is compute-bound, the unpacking competes with the arithmetic and the saving shrinks or disappears. Chapter 20 develops the kernels that interleave unpacking with tensor-core matrix multiplies.

FP8 matrix multiplication also requires a target with native FP8 units; other
targets convert the operands to a wider type. Chapter 19 covers the formats
and their scaling methods.

## Weight Pre-Packing

The VNNI kernel in Listing 11.2 loads 64 bytes of weights per instruction: four consecutive reduction elements for each of 16 output channels. The weights are stored as [out, in] (Appendix C), where those 64 bytes are scattered across 16 rows. **Weight pre-packing** reorders the weight tensor once, when the model is loaded or compiled, into the order the instruction consumes. For VNNI, the packed shape is [N/16, K/4, 16, 4]. For `SMMLA` it is blocks of 2×8, and for tensor cores it is the fragment layout of the chosen instruction shape. Packing pads each dimension to a multiple of its block size with zero weights, which contribute nothing to the dot product.

The packing pass also finishes the constant arithmetic of Chapters 7 and 9.
It computes per-channel weight sums, folds the activation zero-point and
signed-input compensation into the bias, and stores multipliers and shifts
next to packed weights. After packing, a layer needs one packed weight buffer
and a few per-channel vectors; the kernel does no setup at inference time.
Inference runtimes pre-pack during model load or compilation; Appendix A
compares common implementations. If another operation needs the original
layout, the model keeps a second copy of the weights.

```python
import numpy as np

def pack_vnni(W, n_block=16, k_block=4):
    """Pack W [N,K] as [N/16,K/4,16,4] for 64-byte VNNI loads."""
    N, K = W.shape
    Np = -(-N // n_block) * n_block  # round N up to a block
    Kp = -(-K // k_block) * k_block
    Wp = np.zeros((Np, Kp), dtype=np.int8)             # padded weights are zero
    Wp[:N, :K] = W
    packed = Wp.reshape(Np // n_block, n_block, Kp // k_block, k_block)
    packed = np.ascontiguousarray(packed.transpose(0, 2, 1, 3))
    w_sum = Wp.astype(np.int32).sum(axis=1)
    return packed, w_sum

W = np.arange(-64, 64, dtype=np.int8).reshape(16, 8)
packed, w_sum = pack_vnni(W)
print(packed.shape, packed[0, 0, :2])  # (1, 2, 16, 4), first channels
```

*Listing 11.4 — Pre-packing INT8 weights for VNNI and computing per-channel weight sums. Full code: `code/ch11/pack_weights_vnni.py`.*

### Register and Cache Blocking

The 1×16 kernel in Listing 11.2 computes one token against 16 output channels.
For each four-element reduction step, it loads 64 weight bytes and performs
64 MACs: one weight byte per MAC. A 4×64 tile computes four tokens against
64 output channels. It loads 256 weight bytes for that same reduction step,
then reuses each loaded weight vector across four token rows; the step performs
1,024 MACs, or 0.25 weight bytes per MAC. This is a fourfold reduction in
weight-load traffic per MAC for the tile, not a fourfold latency claim.

The kernel keeps its 4×64 INT32 accumulators in 16 vector registers. A larger
tile increases reuse but consumes more registers and can reduce occupancy or
spill values to memory. Cache blocking keeps packed weights in L1 across row
tiles; on a GPU, the analogous tile is staged in shared memory and reused
across warps. Listing 11.5 adds a 4×64 AVX-512 VNNI path to the portable
1×16 reference file and runs that path only when the CPU reports AVX-512 VNNI.

```c
for (int k = 0; k < K; k += 4) {
    for (int group = 0; group < 4; ++group) {
        const int8_t *weights = Wp + (k / 4) * 256 + group * 64;
        __m512i w = _mm512_loadu_si512(weights);
        for (int row = 0; row < 4; ++row) {
            int32_t x4;
            memcpy(&x4, x[row] + k, sizeof x4);
            __m512i a = _mm512_set1_epi32(x4);
            acc[row][group] = _mm512_dpbusd_epi32(
                acc[row][group], a, w);
        }
    }
}
```

*Listing 11.5 — Register-blocked 4×64 VNNI accumulation. Full code, including the portable reference and runtime feature check: `code/ch11/dot16_vnni.c`.*

## The Capability Envelope

A quantized model runs natively only where the target supports the graph's
operators, types, granularities and layouts. This set is the target's
**capability envelope**. A support table usually lists which operators accept
integer inputs and whether their kernels accept per-channel weights,
per-tensor activations and the model's dimensions.

Toolchains publish operator support tables; for example, a TensorFlow Lite
(TFLite) delegate is a backend that TFLite hands supported subgraphs to.
Runtime providers use the
envelope to partition a graph. Each maximal supported subgraph becomes one
accelerator partition; unsupported operators run on a fallback device,
usually the CPU in floating point. Table 11.3 gives a hypothetical INT8
accelerator's support table for a small transformer MLP.

| Operator or constraint | Supported form |
|---|---|
| MatMul | INT8, per-channel weights, per-tensor asymmetric activations |
| Add, ReLU | INT8; inputs use the same per-tensor domain |
| LayerNorm (feature normalization, Chapter 17), GELU (smooth activation, Chapter 9) | No INT8 kernel; CPU FP32 fallback |
| Channels | Multiples of 16 |

*Table 11.3 — Hypothetical accelerator support table for the worked partition example.*

Table 11.3 models a target that accepts the MLP's matrix dimensions and
integer boundaries but does not implement its normalization or GELU.

### Worked Partition and Traffic Example

Consider the graph `LayerNorm → MatMul1(64→256) → ReLU → GELU →
MatMul2(256→64) → Add(skip)` for one token. All channels are multiples of
16. The runtime forms four partitions: CPU FP32 LayerNorm, accelerator INT8
MatMul1 plus ReLU, CPU FP32 GELU, and accelerator INT8 MatMul2 plus Add.
Each CPU fallback dequantizes its INT8 input, reads and writes FP32 values for
the operation, then requantizes the output; the input and output also cross
the device boundary as INT8. Listing 11.6 counts these tensor bytes. It
reports 1,280 bytes for LayerNorm and 5,120 bytes for GELU, 6,400 bytes total.
Those are modeled tensor transfers only; weights, launch overhead, cache-line
traffic and synchronization are excluded.

```python
from math import prod


def fallback_bytes(elements):
    int8_bytes = elements
    fp32_bytes = 4 * elements
    convert = int8_bytes + fp32_bytes
    operation = 2 * fp32_bytes
    requantize = fp32_bytes + int8_bytes
    device_transfer = 2 * int8_bytes
    return convert, operation, requantize, device_transfer


if __name__ == "__main__":
    total = 0
    for name, shape in (("LayerNorm", (1, 64)), ("GELU", (1, 256))):
        convert, op, requant, transfer = fallback_bytes(prod(shape))
        cost = convert + op + requant + transfer
        total += cost
        print(name, convert, op, requant, transfer, cost)
    print("fallback total:", total, "bytes")
    assert total == 6400
```

*Listing 11.6 — Counting quantize/dequantize, operator and device-boundary traffic. Full code: `code/ch11/partition_cost.py`.*

## Fallback and Its Cost

When an operator lies outside the envelope, the runtime either rejects the model or **falls back**: it dequantizes the operator's inputs to float, runs a float kernel, and quantizes the outputs back to the integer domain. Each fallback adds a dequantize and a quantize boundary, materializes float tensors that are two or four times larger than their 8-bit forms, and splits a fusion chain.

For a [1, 256, 56, 56] tensor, the INT8 form occupies 0.80 MB and the FP32 form 3.21 MB. A native INT8 elementwise operator reads and writes the INT8 tensor, moving 1.61 MB, about 1.8 µs at 900 GB/s. The fallback sequence reads 0.80 MB and writes 3.21 MB to dequantize, reads and writes 3.21 MB for the float operator, and reads 3.21 MB and writes 0.80 MB to quantize again: 14.45 MB, about 16 µs, nine times the native cost. When the fallback runs on a different processor from the accelerator, the tensors also cross between devices, and the transfer and synchronization often cost more than the computation. A model with a handful of fallback operators per layer can therefore run slower than the same model entirely in float, because the float model has no conversions at all. Check runtime placement before interpreting a latency number.

## Precision Boundaries in Mixed-Precision Graphs

Some models keep sensitive layers in FP16 and run the rest in INT8, a configuration called mixed precision that Chapter 15 develops. Every transition between an INT8 region and an FP16 region is a precision boundary, implemented by a dequantize or quantize operation. Each costs a conversion, doubles the bytes on the FP16 side, and limits fusion, because most fused kernels expect one type throughout.

The cost depends more on the number of transitions than on the number of FP16 layers. A contiguous FP16 region has two boundaries however many layers it contains, while alternating INT8 and FP16 layers creates two boundaries per FP16 layer. Kernels can absorb the conversions: an INT8 GEMM can dequantize its output in the epilogue and store FP16 directly, and an FP16 consumer can quantize in its output stage. Place boundaries where a kernel can absorb them in this way, and group sensitive layers into contiguous regions where the model allows it.

## Layout and Alignment

Quantization changes how many values fit in one memory transaction. A 256-bit load fetches 32 INT8 values or 8 FP32 values, so an INT8 kernel feeds its arithmetic units four times as many operands per load. That advantage depends on the data being laid out the way the instructions consume it. For convolutions, NCHW means batch, channels, height, width; NHWC means
batch, height, width, channels. NHWC puts channels contiguously in memory,
which suits dot-product instructions that consume adjacent bytes. A blocked
layout such as NC/4HW4 stores four channels together in each 32-bit word.
The x86 `nChw16c` layout splits channels into blocks of 16, with each block
innermost.
Chapter 7 covers the arithmetic constraints of convolution, including
zero-point padding, depthwise shapes and the limits of Winograd transforms.

Blocked layouts and tiled matrix units require dimensions to be multiples of
the block size. A channel count that is not a multiple of 4, 16 or 32 is
padded; 513 weight rows padded to 544, the next multiple of 32, carry 6.0%
extra memory and bandwidth. Dimensions that cannot be padded use a remainder
path, which on some targets is scalar code with a fraction of vector
throughput. Converting between NCHW and NHWC at a partition edge requires a
full tensor pass.

## Hardware Constraints and Their Symptoms

Each constraint produces a symptom that Chapter 16 names and diagnoses.
Table 11.4 records the mechanism and the first check for each.

| Constraint | Mechanism | What you observe | First check |
|---|---|---|---|
| Operator outside the envelope | dequantize → float op → quantize | quantized model no faster, or slower, than float | per-operator placement in the runtime profile |
| Missing fusion recipe | extra boundaries and tensor passes | many small kernels; small accuracy loss at merges | optimized graph: count Q, DQ and requantize nodes |
| Accumulator too narrow | wraparound or saturation | large errors at specific outputs; no NaN or Inf | worst-case bound \\(K \cdot \max\lvert q_x \rvert \cdot \max\lvert q_w \rvert\\); compare against an INT64 reference |
| INT16 saturation in `vpmaddubsw` | pairs of products clamp to 32,767 | 67.8% of 2,000 seeded \\(K=64\\) dots wrong; median absolute error 2,488, median nonzero error 5,335 | backend `reduce_range` setting; VNNI availability |
| Misaligned dimensions | padding or remainder path | INT8 throughput close to FP16 | dimensions against the block size |
| Per-tensor weights forced | one scale for all channels | accuracy loss concentrated in narrow-range channels | per-channel weight ranges |

*Table 11.4 — Hardware constraints, observed symptoms and first checks.*

Table 11.4 gives the measured saturation example from Listing 11.1; its
accumulator-unit errors apply to the seeded synthetic inputs, not every model.

Integer overflow deserves emphasis because its symptom is easy to misread. Integer arithmetic has no NaN or infinity: an overflowing INT32 accumulator wraps to a value of the wrong sign or magnitude, and a saturating instruction returns its maximum. Neither raises a flag. A NaN in a quantized model's output therefore comes from a float part of the graph, such as a fallback operator or a dequantized output fed to a float operation. Detect integer overflow by bounding the accumulator analytically or by recomputing a layer with 64-bit accumulation and comparing.

Before tuning a quantization parameter on a new target, compare the model
against the target's envelope.

1. Integer kernel coverage: convolution, matrix multiplication, elementwise operations, pooling, normalization and activations.
2. Supported types per operator: INT8, UINT8, INT16, INT4, FP8, FP16, BF16.
3. Supported granularities: per-tensor, per-channel, per-group, and whether activations may be asymmetric.
4. Fusion recipes: Conv or Linear with BN folding, activation, residual add.
5. Dot-product instruction and accumulator behavior, including any INT16 intermediate that saturates.
6. Layout and alignment requirements: NHWC or blocked layouts, channel multiples, tile sizes.
7. Requantization pipeline and rounding mode, for bit-exact validation (Chapter 9).

## Summary

Integer dot-product instructions differ in operand signedness, group size,
accumulator width and overflow behavior. On x86, `vpmaddubsw` saturates sums
of two UINT8 × INT8 products at INT16, which PyTorch avoids with 7-bit
activations; VNNI's `vpdpbusd` accumulates four products into INT32 and
accepts UINT8 activations with INT8 weights. Arm provides `SDOT` and `SMMLA`,
NVIDIA GPUs provide `dp4a` and Tensor Cores, and Qualcomm Hexagon HVX provides
byte dot-product instructions. INT4 weights need unpacking on most targets,
which pays off when the layer is memory-bound.

Kernels pre-pack weights into the instruction layout, and that pass completes
the constant arithmetic of Chapters 7 and 9. The capability envelope
determines which operators run natively. The worked example counts 6,400
bytes of fallback tensor and device-boundary traffic for two unsupported
operators; larger fallback regions can multiply the traffic. Mixed-precision
graphs pay per precision transition, so contiguous regions are cheaper than
alternating layers. Layouts and alignment determine whether the theoretical
INT8 throughput appears. Integer overflow wraps or saturates without
producing NaN.

Part II has now described how a quantized model executes, given its scales and zero-points. Part III turns to where those parameters come from, starting with Chapter 12, which chooses activation ranges by observing the fused graph on calibration data.

## Further Reading

- Intel. (2026). *Intel 64 and IA-32 Architectures Software Developer's Manual*. Documentation.
- Arm. (2025). *Arm Architecture Reference Manual for A-profile Architecture*. Documentation.
- NVIDIA. (2026). *CUDA C++ Programming Guide* and *PTX ISA*. Documentation.
- NVIDIA. (2026). *Turing Tuning Guide*. Documentation.
- Qualcomm. (2024). *Qualcomm Hexagon V73 HVX Programmer's Reference Manual*. Documentation.
- Qualcomm. (2026). *Qualcomm Hexagon V81 HMX Programmer's Reference Manual*. Documentation.
- PyTorch. (2026). *Quantization*. Documentation.
- ONNX Runtime. (2026). *Graph optimizations*. Documentation.
- Khudia, D., et al. (2021). *FBGEMM: Enabling High-Performance Low-Precision Deep Learning Inference*. arXiv:2101.05615.
- oneDNN. (2026). *Int8 Computation Aspects*. Documentation.
- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
