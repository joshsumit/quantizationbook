# Chapter 4: Hardware Constraints on Quantized Inference

This chapter explains how hardware kernels and datatypes constrain weight and activation quantization.

## Hardware-Dependent Execution

An int8 x int8 multiply-accumulate runs on specialized low-precision units in modern accelerators. These units multiply two 8-bit operands and accumulate the result in a wider register, commonly int32. Their integer datapaths omit exponent handling, normalization, and rounding.

A float32 x float32 multiply-accumulate uses circuitry for exponent addition, significand multiplication, normalization, and rounding. These stages consume silicon area and energy. Integer paths use simpler circuits and pack more operations into dedicated matrix units, including NVIDIA tensor cores, Intel Gaudi matrix engines, and Google TPU systolic arrays.

Inference throughput often depends on memory bandwidth, and quantization aligns data representation with hardware operations that use less area and energy. Accelerators therefore include int8 datapaths to combine storage efficiency with execution throughput.

Int8 x int8 multiplication typically accumulates into an int32 register. After a tile of dot products completes, an *epilogue* applies scale, rounding, clamping, and optional fused activation before converting the accumulator back to int8. Quantized inference engines rely on this accumulate-then-requantize cycle.

---

## Supported Quantized Operations

A quantized model runs on hardware with a defined set of supported operations and precisions. Each CPU, GPU, NPU, or DSP exposes a *capability envelope* containing its supported operations, datatypes, layouts, and fusions.

A typical capability envelope for an int8 accelerator includes convolution, matrix multiplication, element-wise addition, ReLU, max pooling, and concatenation. These operations run in int8 at full speed. Operations outside the envelope, such as GELU activation, layer normalization, or a specific attention variant, may lack int8 implementations on that hardware.

When a model reaches an operation outside the capability envelope, the runtime either rejects the model or *falls back* by dequantizing inputs to fp16 or fp32, executing the operation in floating point, and quantizing outputs back to int8.

Fallback changes the execution path and adds conversion work.

---

## Fallback Costs

When one operation falls back to floating point, the runtime performs a complete conversion sequence:

1. Dequantize inputs from int8 to float (memory write + read in the larger format).
2. Execute the operation in floating-point
3. Quantize outputs back to int8 (another conversion + memory write).

The dequantize-compute-requantize round trip adds memory transactions beyond the native int8 path. On a memory-bandwidth-bound system, these additional transactions can dominate the cost.

Consider a model where 90% of operations run in int8 and 10% fall back to float. Fallback operations add conversion traffic and floating-point computation, so the quantized model can run slower than the original floating-point model.

Hardware support determines whether quantization delivers its intended benefit. Each floating-point fallback adds conversion traffic and raises total latency.

---

## Backend Capability Differences

A model quantized for one backend can produce different latency, accuracy, and execution patterns on another because each backend supports a different set of int8 operations.

A backend that supports fused Conv-BatchNorm-ReLU as a single int8 operation executes three layers in one pass: one memory read for input, one memory write for output, and zero intermediate values materialized. A backend lacking this fusion, with batch normalization still separate from convolution weights during model preparation, executes three separate operations: convolution produces an int32 accumulator, conversion writes int8 output to memory, batch normalization reads and writes again, and ReLU reads once more. The same model and weights therefore create three additional memory round trips on the second backend.

**Concrete cost.** For an activation tensor of shape [1, 256, 56, 56] in int8, roughly 0.8 MB, each memory round trip (write + read) costs \\(2 \times 0.8 = 1.6\\) MB of bandwidth. Three extra round trips create 4.8 MB of additional traffic per layer. At 900 GB/s bandwidth, this traffic costs about 5.3 us per layer. Across 50 convolutional layers in a ResNet, \\(50 \times 5.3 = 265\\) us of pure memory overhead appears on the unfused backend. If total inference time is 2 ms, the unfused backend spends 13% of inference shuttling intermediate values to and from memory.

The quantized model acts as a compiled artifact for specific silicon. Each deployment requires capability-envelope verification because the target determines the execution graph.

---

## Mixed-Precision Overhead

When some layers run in int8 and others in float16, the model graph contains precision boundaries where data converts between integer and floating-point formats. Each boundary introduces conversion work, memory traffic, and potential fusion limits.

Hardware with efficient independent units for both datatypes still converts int8 values to float16 or float16 values to int8 at each transition. Memory movement and graph fragmentation often cost more than conversion arithmetic.

Mixed precision supports accuracy-sensitive layers, and each precision boundary carries a measurable cost. The deployment target determines whether that cost stays below the benefit of reduced precision.

---

## Packing and Memory Layout

Int8 values occupy one quarter of the memory used by float32 values. A tensor that occupies 4 MB in float32 occupies 1 MB in int8. This density also changes how hardware loads data into compute units.

Modern accelerators load data in fixed-width chunks such as 128 or 256 bits. A 256-bit load fetches 32 int8 values or 8 float32 values, so the int8 path delivers four times as many values per transaction and more operands per cycle.

This advantage depends on alignment. Tiled matrix units expect rows packed into blocks that match their native processing dimensions. Misaligned tensor dimensions require padding or a less efficient execution path.

Quantization changes tensor values and their physical memory layout. The compiler packs and aligns quantized tensors for the target hardware, and those choices determine whether theoretical int8 throughput appears in practice.

Some accelerators require specific packing formats, such as tiled layouts that interleave four int8 channels in one 32-bit word. Mobile NPUs and DSPs use formats such as NHWC4 and NC/4HW4 for this purpose. A channel count outside multiples of 4 requires padding in remaining slots. Many tiled matrix units also align tensor dimensions to 32 or 64 bytes. Padding a [513 x 4096] weight matrix to [544 x 4096] adds 6% overhead in memory and bandwidth.

On edge devices with NPUs or DSPs, misalignment can route execution to a less-vectorized code path and reduce packed int8 throughput. Profiling reveals this behavior when compiler diagnostics miss it.

---

## Hardware Constraints Predict Failure Patterns

Each hardware limitation maps to a specific quantization failure mode. Chapter 13 explains the pattern names in detail; the table summarizes their hardware causes and symptoms.

| Hardware Constraint | What It Causes | Failure Pattern |
|---|---|---|
| Operation outside int8 capability envelope | Silent dequantize->float->requantize | **Silent Fallback** - model runs slower than float32 |
| Lack of fused kernel support | Extra requantization boundaries | **Residual Ghost** - error accumulates at merge points |
| Narrow accumulator bit-width | Overflow during dot products | **Numerical Explosion** - invalid outputs on long sequences |
| Misaligned tensor dimensions | Padding overhead or scalar fallback | **Throughput Collapse** - int8 model matches float16 speed |
| Per-channel scale unsupported | Per-tensor scale forced by hardware | **Outlier Explosion** - one channel sets resolution for all |

**Detection methods:**

- **Silent Fallback:** Profile with the backend's op-level tracer (e.g., TensorRT `trtexec --verbose`, ONNX Runtime profiling). Look for ops executing in fp16/fp32 that you expected in int8.
- **Residual Ghost:** Compare per-layer output between float and quantized models. Error spikes at merge/add nodes signal missing fusion.
- **Numerical Explosion:** Monitor accumulator outputs or final logits for NaN/Inf. Reduce sequence length or accumulation depth to confirm.
- **Throughput Collapse:** Compare int8 vs fp16 latency. If int8 fails to beat fp16, check tensor dimension alignment and padding in the profiler.
- **Outlier Explosion:** Inspect per-channel activation ranges. A ratio above 10:1 between the largest and smallest channel range signals the problem.

When a quantized model misbehaves, compare its requirements with the target hardware's capability envelope before tuning quantization parameters.

---

## Summary

A quantized model runs through the integer operations and throughput that the target hardware provides. Operations outside the capability envelope use floating-point fallback and add conversion and memory costs.

Before selecting precision, identify the target hardware's supported operations, datatypes, layouts, and fusions, then compare them with every model operation.

**Envelope checklist for a new target:**

1. Int8 kernel coverage (convolution, MatMul, element-wise, pooling, normalization).
2. Supported datatypes (int8, int4, fp16, bf16, fp8).
3. Quantization granularity support (per-channel, per-tensor).
4. Available fusions (Conv-ReLU, Conv-BN-ReLU, MatMul-Add).
5. Layout and packing requirements (NHWC, tiled, channel-multiple constraints).
6. Accumulator width (int16, int32) and epilogue operations before writeback.

