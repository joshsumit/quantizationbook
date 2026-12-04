# Quantization Objectives and System Benefits

Deploying large language models at scale introduces fundamental hardware and memory constraints. A model with 7 billion parameters requires approximately 28 GB of storage for its weights in FP32 precision, compared with approximately 7 GB in INT8 representation, excluding quantization metadata and other runtime memory requirements. Inference performance and cost depend heavily on factors such as weight storage, memory bandwidth, and KV-cache growth. Quantization reduces the precision used to represent model values, potentially lowering memory requirements and improving inference efficiency.

## Quantization Definition

FP32 is a 32-bit floating-point format that provides a wide numerical range and approximately seven decimal digits of precision. It is useful for numerical operations during neural network training, although modern training systems also use mixed-precision formats such as FP16 and BF16. This 4-byte format significantly increases the memory footprint and bandwidth required during inference, compounding model storage requirements and inflating memory traffic across the system bus.

Model quantization addresses this overhead by mapping floating-point values to discrete numerical representations. INT8 and INT4 representations can encode up to 256 and 16 distinct integer values, respectively. Quantization schemes map floating-point values to these discrete representations using scale factors and, in affine quantization, zero-points. This reduction decreases the storage required for model weights and can lower memory traffic during inference. On hardware with efficient support for the chosen quantization format, it can also enable faster low-precision computation, although conversion overhead and kernel implementation affect the realized gains.

Quantization introduces error because continuous floating-point values are mapped to a finite set of discrete representable levels. The magnitude of this error depends on the quantization scheme, scale, and distribution of the values being quantized. Subsequent chapters locate this error within the model pipeline, trace its propagation across layers, and detail methods to measure and mitigate its impact on model accuracy.

## Memory and Compute Bottlenecks

A modern accelerator or graphics processor executes trillions of arithmetic operations per second. Peak floating-point compute throughput is commonly measured in TFLOP/s, where one TFLOP/s represents $10^{12}$ floating-point operations per second. In many large-model inference workloads, data transfers between off-chip memory (DRAM) and on-chip compute units are a major performance bottleneck. Whether memory bandwidth dominates depends on the workload's arithmetic intensity, batch size, context length, and hardware configuration. A workload is *memory-bandwidth-bound* when the rate of data transfer limits its performance and *compute-bound* when arithmetic throughput is the primary constraint.

During low-batch autoregressive generation, large dense models are often memory-bandwidth-bound because each decoding step must access model weights and may also need to read and update the attention key-value (KV) cache. The relative cost of these transfers depends on model size, context length, batch size, attention implementation, and hardware characteristics.

Consider a 7-billion-parameter model stored in FP32, occupying a 28 GB weight footprint. For a dense model in a low-batch, memory-bandwidth-bound decoding regime, each generated token may require reading most model weights from off-chip memory. The actual traffic depends on batch size, weight reuse, caching, model architecture, and execution strategy.

Assume an illustrative sustained memory bandwidth of $900\text{ GB/s}$. Under the simplifying assumption that the complete weight footprint must be read from off-chip memory for each decoding step, the idealized weight-transfer time can be estimated for each precision as follows. For INT8, each weight requires one byte, reducing the nominal weight footprint to approximately 7 GB. For INT4, two weights can be packed into one byte, reducing the nominal footprint to approximately 3.5 GB. These estimates assume 7 billion parameters and exclude quantization metadata, alignment, padding, and other runtime memory requirements.

The theoretical weight-transfer times for these formats are summarized below:

\\[\text{FP32 Transfer Time} = \frac{28\text{ GB}}{900\text{ GB/s}} \approx 0.0311\text{ seconds}\\]

\\[\text{INT8 Transfer Time} = \frac{7\text{ GB}}{900\text{ GB/s}} \approx 0.0078\text{ seconds}\\]

\\[\text{INT4 Transfer Time} = \frac{3.5\text{ GB}}{900\text{ GB/s}} \approx 0.0039\text{ seconds}\\]

For FP32, this corresponds to approximately 31 milliseconds of theoretical weight-transfer time per token step, assuming the full 28 GB weight footprint must be transferred at the stated bandwidth. Relative to FP32, INT8 reduces the idealized weight-transfer time by a factor of four, while INT4 reduces it by a factor of eight. These are idealized estimates of the weight-transfer component, not predictions of end-to-end token latency. Actual latency and performance improvements depend on achieved bandwidth, caching, computation, synchronization, kernel overhead, and other system costs.

## Energy Scales with Data Movement

Memory transfers can consume substantially more energy than individual arithmetic operations. Mark Horowitz's *Computing's Energy Problem (and What We Can Do About It)* (ISSCC 2014) presents illustrative energy estimates of approximately 0.2 picojoules (pJ) for an 8-bit multiplication and 3.7 pJ for a 32-bit floating-point multiplication. These values correspond to an approximately 18-fold difference in arithmetic energy. They are representative estimates from a particular hardware model, not universal values for current processors.

The same energy model estimates approximately 640 pJ for a 32-bit read from off-chip DRAM. This is roughly 173 times the estimated energy of an FP32 multiplication and 3,200 times that of an 8-bit multiplication. These ratios illustrate why data movement can dominate arithmetic energy in some workloads. However, the estimates depend on the assumed technology, memory type, and accounting methodology, and should not be interpreted as measurements of energy consumption on a modern AI accelerator.

The physical distance between memory and compute, together with interconnect capacitance, contributes to data-transfer energy. Quantization can reduce total weight-transfer energy by reducing the number of bits required to represent model weights. The realized savings depend on memory-system behavior, quantization metadata, hardware support, kernel efficiency, and the workload's memory-access patterns.

*Sources:*

* Horowitz, M. (2014). *Computing's Energy Problem (and What We Can Do About It)*. ISSCC 2014.

## Limits of Hardware Scaling

The gap between compute throughput and memory bandwidth is a persistent challenge in accelerator architecture. Arithmetic throughput has generally scaled faster than off-chip memory bandwidth, meaning modern processors can perform significantly more operations for each byte transferred from memory. In bandwidth-bound workloads, data movement can limit performance even when some arithmetic capacity remains underutilized. The magnitude of this gap depends on hardware generations, numerical precision, and performance metrics being compared.

A comparison of compute throughput and memory bandwidth illustrates this architectural tension. For illustration, a hypothetical accelerator with a peak compute throughput of 1 TFLOP/s and a memory bandwidth of 50 GB/s would have a peak compute-to-bandwidth ratio of 20 FLOPs per byte.

By comparison, NVIDIA specifies peak FP16 or BF16 Tensor Core throughput of up to 1,979 TFLOP/s for the H100 SXM GPU when sparsity is enabled, alongside 3.35 TB/s of memory bandwidth. Dividing peak compute throughput by the stated bandwidth gives a nominal ratio of approximately 590 FLOPs per byte. This ratio combines sparsity-enabled compute throughput with the GPU's memory-bandwidth specification; it is a theoretical comparison metric, not a measure of achieved inference performance. Because the result depends on numerical precision and sparsity assumptions, it should not be compared directly with ratios calculated using different conventions. Nevertheless, the example illustrates why peak compute throughput must be evaluated alongside memory bandwidth.

*Sources:*

* [NVIDIA H100 Specifications](https://www.nvidia.com/en-in/data-center/h100): FP16/BF16 Tensor Core throughput and memory bandwidth.

Increasing off-chip memory bandwidth can require additional interface resources, power, and silicon area. Quantization addresses part of this data-movement bottleneck by reducing the number of bits needed to represent model weights, allowing more parameters to be transferred per unit of memory bandwidth.

## Accuracy-Efficiency Trade-Off

Low-precision quantization reduces the number of representable values available for each weight or activation. INT8 and INT4 provide up to 256 and 16 integer codes, respectively, so multiple original floating-point values may map to the same quantized code. The resulting approximation error can affect model quality, depending on the quantization scheme and the sensitivity of the model to these changes.

Some models retain most of their original performance at 8-bit or even 4-bit weight precision, whereas others require more conservative quantization strategies or higher precision in sensitive layers. Accuracy should therefore be evaluated empirically on the target model and workload, using task-appropriate evaluation metrics.

Subsequent chapters analyze these accuracy differences and examine how activations and the autoregressive key-value (KV) cache interact with memory bandwidth during runtime execution.

## Quantization End-to-End Pipeline

<div style="background:#121214; padding:14px; border-radius:10px;">
	<img src="diagrams/pipline.svg" alt="Quantization - End-to-End Pipeline" style="width:100%; height:auto; display:block;" />
</div>

The end-to-end quantization pipeline illustrates how a tensor transitions across calibration, representation mapping, kernel execution, and runtime inference. Each stage corresponds to core topics covered in detail throughout the subsequent chapters of this book.

## Summary

Quantization reduces model-weight storage requirements and can lower memory traffic, inference latency, and energy consumption. These benefits are especially important in memory-bandwidth-bound workloads, where transferring model weights can account for a substantial share of token-generation time. The realized gains depend on hardware support, execution efficiency, and the accuracy trade-offs introduced by lower-precision representations.