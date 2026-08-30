# Chapter 1: Quantization Objectives and System Benefits

This chapter defines the deployment constraints that motivate model quantization. A 7-billion-parameter model occupies about 28 GB in Float32 and about 7 GB in INT8. Weight storage, memory bandwidth, and KV-cache growth set much of the memory and latency profile of large-model inference.

## Quantization Definition

Quantization maps floating-point values to a finite integer code set through a scale factor. The scale maps integer codes back to real values. Low-precision representations reduce storage and can increase inference throughput on hardware with integer or low-precision arithmetic units.

During standard training, networks commonly use 32-bit floating-point precision (\\(\text{Float32}\\)). Float32 provides more than four billion bit patterns and supports the numerical range required by training gradients and model activations. Its four-byte representation also increases model storage and memory traffic during deployment.

Quantization replaces 32-bit values with 8-bit (\\(\text{INT8}\\)) or 4-bit (\\(\text{INT4}\\)) representations. These formats provide 256 or 16 codes per value. The smaller representations reduce model storage and memory traffic, and compatible processors can execute them through specialized low-precision datapaths.

The reduced code set introduces quantization error by approximating original values. The following chapters locate this error in the model pipeline, trace its propagation, and describe methods that measure and control its effect on model accuracy.

---

## Memory and Compute Bottlenecks

A modern accelerator or graphics processor executes trillions of arithmetic operations per second. Peak compute throughput is measured in \\(\text{TFLOP/s}\\), where one tera-operation represents \\(10^{12}\\) operations. In many inference workloads, memory movement limits utilization before arithmetic throughput reaches peak.

Data transfer between off-chip memory and compute units often sets the main constraint. A workload is *memory-bandwidth-bound* when data transfer limits arithmetic utilization and *compute-bound* when arithmetic operations limit throughput. Production language models, especially during low-batch autoregressive generation, often spend a large share of execution time moving weights and cache data.

Consider a 7-billion-parameter model stored in \\(\text{Float32}\\). The parameters occupy 28 GB. In a weight-streaming deployment, inference reads the model weights from memory during each generated token step.

With a maximum memory bandwidth of 900 GB/s, the transfer time for the full model footprint is:

\\[\text{Transfer Time} = \frac{28\text{ GB}}{900\text{ GB/s}} \approx 0.0311\text{ seconds}\\]

The transfer takes about 31 milliseconds. This example isolates the memory component of token latency; complete latency also includes arithmetic, synchronization, kernel launch, and other system costs.

INT8 quantization reduces the parameter storage to about 7 GB because each weight occupies 1 byte instead of 4. At the same bandwidth, the corresponding transfer time is:

\\[\text{Transfer Time} = \frac{7\text{ GB}}{900\text{ GB/s}} \approx 0.0078\text{ seconds}\\]

This drop to roughly 7.8 milliseconds provides a \\(4\times\\) reduction in transfer time from lower memory bandwidth demand. An \\(\text{INT4}\\) representation reduces the parameter footprint to about 3.5 GB and the transfer time to about 3.9 milliseconds. Across these settings, reducing bytes moved per token step drives much of the latency gain.

---

## Energy Scales with Data Movement

Arithmetic operations consume relatively little energy. On a modern 7nm-class process node, a single 8-bit integer multiplication consumes roughly 0.2 picojoules (\\(\text{pJ}\\)), whereas a 32-bit floating-point multiplication costs approximately 3.7 pJ. This is about an \\(18\times\\) difference per operation.

Moving a single 32-bit value from off-chip Dynamic Random-Access Memory (\\(\text{DRAM}\\)) to the compute core costs roughly 640 pJ. This transfer cost exceeds the \\(\text{Float32}\\) multiplication energy by over \\(170\times\\) and the \\(\text{INT8}\\) multiplication energy by over \\(3{,}200\times\\).

Data movement therefore contributes substantially to inference energy. Wire capacitance and physical distance between memory and compute increase the cost of each transfer. Compressing representations from 32 bits to 8 or 4 bits reduces memory traffic and lowers deployment energy and storage.

---

## Limits of Hardware Scaling

The gap between compute performance and memory bus throughput reflects a persistent physical asymmetry. Over the past two decades, peak arithmetic throughput across major silicon architectures increased by roughly 60,000\\(\times\\), whereas off-chip memory bandwidth increased by about 100\\(\times\\).

A historical comparison quantifies this divergence. A datacenter graphics processor in the early 2000s delivered roughly 1 \\(\text{TFLOP}\\) of peak compute with 50 GB/s of memory bandwidth, which gives \\(1{,}000\text{ GFLOPs} / 50\text{ GB/s} = 20\\) \\(\text{FLOPs}\\) per byte of transferred data. By 2024, an enterprise AI accelerator delivers approximately 2,000 \\(\text{TFLOPs}\\) with 3,000 GB/s of bandwidth, which gives \\(2{,}000{,}000\text{ GFLOPs} / 3{,}000\text{ GB/s} \approx 667\\) \\(\text{FLOPs}\\) per byte. Compute capacity grew by about \\(2{,}000\times\\) while bandwidth grew by about \\(60\times\\), so modern chips are over \\(33\times\\) more compute-dense relative to memory bandwidth.


Wider memory buses and faster memory cells increase thermal, area, and signal-integrity costs. Quantization responds to this hardware constraint by increasing the information density of each byte transferred across the bus.

---

## Accuracy-Efficiency Trade-Off

Low-precision execution reduces storage and memory traffic while introducing a representational constraint. Mapping a continuous value to a 256-level or 16-level grid removes fine numerical distinctions from the integer representation.

The effect on model accuracy depends on layer architecture, task, and value distributions. Some networks tolerate aggressive quantization with small accuracy changes, while others require wider ranges or higher precision.

The following chapters analyze these accuracy differences and examine how activations and the autoregressive Key-Value (\\(\text{KV}\\)) cache interact with memory during runtime execution.

---

## Quantization Pipeline

The end-to-end quantization pipeline shows how a tensor changes during execution. Each stage corresponds to a topic developed later in the book.

---

>## Quantization End-to-End Pipeline

<div style="background:#121214; padding:14px; border-radius:10px;">
	<img src="diagrams/pipline.svg" alt="Quantization - End-to-End Pipeline" style="width:100%; height:auto; display:block;" />
</div>


Chapter 9 examines the pipeline stages individually, and Appendix B applies the complete process to a numerical example. Together, they provide a method for estimating representation error before implementation.

---

## Summary

Modern deep-learning inference depends strongly on memory bandwidth alongside arithmetic throughput. Reducing parameter bit width lowers storage, memory traffic, and transfer energy. These properties make quantization a central deployment technique for large production models.
