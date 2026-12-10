# Chapter 1: Why Quantize: Memory, Bandwidth, and Energy

A trained neural network is a large collection of real numbers, and the hardware that runs it spends most of its time and energy moving those numbers between memory and arithmetic units. A 7-billion-parameter language model stored in 16-bit floating point occupies 14 GB before it processes a single token. Every generated token reads most of those bytes again. The arithmetic units of a modern accelerator could finish the required multiplications in a few microseconds, but the memory system needs milliseconds to deliver the operands. Quantization attacks that imbalance directly by storing and moving fewer bits per value.

This chapter builds the systems argument for quantization from first principles. It defines quantization informally, introduces arithmetic intensity and the roofline model that decide whether a workload is limited by memory or by compute, and works through the bandwidth arithmetic of autoregressive decoding, the single place in this book where that arithmetic is done in full. It then quantifies the energy cost of data movement, separates the tensors that can be quantized, and distinguishes weight-only from full-integer execution. By the end of the chapter you will be able to estimate the best-case speed-up of a quantized model from its size and the hardware's bandwidth, and to say which quantization scheme can deliver it.

## What Quantization Does

Quantization replaces a value drawn from a wide, finely spaced set (a floating-point format) with a value drawn from a small, coarsely spaced set (usually a short integer format) plus a little shared metadata that says how to interpret the integers. An 8-bit integer can take 256 distinct values and a 4-bit integer can take 16. A quantized tensor therefore stores, for each element, a small integer called a **code**, and for the whole tensor or for slices of it, a real-valued **scale** that converts codes back to approximate real values. Chapters 3 and 4 make this mapping precise, and Chapter 5 explains how many scales a tensor carries.

Three kinds of tensor are candidates for quantization in an inference workload. **Weights** are the learned parameters of the model, fixed after training and known before deployment. **Activations** are the intermediate tensors that flow between layers; they depend on the input and exist only while a request is processed. In autoregressive transformers a third kind appears: the **KV cache**, the stored attention keys and values of every previous token, which grows with the length of the context and is read again at every generation step (Chapter 17 describes attention, and Chapter 22 is devoted to quantizing the cache). The three differ in when their values are known, how large they are, and how sensitive the model is to errors in them, and each later Part of the book treats them separately.

The price of quantization is approximation. Mapping a continuous range onto 256 or 16 levels means that distinct real values collapse onto the same code, and values beyond the chosen range are pinned to its edge. Chapter 6 analyses that error in detail. The rest of this chapter establishes what the approximation buys.

## The Pipeline at a Glance

Before the systems argument, it helps to see the whole path a tensor follows through a quantized layer, because every chapter of the book attaches to one stage of it. Figure 1.1 traces one layer from floating-point inputs to the quantized output handed to the next layer.

<img src="diagrams/pipeline.svg" alt="End-to-end quantization pipeline for one layer: weights and activations are mapped to integer grids, multiplied in an integer MAC engine, accumulated in INT32, requantized, passed through fused nonlinearities and emitted as an INT8 output." style="width:100%; height:auto; display:block;" />

*Figure 1.1 — The end-to-end quantization pipeline for one layer, used as a roadmap for the book. Static FP32 weights pass through affine parameter derivation (scale and zero-point, Chapter 4, at the granularity chosen in Chapter 5) and are rounded onto a discrete grid (rounding error, Chapter 6). Activations pass through range calibration by observers (Chapter 12) and are clipped to the calibrated range (clipping error, Chapter 6). The integer MAC engine multiplies codes and sums them in an INT32 accumulator (Chapter 7; the instructions that do this are covered in Chapter 11). Requantization converts the accumulator back to an 8-bit output (Chapter 9), fused nonlinearities run inside the same kernel (Chapter 10), and the output crosses a graph boundary into the next layer (Chapter 8).*

Part I of the book builds the representation that the left half of the figure relies on: number formats, grids, the affine mapping, granularity and error. Part II follows the right half through integer arithmetic, graphs, requantization, fusion and hardware. Part III covers how the parameters in the figure are produced, Part IV applies everything to large language models, and Part V shows two vendor toolchains executing the pipeline.

## Memory-Bound and Compute-Bound Execution

A processor running a layer does two things: it moves operands from memory to its arithmetic units, and it performs arithmetic on them. Each has a peak rate. Peak compute is measured in floating-point operations per second (FLOP/s) or, for integer units, operations per second (OP/s). Following the convention of hardware datasheets, one multiply-accumulate (MAC) counts as two operations. Peak memory bandwidth is measured in bytes per second. A kernel is **compute-bound** when the arithmetic units are the bottleneck and **memory-bound** when the memory system is.

The quantity that decides which limit applies is **arithmetic intensity**: the number of operations a kernel performs per byte it moves from off-chip memory (DRAM or HBM). A matrix-vector product with an FP16 weight matrix performs one MAC, two operations, per weight, and reads two bytes per weight, so its intensity is about 1 FLOP/byte. A large matrix-matrix product reuses each weight across many rows of the input and reaches intensities in the hundreds or thousands. Intensity is a property of the algorithm and the data format together: halving the bytes per weight doubles the intensity of the same computation.

The **roofline model** combines the two limits into one bound. A kernel with intensity \\(I\\) on a machine with peak compute \\(P\\) and bandwidth \\(B\\) can attain at most

\\[
\text{attainable throughput} = \min\left(P, I \cdot B\right).
\\]

Below the **ridge point** \\(I_{\mathrm{ridge}} = P / B\\) the bound rises linearly with intensity, and the kernel is memory-bound. Above it the bound is flat at \\(P\\), and the kernel is compute-bound. Figure 1.2 sketches the shape.

```text
 attainable
 throughput
     ^
  P  |                         +---------------*---------------  compute roof
     |                       /                 prefill
     |                     /                   (I ~ thousands)
     |                   /   <- slope = bandwidth B
     |                 /
     |               /
     |             /
     |           /
     |     *   /
     |   decode (I ~ 1)
     +-------------------------+---------------------------------->
          1             I_ridge = P / B              arithmetic intensity
                                                     (ops per byte)
```

*Figure 1.2 — Roofline sketch. Kernels to the left of the ridge point \\(I_{\mathrm{ridge}}\\) are limited by memory bandwidth; kernels to the right are limited by peak compute. Batch-1 decoding sits far to the left, prompt processing far to the right.*

Datasheet numbers for a current accelerator make the ridge point concrete. NVIDIA specifies the H100 SXM at about 990 TFLOP/s of dense FP16/BF16 tensor-core throughput (1,979 TFLOP/s with structured sparsity) and 3.35 TB/s of HBM bandwidth. The dense ridge point is \\(990 / 3.35 \approx 295\\) FLOP/byte. For dense INT8 or FP8 at about 1,979 TOP/s it is about 590 OP/byte. A kernel must perform hundreds of operations per byte it loads before the tensor cores become the bottleneck. Over successive hardware generations peak compute has grown faster than memory bandwidth, so ridge points have moved steadily to the right and more workloads have become memory-bound.

## Prefill and Decode

Large language models generate text in two phases with opposite positions on the roofline. In **prefill**, the model processes the whole prompt at once. Every linear layer multiplies a matrix of \\(T\\) prompt tokens by its weight matrix, so each weight loaded from memory is reused \\(T\\) times. For a 2,048-token prompt the intensity is in the thousands, far right of the ridge, and prefill is compute-bound. In **decode**, the model produces one new token per step, and each step depends on the previous one. At batch size 1 every linear layer becomes a matrix-vector product, each weight is used once per step, and the intensity collapses to about 1 FLOP/byte for FP16 weights. Chapter 17 describes the two phases in full; for this chapter the contrast in intensity is what matters.

Batching raises decode intensity. When several independent requests decode together, each weight load serves one MAC per request, so the intensity of FP16 weights in FLOP/byte roughly equals the batch size. On the H100 numbers above, a dense FP16 decode stays memory-bound until the batch approaches 300. That estimate ignores the KV-cache traffic of the next section, which batching leaves unchanged because each request reads its own cache. Latency targets and memory capacity keep many deployments well below that batch size, so decode spends most of its time waiting for weights.

Quantizing weights moves decode along the roofline in a predictable way. Storing weights in 8 bits doubles the intensity of the same computation, and 4 bits quadruples it, because the arithmetic is unchanged and the bytes shrink. As long as the kernel stays left of the ridge, attainable throughput grows in proportion. Prefill sits right of the ridge already, so shrinking the weights helps it far less; to speed up prefill the arithmetic itself has to get cheaper, which requires low-precision compute and therefore quantized activations as well as weights.

## Decode-Bandwidth Arithmetic

The bandwidth bound on decoding follows from one division. A dense model reads essentially all of its weights once per decode step, so the time per step cannot fall below the weight footprint divided by the sustained bandwidth. Take the 7B-parameter model that serves as the running example of Part IV, and an illustrative sustained bandwidth of 900 GB/s, the peak bandwidth of an older data-centre GPU such as the NVIDIA V100. The weight footprints use decimal gigabytes and exclude scale metadata, which Chapter 5 shows adds a few percent at 4 bits.

| Weight format | Bytes per weight | Weight footprint | Minimum time per token at 900 GB/s | Upper bound on tokens/s | At 3.35 TB/s |
|---|---|---|---|---|---|
| FP32 | 4 | 28 GB | 31.1 ms | 32 | 8.4 ms (120 tokens/s) |
| FP16 / BF16 | 2 | 14 GB | 15.6 ms | 64 | 4.2 ms (239 tokens/s) |
| INT8 | 1 | 7 GB | 7.8 ms | 129 | 2.1 ms (479 tokens/s) |
| INT4 | 0.5 | 3.5 GB | 3.9 ms | 257 | 1.0 ms (957 tokens/s) |

The table shows the mechanism behind most of the practical interest in quantizing language models. Relative to the FP16 baseline, INT8 weights halve the minimum time per token and INT4 weights quarter it, regardless of the accelerator, because the ratio depends only on bytes. The arithmetic itself is small by comparison: one decode step of a 7B model performs about \\(2 \times 7 \times 10^{9} = 1.4 \times 10^{10}\\) operations, which the H100's FP16 peak would complete in about 14 µs, two orders of magnitude less than the 4.2 ms it takes to read the FP16 weights. These figures are upper bounds on throughput. Real decoders also spend time on kernel launches, attention, sampling and synchronisation, so achieved speed-ups are smaller, but the bound explains where the speed-up comes from.

The KV cache adds a second stream of bytes to every decode step. For a Llama-2-7B-style model with 32 layers, 32 key-value heads of dimension 128 and FP16 storage, each token of context occupies 512 KiB of cache, and a 4,096-token context occupies 2 GiB, all of which is read at every step. At long contexts or large batches the cache rivals or exceeds the weights as the dominant traffic, which is why Chapter 22 treats its quantization separately. Grouped-query attention, which shares each key-value head among several query heads, reduces the cache by the sharing factor; Chapter 22 derives the general size formula.

Listing 1.1 turns the bandwidth bound into a function. It is the estimate to run before any quantization work, because it says how much a given format can possibly buy on a given machine.

```python
def decode_step_lower_bound(n_params, bits_per_weight, bandwidth_gbs,
                            kv_bytes_per_step=0.0, metadata_bits=0.0):
    """Lower bound on seconds per decode step for a dense model at batch 1.

    Every weight is read once per step; bits_per_weight excludes scale
    metadata, which is passed separately as extra bits per weight.
    """
    weight_bytes = n_params * (bits_per_weight + metadata_bits) / 8
    total_bytes = weight_bytes + kv_bytes_per_step
    return total_bytes / (bandwidth_gbs * 1e9)

for name, bits, meta in [("fp16", 16, 0), ("int8", 8, 0), ("int4-g128", 4, 0.125)]:
    t = decode_step_lower_bound(7e9, bits, 900, metadata_bits=meta)
    print(f"{name:10s} {t * 1e3:6.2f} ms/token  <= {1 / t:6.1f} tokens/s")
```

*Listing 1.1 — Bandwidth lower bound on decode time, with optional KV-cache traffic and per-weight metadata. Full code: `code/ch01/decode_bandwidth.py`.*

## Energy: Data Movement Dominates

Bandwidth is one face of the data-movement problem; energy is the other. Horowitz's 45 nm estimates put an 8-bit integer multiplication at about 0.2 pJ and a 32-bit floating-point multiplication at about 3.7 pJ, a ratio of about 18. Reading 32 bits from off-chip DRAM costs about 640 pJ in the same set of figures (as tabulated by Han et al.), roughly 173 times an FP32 multiply and 3,200 times an 8-bit multiply. The absolute values depend on process technology and memory type and are more than a decade old, but the ordering has held across generations: fetching an operand from off-chip memory costs orders of magnitude more energy than computing with it.

Two consequences follow. First, shrinking the bits per value saves energy wherever data moves, and data moves at every level of the memory hierarchy, from DRAM to on-chip SRAM to registers. A 4-bit weight costs one eighth of the DRAM transfer energy of an FP32 weight. Second, the arithmetic savings of low-precision multipliers are real but secondary in a memory-bound workload. On battery-powered devices and in data centres limited by power delivery, energy per inference is often the binding constraint, and quantization reduces it even where latency is already acceptable.

Narrow integer datapaths also save silicon area. An 8-bit integer multiplier is several times smaller than an FP32 multiplier, so a chip of fixed size can hold more of them, which is how accelerators reach INT8 peak rates double their FP16 rates. That gain is available only when the computation itself runs in low precision, which brings the discussion to the choice of which tensors to quantize.

## Which Tensors to Quantize

The bandwidth and compute arguments point to two different deployment styles. In **weight-only quantization**, only the weights are stored in low precision. At run time a kernel loads the quantized weights, converts them to FP16 or BF16 in registers, and performs the matrix product in floating point. Activations stay in 16-bit floating point throughout. Weight-only quantization cuts the dominant memory traffic of decode and leaves the arithmetic untouched, which makes it the standard way to accelerate memory-bound LLM inference; Chapter 20 covers it in depth.

In **full-integer execution**, both weights and activations are quantized, and the matrix product itself runs on integer (or FP8) units, accumulating into a wider register before the result is converted back. This style raises peak arithmetic throughput and lowers energy per operation, so it speeds up compute-bound work such as prefill, large-batch serving and convolutional networks on mobile NPUs (neural processing units). It also requires choosing activation ranges ahead of time or at run time and handling the conversions between layers, which is the subject of Part II. Chapter 17 introduces the compact WxAy notation (W4A16, W8A8) for naming these combinations.

| Style | Quantized tensors | Arithmetic | What it speeds up | Main cost |
|---|---|---|---|---|
| Weight-only | Weights | FP16/BF16 after on-the-fly conversion | Memory-bound decode; model fits in less memory | Conversion work inside the kernel; prefill barely changes |
| Full-integer | Weights and activations | INT8 (or FP8) multiply, wide accumulation | Compute-bound layers, prefill, CNNs on NPUs; lower energy | Activation ranges must be chosen; conversions between layers |
| KV-cache quantization | Keys and values | Usually converted back before attention math | Long-context and large-batch decode; more requests per GPU | Attention accuracy at long context |

The table summarises the three choices. They combine freely: a large-model deployment can run 4-bit weight-only linear layers with an 8-bit KV cache, while a mobile vision model typically runs every convolution in full INT8. Which combination is right depends on where the workload sits on the roofline and on how much accuracy the application can give up, and Chapter 23 turns that dependency into a decision procedure.

## The Accuracy Cost

Every gain above comes from representing values with fewer distinct levels, and fewer levels means larger approximation error. Many convolutional networks lose well under one percentage point of accuracy at INT8 with straightforward methods. Large language models tolerate 8-bit weights well and 4-bit weights with care, while their activations contain rare, very large values that make naive 8-bit activation quantization fail; Chapters 17 and 18 explain why. Other models need sensitive layers kept in higher precision. No formula predicts the outcome for a specific model, so every quantization decision is validated on the target model with a task metric.

What the rest of the book provides is the machinery for making those decisions deliberately. Part I explains exactly what a quantized number is and where its error comes from. Part II follows the integers through the arithmetic of a layer and the graph of a model. Part III shows how to choose quantization parameters with calibration or training, and how to diagnose the failures that remain.

## Summary

Inference cost is dominated by moving data. Arithmetic intensity, the number of operations performed per byte loaded, places a kernel on the roofline: below the ridge point, at a few hundred operations per byte on current accelerators, bandwidth sets the speed; above it, compute does. Batch-1 decoding of a language model sits near one operation per byte and is firmly memory-bound, while prompt processing and convolutional networks sit near or beyond the ridge.

For memory-bound decoding, the time per token is bounded below by the bytes read per step divided by bandwidth. A 7B model needs at least 15.6 ms per token in FP16 at 900 GB/s, 7.8 ms in INT8 and 3.9 ms in INT4, before counting the KV cache, which adds 2 GiB of reads per step at a 4,096-token context for a Llama-2-7B-style model. Data movement also dominates energy: an off-chip read costs orders of magnitude more than an 8-bit multiply.

Weight-only quantization converts these savings into faster decoding without changing the arithmetic. Full-integer execution also quantizes activations and runs the arithmetic on narrow units, which speeds up compute-bound work at the price of managing activation ranges. Both trade accuracy for efficiency, and both rest on the same question: how a real number is represented by a few bits. Chapter 2 answers that question for the floating-point and integer formats that quantization converts between.

## Further Reading

- Horowitz, M. (2014). *Computing's Energy Problem (and What We Can Do About It)*. IEEE International Solid-State Circuits Conference (ISSCC).
- Han, S., Pool, J., Tran, J., Dally, W. J. (2015). *Learning both Weights and Connections for Efficient Neural Networks*. NeurIPS. (Table of 45 nm energy costs, including the 640 pJ DRAM access.)
- Williams, S., Waterman, A., Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4).
- NVIDIA (2022). *NVIDIA H100 Tensor Core GPU Datasheet*. (Peak throughput and bandwidth figures.)
- Pope, R., et al. (2023). *Efficiently Scaling Transformer Inference*. Proceedings of Machine Learning and Systems (MLSys).
- Gholami, A., et al. (2021). *A Survey of Quantization Methods for Efficient Neural Network Inference*. arXiv:2103.13630.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
