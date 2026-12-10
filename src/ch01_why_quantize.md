# Chapter 1: Why Quantize: Memory, Bandwidth, and Energy

A trained neural network is a large collection of real numbers, and the hardware that runs it spends most of its time and energy moving those numbers between memory and arithmetic units. A 7-billion-parameter language model stored in 16-bit floating point occupies 14 GB before its first generation step. Each step reads most of those bytes again. The arithmetic units of a modern accelerator could finish the required multiplications in a few microseconds, but the memory system needs milliseconds to deliver the operands. Quantization attacks that imbalance directly by storing and moving fewer bits per value.

This chapter builds the systems argument for quantization from first principles. It defines quantization informally, introduces arithmetic intensity and the roofline model that decide whether a workload is limited by memory or by compute, and works through the bandwidth arithmetic of autoregressive decoding, the single place in this book where that arithmetic is done in full. It then quantifies the energy cost of data movement, separates the tensors that can be quantized, and distinguishes weight-only from full-integer execution. By the end of the chapter you will be able to estimate the best-case speed-up of a quantized model from its size and the hardware's bandwidth, and to say which quantization scheme can deliver it.

## What Quantization Does

Quantization replaces a value drawn from a wide, finely spaced set (a floating-point format) with a value drawn from a small, coarsely spaced set (usually a short integer format) plus a little shared metadata that says how to interpret the integers. An 8-bit integer can take 256 distinct values and a 4-bit integer can take 16. A quantized tensor therefore stores, for each element, a small integer called a **code**, and for the whole tensor or for slices of it, a real-valued **scale** that converts codes back to approximate real values. Chapters 3 and 4 make this mapping precise, and Chapter 5 explains how many scales a tensor carries.

Three kinds of tensor are candidates for quantization in an inference workload. **Weights** are the learned parameters of the model, fixed after training and known before deployment. **Activations** are the intermediate tensors that flow between layers; they depend on the input and exist only while a request is processed. In autoregressive transformers a third kind appears: the **KV cache**, the stored attention keys and values of every previous token, which grows with the length of the context and is read again at every generation step (Chapter 17 describes attention, and Chapter 22 is devoted to quantizing the cache). The three differ in when their values are known, how large they are, and how sensitive the model is to errors in them, and each later Part of the book treats them separately.

The price of quantization is approximation. Mapping a continuous range onto 256 or 16 levels means that distinct real values collapse onto the same code, and values beyond the chosen range are pinned to its edge. Chapter 6 analyzes that error in detail.

## The Pipeline at a Glance

Figure 1.1 traces one layer from floating-point inputs to the quantized output handed to the next layer.

<img src="diagrams/pipeline.svg" alt="End-to-end quantization pipeline for one layer: weights and activations are mapped to integer grids, multiplied in an integer MAC engine, accumulated in INT32, requantized, passed through fused nonlinearities and emitted as an INT8 output." style="width:100%; height:auto; display:block;" />

*Figure 1.1 — Quantized inference pipeline. Both rounding and clipping can
affect weights and activations. ZP means zero-point; later chapters define
the other terms.*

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
     |      *  decode (I ~ 1)
     +-------------------------+---------------------------------->
          1             I_ridge = P / B              arithmetic intensity
                                                     (ops per byte)
```

*Figure 1.2 — Roofline sketch. Kernels to the left of the ridge point \\(I_{\mathrm{ridge}}\\) are limited by memory bandwidth; kernels to the right are limited by peak compute. Batch-1 decoding sits far to the left, prompt processing far to the right.*

High-bandwidth memory (HBM) is the stacked DRAM mounted beside a data-center
GPU's compute package. Tensor cores are NVIDIA's matrix-multiply units. The
H100 SXM provides about 990 TFLOP/s of dense FP16/BF16 tensor-core throughput
(1,979 TFLOP/s with structured sparsity) and 3.35 TB/s of HBM bandwidth. The
B200 raises dense FP16 throughput to about 2,250 TFLOP/s and HBM bandwidth to
about 8 TB/s; its dense FP8 rate is about 4,500 TFLOP/s. Table 1.1 compares the
resulting ridge points. The H100 remains the worked example; the B200 row shows
how newer peak compute and bandwidth shift the bound.

| GPU | Dense FP16 (TFLOP/s) | Dense FP8 (TFLOP/s) | HBM type / bandwidth (TB/s) | FP16 ridge (FLOP/byte) | FP8 ridge (FLOP/byte) |
|---|---:|---:|---:|---:|---:|
| H100 SXM | 989.5 | 1,979 | HBM3 / 3.35 | 295 | 591 |
| B200 | 2,250 | 4,500 | HBM3e / 8.0 | 281 | 563 |

*Table 1.1 — Dense peak throughput, memory bandwidth and the derived
arithmetic-intensity ridge point for two NVIDIA accelerators.*

Source: NVIDIA H100 and DGX B200 datasheets; ridge points are calculated from
dense peak throughput and HBM bandwidth.

The ridge point is peak throughput divided by bandwidth. A kernel must perform
hundreds of operations per byte before tensor-core throughput becomes its
limit.

An LLM (large language model) reads a prompt, an input sequence of tokens
(word or subword units), and predicts the next token. Its LM head, the final
output projection, produces logits (scores for each vocabulary item), and
softmax converts them to next-token probabilities. Generation is
autoregressive: each new token is appended to the context and used as input
for the next step. In attention, a query vector scores stored key vectors and
uses the corresponding value vectors to form context; a head is one parallel
group of query, key and value vectors. Chapter 17 derives these operations.

## Prefill and Decode

Large language models generate text in two phases with opposite positions on the roofline. In **prefill**, the model processes the whole prompt at once. Every linear layer multiplies a matrix of \\(T\\) prompt tokens by its weight matrix, so each weight loaded from memory is reused \\(T\\) times. For a 2,048-token prompt the intensity is in the thousands, far right of the ridge, and prefill is compute-bound. In **decode**, the model produces one new token per step, and each step depends on the previous one. At batch size 1 every linear layer becomes a matrix-vector product, each weight is used once per step, and the intensity collapses to about 1 FLOP/byte for FP16 weights. Chapter 17 describes the two phases in full; for this chapter the contrast in intensity is what matters.

Batching raises decode intensity. When several independent requests decode together, each weight load serves one MAC per request, so the intensity of FP16 weights in FLOP/byte roughly equals the batch size. On the H100 numbers above, a dense FP16 decode stays memory-bound until the batch approaches 300. That estimate ignores the KV-cache traffic of the next section, which batching leaves unchanged because each request reads its own cache. Latency targets and memory capacity keep many deployments well below that batch size, so decode spends most of its time waiting for weights.

Quantizing weights moves decode along the roofline in a predictable way. Storing weights in 8 bits doubles the intensity of the same computation, and 4 bits quadruples it, because the arithmetic is unchanged and the bytes shrink. As long as the kernel stays left of the ridge, attainable throughput grows in proportion. Prefill sits right of the ridge already, so shrinking the weights helps it far less; to speed up prefill the arithmetic itself has to get cheaper, which requires low-precision compute and therefore quantized activations as well as weights.

## Decode-Bandwidth Arithmetic

The bandwidth bound on decoding follows from one division. A dense model reads
essentially all of its weights once per decode step, so the time per step
cannot fall below the weight footprint divided by bandwidth. Take the
7B-parameter model that serves as the running example of Part IV and a
bandwidth of 900 GB/s, the V100's peak; sustained bandwidth is lower. The
weight footprints use decimal gigabytes and exclude scale metadata, which
Chapter 5 shows adds a few percent at 4 bits.

| Weight format | Bytes per weight | Weight footprint | Minimum time per token at 900 GB/s | Upper bound on tokens/s | At 3.35 TB/s |
|---|---|---|---|---|---|
| FP32 | 4 | 28 GB | 31.1 ms | 32 | 8.4 ms (120 tokens/s) |
| FP16 / BF16 | 2 | 14 GB | 15.6 ms | 64 | 4.2 ms (239 tokens/s) |
| INT8 | 1 | 7 GB | 7.8 ms | 129 | 2.1 ms (479 tokens/s) |
| INT4 | 0.5 | 3.5 GB | 3.9 ms | 257 | 1.0 ms (957 tokens/s) |

*Table 1.2 — Dense 7B-model decode bandwidth bounds. GB is decimal; the
throughput figures omit cache traffic, scale metadata and runtime overhead.*

Table 1.2 shows the effect of weight size. Relative to FP16, INT8 halves the
minimum time per step and INT4 quarters it, regardless of accelerator. One
decode step performs about \\(2 \times 7 \times 10^{9} = 1.4 \times 10^{10}\\)
operations; the H100's FP16 peak could complete them in about 14 µs, two
orders of magnitude less than the 4.2 ms required to read FP16 weights. Real
decoders also spend time on kernel launches, attention, sampling and
synchronization, so achieved speed-ups are smaller than the bounds.

The KV cache adds a second stream of bytes to every decode step. It stores one
key vector and one value vector for every past token, layer and key/value head.
For a Llama-2-7B-style model with 32 layers, 32 key/value heads of dimension
128, and FP16 storage, the cache uses \\(2 \times 32 \times 32 \times 128
\times 2 = 524{,}288\\) bytes, or 512 KiB, per token. A 4,096-token context
therefore occupies 2 GiB in binary units, all of which is read at every step. The companion
code for Listing 1.1 prints a combined FP16-weights-plus-cache bound of
17.9 ms per step at 900 GB/s. Grouped-query attention shares each key/value
head among several query heads and reduces cache size; Chapter 22 derives the
general formula.

Mixture-of-experts (MoE) models add routed expert weights to shared weights.
With \\(E\\) experts, top-\\(k\\) routing and batch \\(B\\), uniform independent
routing touches an expected \\(E[1-(1-k/E)^B]\\) distinct experts. For eight
experts with top-2 routing, one request reads 25% of the expert weights; a
batch of 16 touches an expected 7.92 experts, or 99.0%. The shared weights are
read in either case, and real routing can be non-uniform. In an illustrative
model with 4B shared parameters and 1B parameters per expert, the batch reads
6B active parameters at batch 1 and 11.92B at batch 16. Passing that effective
count to `decode_step_lower_bound` estimates aggregate weight traffic for the
batch step; the code omits KV traffic in this comparison. Chapter 23 treats
expert routing and its effect on quantization in detail.

Listing 1.1 turns the bandwidth bound into a function. It estimates the
maximum speed-up a format can buy on a given machine.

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

formats = [("fp16", 16, 0), ("int8", 8, 0), ("int4-g128", 4, 0.125)]
for name, bits, meta in formats:
    # One FP16 scale per 128 weights adds 16/128 bits per weight (Chapter 5).
    t = decode_step_lower_bound(7e9, bits, 900, metadata_bits=meta)
    print(f"{name:10s} {t * 1e3:6.2f} ms/token  <= {1 / t:6.1f} tokens/s")
```

*Listing 1.1 — Bandwidth lower bound on decode time, with optional KV-cache
traffic and per-weight metadata. Full code:
`code/ch01/decode_bandwidth.py`.*

For weight-only execution, quantization increases decode arithmetic intensity
by reducing bytes per weight. The batch where the kernel reaches the ridge
point follows from Table 1.1: W4A16 reaches the H100 FP16 ridge at
\\(295/(2/0.5) \approx 74\\), W8A16 at 148, and W16A16 at 295. Dequantization
work moves the practical crossover lower; Chapters 16 and 20 discuss that
overhead.

Listing 1.2 calculates these crossover batches from peak compute, bandwidth
and bytes per weight.

```python
def crossover_batch(bytes_per_weight, peak_tflops, bandwidth_tbs):
    ridge = peak_tflops / bandwidth_tbs
    return ridge * bytes_per_weight / 2

sizes = [("W16A16", 2), ("W8A16", 1), ("W4A16", 0.5)]
for name, bytes_per_weight in sizes:
    batch = crossover_batch(bytes_per_weight, 989.5, 3.35)
    print(f"{name}: memory-bound below batch {batch:.0f}")
```

*Listing 1.2 — Ridge points from peak specifications and H100 decode
batch-size crossovers. Full code: `code/ch01/roofline_batch.py`.*

Listing 1.3 estimates how many expert-weight sets an MoE decode batch touches
and uses the result to bound its aggregate weight-read time.

```python
def expected_experts(n_experts, top_k, batch):
    return n_experts * (1 - (1 - top_k / n_experts) ** batch)

shared_params, expert_params = 4e9, 1e9
for batch in (1, 16):
    count = expected_experts(8, 2, batch)
    active = shared_params + expert_params * count
    seconds = decode_step_lower_bound(active, 4, 900)
    print(f"batch {batch}: {count:.2f} experts, {active / 1e9:.2f}B params")
    print(f"  aggregate weight bound: {seconds * 1e3:.2f} ms")
```

*Listing 1.3 — Expected unique experts selected by independent, uniform
top-k routing. Full code: `code/ch01/decode_bandwidth.py`.*

## Energy: Data Movement Dominates

Bandwidth is one face of the data-movement problem; energy is the other. Horowitz's 45 nm estimates put an 8-bit integer multiplication at about 0.2 pJ and a 32-bit floating-point multiplication at about 3.7 pJ, a ratio of about 18. Reading 32 bits from off-chip DRAM costs about 640 pJ in the same set of figures (as tabulated by Han et al.), roughly 173 times an FP32 multiply and 3,200 times an 8-bit multiply. The absolute values depend on process technology and memory type and are more than a decade old, but the ordering has held across generations: fetching an operand from off-chip memory costs orders of magnitude more energy than computing with it.

Two consequences follow. First, shrinking the bits per value saves energy wherever data moves, and data moves at every level of the memory hierarchy, from DRAM to on-chip SRAM to registers. A 4-bit weight costs one eighth of the DRAM transfer energy of an FP32 weight. Second, the arithmetic savings of low-precision multipliers are real but secondary in a memory-bound workload. On battery-powered devices and in data centers limited by power delivery, energy per inference is often the binding constraint, and quantization reduces it even where latency is already acceptable.

Narrow integer datapaths also save silicon area. An 8-bit integer multiplier is several times smaller than an FP32 multiplier, so a chip of fixed size can hold more of them, which is how accelerators reach INT8 peak rates double their FP16 rates. That gain is available only when the computation itself runs in low precision, which brings the discussion to the choice of which tensors to quantize.

## Which Tensors to Quantize

The bandwidth and compute arguments point to two different deployment styles. In **weight-only quantization**, only the weights are stored in low precision. At run time a kernel loads the quantized weights, converts them to FP16 or BF16 in registers, and performs the matrix product in floating point. Activations stay in 16-bit floating point throughout. Weight-only quantization cuts the dominant memory traffic of decode and leaves the arithmetic untouched, which makes it the standard way to accelerate memory-bound LLM inference; Chapter 20 covers it in depth.

In **full-integer execution**, both weights and activations are quantized, and the matrix product itself runs on integer (or FP8) units, accumulating into a wider register before the result is converted back. This style raises peak arithmetic throughput and lowers energy per operation, so it speeds up compute-bound work such as prefill, large-batch serving and convolutional networks on mobile NPUs (neural processing units). It also requires choosing activation ranges ahead of time or at run time and handling the conversions between layers, which is the subject of Part II. Chapter 17 introduces the compact WxAy notation (W4A16, W8A8) for naming these combinations.

| Style | Quantized tensors | Arithmetic | What it speeds up | Main cost |
|---|---|---|---|---|
| Weight-only | Weights | FP16/BF16 after on-the-fly conversion | Memory-bound decode; model fits in less memory | Conversion work inside the kernel; prefill barely changes |
| Full-integer | Weights and activations | INT8 (or FP8) multiply, wide accumulation | Compute-bound layers, prefill, CNNs on NPUs; lower energy | Activation ranges must be chosen; conversions between layers |
| KV-cache quantization | Keys and values | Usually converted back before attention math | Long-context and large-batch decode; more requests per GPU | Attention accuracy at long context |

*Table 1.3 — Quantization styles, the tensors and arithmetic they use, and
their deployment trade-offs.*

Table 1.3 compares three choices. They combine freely: a large-model
deployment can run 4-bit weight-only linear layers with an 8-bit KV cache,
while a mobile vision model typically runs every convolution in full INT8.
Chapter 24 gives a procedure for selecting a combination from workload and
accuracy requirements.

## The Accuracy Cost

Every gain above comes from representing values with fewer distinct levels, and fewer levels means larger approximation error. Many convolutional networks lose well under one percentage point of accuracy at INT8 with straightforward methods. Large language models tolerate 8-bit weights well and 4-bit weights with care, while their activations contain rare, very large values that make naive 8-bit activation quantization fail; Chapters 17 and 18 explain why. Other models need sensitive layers kept in higher precision. No formula predicts the outcome for a specific model, so every quantization decision is validated on the target model with a task metric.

## Summary

Inference cost is dominated by moving data. Arithmetic intensity, the number of operations performed per byte loaded, places a kernel on the roofline: below the ridge point, at a few hundred operations per byte on current accelerators, bandwidth sets the speed; above it, compute does. Batch-1 decoding of a language model sits near one operation per byte and is firmly memory-bound, while prompt processing and convolutional networks sit near or beyond the ridge.

For memory-bound decoding, the time per token is bounded below by the bytes read per step divided by bandwidth. A 7B model needs at least 15.6 ms per token in FP16 at 900 GB/s, 7.8 ms in INT8 and 3.9 ms in INT4, before counting the KV cache, which adds 2 GiB of reads per step at a 4,096-token context for a Llama-2-7B-style model. Data movement also dominates energy: an off-chip read costs orders of magnitude more than an 8-bit multiply.

Weight-only quantization converts these savings into faster decoding without changing the arithmetic. Full-integer execution also quantizes activations and runs the arithmetic on narrow units, which speeds up compute-bound work at the price of managing activation ranges. Both trade accuracy for efficiency, and both rest on the same question: how a real number is represented by a few bits. Chapter 2 answers that question for the floating-point and integer formats that quantization converts between.

## Further Reading

- Horowitz, M. (2014). *Computing's Energy Problem (and What We Can Do About It)*. IEEE International Solid-State Circuits Conference (ISSCC).
- Han, S., Pool, J., Tran, J., Dally, W. J. (2015). *Learning both Weights and Connections for Efficient Neural Networks*. NeurIPS. (Table of 45 nm energy costs, including the 640 pJ DRAM access.)
- Williams, S., Waterman, A., Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4).
- NVIDIA. (2022). *NVIDIA H100 Tensor Core GPU Datasheet*. Documentation.
- NVIDIA. (2024). *NVIDIA DGX B200 Datasheet*. Documentation.
- Pope, R., et al. (2023). *Efficiently Scaling Transformer Inference*. Proceedings of Machine Learning and Systems (MLSys).
- Gholami, A., et al. (2021). *A Survey of Quantization Methods for Efficient Neural Network Inference*. arXiv:2103.13630.
- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
