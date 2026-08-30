# Chapter 16: Weight-Only and Group-Wise Quantization

This chapter covers weight quantization with higher-precision activations.

## LLM Decode Memory Bandwidth

Low-batch large language model (LLM) generation is often memory-bandwidth-bound because parameter loads from High Bandwidth Memory (HBM) dominate arithmetic time. **Weight-only quantization** reduces this traffic by compressing weights while keeping activations in floating point.

This method targets the main hardware and memory constraints in LLM serving:

* **Weight Footprint:** A 70-billion-parameter model in float16 requires 140 GB. On hardware with 900 GB/s memory bandwidth, streaming the full model for one token takes about 156 ms. Quantizing weights to int4 reduces the footprint to 35 GB and lowers single-token transfer time to about 39 ms, a linear \\(4\times\\) throughput increase.
* **Activation Scale during Decode:** In autoregressive decode at batch size 1, each layer activation is small, typically [1, hidden_dim], usually a few kilobytes. In float16, this traffic remains minor. Activation quantization in decode therefore contributes little bandwidth reduction.

During prefill or large-batch execution, activation transfer and compute density rise and can shift the workload toward compute-bound behavior. In low-batch decode, weight streaming remains the dominant bottleneck, so weight compression delivers the primary bandwidth gain.

---

## Weight-Only Quantization Operating Regimes

Weight-only quantization delivers different outcomes in memory-bound and compute-bound regimes.

**Memory-bound workloads** (for example, LLM token generation at batch size 1): the GPU spends most cycles loading weights from HBM, and compute units wait for data. Weight-only quantization cuts transfer volume by \\(2\times\\) to \\(4\times\\), which directly increases tokens-per-second throughput. This regime dominates many LLM serving deployments.

**Compute-bound workloads** (for example, CNN inference, large-batch LLM prefill, image models): compute units stay occupied and arithmetic throughput sets the limit. Weight-only quantization still reduces model footprint and improves placement capacity, but throughput tracks native float16 GEMM speed because kernels dequantize weights on the fly before multiplication. Dequantization overhead can also reduce net performance when implementation costs are high.

| Workload | Bottleneck | Weight-Only Benefit | Full int8 Benefit |
| :--- | :--- | :--- | :--- |
| **LLM Decode** (\\(B=1\\)) | Memory bandwidth | High (\\(2\times\\) to \\(4\times\\) throughput) | Limited (activations are negligible) |
| **LLM Prefill** (\\(B=32\\)) | Compute | Low (memory footprint savings only) | High (up to \\(2\times\\) compute throughput, hardware-dependent) |
| **CNN Inference** | Compute | Low | High |
| **Batch Embedding** | Compute | Low | High |

This distinction explains current deployment patterns: weight-only quantization is common in LLM serving and less prevalent in vision inference. A ResNet-50 pipeline at batch size 32 is compute-bound, so full int8 can raise throughput while weight-only mostly changes memory footprint.

---

## Weight-Only Quantization

Weight-only quantization stores weights in low precision, usually int4 or int8, while activations stay unquantized. At inference time, kernels dequantize weights to float16 immediately before matrix multiplication, so GEMM runs in native float16 precision.

The data flow for one linear layer is:

1. **Load:** Read low-precision weights (for example, int4) from memory to reduce bandwidth use.
2. **Dequantize:** Unpack and scale weights to float16 on the fly, usually fused into the GEMM kernel to avoid extra memory traffic.
3. **Compute:** Execute floating-point matrix multiplication (float16 activations \\(\times\\) float16 weights).
4. **Output:** Emit a float16 tensor to the next layer.

In this setup, quantization noise comes from static weight representation error. Fixed weights make this error deterministic across runtime inputs.

Common deployments use symmetric int4 with per-group scales and zero-point fixed at 0. This format reduces metadata and avoids additional integer alignment logic for explicit zero-points.

Arithmetic therefore remains bounded by float16 precision limits, and layer outputs stay in floating point. The execution path bypasses requantization boundaries from Chapter 7, so weight-only behavior follows a static weight-error model instead of a boundary-driven cumulative rounding model.

---

## Int4 Resolution Constraints

Standard int4 quantization has 16 discrete levels. For a symmetric weight range such as [-0.5, 0.5], the quantization step size \\(S\\) is:

\\[S = \frac{1.0}{15} \approx 0.067\\]

Any two weight values that differ by less than 0.067 map to the same integer code. In large language models, this coarse grid can remove parameter distinctions that affect accuracy.

> **Canonical Category: Resolution Collapse** > The int4 grid can be too coarse to preserve small but important weight differences.

Coarse granularity, especially per-tensor quantization, amplifies this effect. If one region sits in [-0.01, 0.01] and another spans [-0.5, 0.5], the global scale follows the largest range. The narrow region then uses only a small fraction of available codes, which reduces effective precision.

Per-channel quantization assigns one scale per output channel (one row in [out_features, in_features]) and improves inter-row range matching. Intra-row variance can still remain high, so finer granularity is often required.

---

## Group-Wise Quantization

Group-wise quantization assigns an independent scale (and optional zero-point) to each fixed group of consecutive weights along one dimension. Instead of one scale for a full tensor or one scale per channel, it partitions each dimension into blocks of size \\(g\\).

Consider a [4096, 4096] weight matrix, about 16.7 million weights.

* **Per-tensor (group size = all):** 1 scale factor. One global range, so outliers in one region reduce resolution elsewhere.
* **Per-channel (group size = 4096, one per row):** 4,096 scale factors. One range per output channel; this captures inter-row variance but misses finer intra-row variance.
* **Group-wise (group size = 128):** Each 4096-element row splits into 32 groups of 128 weights, each with its own scale. Total metadata count:
  \\[4096 \times \left(\frac{4096}{128}\right) = 131,072 \text{ scales}\\]

### Intra-Row Range Variance

Evaluate row 1 of the [4096, 4096] matrix across its 32 groups with symmetric 4-bit quantization (15 steps from center):

* **Group 1 (columns 0-127):** Local range [-0.12, 0.15], width 0.27.
  Scale factor:
  \\[S_1 = \frac{0.27}{15} = 0.018\\]
  For weight value 0.05, integer code:
  \\[\text{round}\left(\frac{0.05 - (-0.12)}{0.018}\right) = \text{round}(9.44) = 9\\]
  Dequantized value:
  \\[-0.12 + (9 \times 0.018) = 0.042 \quad (\text{Absolute Error} = 0.008)\\]

* **Group 17 (columns 2176-2303):** Local range [-0.48, 0.47], width 0.95.
  Scale factor:
  \\[S_{17} = \frac{0.95}{15} = 0.063\\]
  For the same value 0.05, integer code:
  \\[\text{round}\left(\frac{0.05 - (-0.48)}{0.063}\right) = \text{round}(8.41) = 8\\]
  Dequantized value:
  \\[-0.48 + (8 \times 0.063) = 0.024 \quad (\text{Absolute Error} = 0.026)\\]

Group 1 isolates a narrower range and achieves \\(3.3\times\\) better precision for the same value. Under global per-tensor quantization, both groups would share a matrix-wide range such as [-0.52, 0.50], with \\(S = \frac{1.02}{15} = 0.068\\). At that scale, group 1 uses about 4 effective grid levels instead of 15.

For a very tight 128-weight group in [-0.02, 0.02], the step size is:

\\[S = \frac{0.04}{15} \approx 0.00267\\]

Compared with global per-tensor \\(S = 0.067\\), local resolution is \\(25\times\\) finer.

> **Canonical Category: Resolution Collapse & Distribution Mismatch** > Group-wise quantization addresses Resolution Collapse and Budget Waste by matching scale to local range, which prevents code allocation from being dominated by global outliers.

### Scale Metadata Overhead

Local scales travel with quantized weights. Storing 131,072 scales in float16 (2 bytes each) adds:

\\[131,072 \times 2 \text{ bytes} = 262 \text{ KB}\\]

The packed int4 weight matrix size is:

\\[16.7 \times 10^6 \times 0.5 \text{ bytes} = 8.35 \text{ MB}\\]

Metadata overhead is about 3% of the weight footprint.

### Group-Size Trade-offs

Group size \\(g\\) sets a direct trade-off between representation accuracy and metadata overhead:

| Group Size (\\(g\\)) | Scales per Row | Representation Accuracy | Metadata Overhead |
| :--- | :--- | :--- | :--- |
| **4096** (Per-Channel) | 1 | Lowest | Negligible |
| **128** | 32 | Good | $\sim 3\%$ |
| **32** | 128 | Better | $\sim 12\%$ |
| **1** (Per-Element) | 4096 | Best (Theoretical Maximum) | $> 100\%$ (Defeats the purpose) |

In production, group sizes 128 and 32 are common. Group size 128 is a common default for int4 LLM deployment.

---
## Weight-Only Error Propagation

Full integer pipelines in Chapters 6-8 emphasize quantization boundaries, requantization noise, and fusion for error control. Weight-only execution follows a different error path.

Reference integer pipeline:
\\[\text{int8} \times \text{int8} \rightarrow \text{int32 accumulator} \rightarrow \text{requantize to int8} \rightarrow \text{downstream layer}\\]

Each stage in that pipeline adds a rounding boundary. Weight-only execution keeps activations in floating point end to end, so kernels bypass integer accumulation outputs and downstream requantization.

Hardware and numerical implications:

* **Elimination of the Integer Accumulator Stage:** Matrix multiplication runs on floating-point units. Accumulation stays in floating-point precision (fp16, or fp32 internally depending on tensor core configuration), which removes int32 downscaling.
* **Absence of Requantization Boundaries:** GEMM outputs remain float16, so domain conversion to integer is absent. This path operates outside Chapter 7 requantization-budget constraints.
* **Altered Purpose of Operator Fusion:** Fusion still improves system performance by reducing launch overhead and memory traffic, often by fusing dequantization into GEMM loading. Its purpose here is throughput and efficiency rather than downstream rounding-error control.

The remaining quantization noise source is static weight representation error: the delta between original float16 weights and their int4/int8 codes. This error stays deterministic across runtime inputs and avoids activation calibration drift. Chapter 13 *Cumulative Rounding Noise* appears here as fixed representation error rather than boundary accumulation.

> **Canonical Category: Error Insulation** > Weight-only serving avoids boundary-form Cumulative Rounding Noise and Calibration Mismatch tied to activation quantization. The main residual vulnerability is Resolution Collapse in the weight grid, controlled by group size.

---

## KV-Cache Memory Bandwidth

Weight-only quantization reduces weight-loading cost during generation. Long-context LLM execution introduces a second memory bottleneck: the **Key-Value (KV) cache**.

During autoregressive generation, each transformer layer stores Key and Value projections for prior tokens to avoid recomputation. For a 70B model with 80 layers, 8 Grouped-Query Attention (GQA) KV heads, and head dimension 128, per-token KV-cache storage is:

\\[80 \text{ layers} \times 2 \ (\text{K and V}) \times 8 \text{ heads} \times 128 \text{ dim} \times 2 \text{ bytes (float16)} = 327,680 \text{ bytes} \approx 320 \text{ KB per token}\\]

Context scaling:
* **At a context of 8,192 tokens:** \\(320 \text{ KB} \times 8,192 = 2.56 \text{ GB}\\)
* **At a context of 128,000 tokens:** \\(320 \text{ KB} \times 128,000 = 40 \text{ GB}\\)

KV-cache size grows linearly with sequence length and batch size, and decode reads it from HBM at each step. For deep long-context runs, KV-cache bandwidth can match or exceed static weight streaming bandwidth.

KV-cache quantization reduces this growth. Int8 keys and values cut footprint by 50%. Native fp8 formats (Chapter 19) provide the same capacity reduction with a non-uniform floating-point grid that often matches activation distributions better.

KV-cache quantization and weight-only quantization differ in compilation and numerical behavior:

* **Static vs. Dynamic Lifecycles:** Weights are static parameters quantized once offline or at load time. KV-cache entries are dynamic runtime state appended token by token and quantized inside the inference path.
* **Offline Calibration vs. Online Extraction:** Teams profile weight distributions before deployment. KV-cache distributions depend on live input sequences, so runtime extracts scales online per layer and head as context evolves.
* **Deterministic vs. Stochastic Noise Budgets:** Weight quantization error remains fixed. KV-cache quantization error varies across sequences because activation distributions vary with prompts.

> **Canonical Category: Runtime State Degradation** > KV-cache quantization introduces *Calibration Mismatch* risk from online scale estimation and *Tail Clipping* risk when evolving sequences exceed current bounds. This places KV-cache quantization in the dynamic activation quantization regime from Chapter 12.

KV-cache quantization is covered in Chapter 18.

---

## Weight-Only Quantization Design Principles

Weight-only quantization targets memory bandwidth for parameter streaming in LLM decode. Activations remain in float16 or bfloat16 because their decode-time footprint is small.

Group-wise quantization restores resolution at low bit-widths such as int4 by assigning local scales to local ranges. Group size \\(g\\) acts as a direct control for the trade-off between accuracy and metadata cost.

In practice, weight-only design focuses on selecting group size for model sensitivity and hardware overhead limits.