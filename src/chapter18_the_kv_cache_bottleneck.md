# Chapter 18: KV-Cache Quantization

> **Chapter Horizon**
> Weight quantization reduces static parameter memory, while KV-cache quantization reduces dynamic runtime memory that limits long-context inference.

Previous chapters focused on static parameter quantization: mapping fixed offline weights into lower-precision formats while controlling reconstruction error. The Key-Value (KV) cache introduces a different constraint because it stores dynamic activation data that grows during decoding.

+--------------------------------------------------------+
| VISUAL CONTRAST                                        |
|                                                        |
| Weight Quantization (Static Compression):              |
| Compress immutable parameters stored in memory.        |
| [########] --(Quantize)--> [####]                      |
|                                                        |
| KV-Cache Quantization (Dynamic Compression):           |
| Compress a runtime tensor that grows each decode step. |
| [###] --> [######] --> [##########] --> (Iterative)    |
+--------------------------------------------------------+

---

## KV-Cache Function

During autoregressive decoding, the model generates one token per step. To compute attention for token \(t_n\), self-attention needs dot products against prior token representations \(t_1, \dots, t_{n-1}\).

Without caching, the engine recomputes Key \(K\) and Value \(V\) projections for historical tokens at each generation step. This repeated work creates the \(O(n^2)\) recomputation burden that slows decoding.

Serving systems use a KV cache to remove that recomputation loop. The engine computes \(K\) and \(V\) once per token and appends them to High-Bandwidth Memory (HBM). Later decode steps fetch stored tensors, which shifts the bottleneck from compute to memory bandwidth.

---

## KV-Cache Memory Cost

Weight optimization reduces static parameter memory on the accelerator, but KV-cache memory grows linearly with sequence length, batch size, and layer depth. That scaling drives capacity pressure in long-context deployment.

### KV-Cache Size Equation

The following expression defines total KV-cache bytes for active inference:

\[S\_{\text{cache}} = 2 \times B \times L \times H \times D \times P \times N\]

Where:
* \(2\) accounts for the distinct storage pools required for the Key \(K\) and Value \(V\) matrices.
* \(B\) represents the active execution batch size (concurrent request streams).
* \(L\) represents the sequence context length (total processed tokens, including prompt and generated outputs).
* \(H\) represents the operational head count allocated to the attention block.
* \(D\) represents the inner hidden dimension size allocated per attention head.
* \(P\) represents the numerical precision byte-width configuration (e.g., \(2\) bytes for standard `FP16` or `BF16`).
* \(N\) represents the total number of transformer layers in the model architecture.

### Mistral-7B KV-Cache Size Example

Consider a server deployment of Mistral-7B under concurrent load. The model has the following parameters:
* **Layers \(N\):** \(32\)
* **Attention Heads \(H\):** \(8\) (utilizing Grouped-Query Attention)
* **Head Dimension \(D\):** \(128\)
* **Baseline Precision \(P\):** \(2\) bytes (`BF16`)

Assume batch size \(B = 16\) with sequence length \(L = 32,768\) tokens \(32\text{k}\).

Baseline model-weight memory at rest:

\[W_{\text{bytes}} = 7 \times 10^9 \times 2 \text{ bytes} \approx 14.0 \text{ GB}\]

Runtime `BF16` KV-cache memory for one transformer layer:

\[S_{\text{layer}} = 2 \times 16 \times 32,768 \times 8 \times 128 \times 2 \text{ bytes}\]

\[S_{\text{layer}} = 33,554,432 \text{ bytes} \approx 33.55 \text{ MB per layer}\]

Aggregate KV-cache memory across \(N = 32\) layers:

\[S_{\text{total}} = 32 \times 33,554,432 \text{ bytes} = 1,073,741,824 \text{ bytes} = 1.0 \text{ GB}\]

At batch size 16 and context length 32k, the dynamic KV cache uses \(1.0 \text{ GB}\). Scaling to batch size \(128\) increases cache memory proportionally:

\[S_{\text{scaled}} = 1.0 \text{ GB} \times \left(\frac{128}{16}\right) = 8.0 \text{ GB}\]

This growth creates a deployment bottleneck. The \(14.0 \text{ GB}\) weight block stays static, while the KV cache scales with runtime load and can exceed accelerator memory. KV-cache quantization therefore becomes a core long-context optimization.

---

## Memory Capacity and Bandwidth Constraints

Large-model serving operates under two constraints: memory capacity (SRAM/VRAM footprint) and memory bandwidth (data transfer rate across memory links).

+------------------------------------------------------------+
|              HARDWARE EXECUTOR MEMORY MATRIX               |
+-----------------------------+------------------------------+
|      CAPACITY CONSTRAINTS   |     BANDWIDTH CONSTRAINTS    |
+-----------------------------+------------------------------+
| * Physical VRAM Allocation  | * HBM-to-SRAM Bus Width      |
| * Max Batch Capacity Limit  | * Arithmetic Intensity Drops |
| * Out-Of-Memory (OOM) Walls | * Memory-Bound Token Decode  |
+-----------------------------+------------------------------+


During prefill, the engine processes prompt tokens in parallel. Arithmetic intensity stays high because the GPU reuses weight matrices across many tokens, so this phase remains compute-bound.

During decoding, dynamics shift. The engine emits one token per step, and each step streams large weight tensors plus historical KV tensors from HBM into SRAM.

Operations per transferred byte drop, so memory movement dominates runtime. KV-cache quantization reduces payload size, cuts memory traffic, and improves token throughput.

---

## Key and Value Precision Sensitivity

KV compression depends on asymmetric quantization sensitivity between Key \(K\) and Value \(V\) tensors.

### Key Tensor Sensitivity

Key vectors determine attention similarity through query-key dot products, followed by softmax:

\[\text{Attention Weights} = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right)\]

Softmax amplifies small perturbations, so Key quantization noise can distort attention weights and weaken long-range token alignment. Key caches therefore need tighter precision control.

### Value Tensor Quantization Tolerance

Value vectors carry content features and feed a weighted linear reduction:

\[\text{Output} = \text{Attention Weights} \times V\]

Because outputs average across many tokens, local Value quantization noise often cancels during reduction. Value caches can therefore use lower-bit formats, including 4-bit settings, with limited task impact.

---

## Production Quantization Granularity and Paging

Production systems combine localized quantization granularity with memory layouts that keep decoding efficient.

### Block-Wise Quantization

Instead of one global scale for a full sequence, serving engines split KV tensors into fixed-size blocks along token or channel dimensions. A common choice uses blocks of \(64\) or \(128\) tokens.

The runtime computes one scale per block. Local scaling prevents a high-magnitude outlier in one segment from widening quantization ranges across unrelated segments.

### PagedAttention Integration

Modern runtimes such as `vLLM` use PagedAttention to reduce fragmentation by mapping logical KV blocks onto non-contiguous physical pages.

Logical KV Cache:   [ Token Block 0 ] --> [ Token Block 1 ] --> [ Token Block 2 ]
                        |                     |                     |
Virtual Page Table:     v                     v                     v
Physical VRAM Pool: [ Page 0x7F00 ]      [ Page 0x1A02 ]      [ Page 0x4B09 ]
(Allocated Int8)      (Allocated Int8)      (Allocated Int8)


Quantization scales integrate into each page allocation. Every physical block stores compressed integer data plus metadata for block scale factors.

Execution kernels stream compressed blocks into GPU registers and dequantize on the fly. This design keeps memory access efficient and matches optimized attention kernels.

---

## Summary

Weight quantization reduces static parameter volume, while KV-cache memory scales linearly with sequence length and runtime concurrency. Long-context inference often hits KV-driven capacity and bandwidth limits first.

Runtime-dependent cache arrays require low-latency inline compression that adapts to activation range shifts. Key tensors need stricter precision than Value tensors because attention weights react strongly to Key perturbations.

Production stacks deploy block-wise `INT8`, `FP8`, or mixed-precision KV formats inside PagedAttention layouts to improve throughput while preserving accuracy.

**Runtime Failure Diagnostic Signals:**
* **Outlier-Driven Local Instability:** Perplexity or validation accuracy drops rapidly on long-context prompts, which signals outlier saturation in high-exponent ranges.
* **Attention Block Degradation:** Multi-head attention quality drops while dense MLP quality stays stable, which indicates a need for FP16/FP32 fallback in sensitive reduction paths.
* **Context-Length Coherency Loss:** Output quality drops as context length grows, which indicates rounding-error accumulation along the token axis.