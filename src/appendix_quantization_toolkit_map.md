# Appendix A: Quantization Tools and Runtimes

## Tool Selection Context

Quantized deployment requires an algorithm, storage format, and runtime. Tools differ in hardware support, kernel coverage, conversion paths, and workload optimization. This appendix maps those roles to common deployment targets.

---

## Workload and Runtime Matrix

The primary bottleneck determines the relevant tools. LLM decoding at small batch sizes is commonly memory-bandwidth-bound, while CNN inference and large-batch workloads can become compute-bound. Profiling confirms the classification for a specific model and device (Chapter 16).

| Workload | Hardware | Candidate Tool | Algorithm | Format |
|---|---|---|---|---|
| CNN inference (edge) | Mobile NPU / DSP | TensorFlow Lite, ONNX Runtime | PTQ (int8) | TFLite FlatBuffer, ONNX |
| CNN inference (server) | NVIDIA GPU | TensorRT | PTQ or QAT (int8) | TensorRT engine |
| LLM serving (single GPU) | NVIDIA GPU (Ampere+) | vLLM, TensorRT-LLM | GPTQ, AWQ (int4) | safetensors, GGUF |
| LLM serving (multi-GPU) | NVIDIA GPU (H100+) | TensorRT-LLM, vLLM | FP8, AWQ | safetensors (with FP8 scales) |
| LLM local / desktop | CPU or consumer GPU | llama.cpp, ollama | GGUF K-quants (weight-only schemes) | GGUF |
| Research / prototyping | Any GPU | PyTorch (torchao) | PTQ, GPTQ, AWQ | safetensors / PyTorch checkpoints |
| Fine-tuning with quant | NVIDIA GPU | bitsandbytes + PEFT | QLoRA (NF4) | bitsandbytes format |
| Training in FP8 | H100+ | Transformer Engine | FP8 mixed precision | framework checkpoint (with FP8 scales) |

---

## Tool Profiles

### PyTorch Native Quantization (torchao)

**What it does:** Provides PTQ and QAT components for PyTorch models, including dynamic, static, and weight-only quantization recipes. Exact dtype and backend support varies by release.

**When to use:** Quantization development, research, and workflows that require control over observers, tensor granularity, or graph transformations.

**Limitations:** Runtime performance depends on the selected PyTorch backend or export target. Export compatibility depends on the model, quantization recipe, and target runtime.

**Decision guidance:** torchao exposes observers and per-layer quantization choices for sensitivity analysis and recipe development. Deployment can remain in PyTorch when its backend meets requirements or proceed through a supported export path to a target runtime.

### TensorRT / TensorRT-LLM

**What it does:** TensorRT applies graph optimization, fusion, precision selection, and kernel planning for supported NVIDIA GPUs. TensorRT-LLM adds LLM-specific kernels, KV-cache management, and distributed execution features.

**When to use:** Production deployment on supported NVIDIA GPUs when engine compilation and hardware-specific optimization fit the operational workflow.

**Limitations:** Engines target NVIDIA hardware and specific compatibility ranges. Conversion and engine inspection provide less model-level visibility than eager frameworks; TensorRT profiling and NVIDIA Nsight tools expose runtime behavior.

**Decision guidance:** TensorRT suits fixed NVIDIA deployment targets that benefit from compiled engines and explicit optimization profiles. TensorRT-LLM and vLLM both support LLM serving features, but their latency, throughput, model coverage, and operational cost vary by release and workload. Benchmark both with the target model, request distribution, and hardware.

*Common failure patterns: Silent Fallback (unsupported ops fall to float), Fusion Loss (unexpected boundary materialization). Profile with Nsight Systems to detect both.*

### vLLM

**What it does:** Provides LLM serving with paged KV-cache management, continuous batching, and multiple quantized model loaders. Algorithm and hardware support varies by release.

**When to use:** Serving LLMs in production with high concurrency. Supports quantized models from multiple sources (GPTQ, AWQ, bitsandbytes).

**Limitations:** Hardware, quantization, and model support depend on the current compatibility matrix. Its architecture targets generative-model serving rather than edge or general CNN deployment.

**Decision guidance:** vLLM targets concurrent generative-model serving. Continuous batching can improve accelerator utilization under variable request loads. Quantization-recipe development remains the responsibility of upstream tools.

*Common failure patterns: Dequantization Bottleneck (int4 unpack overhead on some kernels), KV-cache bottleneck at long context lengths (Chapter 18).*

### llama.cpp / GGUF

**What it does:** Provides CPU and GPU inference for generative models stored in GGUF. GGUF supports multiple quantization types, including block-quantized K-quant variants.

**When to use:** Local inference on CPUs, integrated GPUs, Apple silicon, and supported discrete GPUs. K-quant variants offer different size, quality, and kernel-cost trade-offs.

**Limitations:** Custom formats not interoperable with other runtimes. Optimized for batch-size-1 generation, not high-throughput serving.

**Decision guidance:** llama.cpp integrates local execution with GGUF model packaging. A GGUF file can contain tensors, quantization metadata, and model metadata, although auxiliary files may still participate in a deployment. Runtime interoperability depends on support for the exact GGUF architecture and quantization type; conversion from source weights provides the most reliable path to another format.

*Common failure patterns: memory bandwidth saturation (CPU inference is purely bandwidth-bound), CPU vectorization limits on older hardware.*

### bitsandbytes

**What it does:** Provides low-precision PyTorch layers and optimizers, including int8 and 4-bit NF4 workflows used by QLoRA. Available features depend on platform and release.

**When to use:** Parameter-efficient fine-tuning under constrained accelerator memory. Feasibility depends on model size, sequence length, batch size, activation checkpointing, optimizer state, and offload configuration.

**Limitations:** Not an inference optimizer. Inference throughput is lower than dedicated serving frameworks.

**Decision guidance:** bitsandbytes reduces parameter and optimizer memory during fine-tuning. Serving runtimes may accept bitsandbytes checkpoints, while prequantized GPTQ, AWQ, or native runtime formats can offer different kernel coverage. Adapter merging and requantization form one deployment path; supported runtimes can also serve adapters separately.

### ONNX Runtime

**What it does:** Cross-platform inference runtime. Supports int8 quantization (PTQ and QAT) with CPU and GPU execution providers. Exports quantized models in the ONNX format.

**When to use:** Cross-platform deployment through execution providers for CPUs and accelerators. It is commonly used for CNN and vision models.

**Limitations:** LLM support is less mature than TensorRT-LLM or vLLM. Quantization options are more limited.

**Decision guidance:** ONNX Runtime separates the model format from hardware-specific execution providers. Provider coverage, quantized operator support, and graph partitioning determine whether one model behaves consistently across targets. Hardware-specific formats can expose additional optimizations, so each provider requires profiling and accuracy validation.

*Common failure patterns: Silent Fallback (execution provider may not cover all quantized ops), Fusion Loss (less aggressive fusion than vendor-specific runtimes).*

### NVIDIA Transformer Engine

**What it does:** Provides low-precision transformer modules, including FP8 recipes, scaling management, and framework integrations for supported NVIDIA GPUs.

**When to use:** Low-precision transformer training or inference on architectures listed in the current Transformer Engine support matrix (Chapter 19).

**Limitations:** Feature availability depends on GPU architecture, CUDA, framework, and Transformer Engine versions. Inference-only deployments should compare framework execution with compiled serving runtimes.

**Decision guidance:** Transformer Engine integrates low-precision execution into transformer training code and manages recipe-specific scaling state. Speedup and memory reduction depend on tensor shapes, communication, optimizer cost, and model architecture. Integer weight-only deployment belongs to tools that provide the corresponding integer formats and kernels.

---

## Additional Ecosystem Tools

- **OpenVINO** (Intel): Quantization toolkit + inference runtime for Intel CPUs, iGPUs, and VPUs. Strong int8 PTQ support with post-training optimization toolkit (POT/NNCF).
- **Core ML** (Apple): On-device deployment for iOS/macOS. Supports int8 and palettization (weight clustering). Primary path for quantized models on Apple hardware.
- **ExecuTorch** (Meta): Mobile deployment for PyTorch models. Successor to PyTorch Mobile with quantization-aware export.
- **Triton Inference Server** (NVIDIA): Serving orchestrator — not a quantization tool itself, but hosts TensorRT-LLM and vLLM backends.
- **TGI** (Hugging Face): Text Generation Inference server. Supports GPTQ/AWQ/bitsandbytes models with a serving API.

---

## Algorithm, Format, and Runtime

The same quantized model can be described by three independent labels (Chapter 17):

| Label | Examples | What It Describes |
|---|---|---|
| **Algorithm** | GPTQ, AWQ, RTN, SmoothQuant | How the integer values were chosen |
| **Format** | GGUF, safetensors, GPTQ-format, AWQ-format | How the data is stored on disk |
| **Runtime** | llama.cpp, vLLM, TensorRT-LLM, ExLlamaV2 | What executes the model |

Common valid combinations:
- AWQ (algorithm) → safetensors (format) → vLLM (runtime)
- GPTQ (algorithm) → GPTQ-format (format) → ExLlamaV2 (runtime)
- GGML k-quants (algorithm) → GGUF (format) → llama.cpp (runtime)

The statement "using GPTQ" identifies an algorithm family rather than a complete deployment specification. Storage variants and runtime kernels can produce different compatibility and performance characteristics.

---

## Deployment Workflow

The following sequence connects workload requirements to a measurable deployment:

1. **Identify the bottleneck.** Profile whether the target workload is limited by memory bandwidth, compute, communication, or launch overhead (Chapter 16).

2. **Check hardware support.** Record accelerated formats, accumulation types, kernel coverage, and alignment requirements from the target runtime and hardware (Chapter 4).

3. **Establish a PTQ baseline.** Measure post-training quantization when the model and runtime support it (Chapter 10). Compare accuracy, latency, throughput, and memory with the floating-point baseline.

4. **Diagnose deviations.** Apply the Chapter 13 sequence. Candidate mitigations include representative calibration data (Chapter 9), SmoothQuant (Chapter 15), FP8 (Chapter 19), and mixed precision (Chapter 12).

5. **Evaluate LLM formats.** Compare supported weight-only, activation-quantized, and floating-point formats. Group size, calibration method, kernel availability, and model sensitivity determine the result (Chapter 17).

6. **Profile the deployed graph.** Measure end-to-end latency, throughput, memory, accuracy, fallback, and dequantization overhead on the target workload (Chapters 13 and 17).

---

## Summary

Algorithm, format, and runtime are separate deployment choices. Hardware and workload constrain the runtime; accuracy and performance measurements constrain the algorithm; interoperability and packaging requirements constrain the format. The decision matrix provides an initial candidate set, while the runtime's current compatibility documentation supplies version-specific support.
