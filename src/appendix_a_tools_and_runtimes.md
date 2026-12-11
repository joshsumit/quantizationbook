# Appendix A: Quantization Tools and Runtimes

The chapters of this book describe mechanisms: grids, scales, kernels and algorithms. Deploying a quantized model also requires choosing software, and the software landscape changes faster than the mechanisms. This appendix maps the mechanisms onto the tools that implement them. It separates the three choices every quantized deployment makes (algorithm, format and runtime), gives a device-to-runtime matrix and a workload matrix, profiles the main tools that produce and execute quantized models, and closes with a short deployment workflow that points back into the chapters.

> **Note:** The project statuses and capabilities in this appendix were checked against project documentation in December 2026. Quantization support changes from release to release. Confirm a specific combination of model, format, data type and hardware against the current compatibility matrix of the runtime before committing to it.

## Algorithm, Format, and Runtime

A quantized model is described by three independent labels.

Table A.1 separates the algorithm, serialized format and runtime decisions.

| Label | Examples | What it determines |
|---|---|---|
| Algorithm | RTN, GPTQ, AWQ, SmoothQuant, HQQ, FP8 calibration | Selects codes and scales |
| Format | GPTQ/AWQ safetensors, GGUF, ONNX QDQ, EXL2 | Stores codes and scales |
| Runtime | vLLM, SGLang, TensorRT-LLM, llama.cpp, ExecuTorch | Loads and executes the format |

*Table A.1 — Algorithm, checkpoint format and runtime roles.*

The labels combine freely within the limits of what each runtime can load. GPTQ codes can be stored in a GPTQ-style safetensors checkpoint and served by vLLM, or converted to GGUF and run by llama.cpp. AWQ and GPTQ can both target the same format and the same kernels, because both produce ordinary group-wise INT4 (Chapter 21). A statement such as "the model uses GPTQ" therefore names only the algorithm. A deployable specification also names the bit width, group size, symmetric or asymmetric convention, act-order and group-index usage, packing order, and the runtime kernel. Round-to-nearest (RTN), the data-free baseline defined in Chapter 13 and extended to group scales in Chapter 20, appears in many tools as the default algorithm when no calibration data is supplied.

### Checkpoint Formats

The common formats differ mainly in how they pack INT4 codes and where they store scales (Chapter 20). GPT-OSS checkpoints add a current microscaling example.

- **GPTQ-style safetensors** store `qweight` (eight INT4 codes per INT32, packed along the input dimension), `qzeros` (packed INT4 zero-points), FP16 `scales`, and, with act-order, a per-column group index `g_idx`.
- **AWQ-style safetensors** store the same quantities with packing along the output dimension and a different nibble order. Runtimes repack them for their kernels at load time.
- **compressed-tensors** is the format written by llm-compressor and loaded by vLLM. It describes each layer's scheme (for example W4A16 group-128, W8A8 INT8, FP8, NVFP4) in a configuration block, so one checkpoint can mix schemes across layers.
- **FP8 checkpoints** store E4M3 weights with per-tensor, per-channel or block scales, and optionally the KV-cache `k_scale` and `v_scale` of Chapter 22.
- **GPT-OSS checkpoints** use MXFP4 weights with E8M0 block scales. The
  TensorRT-LLM 1.3.0rc25 model matrix lists MXFP4 for GPT-OSS; vLLM's
  GPT-OSS recipe and the llama.cpp project document native MXFP4 support.
  Verify the model/runtime pair in the runtime's hardware matrix.
- **GGUF** is llama.cpp's single-file format holding tensors, quantization types and model metadata.
- **ONNX QDQ** expresses quantization as QuantizeLinear/DequantizeLinear pairs in the graph (Chapter 8), which the execution provider fuses.
- **EXL2** is ExLlamaV2's format, which mixes bit widths within and across layers to hit a target average bit rate. Its successor **EXL3**, written by ExLlamaV3, is a variant of the QTIP trellis-coded quantizer.

### GGUF Quantization Types and K-Quants

GGUF names its quantization types by bit width and scheme. The legacy types quantize blocks of 32 weights with one FP16 scale: Q4_0 stores 18 bytes per 32 weights (4.5 bits per weight) and Q8_0 stores 34 bytes (8.5 bits per weight). K-quants are llama.cpp's two-level block formats. They group 256 weights into a super-block, split it into sub-blocks of 16 or 32 weights, store a 4-, 6- or 8-bit scale (and, for some types, a minimum) per sub-block, and store an FP16 scale for the super-block (plus an FP16 minimum for the types with minimums) that dequantizes the sub-block values. This is the double quantization of Chapter 20 applied to small groups. Table A.2 gives the payload sizes.

| Type | Super-block layout | Bytes per 256 weights | Bits per weight |
|---|---|---|---|
| Q2_K | 16 sub-blocks of 16, 4-bit scales and minimums | 84 | 2.625 |
| Q3_K | 16 sub-blocks of 16, 6-bit scales | 110 | 3.4375 |
| Q4_K | 8 sub-blocks of 32, 6-bit scales and minimums | 144 | 4.5 |
| Q5_K | 8 sub-blocks of 32, 6-bit scales and minimums | 176 | 5.5 |
| Q6_K | 16 sub-blocks of 16, 8-bit scales | 210 | 6.5625 |

*Table A.2 — GGUF K-quant super-block sizes and effective storage rates.*

Mixture names such as Q4_K_M and Q4_K_S are recipes over these types: Q4_K_M stores most tensors as Q4_K and gives selected sensitive tensors, such as parts of the attention value and MLP down projections, Q5_K or Q6_K. This is the mixed-precision assignment of Chapter 15 applied by rule. llama.cpp can also weight the rounding of each type by an importance matrix collected from calibration text, which plays the role of AWQ's activation statistics. IQ2 and IQ3 use codebook/lattice methods related to QuIP#; IQ4_NL and IQ4_XS use nonuniform scalar levels, not the same lattice construction.

## Device-to-Runtime Matrix

The target device narrows the runtime choice. Tables A.3 and A.4 group example toolchains by platform; each row is a starting point, not a support guarantee for every model or operator.

| Target | Runtime and quantized path | Producer or converter |
|---|---|---|
| x86 CPU | PT2E/Inductor, OpenVINO, ONNX Runtime | torchao, NNCF, Intel Neural Compressor |
| Arm CPU | XNNPACK (ExecuTorch/LiteRT); INT8, some INT4 | torchao PT2E, ExecuTorch, LiteRT |
| NVIDIA GPU | TensorRT (CNN); vLLM/SGLang/TRT-LLM (LLM) | ModelOpt, llm-compressor |
| AMD Instinct GPU | vLLM/SGLang on ROCm; FP8/MX vary by GPU | AMD Quark, llm-compressor |

*Table A.3 — Example CPU and accelerator toolchains.*

| Target | Runtime and quantized path | Producer or converter |
|---|---|---|
| Qualcomm Hexagon HTP | QAIRT/QNN, ExecuTorch or LiteRT QNN | AIMET, Qualcomm AI Hub |
| Other Android accelerators | LiteRT GPU/vendor NPU; NNAPI deprecated in Android 15 | LiteRT converter |
| Apple silicon | Core ML, ExecuTorch Core ML/MPS, MLX or llama.cpp/Metal | coremltools, MLX |
| Intel GPU/NPU | OpenVINO with supported INT8 and INT4 weight-compression paths | NNCF |
| Browser | ONNX Runtime Web or WebLLM/MLC with WebGPU quantized kernels | MLC-LLM, ONNX Runtime |

*Table A.4 — Example mobile, desktop and browser toolchains.*

Android deprecated NNAPI in Android 15; current on-device paths include LiteRT and ExecuTorch with vendor backends. On x86, PT2E with X86InductorQuantizer is the export-based PyTorch route; torchao provides PT2E entry points and ExecuTorch ships backend quantizers such as XNNPACKQuantizer. Chapters 25 and 26 cover Qualcomm and NVIDIA toolchains in depth.

## Workload Matrix

The workload decides which bottleneck quantization must relieve (Chapter 1). Table A.5 maps example workloads to a scheme and candidate runtime.

| Workload | Bottleneck and typical scheme | Candidate runtimes |
|---|---|---|
| Mobile CNN | Compute/power; INT8 PTQ or QAT, per-channel weights | LiteRT, ExecuTorch, QNN |
| Server CNN | Compute; INT8 or FP8 PTQ | TensorRT, ONNX Runtime |
| Single-user LLM decode | Weight bandwidth; W4A16, group-128 | vLLM, SGLang, TensorRT-LLM, llama.cpp |
| High-concurrency LLM | Prefill/KV bandwidth; FP8 or supported NVFP4 | TensorRT-LLM, vLLM, SGLang |
| Desktop LLM | Weight bandwidth/capacity; GGUF K-quants | llama.cpp and front ends |
| LLM fine-tuning | Memory capacity; NF4 base with BF16 adapters | bitsandbytes, PEFT |
| FP8 training | Compute/memory; per-tensor or block FP8 | Transformer Engine |

*Table A.5 — Workloads, representative quantization schemes and runtimes.*

## Compilers and Evaluation Tools

Quantization tools choose codes and scales; compilers lower those choices into
target operations. MLIR-based pipelines represent quantization in dialects
such as `quant`, TOSA and StableHLO, then legalize operations and lower them
to target kernels (Chapter 8). PyTorch PT2E and torchao express quantized
patterns for Inductor or ExecuTorch backends. IREE compiles MLIR-based graphs
through its linalg and target-specific pipelines. XLA consumes StableHLO
quantized types, including per-tensor and per-axis uniform quantization.
Apache TVM and MLC-LLM compile model graphs and quantized operators for
multiple devices; MLC's `q4f16_1` names an INT4 group-wise weight path with
FP16 activations. Triton is a language for authoring GPU kernels, including
fused quantize/dequantize and matrix operations, rather than a checkpoint
format or end-to-end quantizer. These systems share concepts but differ in
operator coverage, supported encodings, and runtime integration; verify the
target backend before choosing a lowering path.

Evaluation tools answer different questions. EleutherAI's lm-evaluation-harness
and Hugging Face LightEval run task suites with explicit prompts, templates,
and scoring protocols. LongBench and RULER target long-context quality; they
complement short task suites and perplexity rather than replacing them.
Record harness version, tokenizer, chat template, context limit, sample set,
and decoding settings with each comparison (Chapter 24).

## Tools That Produce Quantized Models

These tools take a floating-point model and calibration data and emit a quantized checkpoint or graph.

**NVIDIA Model Optimizer (ModelOpt).** NVIDIA's quantization library for PyTorch and Hugging Face models, formerly TensorRT Model Optimizer. It implements FP8 and NVFP4 PTQ, INT8 SmoothQuant, INT4 AWQ, W4A8 schemes, FP8 KV-cache calibration and quantization-aware training. It exports a unified Hugging Face checkpoint that TensorRT-LLM, vLLM and SGLang load, or ONNX QDQ models for TensorRT. NVFP4 checkpoints can be produced on Hopper but run only on Blackwell.

**llm-compressor.** The vLLM project's quantization library. It applies recipes (GPTQ, AWQ, SmoothQuant, RTN, FP8 dynamic and static, INT8 W8A8, W4A16, W4AFP8, NVFP4, MXFP4, FP8 KV scales) to Hugging Face models and writes compressed-tensors checkpoints that vLLM loads directly. Recipes compose, for example SmoothQuant followed by GPTQ. Its AWQ implementation is the maintained successor of AutoAWQ.

**torchao and PT2E.** PyTorch's native quantization library, where PyTorch now centralizes its quantization development. torchao provides tensor-subclass quantization for eager and compiled models (INT8 dynamic, INT4 weight-only, FP8, and QAT flows) through its `quantize_` API. PT2E quantization, whose entry points live in `torchao.quantization.pt2e`, exports the model with `torch.export`, inserts observers according to a backend-specific quantizer (X86InductorQuantizer for x86 CPUs, ExecuTorch's XNNPACKQuantizer for Arm, ExecuTorch's QNN quantizer for Qualcomm), calibrates, and converts to a graph with quantize/dequantize nodes that Inductor or ExecuTorch lowers to integer kernels.

**Intel Neural Compressor (INC).** Intel's toolkit for Intel CPUs, GPUs and Gaudi accelerators, and the official quantization tool for Gaudi. Its 3.x API covers INT8 PTQ, SmoothQuant, FP8 static and dynamic quantization on Gaudi, and weight-only RTN, GPTQ, AWQ and Intel's AutoRound, which tunes rounding offsets by signed gradient descent. QAT remains available through the older 2.x API. OpenVINO's NNCF provides PTQ and INT4/INT8 weight compression for the OpenVINO runtime.

**Hugging Face Optimum and Quanto.** Optimum connects Transformers models to hardware-specific toolchains (ONNX Runtime, OpenVINO, TensorRT and others) for export and quantization. Optimum-Quanto is a backend-agnostic PyTorch library that quantizes weights to INT2, INT4, INT8 or FP8 and activations to INT8 or FP8. It is in maintenance mode and receives bug fixes only, so it suits experiments better than new production pipelines.

**GPTQ and AWQ libraries.** GPTQModel implements GPTQ (with act-order, static groups and several kernel backends). It began as a fork of AutoGPTQ, replaces it as the GPTQ backend of Hugging Face Transformers, and is maintained. AutoAWQ implemented AWQ and produced most published AWQ checkpoints. It is deprecated: the vLLM project adopted it, and AWQ quantization continues in llm-compressor, whose API and checkpoint format differ. Runtimes still load existing AutoAWQ checkpoints.

**HQQ.** The calibration-free half-quadratic method of Chapter 21, available as a standalone library and as a Transformers quantization backend. It quantizes even the largest models in a few minutes and suits cases without calibration data.

**bitsandbytes.** Provides LLM.int8() (Chapter 17), NF4 and FP4 weight storage with double quantization (Chapter 20), and 8-bit optimizers. Its main role is memory-constrained fine-tuning with QLoRA; dedicated serving runtimes reach higher inference throughput.

**AIMET and vendor converters.** Qualcomm's AIMET implements PTQ techniques (cross-layer equalization, bias correction, AdaRound) and QAT for models headed to the Hexagon NPU (Chapter 25). coremltools, the LiteRT converter and AMD Quark play the corresponding role for their platforms.

## Chapter 23 Workloads and Research Tools

Chapter 23 covers model structures for which a general-purpose weight
quantizer may be an incomplete fit. PTQ4ViT and RepQ-ViT are research methods
with published implementations for vision-transformer quantization; they
address activation distributions and attention/normalization behavior rather
than replacing the deployment runtime. Q-Diffusion provides timestep-aware
calibration for diffusion denoisers. SVDQuant moves activation outliers into
low-rank weight components for low-bit diffusion inference. Treat these
projects as method implementations: verify repository maintenance, model
coverage, license, and runtime integration before selecting them for
production.

MoE quantization needs routing-aware calibration and a runtime with compatible
expert kernels. GPTQModel and ModelOpt can quantize supported transformer
models, but check whether a release covers the specific expert architecture,
router behavior, and serving kernel. EAQuant and GEMQ are research methods
discussed in Chapter 23; their papers describe algorithms, not a general
runtime-support guarantee. Keep natural-route evaluation and per-expert
coverage checks even when using a specialized quantizer.

For quantized draft models in speculative decoding, use the serving
implementation's documented verifier and measure acceptance by position,
draft latency, and target verification time. Quantization tools do not
themselves guarantee that a speculative-decoding implementation preserves
the target distribution.

## Runtimes That Execute Quantized Models

**TensorRT and TensorRT-LLM.** TensorRT compiles an ONNX or framework graph into an engine for one NVIDIA GPU architecture, fusing operators and selecting kernels; since TensorRT 11 every network is strongly typed, so the Q/DQ nodes and casts in the graph fix each tensor's precision. TensorRT-LLM adds LLM-specific kernels, in-flight batching, paged KV caches with FP8 or NVFP4 storage, and multi-GPU parallelism, and loads ModelOpt checkpoints. Failures to watch: Fusion Loss at Q/DQ boundaries TensorRT cannot fold and, in weakly typed TensorRT 10 builds, Silent Fallback of layers to higher precision (Chapter 16); the exported layer information and Nsight Systems profiles expose both.

**vLLM.** A serving engine built around PagedAttention (Chapter 22) and continuous batching. It loads compressed-tensors, GPTQ, AWQ, FP8, bitsandbytes, GGUF and other formats, runs INT4 weights through Marlin-class and Machete kernels, and supports FP8 KV caches with checkpoint or runtime-computed scales.

**SGLang.** A serving engine with RadixAttention, which shares KV-cache prefixes across requests through a radix tree, and an optimized scheduler. Its quantization support overlaps vLLM's: FP8, INT4 weight-only from GPTQ and AWQ checkpoints through Marlin kernels, ModelOpt FP8 checkpoints (Hopper and Blackwell) and NVFP4 checkpoints (Blackwell), and FP8 KV caches.

**llama.cpp.** A C/C++ runtime for GGUF models on CPUs (x86 and Arm), Apple silicon through Metal, and GPUs through CUDA, ROCm and Vulkan. It is the reference implementation of K-quants and I-quants, and the engine underneath many desktop front ends. At batch size 1 on a CPU, decode is weight-bandwidth-bound and prefill is compute-bound, so prompt processing speed depends on the CPU's matrix instructions.

**ExLlamaV2 and ExLlamaV3.** Runtimes for consumer NVIDIA GPUs. ExLlamaV2 runs GPTQ checkpoints and its own EXL2 format, which uses a GPTQ-based quantizer with a measurement pass that assigns bit widths per layer to meet an average bit-rate target, such as 4.0 or 2.5 bits per weight. The ExLlamaV2 repository is archived, and development continues in ExLlamaV3, whose EXL3 format adapts QTIP, a trellis-coded quantizer with a procedural codebook.

**MLC-LLM.** A compiler-based runtime built on Apache TVM that compiles a model and its quantization scheme (for example `q4f16_1`, INT4 group-wise weights with FP16 activations) into kernels for CUDA, ROCm, Vulkan, Metal, OpenCL and WebGPU. WebLLM, its browser variant, runs quantized LLMs inside a web page. A compiled model library must match the version of the runtime that loads it.

**ONNX Runtime.** A cross-platform runtime that executes ONNX graphs, including QDQ-quantized ones, through execution providers for CPUs, CUDA, TensorRT, DirectML, OpenVINO and QNN. Its quantizer produces static and dynamic INT8 models and INT4 weight-only models. Coverage of quantized operators differs by execution provider, so profile each target for Silent Fallback.

**ExecuTorch and LiteRT.** The on-device runtimes for PyTorch and TensorFlow models respectively. ExecuTorch lowers PT2E-quantized graphs to backends such as XNNPACK, Core ML, MPS, Vulkan and Qualcomm QNN. LiteRT, the renamed TensorFlow Lite, runs quantized flat-buffer models on CPUs and on GPUs and NPUs through delegates and, in its newer CompiledModel API, through hardware accelerators such as the Qualcomm QNN accelerator.

**Core ML and MLX.** Core ML runs on the Apple Neural Engine, GPU and CPU and supports linear and block-wise INT8 and INT4 weights, palettized (clustered) weights and INT8 activations. MLX is Apple's array framework for Apple silicon and serves LLMs with group-wise INT4 and INT8 weights.

**Transformer Engine.** NVIDIA's library of FP8- and FP4-capable transformer layers for training and inference, which manages the amax histories and scaling recipes of Chapter 19. It serves training more than deployment; serving runtimes load the resulting checkpoints.

## Further Reading

- Yuan, Z., Xue, C., Chen, Y., Wu, Q., and Sun, G. (2022). *PTQ4ViT:
  Post-Training Quantization for Vision Transformers with Twin Uniform
  Quantization*. arXiv:2111.12293.
- Li, Z., Xiao, J., Yang, L., and Gu, Q. (2023). *RepQ-ViT: Scale
  Reparameterization for Post-Training Quantization of Vision Transformers*.
  arXiv:2212.08254.
- Li, X., Liu, Y., Lian, L., Yang, H., Dong, Z., Kang, D., Zhang, S., and
  Keutzer, K. (2023). *Q-Diffusion: Quantizing Diffusion Models*. ICCV 2023.
- Li, M., Lin, Y., Zhang, Z., Cai, T., Li, X., Guo, J., Xie, E., Meng, C.,
  Zhu, J.-Y., and Han, S. (2024). *SVDQuant: Absorbing Outliers by Low-Rank
  Components for 4-Bit Diffusion Models*. arXiv:2411.05007.
- Fu, Z., Ding, N., Han, K., Yu, X., Li, X., Chen, X., Tang, Y., and Wang, Y.
  (2025). *EAQuant: Enhancing Post-Training Quantization for MoE Models via
  Expert-Aware Optimization*. arXiv:2506.13329.
- Deng, J., Wang, S., Wang, D., Liu, Z., Chen, T., Yang, H., and Hu, J.
  (2026). *GEMQ: Global Expert-Level Mixed-Precision Quantization for MoE
  LLMs*. arXiv:2605.23078.
- NVIDIA. (2026). [*TensorRT-LLM 1.3.0rc25 Quantization Documentation*](https://nvidia.github.io/TensorRT-LLM/1.3.0rc25/features/quantization.html).
  Documentation. Consult the release-specific model and hardware matrices.
- vLLM Project. (2026). [*GPT-OSS Recipe*](https://docs.vllm.ai/projects/recipes/en/stable/OpenAI/GPT-OSS.html).
  Documentation.
- ggml-org. (2025). [*llama.cpp Supports GPT-OSS in Native MXFP4 Format*](https://github.com/ggml-org/llama.cpp/discussions/15095).
  GitHub Discussion.
- PyTorch. (2026). [*PT2E Quantization*](https://docs.pytorch.org/ao/stable/pt2e_quantization/index.html). torchao documentation.
- OpenXLA. (2025). *StableHLO Quantization*. Documentation.
- IREE. (2026). *Quantization*. Documentation.
- Apache TVM. (2026). *TVM Documentation*. Documentation.
- Triton. (2026). *Triton Language Documentation*. Documentation.
- EleutherAI. (2026). *Language Model Evaluation Harness Documentation*.
  Documentation.
- Hugging Face. (2026). *LightEval Documentation*. Documentation.
- Bai, Y., Lv, X., Zhang, J., et al. (2024). *LongBench: A Bilingual,
  Multitask Benchmark for Long Context Understanding*. ACL 2024.
- Hsieh, C.-P., Sun, S., Kriman, S., et al. (2024). *RULER: What's the Real
  Context Size of Your Long-Context Language Models?* arXiv:2404.06654.

## Deployment Workflow

The steps below connect a workload to a measured deployment, with the chapter that covers each step.

1. **Classify the bottleneck.** Measure whether the target workload is limited by weight bandwidth, KV bandwidth, compute or capacity (Chapter 1).
2. **Check the hardware envelope.** List the data types, granularities and fused operators the target runtime accelerates (Chapter 11), using the device matrix above.
3. **Pick the scheme.** Choose the weight, activation and KV formats that relieve the bottleneck within the envelope (Chapter 24).
4. **Produce the model.** Run PTQ or an LLM-specific algorithm with representative calibration data (Chapters 12–13, 18, 21), and move to QAT if PTQ falls short (Chapter 14).
5. **Diagnose deviations.** Follow the diagnostic order of Chapter 16, using per-layer error diffing and the canonical failure names.
6. **Profile the deployed artifact.** On the target device, measure accuracy, latency, throughput and memory, and check for Silent Fallback, Fusion Loss and Dequantization Overhead (Chapters 16 and 20).

Algorithm, format and runtime are separate decisions. The device restricts the runtime, the runtime restricts the formats it can load, and accuracy measurements choose among the algorithms that produce those formats. For the full toolchains of the two largest vendor ecosystems, continue to Chapter 25 (Qualcomm) and Chapter 26 (NVIDIA).
