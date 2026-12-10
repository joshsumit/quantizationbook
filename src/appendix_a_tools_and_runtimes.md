# Appendix A: Quantization Tools and Runtimes

The chapters of this book describe mechanisms: grids, scales, kernels and algorithms. Deploying a quantized model also requires choosing software, and the software landscape changes faster than the mechanisms. This appendix maps the mechanisms onto the tools that implement them. It separates the three choices every quantized deployment makes (algorithm, format and runtime), gives a device-to-runtime matrix and a workload matrix, profiles the main tools that produce and execute quantized models, and closes with a short deployment workflow that points back into the chapters.

> **Note:** The project statuses and capabilities in this appendix were checked against project documentation in December 2026. Quantization support changes from release to release. Confirm a specific combination of model, format, data type and hardware against the current compatibility matrix of the runtime before committing to it.

## Algorithm, Format, and Runtime

A quantized model is described by three independent labels.

| Label | Examples | What it determines |
|---|---|---|
| Algorithm | RTN, GPTQ, AWQ, SmoothQuant, HQQ, FP8 amax calibration | How the codes and scales were chosen (Chapters 12–15, 18, 21) |
| Format | GPTQ-style and AWQ-style safetensors, compressed-tensors, GGUF, ONNX QDQ, EXL2, TensorRT engine | How codes, scales, zero-points and metadata are laid out on disk |
| Runtime | vLLM, SGLang, TensorRT-LLM, llama.cpp, ExLlamaV3, ONNX Runtime, ExecuTorch | Which kernels load, dequantize and multiply the data |

The labels combine freely within the limits of what each runtime can load. GPTQ codes can be stored in a GPTQ-style safetensors checkpoint and served by vLLM, or converted to GGUF and run by llama.cpp. AWQ and GPTQ can both target the same format and the same kernels, because both produce ordinary group-wise INT4 (Chapter 21). A statement such as "the model uses GPTQ" therefore names only the algorithm. A deployable specification also names the bit width, group size, symmetric or asymmetric convention, act-order and group-index usage, packing order, and the runtime kernel. Round-to-nearest (RTN), the data-free baseline defined in Chapter 13 and extended to group scales in Chapter 20, appears in many tools as the default algorithm when no calibration data is supplied.

### Checkpoint Formats

The common formats differ mainly in how they pack INT4 codes and where they store scales (Chapter 20).

- **GPTQ-style safetensors** store `qweight` (eight INT4 codes per INT32, packed along the input dimension), `qzeros` (packed INT4 zero-points), FP16 `scales`, and, with act-order, a per-column group index `g_idx`.
- **AWQ-style safetensors** store the same quantities with packing along the output dimension and a different nibble order. Runtimes repack them for their kernels at load time.
- **compressed-tensors** is the format written by llm-compressor and loaded by vLLM. It describes each layer's scheme (for example W4A16 group-128, W8A8 INT8, FP8, NVFP4) in a configuration block, so one checkpoint can mix schemes across layers.
- **FP8 checkpoints** store E4M3 weights with per-tensor, per-channel or block scales, and optionally the KV-cache `k_scale` and `v_scale` of Chapter 22.
- **GGUF** is llama.cpp's single-file format holding tensors, quantization types and model metadata.
- **ONNX QDQ** expresses quantization as QuantizeLinear/DequantizeLinear pairs in the graph (Chapter 8), which the execution provider fuses.
- **EXL2** is ExLlamaV2's format, which mixes bit widths within and across layers to hit a target average bit rate. Its successor **EXL3**, written by ExLlamaV3, is a variant of the QTIP trellis-coded quantizer.

### GGUF Quantization Types and K-Quants

GGUF names its quantization types by bit width and scheme. The legacy types quantize blocks of 32 weights with one FP16 scale: Q4_0 stores 18 bytes per 32 weights (4.5 bits per weight) and Q8_0 stores 34 bytes (8.5 bits per weight). K-quants are llama.cpp's two-level block formats. They group 256 weights into a super-block, split it into sub-blocks of 16 or 32 weights, store a 4-, 6- or 8-bit scale (and, for some types, a minimum) per sub-block, and store an FP16 scale for the super-block (plus an FP16 minimum for the types with minimums) that dequantizes the sub-block values. This is the double quantization of Chapter 20 applied to small groups.

| Type | Super-block layout | Bytes per 256 weights | Bits per weight |
|---|---|---|---|
| Q2_K | 16 sub-blocks of 16, 4-bit scales and minimums | 84 | 2.625 |
| Q3_K | 16 sub-blocks of 16, 6-bit scales | 110 | 3.4375 |
| Q4_K | 8 sub-blocks of 32, 6-bit scales and minimums | 144 | 4.5 |
| Q5_K | 8 sub-blocks of 32, 6-bit scales and minimums | 176 | 5.5 |
| Q6_K | 16 sub-blocks of 16, 8-bit scales | 210 | 6.5625 |

Mixture names such as Q4_K_M and Q4_K_S are recipes over these types: Q4_K_M stores most tensors as Q4_K and gives selected sensitive tensors, such as parts of the attention value and MLP down projections, Q5_K or Q6_K. This is the mixed-precision assignment of Chapter 15 applied by rule. llama.cpp can also weight the rounding of each type by an importance matrix collected from calibration text, which plays the role of AWQ's activation statistics, and its I-quant types (IQ2, IQ3, IQ4) use lattice codebooks related to QuIP# for 2- and 3-bit weights.

## Device-to-Runtime Matrix

The target device narrows the runtime choice more than any other factor. The matrix gives the default path for each device class.

| Target device | Float path | Quantized path | Quantization tool |
|---|---|---|---|
| x86 CPU (server or desktop) | `torch.compile` with Inductor; ONNX Runtime; OpenVINO | PT2E with X86InductorQuantizer (INT8 static or dynamic, VNNI/AMX kernels); OpenVINO; ONNX Runtime; llama.cpp for LLMs | torchao PT2E, NNCF, Intel Neural Compressor, ONNX Runtime quantizer |
| ARM CPU (mobile, embedded, server) | ExecuTorch with XNNPACK; LiteRT with XNNPACK | Same runtimes with INT8 and INT4 weight kernels; llama.cpp | torchao PT2E with ExecuTorch's XNNPACKQuantizer, LiteRT converter |
| NVIDIA GPU, CNN and encoder models | FP16/BF16 with `torch.compile` | TensorRT INT8 or FP8 engines from ONNX QDQ or ModelOpt | Model Optimizer (ModelOpt), ONNX QDQ export |
| NVIDIA GPU, LLM serving | FP16/BF16 in vLLM, SGLang or TensorRT-LLM | FP8 W8A8 (Ada, Hopper, Blackwell), NVFP4 (Blackwell), INT4 W4A16 (Marlin-class kernels), FP8 KV cache | ModelOpt, llm-compressor, GPTQModel; existing AutoAWQ checkpoints |
| AMD Instinct GPU | FP16/BF16 in vLLM or SGLang on ROCm | FP8 (E4M3FNUZ on MI300-class; OCP E4M3FN/E5M2 plus MXFP8, MXFP6 and MXFP4 on MI350-class; Chapter 19), INT4 weight-only | AMD Quark, llm-compressor |
| Qualcomm Snapdragon NPU (Hexagon HTP) | QNN FP16 on recent HTP generations | QNN/QAIRT via the ExecuTorch QNN backend or LiteRT's Qualcomm AI Engine Direct (QNN) accelerator; INT8/INT16 activations, INT4/INT8 weights | AIMET, Qualcomm AI Hub (Chapter 24) |
| Other Android NPUs and GPUs | LiteRT GPU delegate | LiteRT with vendor NPU accelerators; NNAPI is deprecated as of Android 15 | LiteRT converter |
| Apple Neural Engine and GPU | Core ML; MLX for LLMs | Core ML (INT8/INT4 linear and block-wise weights, palettization); ExecuTorch Core ML and MPS backends; MLX and llama.cpp (Metal) for LLMs | coremltools, MLX |
| Intel GPU and NPU | OpenVINO | OpenVINO INT8 and INT4 weight compression | NNCF |
| Browser | ONNX Runtime Web; WebLLM (MLC) | WebGPU kernels with INT4 group-wise weights | MLC-LLM, ONNX Runtime quantizer |

Two entries replace older advice. Android deprecated NNAPI in Android 15, so on-device Android deployments go through LiteRT (formerly TensorFlow Lite) or ExecuTorch with a vendor backend. For Qualcomm NPUs, LiteRT offers a Qualcomm AI Engine Direct (QNN) accelerator, compiled ahead of time or on the device, alongside the older QNN delegate. On x86 CPUs, the PyTorch 2 export path (PT2E) with X86InductorQuantizer replaces the eager-mode and FX flows of `torch.ao.quantization`, which PyTorch is deprecating. The PT2E entry points (`prepare_pt2e`, `convert_pt2e`) and X86InductorQuantizer now live in torchao, and backend-specific quantizers such as XNNPACKQuantizer ship with ExecuTorch. Chapters 24 and 25 cover the Qualcomm and NVIDIA stacks in depth.

## Workload Matrix

The workload decides which bottleneck the quantization must relieve (Chapter 1), and with it the family of techniques.

| Workload | Bottleneck | Typical scheme | Candidate runtimes |
|---|---|---|---|
| CNN inference on a mobile NPU | Compute and power | INT8 PTQ or QAT, per-channel weights (Chapters 13–14) | LiteRT, ExecuTorch, QNN |
| CNN inference on a server GPU | Compute | INT8 or FP8 PTQ | TensorRT, ONNX Runtime |
| LLM decode, single user | Weight bandwidth | W4A16 group-128 (AWQ or GPTQ) | vLLM, SGLang, TensorRT-LLM, ExLlamaV3, llama.cpp, MLC-LLM |
| LLM serving at high concurrency | Compute (prefill) and KV bandwidth (decode) | FP8 W8A8 or NVFP4 with FP8 KV cache | TensorRT-LLM, vLLM, SGLang |
| LLM on a laptop or desktop CPU | Weight bandwidth and capacity | GGUF K-quants | llama.cpp and front ends built on it |
| Fine-tuning a large model on one GPU | Memory capacity | NF4 base weights with BF16 adapters (QLoRA) | bitsandbytes with PEFT |
| FP8 training | Compute and memory | FP8 with per-tensor or block scaling (Chapter 19) | Transformer Engine |

## Tools That Produce Quantized Models

These tools take a floating-point model and calibration data and emit a quantized checkpoint or graph.

**NVIDIA Model Optimizer (ModelOpt).** NVIDIA's quantization library for PyTorch and Hugging Face models, formerly TensorRT Model Optimizer. It implements FP8 and NVFP4 PTQ, INT8 SmoothQuant, INT4 AWQ, W4A8 schemes, FP8 KV-cache calibration and quantization-aware training. It exports a unified Hugging Face checkpoint that TensorRT-LLM, vLLM and SGLang load, or ONNX QDQ models for TensorRT. NVFP4 checkpoints can be produced on Hopper but run only on Blackwell.

**llm-compressor.** The vLLM project's quantization library. It applies recipes (GPTQ, AWQ, SmoothQuant, RTN, FP8 dynamic and static, INT8 W8A8, W4A16, W4AFP8, NVFP4, MXFP4, FP8 KV scales) to Hugging Face models and writes compressed-tensors checkpoints that vLLM loads directly. Recipes compose, for example SmoothQuant followed by GPTQ. Its AWQ implementation is the maintained successor of AutoAWQ.

**torchao and PT2E.** PyTorch's native quantization library, where PyTorch now centralizes its quantization development. torchao provides tensor-subclass quantization for eager and compiled models (INT8 dynamic, INT4 weight-only, FP8, and QAT flows) through its `quantize_` API. PT2E quantization, whose entry points live in `torchao.quantization.pt2e`, exports the model with `torch.export`, inserts observers according to a backend-specific quantizer (X86InductorQuantizer for x86 CPUs, ExecuTorch's XNNPACKQuantizer for ARM, ExecuTorch's QNN quantizer for Qualcomm), calibrates, and converts to a graph with quantize/dequantize nodes that Inductor or ExecuTorch lowers to integer kernels.

**Intel Neural Compressor (INC).** Intel's toolkit for Intel CPUs, GPUs and Gaudi accelerators, and the official quantization tool for Gaudi. Its 3.x API covers INT8 PTQ, SmoothQuant, FP8 static and dynamic quantization on Gaudi, and weight-only RTN, GPTQ, AWQ and Intel's AutoRound, which tunes rounding offsets by signed gradient descent. QAT remains available through the older 2.x API. OpenVINO's NNCF provides PTQ and INT4/INT8 weight compression for the OpenVINO runtime.

**Hugging Face Optimum and Quanto.** Optimum connects Transformers models to hardware-specific toolchains (ONNX Runtime, OpenVINO, TensorRT and others) for export and quantization. Optimum-Quanto is a backend-agnostic PyTorch library that quantizes weights to INT2, INT4, INT8 or FP8 and activations to INT8 or FP8. It is in maintenance mode and receives bug fixes only, so it suits experiments better than new production pipelines.

**GPTQ and AWQ libraries.** GPTQModel implements GPTQ (with act-order, static groups and several kernel backends). It began as a fork of AutoGPTQ, replaces it as the GPTQ backend of Hugging Face Transformers, and is maintained. AutoAWQ implemented AWQ and produced most published AWQ checkpoints. It is deprecated: the vLLM project adopted it, and AWQ quantization continues in llm-compressor, whose API and checkpoint format differ. Runtimes still load existing AutoAWQ checkpoints.

**HQQ.** The calibration-free half-quadratic method of Chapter 21, available as a standalone library and as a Transformers quantization backend. It quantizes even the largest models in a few minutes and suits cases without calibration data.

**bitsandbytes.** Provides LLM.int8() (Chapter 17), NF4 and FP4 weight storage with double quantization (Chapter 20), and 8-bit optimizers. Its main role is memory-constrained fine-tuning with QLoRA; dedicated serving runtimes reach higher inference throughput.

**AIMET and vendor converters.** Qualcomm's AIMET implements PTQ techniques (cross-layer equalization, bias correction, AdaRound) and QAT for models headed to the Hexagon NPU (Chapter 24). coremltools, the LiteRT converter and AMD Quark play the corresponding role for their platforms.

## Runtimes That Execute Quantized Models

**TensorRT and TensorRT-LLM.** TensorRT compiles an ONNX or framework graph into an engine for one NVIDIA GPU architecture, fusing operators and selecting kernels; since TensorRT 11 every network is strongly typed, so the Q/DQ nodes and casts in the graph fix each tensor's precision. TensorRT-LLM adds LLM-specific kernels, in-flight batching, paged KV caches with FP8 or NVFP4 storage, and multi-GPU parallelism, and loads ModelOpt checkpoints. Failures to watch: Fusion Loss at Q/DQ boundaries TensorRT cannot fold and, in weakly typed TensorRT 10 builds, Silent Fallback of layers to higher precision (Chapter 16); the exported layer information and Nsight Systems profiles expose both.

**vLLM.** A serving engine built around PagedAttention (Chapter 22) and continuous batching. It loads compressed-tensors, GPTQ, AWQ, FP8, bitsandbytes, GGUF and other formats, runs INT4 weights through Marlin-class and Machete kernels, and supports FP8 KV caches with checkpoint or runtime-computed scales.

**SGLang.** A serving engine with RadixAttention, which shares KV-cache prefixes across requests through a radix tree, and an optimized scheduler. Its quantization support overlaps vLLM's: FP8, INT4 weight-only from GPTQ and AWQ checkpoints through Marlin kernels, ModelOpt FP8 checkpoints (Hopper and Blackwell) and NVFP4 checkpoints (Blackwell), and FP8 KV caches.

**llama.cpp.** A C/C++ runtime for GGUF models on CPUs (x86 and ARM), Apple silicon through Metal, and GPUs through CUDA, ROCm and Vulkan. It is the reference implementation of K-quants and I-quants, and the engine underneath many desktop front ends. At batch size 1 on a CPU, decode is weight-bandwidth-bound and prefill is compute-bound, so prompt processing speed depends on the CPU's matrix instructions.

**ExLlamaV2 and ExLlamaV3.** Runtimes for consumer NVIDIA GPUs. ExLlamaV2 runs GPTQ checkpoints and its own EXL2 format, which uses a GPTQ-based quantizer with a measurement pass that assigns bit widths per layer to meet an average bit-rate target, such as 4.0 or 2.5 bits per weight. The ExLlamaV2 repository is archived, and development continues in ExLlamaV3, whose EXL3 format adapts QTIP, a trellis-coded quantizer with a procedural codebook.

**MLC-LLM.** A compiler-based runtime built on Apache TVM that compiles a model and its quantization scheme (for example `q4f16_1`, INT4 group-wise weights with FP16 activations) into kernels for CUDA, ROCm, Vulkan, Metal, OpenCL and WebGPU. WebLLM, its browser variant, runs quantized LLMs inside a web page. A compiled model library must match the version of the runtime that loads it.

**ONNX Runtime.** A cross-platform runtime that executes ONNX graphs, including QDQ-quantized ones, through execution providers for CPUs, CUDA, TensorRT, DirectML, OpenVINO and QNN. Its quantizer produces static and dynamic INT8 models and INT4 weight-only models. Coverage of quantized operators differs by execution provider, so profile each target for Silent Fallback.

**ExecuTorch and LiteRT.** The on-device runtimes for PyTorch and TensorFlow models respectively. ExecuTorch lowers PT2E-quantized graphs to backends such as XNNPACK, Core ML, MPS, Vulkan and Qualcomm QNN. LiteRT, the renamed TensorFlow Lite, runs quantized flat-buffer models on CPUs and on GPUs and NPUs through delegates and, in its newer CompiledModel API, through hardware accelerators such as the Qualcomm QNN accelerator.

**Core ML and MLX.** Core ML runs on the Apple Neural Engine, GPU and CPU and supports linear and block-wise INT8 and INT4 weights, palettized (clustered) weights and INT8 activations. MLX is Apple's array framework for Apple silicon and serves LLMs with group-wise INT4 and INT8 weights.

**Transformer Engine.** NVIDIA's library of FP8- and FP4-capable transformer layers for training and inference, which manages the amax histories and scaling recipes of Chapter 19. It serves training more than deployment; serving runtimes load the resulting checkpoints.

## Deployment Workflow

The steps below connect a workload to a measured deployment, with the chapter that covers each step.

1. **Classify the bottleneck.** Measure whether the target workload is limited by weight bandwidth, KV bandwidth, compute or capacity (Chapter 1).
2. **Check the hardware envelope.** List the data types, granularities and fused operators the target runtime accelerates (Chapter 11), using the device matrix above.
3. **Pick the scheme.** Choose the weight, activation and KV formats that relieve the bottleneck within the envelope (Chapter 23).
4. **Produce the model.** Run PTQ or an LLM-specific algorithm with representative calibration data (Chapters 12–13, 18, 21), and move to QAT if PTQ falls short (Chapter 14).
5. **Diagnose deviations.** Follow the diagnostic order of Chapter 16, using per-layer error diffing and the canonical failure names.
6. **Profile the deployed artifact.** On the target device, measure accuracy, latency, throughput and memory, and check for Silent Fallback, Fusion Loss and Dequantization Overhead (Chapters 16 and 20).

Algorithm, format and runtime are separate decisions. The device restricts the runtime, the runtime restricts the formats it can load, and accuracy measurements choose among the algorithms that produce those formats. For the full toolchains of the two largest vendor ecosystems, continue to Chapter 24 (Qualcomm) and Chapter 25 (NVIDIA).
