# Chapter 26: NVIDIA Quantization and Deployment

Chapter 25 followed the strategies of Chapter 24 onto a static integer target: a Hexagon NPU, where every scale is frozen at compile time, activations run as 8- or 16-bit integers, and the toolchain owns the whole graph from calibration to the device binary. The data-centre GPU is the opposite case. Its tensor cores execute INT8, FP8 and, on the newest generation, 4-bit floating point with block scales in hardware; scales can be static or computed at runtime; and the same model is served by several runtimes, each with its own checkpoint format. The Part IV running example showed the consequence in Chapter 24: on an H100-class GPU the starting scheme for the Llama-style model is FP8 weights, activations and KV cache, while the phone took INT4 weights with INT16 activations.

This chapter follows those GPU choices through NVIDIA's software. It maps the stack, explains how the tensor-core generations constrain the formats, and then walks the two production paths: Model Optimizer and TensorRT for convolutional, vision and encoder models, and Model Optimizer and TensorRT-LLM for large language models, both ending in a serving layer. It closes with validation, profiling, troubleshooting and the operational concerns of running engines in a fleet. The stack changed in two fundamental ways during 2025 and 2026: TensorRT 11 removed implicit quantization and every precision flag, and TensorRT-LLM removed its engine-building backend. The chapter describes the current tools as of December 2026 and marks the older interfaces where readers still meet them. After reading it you can take a model from a PyTorch checkpoint to a profiled, validated quantized deployment on an NVIDIA GPU and name the failure pattern when the result disappoints.

## The NVIDIA Stack

Five pieces of software carry a quantized model from training to production. **NVIDIA Model Optimizer** (ModelOpt, formerly TensorRT Model Optimizer, installed as `nvidia-modelopt`) is the producer: it inserts quantizers into a PyTorch or ONNX model, calibrates them, applies SmoothQuant, AWQ and related algorithms, runs quantization-aware training, and exports either an ONNX graph with QuantizeLinear/DequantizeLinear (Q/DQ) nodes or a Hugging Face checkpoint with quantized weights and scales. **TensorRT** is the compiler and runtime for general networks: it parses an ONNX graph, fuses operators and Q/DQ pairs into kernels, times candidate kernels on the target GPU, and serializes the result as an **engine** (also called a plan, stored as a `.plan` or `.engine` file). **TensorRT-LLM** is the runtime for large language models. Since its 1.2 and 1.3 releases it is a PyTorch-based library with hand-written attention, GEMM and mixture-of-experts kernels, a paged KV-cache manager and in-flight batching; it loads ModelOpt checkpoints directly and builds no TensorRT engine. **Triton Inference Server** hosts models behind HTTP and gRPC endpoints, with dynamic batching, model versioning and metrics, through a TensorRT backend for engines and a TensorRT-LLM backend for LLMs. **Torch-TensorRT** compiles PyTorch programs through TensorRT without a separate ONNX step.

Underneath sit the kernel libraries: cuBLASLt for GEMMs with FP8 and block-scaled operands, cuDNN for convolutions, and CUTLASS, the template library from which TensorRT and TensorRT-LLM generate many of their fused kernels. `trtexec` builds and benchmarks engines, Polygraphy compares outputs across runtimes and bisects failures, and Nsight Systems and Nsight Compute profile timelines and kernels. Figure 26.1 shows the two paths this chapter follows.

```text
                    PyTorch or Hugging Face model (FP32/BF16)
                                    |
           +------------------------+-------------------------+
           | CNN, vision, encoder                              | LLM
           v                                                   v
  ModelOpt PTQ or QAT                                ModelOpt PTQ
  (torch: mtq.quantize, or ONNX PTQ)                 (FP8, NVFP4, INT4 AWQ, W4A8, KV)
           | ONNX: Q/DQ nodes + FP16 casts                     | unified HF checkpoint:
           v                                                   v safetensors + hf_quant_config.json
  TensorRT builder (strongly typed)                  TensorRT-LLM LLM API (PyTorch backend)
           | engine (.plan) for one GPU arch                   | FP8/NVFP4 GEMMs, paged KV cache,
           v                                                   v in-flight batching
  Triton, tensorrt_plan model                        trtllm-serve, or Triton llmapi model
           |                                                   |
           +------> cuBLASLt / cuDNN / CUTLASS kernels on tensor cores <------+
```

*Figure 26.1 — The two NVIDIA deployment paths. The quantization decisions are made in ModelOpt on both paths; TensorRT and TensorRT-LLM execute them.*

The figure carries the chapter's central design fact: on current NVIDIA software, every quantization decision is made before compilation and travels with the model. The ONNX graph records which tensors are INT8 or FP8, with their scales, and which run in FP16; the LLM checkpoint records the format of each layer and the KV cache. TensorRT and TensorRT-LLM honour those decisions and choose only kernels, layouts and fusion. Chapter 8 called this the numerical contract of a quantized graph, and the stack now enforces it end to end.

### Versions, Containers and Drivers

The components form a dependency chain: the host driver supports a maximum CUDA version, the CUDA toolkit fixes the cuBLAS and cuDNN builds, TensorRT is built against one CUDA major version, and TensorRT-LLM and Triton pin a TensorRT and PyTorch release. A mismatch produces load failures or, worse, different kernels and slightly different numerics. NVIDIA's NGC containers ship a tested combination per monthly release, tagged `YY.MM` (for example `nvcr.io/nvidia/tensorrt:26.10-py3`, `nvcr.io/nvidia/tritonserver:26.10-py3` and `nvcr.io/nvidia/tritonserver:26.10-trtllm-python-py3`). The host driver must support the CUDA version inside the container; `nvidia-smi` prints that maximum in its header. TensorRT 11.5, current in December 2026, supports GPUs of compute capability 7.5 (Turing) and newer and ships builds for CUDA 12.9 and CUDA 13.x, so Volta GPUs need TensorRT 10.x or older.

Run these three checks once on a new host before pulling any toolchain; each confirms one link of the chain (driver, container runtime, registry access).

```bash
nvidia-smi                                   # driver loaded; header shows max CUDA version
docker run --rm --gpus all nvcr.io/nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
docker login nvcr.io                         # user: $oauthtoken, password: NGC API key
```

Pin the container tag in every build and deployment configuration, and build engines inside the same image that serves them. A `latest` tag means an unpinned TensorRT version, and an engine built by one TensorRT version generally refuses to load in another (the exceptions are the version-compatible engines of "Production Concerns" later in this chapter).

## The Hardware Execution Model

Chapter 11 described NVIDIA's integer datapaths: `dp4a`, which forms four-way INT8 dot products per thread, and the tensor cores, which multiply whole matrix fragments per warp and accumulate into INT32 or FP32. What a quantized model can gain on a given GPU follows from which operand types its tensor cores accept. Table 26.1 lists the generations that current software supports.

| Generation | Compute capability | Example GPUs | Low-precision tensor-core inputs | Quantization consequence |
|---|---|---|---|---|
| Turing | 7.5 | T4, RTX 20 series | FP16, INT8, INT4 | Oldest generation in TensorRT 11; INT8 W8A8 for CNNs, no BF16 |
| Ampere | 8.0, 8.6, 8.7 | A100, A30, A10, RTX 30 series, Jetson Orin | FP16, BF16, TF32, INT8, INT4; 2:4 sparsity | INT8 W8A8 and W4A16; FP8 only as storage |
| Ada Lovelace | 8.9 | L4, L40S, RTX 40 series | adds FP8 (E4M3, E5M2) | FP8 W8A8 with per-tensor scales |
| Hopper | 9.0 | H100, H200 | FP16, BF16, FP8, INT8 (no INT4 type) | FP8 W8A8 the serving default; W4A16 via mixed-input kernels |
| Blackwell | 10.0, 10.3, 11.0, 12.0, 12.1 | B200, B300, GB200, Jetson Thor, RTX 50 and RTX PRO series, DGX Spark | adds FP6 and FP4; MXFP8, MXFP6, MXFP4 and NVFP4 block scales applied in hardware | NVFP4 weights and activations; NVFP4 KV cache on data-centre parts |

*Table 26.1 — NVIDIA GPU generations and the low-precision types their tensor cores execute. Compute capability 10.x denotes data-centre Blackwell, 11.0 Jetson Thor and 12.x the workstation and desktop parts.*

The table explains most of the recipe choices that follow. INT8 tensor cores span every supported generation, so INT8 W8A8 runs everywhere; FP8 begins at Ada, and native block scaling at Blackwell. Chapter 19 described the formats themselves, including NVFP4's 16-element blocks with E4M3 scales and a per-tensor FP32 scale, and showed that Ada and Hopper apply block scales in software inside the kernel's main loop. The Blackwell parts differ among themselves: TensorRT-LLM's support matrix lists FP8 block scaling, NVFP4 KV caches and INT4 AWQ kernels for compute capability 10.0 and 10.3 but a narrower set for 12.0. NVIDIA's next generation, Rubin (compute capability 10.7), appears in the TensorRT 11.5 support matrix and in TensorRT-LLM's quantization matrix, where its NVFP4 KV cache is limited to specific attention configurations.

### Tensor-Core Arithmetic

An INT8 tensor-core instruction multiplies INT8 fragments and accumulates exactly in INT32, the arrangement Chapter 7 analysed; on Ampere, one `mma.sync` of shape m16n8k32 performs 4,096 multiply–accumulates (Chapter 11). The kernel then applies the accumulator scale \\(S_x S_w\\), adds the bias and writes the output in the epilogue (Chapter 10). TensorRT uses symmetric INT8 throughout: every Q/DQ zero-point must be 0, weights take one scale per output channel, and activations take one scale per tensor. The zero-point correction terms of Chapter 7 therefore never arise on this path, and the activation-sum term that asymmetric UINT8 activations would add is absent.

FP8 GEMMs follow the same structure with floating-point codes. With E4M3 inputs \\(X_8\\) and \\(W_8\\) and per-tensor scales \\(s_x\\) and \\(s_w\\), the kernel computes

\\[
Y = s_x s_w \left( X_8 W_8^\top \right),
\\]

with the product accumulated in the tensor core and the scale product folded into the epilogue. Chapter 19 noted the precision caveat: Hopper's FP8 tensor-core accumulator keeps only about 14 bits of precision, so kernels for long reductions promote partial sums to FP32 every 128 elements, which is also where block scales are applied. Per-row scales factor out of the product as an outer product in the epilogue, as for INT8.

The peak rates set the ceiling on arithmetic gains. Counting one multiply–accumulate as two operations, an A100 delivers 312 TFLOP/s dense FP16 and 624 TOPS dense INT8, and an H100 SXM about 990 TFLOP/s dense FP16 or BF16 and 1,979 TFLOP/s dense FP8 or TOPS INT8. Each step down in operand width doubles the rate on hardware that supports it, and the 2:4 structured sparsity of Ampere and later doubles it again for weights pruned to two non-zeros in every four. These figures apply only to compute-bound layers. Chapter 1 placed a kernel on the roofline by its arithmetic intensity, and Chapter 24 computed that on an H100-class GPU a BF16 linear layer of the running example turns compute-bound at about 295 tokens per step; below that, the gain comes from moving fewer bytes, and the INT8 or FP8 arithmetic rate is irrelevant.

Weight-only formats use **mixed-input** kernels: the GEMM loads INT4 or NVFP4 weights, converts them to FP16, BF16 or FP8 in registers, and runs the tensor-core instruction on the converted fragment (Chapter 20). These kernels exist for every generation from Ampere onward, which is how Hopper, whose tensor cores have no INT4 type, runs W4A16 and W4A8. TensorRT-LLM 1.3 added a Marlin-based W4A16 path for NVFP4 weights, so NVFP4 checkpoints also run on Hopper and Ada at weight-only speed.

Tensor-core kernels need aligned shapes: dimensions that are multiples of 16 elements for 8-bit types (8 for FP16) map onto whole fragments, and other shapes are padded or force a slower kernel. Custom heads and unusual hidden sizes are the usual suspects when a layer selects a non-tensor-core kernel.

## The Quantization Toolchain: Model Optimizer

ModelOpt implements the production methods of Parts III and IV as PyTorch module replacements. `mtq.quantize` walks the model, replaces each supported layer (linear, convolution, attention matrix multiplies) with a quantized version that carries **TensorQuantizer** modules on its inputs, weights and optionally outputs, runs a user-supplied `forward_loop` over calibration data to collect statistics, and computes the scales. The quantizers are the fake-quantization nodes of Chapter 14: the model stays in floating point and reproduces the deployed grid, so the same object serves evaluation, QAT and export. Calibration algorithms are selected per configuration: `max` (absmax, the MinMax observer of Chapter 12) is the default, SmoothQuant and AWQ variants run their own searches (Chapters 18 and 21), and entropy calibration is available on the ONNX path.

Each configuration is a dictionary with an algorithm entry and a `quant_cfg` list. Each entry in the list matches quantizers by a wildcard on their names (`*weight_quantizer`, `*lm_head*`) and sets their format, axis, block sizes or enable flag; entries apply in order, so a later entry overrides an earlier one. Older releases wrote `quant_cfg` as a dictionary keyed by the wildcard, a form that release 0.49 still accepts with a deprecation warning, so code that edits a configuration must match the installed release. The predefined configurations cover the recipes in Table 26.2.

| Configuration | Weights | Activations | Algorithm | Target generations |
|---|---|---|---|---|
| `INT8_DEFAULT_CFG` | INT8 per channel | INT8 per tensor | max | All; the CNN default |
| `INT8_SMOOTHQUANT_CFG` | INT8 per channel | INT8 per tensor, smoothed | SmoothQuant | All (LLMs on Ampere and older) |
| `FP8_DEFAULT_CFG` | FP8 E4M3 per tensor | FP8 E4M3 per tensor | max | Ada, Hopper, Blackwell |
| `INT4_AWQ_CFG` | INT4 block-wise (group 128) | FP16/BF16 (W4A16) | AWQ | Ampere and newer |
| `W4A8_AWQ_BETA_CFG` | INT4 block-wise | FP8 per tensor (W4A8) | AWQ | Ada, Hopper |
| `NVFP4_DEFAULT_CFG` | NVFP4 (16-element blocks, E4M3 scales) | NVFP4, dynamic block scales | max | Blackwell to serve; any GPU to calibrate |

*Table 26.2 — Predefined ModelOpt configurations and their formats. The KV-cache configurations `FP8_KV_CFG` and `NVFP4_KV_CFG` carry no algorithm of their own and are merged into an LLM configuration to quantize the cache.*

The table follows the hardware of Table 26.1. ModelOpt's own guidance repeats the roofline argument of Chapter 24: at batch sizes of about 4 or fewer, INT4 AWQ or W4A8 wins because decode is memory-bound; at 16 or more, FP8 comes first and W4A8 second; on Ampere and older, INT4 AWQ or INT8 SmoothQuant. NVFP4 calibration runs on any recent GPU, but the resulting checkpoint is served only on Blackwell.

Two companion features complete the toolkit. **AutoCast** (`python -m modelopt.onnx.autocast`) converts an FP32 ONNX graph to FP16 or BF16, keeping numerically sensitive nodes in FP32 by rule; TensorRT 11 needs this step for any FP16 model, because it no longer lowers precision by itself. **AutoQuantize** searches per-layer formats under an effective-bits budget, an automated form of the sensitivity-driven mixed precision of Chapter 15. ModelOpt also provides 2:4 sparsification (`modelopt.torch.sparsity`, imported as `mts`), with SparseGPT-style and magnitude-based modes; sparsified weights need fine-tuning to recover accuracy, and the sparse tensor-core speedup applies only to the GEMMs whose weights obey the pattern.

### PTQ for the TensorRT Path

The CNN path has two entry points. **ONNX PTQ** starts from an exported FP32 ONNX model and a file of calibration inputs and writes a Q/DQ graph; it needs no PyTorch code and replaces the INT8 calibrators that TensorRT removed. **PyTorch PTQ** quantizes the model in PyTorch with `mtq.quantize` and exports the fake-quantized model to ONNX, which is the path to take when the same model also goes through QAT.

Both need calibration data preprocessed exactly as in training. Listing 26.1 builds the calibration file for ONNX PTQ from a folder of images. The preprocessing function is the single source of truth: the same function must feed calibration, evaluation and the serving client, because a scale calibrated on one normalization and served on another is the Calibration Drift of Chapter 16 created by the pipeline itself.

```python
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.datasets import ImageFolder

PREPROCESS = T.Compose([                       # identical to training and serving
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def make_calibration_npz(image_dir, out_path, n_samples=512, input_name="input"):
    """Write n_samples preprocessed NCHW float32 images to an .npz file."""
    ds = ImageFolder(image_dir, transform=PREPROCESS)
    idx = torch.randperm(len(ds))[:n_samples]           # random, class-balanced on average
    batch = torch.stack([ds[int(i)][0] for i in idx])   # [N, 3, 224, 224]
    assert batch.dtype == torch.float32 and batch.is_contiguous()
    np.savez(out_path, **{input_name: batch.numpy()})
    return batch.shape
```

*Listing 26.1 — Building an ONNX PTQ calibration file with the training preprocessing. Full code: `code/ch26/make_calib_data.py`.*

A few hundred images suffice for most CNNs (Chapter 12), drawn from the production distribution. With the file in place, ModelOpt's ONNX quantizer writes the Q/DQ model. Run it after exporting the FP32 ONNX graph; `--quantize_mode` selects INT8 or FP8, `--calibration_method` selects entropy (the default for INT8 and FP8) or max, and `--high_precision_dtype` sets the type of every unquantized tensor.

```bash
python -m modelopt.onnx.quantization \
    --onnx_path resnet50.onnx \
    --calibration_data_path calib.npz \
    --quantize_mode int8 \
    --calibration_method entropy \
    --high_precision_dtype fp16 \
    --output_path resnet50.int8.onnx
```

The `--op_types_to_exclude` and `--nodes_to_exclude` options (the latter accepts regular expressions) keep sensitive operators in high precision, which is how a sensitivity sweep's result (Chapter 15) reaches the graph. Without `--calibration_data_path` the tool calibrates on random data, which produces a graph valid for timing and meaningless for accuracy.

The PyTorch entry point is Listing 26.2. It quantizes a torchvision model with one of the predefined configurations, calibrates it with a forward loop, checks accuracy in PyTorch before any compilation, and exports ONNX; the exported graph contains QuantizeLinear and DequantizeLinear nodes wherever the model carries active quantizers.

```python
import torch, torchvision
import modelopt.torch.quantization as mtq

def quantize_and_export(calib_loader, eval_fn, out_path, cfg=mtq.INT8_DEFAULT_CFG):
    model = torchvision.models.resnet50(weights="IMAGENET1K_V2").cuda().eval()

    def forward_loop(m):                    # ModelOpt calls this to calibrate
        with torch.no_grad():
            for i, (x, _) in enumerate(calib_loader):
                if i == 16:                 # 16 batches of 32 = 512 images
                    break
                m(x.cuda())

    model = mtq.quantize(model, cfg, forward_loop)   # inserts and calibrates quantizers
    mtq.print_quant_summary(model)                   # one line per quantizer
    print("simulated top-1:", eval_fn(model))        # fake-quant accuracy, pre-export

    dummy = torch.randn(1, 3, 224, 224, device="cuda")
    torch.onnx.export(model, dummy, out_path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
    return model
```

*Listing 26.2 — PyTorch PTQ with ModelOpt and export to a Q/DQ ONNX graph. Full code: `code/ch26/modelopt_ptq_cnn.py`.*

The export uses PyTorch's TorchScript-based exporter, which lowers each quantizer to a QuantizeLinear/DequantizeLinear pair. PyTorch 2.9 made the Dynamo-based exporter the default, so the listing passes `dynamo=False`. ModelOpt's own examples make the same call through the helper `get_onnx_bytes_and_metadata` in `modelopt.torch._deploy.utils`, which also handles FP8 convolutions, NVFP4 and MXFP8 quantizers and an optional Dynamo export; use it for anything beyond an INT8 model.

The simulated accuracy printed in the listing is the middle term of Chapter 16's three-way comparison: float, simulated and deployed. Record it. Every later comparison against the TensorRT engine refers to it, and a gap between simulated and deployed accuracy points at the compiler or the serving path, never at the quantization recipe.

### QAT and Sparsity

When PTQ misses the budget, QAT continues from the calibrated model of Listing 26.2: the quantizers are already in place, and an ordinary training loop with a learning rate of about 1% of the original schedule's final value fine-tunes the weights through them (Chapter 14 covers the straight-through estimator and the schedule). A few epochs usually suffice for CNNs. Export is the same `torch.onnx.export` call, because the quantizers export as Q/DQ nodes whether their scales came from calibration or training. ModelOpt also provides quantization-aware distillation, which trains the quantized model against the float model's outputs, the preferred QAT form for LLMs.

Sparsification follows the same pattern: `mts.sparsify` with a calibration data loader prunes each eligible weight to the 2:4 pattern, fine-tuning restores accuracy, and quantization is applied afterwards on the sparse model. TensorRT uses sparse tensor-core kernels only for weights that already satisfy the pattern, and only when sparse weights are enabled at build time (`BuilderFlag.SPARSE_WEIGHTS`; trtexec's `--sparsity` option is deprecated). The build log reports which layers qualified.

## Compiling with TensorRT

TensorRT's builder turns the Q/DQ graph into an engine in four stages. The ONNX parser builds a network definition; graph optimization folds constants, removes no-op reshapes and transposes, and fuses operators; kernel selection times candidate implementations (TensorRT calls them **tactics**) for every fused layer on the build GPU, together with the tensor layouts between them; and serialization writes the chosen kernels, the weights in their final precision and the memory plan into the engine. Building is slow, from minutes for a ResNet to an hour for a large transformer, because the timing step runs thousands of micro-benchmarks; loading the engine is fast. Because the selected tactics are specific to one GPU architecture, an engine runs only on the compute capability it was built on unless the compatibility options described in "Production Concerns" are set.

### Explicit Quantization and Strong Typing

TensorRT once offered two ways to quantize. In **implicit quantization**, the developer enabled INT8 with a builder flag and supplied a calibrator class; TensorRT ran calibration itself, chose scales per tensor (entropy calibration by default, Chapter 12), and decided layer by layer whether INT8 or FP16 kernels were faster. In **explicit quantization**, the ONNX graph carries Q/DQ nodes with their scales, and TensorRT executes exactly the boundaries they define. TensorRT 10.1 deprecated the implicit mode and its `IInt8Calibrator` classes, TensorRT 10.12 deprecated the rest of **weak typing**, and TensorRT 11.0 removed all of it: the calibrators, `setDynamicRange`, the precision builder flags (`kFP16`, `kBF16`, `kINT8`, `kFP8`, `kINT4`, `kFP4`), per-layer precision and output-type setters, and the matching trtexec options.

Every TensorRT 11 network is **strongly typed**: the type of each tensor follows from the types of the network's inputs, weights and explicit Cast and Q/DQ operations, by the ordinary type rules of each operator. TensorRT no longer lowers precision on its own. An FP32 ONNX graph builds an FP32 engine; FP16 regions must be FP16 in the graph (AutoCast produces them, or the ONNX PTQ tool's `--high_precision_dtype fp16`); INT8 and FP8 regions must be bracketed by Q/DQ nodes. On TensorRT 10.x the same behaviour is available with the `STRONGLY_TYPED` network-creation flag or trtexec's `--stronglyTyped`, and new pipelines should use it there too, so the move to 11 changes nothing.

The consequence for diagnosis is a shift between the patterns of Chapter 16. Under weak typing, a layer could leave INT8 because the builder found an FP16 kernel faster, the classic Silent Fallback. Under strong typing that cannot happen for a layer with Q/DQ on its inputs: if no INT8 kernel exists for the fused pattern, the build either uses an explicit dequantize, an FP16 kernel and a requantize, visible as separate layers, or fails. The runtime failure that remains is Fusion Loss: a Q/DQ pair that TensorRT could not fold into the neighbouring kernel runs as a standalone reformat or scale kernel.

### How TensorRT Lowers Q/DQ

TensorRT processes a Q/DQ graph with two kinds of rewrite. **Q/DQ propagation** moves DequantizeLinear nodes later and QuantizeLinear nodes earlier through operators that commute with quantization: the scale-preserving operators of Chapter 8 such as reshape, transpose, slice, concatenation and max pooling. The goal is to bring each DQ directly in front of a GEMM or convolution and each Q directly behind one. **Q/DQ fusion** then absorbs the DQ nodes on the weights and activation inputs into the kernel, which reads INT8 codes, and absorbs the following Q node into its epilogue, which writes INT8 codes using the requantization of Chapter 9: the output scale becomes part of the epilogue multiplier. Weight Q/DQ pairs are folded at build time, so the engine stores INT8 or FP8 weights.

Figure 26.2 shows the result for the Part II block `Linear1 → ReLU → Linear2` as a Q/DQ graph and as the engine TensorRT builds from it.

```text
ONNX graph (explicit Q/DQ):

  x --Q(Sx)--DQ(Sx)--+                       +--Q(Sh)--DQ(Sh)--+
                     |--MatMul1--Add(b1)--Relu                 |--MatMul2--Add(b2)--> y
  W1 --Q(Sw1,axis0)--DQ--+                    W2 --Q(Sw2,axis0)--DQ--+

TensorRT engine after propagation and fusion:

  x --[quantize x, FP16->INT8]--> [INT8 GEMM1 + bias + ReLU + requant to Sh] --int8-->
      [INT8 GEMM2 + bias, dequantize to FP16] --> y
```

*Figure 26.2 — Q/DQ lowering in TensorRT for the Part II block. Weight Q/DQ pairs fold into stored INT8 weights; activation pairs become the input quantize and the epilogue requantization.*

The figure shows why Q/DQ placement decides performance. The ReLU sits between the GEMM and the next Q, so it fuses into the epilogue as a clamp (Chapter 9). A DQ placed between GEMM1 and the ReLU, or a Q placed after an operator that TensorRT cannot fuse, splits the chain: GEMM1 writes FP16, a separate ReLU kernel runs, and a separate quantize kernel follows, so two extra kernels and two extra tensor round trips replace one epilogue. The engine still produces correct output and runs slower, sometimes slower than the FP16 engine. TensorRT's placement rules are therefore the fusion rules of Chapter 10: quantize the inputs of GEMMs and convolutions, leave the outputs of the fused activation unquantized until the next weighted layer's input, give both inputs of a residual add the same scale where the add should run in INT8 (Chapter 9 explains why merges need aligned scales), and let ModelOpt's exporter place the nodes, because it follows these rules. When a hand-edited or third-party graph violates them, `onnx-graphsurgeon` can move the nodes.

### Building Engines with trtexec

`trtexec` builds an engine from an ONNX file and benchmarks it with synthetic inputs. On TensorRT 11 a quantized build needs no precision options, because the graph carries its types. Build the INT8 model from the ONNX PTQ step with a dynamic batch dimension; the three shape options define an **optimization profile**, the range of input shapes the engine accepts, with kernels tuned for the `opt` shape.

```bash
trtexec --onnx=resnet50.int8.onnx --saveEngine=resnet50.int8.plan \
    --minShapes=input:1x3x224x224 --optShapes=input:16x3x224x224 \
    --maxShapes=input:64x3x224x224 \
    --memPoolSize=workspace:4096 \
    --timingCacheFile=timing.cache \
    --profilingVerbosity=detailed --exportLayerInfo=layers.json
```

The workspace pool bounds the scratch memory a tactic may use; too small a limit silently removes the fastest tactics from the search. The timing cache records tactic timings so that a rebuild on the same GPU and TensorRT version reuses them, which shortens builds and makes tactic selection repeatable. Detailed profiling verbosity keeps per-layer metadata in the engine, which `--exportLayerInfo` writes as JSON and the profiling section of this chapter reads.

For the FP16 baseline that every quantized engine is compared against, convert the FP32 graph with AutoCast first and build it the same way. The second command benchmarks a saved engine at a fixed shape; CUDA graphs and spin-waiting are on by default in TensorRT 11.

```bash
python -m modelopt.onnx.autocast --onnx_path resnet50.onnx --output_path resnet50.fp16.onnx
trtexec --onnx=resnet50.fp16.onnx --saveEngine=resnet50.fp16.plan \
    --minShapes=input:1x3x224x224 --optShapes=input:16x3x224x224 --maxShapes=input:64x3x224x224
trtexec --loadEngine=resnet50.int8.plan --shapes=input:16x3x224x224 \
    --warmUp=500 --duration=10 --dumpProfile
```

Many scripts and articles still use the TensorRT 8 and 10 options. Table 26.3 maps them onto the current interface.

| Option (TensorRT 10.x and older) | Status in TensorRT 11 | Replacement |
|---|---|---|
| `--fp16`, `--bf16` | Removed; trtexec exits with an error | ModelOpt AutoCast before the build |
| `--int8`, `--fp8`, `--int4`, `--best` | Removed | ModelOpt quantization (Q/DQ in the graph) |
| `--calib=<cache>`, `--calibProfile` | Removed | ModelOpt ONNX or PyTorch PTQ |
| `--precisionConstraints`, `--layerPrecisions`, `--layerOutputTypes` | Removed | Types and casts in the ONNX graph |
| `--stronglyTyped` | Accepted, no effect (always on) | None needed |
| `--useCudaGraph`, `--useSpinWait`, `--separateProfileRun` | Accepted, no effect (on by default) | `--noCudaGraph`, `--noSpinWait` to disable |
| `--noDataTransfers` | Accepted, no effect (transfers excluded by default) | `--includeDataTransfers` to time host–device copies |
| `--inputIOFormats`, `--outputIOFormats` | Type part ignored; layout part honoured | I/O types set in the ONNX graph |
| `--workspace=<MiB>` | Replaced since TensorRT 8.4 | `--memPoolSize=workspace:<size>` |
| `--batch=<N>` | Removed with implicit batch in TensorRT 10 | `--shapes`, `--minShapes`/`--optShapes`/`--maxShapes` |
| `--plugins=<lib>` | Deprecated | `--staticPlugins` or `--dynamicPlugins` |
| `--sparsity` | Deprecated | `polygraphy surgeon prune`, then build with sparse weights enabled |

*Table 26.3 — Legacy trtexec options and their TensorRT 11 replacements.*

The pattern in the table is uniform: every option that let the builder decide a numerical question has moved into ModelOpt and the graph, and the builder keeps the options that concern shapes, memory, caching and benchmarking. An old `--int8` build without a calibration cache calibrated on random data; its throughput was real and its accuracy meaningless, and benchmarks quoted from such builds deserve that caveat.

### If You Are on TensorRT 10

TensorRT 10.x remains common in production, in fleets whose containers are pinned to it and on GPUs older than Turing, which TensorRT 11 does not support. Everything in this chapter applies there with one addition: pass `--stronglyTyped` to trtexec, or the `STRONGLY_TYPED` network-creation flag in Python (Listing 26.3 does so), and the Q/DQ graph from ModelOpt builds exactly as on 11. Without that flag a 10.x build is weakly typed, and the precision flags govern every layer outside a Q/DQ pair: such layers run in FP32 unless `--fp16` is given, and the builder may move a layer between precisions on timing alone.

Pipelines that still use implicit calibration, deprecated since 10.1, rely on three objects. A calibrator class derived from `trt.IInt8EntropyCalibrator2` (or the MinMax variant) feeds preprocessed batches through `get_batch` and stores the result through `write_calibration_cache`. The **calibration cache** is a small text file of per-tensor scales keyed by tensor name; trtexec's `--calib` option reads it so later builds skip calibration, and since trtexec itself calibrates only on random data, the cache must come from the Python calibrator. And the precision flags `--int8 --fp16` let the builder choose per layer. The cache is valid only for the exact graph and preprocessing that produced it: delete it whenever either changes, because a stale cache loads silently and produces Graph Mismatch or Calibration Drift. To audit a weakly typed build, export the layer information and compare its data types with the intended precision; to pin a layer, combine `--layerPrecisions` with `--precisionConstraints=obey`, which makes the build fail where the requested precision has no kernel. Migrating such a pipeline means replacing the calibrator with ModelOpt ONNX PTQ on the same calibration images (Listing 26.1), which also makes the build ready for TensorRT 11. Until then, the first command below rebuilds an implicit INT8 engine from an existing cache with this chapter's dynamic profile; the second keeps the final classifier in FP16.

```bash
trtexec --onnx=resnet50.onnx --int8 --fp16 --calib=resnet50.calib.cache \
    --minShapes=input:1x3x224x224 --optShapes=input:16x3x224x224 --maxShapes=input:64x3x224x224 \
    --profilingVerbosity=detailed --exportLayerInfo=layers.json --saveEngine=resnet50.int8.plan
trtexec --onnx=resnet50.onnx --int8 --fp16 --calib=resnet50.calib.cache \
    --precisionConstraints=obey --layerPrecisions="/fc/Gemm:fp16" --saveEngine=resnet50.pinned.plan
```

### The Builder and Runtime APIs

Production pipelines build engines from Python, where the build can be versioned with the rest of the CI code. Listing 26.3 builds a strongly typed engine from a Q/DQ ONNX file with one optimization profile and a persistent timing cache. On TensorRT 10.x it passes the strongly typed creation flag; on 11 the flag is the default.

```python
import os
import tensorrt as trt

def build_engine(onnx_path, plan_path, cache_path, name="input",
                 shapes=((1, 3, 224, 224), (16, 3, 224, 224), (64, 3, 224, 224))):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    strong = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    major = int(trt.__version__.split(".")[0])
    network = builder.create_network(strong if major < 11 else 0)  # 10.x opt-in; 11 default
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError(str(parser.get_error(0)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    old = open(cache_path, "rb").read() if os.path.exists(cache_path) else b""
    config.set_timing_cache(config.create_timing_cache(old), ignore_mismatch=False)
    profile = builder.create_optimization_profile()
    profile.set_shape(name, *shapes)                       # min, opt, max
    config.add_optimization_profile(profile)

    plan = builder.build_serialized_network(network, config)
    open(plan_path, "wb").write(plan)
    open(cache_path, "wb").write(config.get_timing_cache().serialize())
```

*Listing 26.3 — Building a strongly typed engine from a Q/DQ ONNX graph with a persistent timing cache. Full code: `code/ch26/build_engine.py`.*

The listing contains no precision setting, no calibrator and no per-layer override, which is the point of strong typing: the ONNX file fully determines the engine's numerics, and the builder chooses only kernels. Two engines built from the same ONNX file on the same GPU and container with the same timing cache select the same tactics.

The runtime API addresses every input and output by tensor name. TensorRT 10 removed the binding-index API (`get_binding_index`, `execute_v2` with a bindings list, `num_bindings`); the current API enumerates I/O tensors, sets input shapes on the execution context, binds device addresses by name and enqueues on a CUDA stream. Listing 26.4 runs an engine with PyTorch tensors as device buffers.

```python
import tensorrt as trt
import torch

def run_engine(plan_path, inputs):
    """inputs: dict name -> CUDA tensor with the dtype the engine expects."""
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(open(plan_path, "rb").read())
    context = engine.create_execution_context()
    outputs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            context.set_input_shape(name, tuple(inputs[name].shape))
            context.set_tensor_address(name, inputs[name].data_ptr())
    for i in range(engine.num_io_tensors):                 # shapes known after inputs are set
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            dtype = {trt.float32: torch.float32, trt.float16: torch.float16}[engine.get_tensor_dtype(name)]
            outputs[name] = torch.empty(tuple(context.get_tensor_shape(name)), dtype=dtype, device="cuda")
            context.set_tensor_address(name, outputs[name].data_ptr())
    stream = torch.cuda.current_stream()
    context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return outputs
```

*Listing 26.4 — Running a TensorRT engine through the name-based tensor API. Full code: `code/ch26/run_engine.py`.*

Two facts about the engine interface matter for the serving layer. The I/O tensor names come from the ONNX export (`input_names` and `output_names` in Listing 26.2), and every client and server configuration must use them verbatim. The I/O types also come from the graph: a quantized engine usually takes FP32 or FP16 input and quantizes it in its first kernel, so clients send floating-point tensors and never quantize on the host.

### Unsupported Operators and Plugins

The ONNX parser rejects operators that TensorRT does not implement, and the build fails with the node name. Detect this early, before training or quantization effort is spent: `polygraphy inspect capability model.onnx` partitions a graph into supported and unsupported subgraphs, and a plain FP32 build with `trtexec --onnx=model.onnx --skipInference` exercises the parser. The remedies form a ladder of increasing cost. First, re-export with supported operators: a custom attention block rewritten with `torch.nn.functional.scaled_dot_product_attention`, or a custom normalization replaced by its standard equivalent, usually costs an hour. Second, rewrite the ONNX graph with `onnx-graphsurgeon` when an unsupported node has an equivalent built from supported ones. Third, write a plugin, a C++/CUDA operator that TensorRT calls from inside the engine. Plugins must implement the `IPluginV3` interface (the `IPluginV2` family is deprecated in TensorRT 11), must be compiled against the exact TensorRT version of the engine, and must ship with every engine that uses them; budget weeks, including testing and maintenance across upgrades. A plugin also sits outside TensorRT's Q/DQ fusion, so a quantized plugin must declare INT8 or FP8 I/O formats in its format-support method, or the builder inserts conversions around it, a Fusion Loss of the plugin's own making.

### Torch-TensorRT

Torch-TensorRT compiles a PyTorch program through TensorRT with no ONNX step. For a ModelOpt-quantized model, export the program inside ModelOpt's export context, which lowers the quantizers to operators Torch-TensorRT converts into TensorRT Q/DQ layers, and compile the exported program. Its examples cover INT8 and FP8; operators TensorRT cannot run stay in PyTorch, so check the partition summary for fallback segments.

```python
import torch, torch_tensorrt
from modelopt.torch.quantization.utils import export_torch_mode

with torch.no_grad(), export_torch_mode():
    ep = torch.export.export(qmodel, (example_input,), strict=False)   # qmodel from mtq.quantize
    trt_model = torch_tensorrt.dynamo.compile(ep, inputs=[example_input], min_block_size=1)
out = trt_model(example_input)
```

The path suits teams that stay in Python end to end. The ONNX path keeps an inspectable artifact between quantization and compilation, which the validation steps later in this chapter use.

## Serving Engines with Triton

Triton loads models from a **model repository**, a directory with one subdirectory per model, a `config.pbtxt` configuration and numbered version subdirectories that hold the model files. A TensorRT engine is stored as `model.plan` inside its version directory, and the configuration names the TensorRT backend with `platform: "tensorrt_plan"` (or `backend: "tensorrt"`).

```text
model_repository/
  resnet50_int8/
    config.pbtxt
    1/model.plan
```

The configuration below serves the INT8 engine with the batch range of its optimization profile, dynamic batching, two engine instances on GPU 0 and CUDA graphs. Write it after the engine is built and its I/O names are known.

```text
name: "resnet50_int8"
platform: "tensorrt_plan"
max_batch_size: 64
input  [ { name: "input"  data_type: TYPE_FP32 dims: [ 3, 224, 224 ] } ]
output [ { name: "output" data_type: TYPE_FP32 dims: [ 1000 ] } ]
dynamic_batching { preferred_batch_size: [ 16, 32 ] max_queue_delay_microseconds: 2000 }
instance_group [ { count: 2 kind: KIND_GPU gpus: [ 0 ] } ]
optimization { cuda { graphs: true } }
```

Four rules connect this file to the engine. The input and output names and data types must match the engine's I/O tensors exactly; Triton refuses to load the model otherwise and reports the unknown name. With `max_batch_size` greater than zero, `dims` omits the batch dimension, which Triton adds, and `max_batch_size` must not exceed the engine profile's maximum batch; an engine built without a dynamic profile accepts only its export shape. The engine was built for one GPU architecture, so every GPU in `instance_group` must share it. The data types are floating point even for an INT8 engine, because the engine quantizes its own input.

Triton completes missing configuration fields for TensorRT models from the engine's metadata, which is enabled by default (the old `--strict-model-config=false` option is superseded, and `--disable-auto-complete-config` turns the behaviour off). The practical workflow is to start Triton with a minimal or empty configuration, read the completed configuration from `GET /v2/models/<name>/config`, and commit it with the batching and instance settings added, so that the production configuration is explicit and reviewable. Start the server from the pinned container with the repository mounted read-only; port 8000 serves HTTP, 8001 gRPC and 8002 Prometheus metrics.

```bash
docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
    -v $(pwd)/model_repository:/models:ro \
    nvcr.io/nvidia/tritonserver:26.10-py3 \
    tritonserver --model-repository=/models --log-verbose=1
```

The server's model table must show `READY` for every model; `UNAVAILABLE` comes with the reason in the log, usually a name or shape mismatch or an engine built for another GPU or TensorRT version. Before taking traffic, compare the served output with the local engine on the same inputs. Triton adds batching, serialization and a configuration layer between the client and the engine, and each can corrupt results without failing the request. Listing 26.5 performs that parity check.

```python
import numpy as np
import torch
import tritonclient.http as httpclient
from run_engine import run_engine                       # Listing 26.4

def triton_parity(plan_path, model_name, x, url="localhost:8000", tol=1e-5):
    """x: float32 array [N, 3, 224, 224] preprocessed with PREPROCESS (Listing 26.1)."""
    local = run_engine(plan_path, {"input": torch.from_numpy(x).cuda()})["output"].cpu().numpy()
    client = httpclient.InferenceServerClient(url)
    inp = httpclient.InferInput("input", list(x.shape), "FP32")
    inp.set_data_from_numpy(x.astype(np.float32))
    served = client.infer(model_name, [inp]).as_numpy("output")
    diff = np.abs(local - served).max()
    top1 = (local.argmax(-1) == served.argmax(-1)).mean()
    assert diff <= tol, f"served output differs: max |diff| = {diff:.3g}, top-1 agreement {top1:.3f}"
    return diff, top1
```

*Listing 26.5 — Parity check between a local TensorRT engine and the same engine served by Triton. Full code: `code/ch26/triton_parity.py`.*

The served and local outputs should agree to rounding, because the same engine runs both. A difference larger than that points at the serving path: a client that preprocesses differently, a batch dimension added twice, or a model directory that holds a different engine version.

### Batching and Instances

A quantized engine runs each batch faster, which changes how the dynamic batcher should be tuned. The batcher holds requests for up to `max_queue_delay_microseconds` to form a preferred batch size; with a faster engine, the same delay is a larger share of each request's latency. Tune with Triton's `perf_analyzer`, one setting at a time: lower the queue delay until P99 latency meets the target at the expected arrival rate, raise the preferred batch sizes until throughput stops growing, and add engine instances, each with its own execution context and activation memory, while GPU utilization rises. Engines tuned with a narrow optimization profile run fastest near the `opt` shape; when traffic spans batch 1 to 64, building two profiles (for example `opt` at 4 and at 32) and letting the instances use different profiles serves both ends better than one compromise.

## The LLM Path: TensorRT-LLM

Chapter 17 explained why LLM serving differs from CNN serving: autoregressive decode runs one token per step, the KV cache grows with every token (Chapter 22), requests of different lengths share each batch, and decode at small batch is memory-bound while prefill is compute-bound. TensorRT-LLM addresses these with an execution engine specialised for transformers. Its scheduler runs **in-flight batching**, which admits new requests and retires finished ones at every decode step and mixes prefill chunks with decode tokens in one batch. Its KV-cache manager allocates the cache in fixed-size blocks from a pool, the paged layout of Chapter 22, and reuses blocks for shared prefixes. Its kernels implement FP8, NVFP4, MXFP4, INT4 AWQ and GPTQ, and W4A8 GEMMs, fused attention that reads quantized KV blocks, and tensor, pipeline and expert parallelism over NCCL.

The interface changed in 2025 and 2026. TensorRT-LLM used to build a TensorRT engine per model: `convert_checkpoint.py` or `quantize.py` produced a TensorRT-LLM checkpoint, `trtllm-build` compiled it with options such as `--gemm_plugin` and `--paged_kv_cache`, and Triton's `tensorrtllm` backend served the engine directory. Release 1.0 made the PyTorch backend the default; release 1.2 removed the TensorRT backend together with `trtllm-build`, `trtllm-refit`, `trtllm-prune` and the per-model `convert_checkpoint.py` scripts; and release 1.3 removed the engine-based Triton models, leaving only the `llmapi` model. Teams maintaining an engine-based deployment must stay on a release before 1.2 or move to the flow below. The current interface is the **LLM API**: a Python `LLM` object, the `trtllm-serve` OpenAI-compatible server and the `trtllm-bench` benchmark, all of which load a Hugging Face model directory, quantized or not, with no conversion or build step.

### Producing the Checkpoint

ModelOpt quantizes the model in PyTorch and exports a **unified Hugging Face checkpoint**: safetensors files with the quantized weights and their scales, and an `hf_quant_config.json` that records the format of each layer and of the KV cache. TensorRT-LLM, vLLM and SGLang all load this format. For the common recipes, ModelOpt's LLM example script runs calibration and export in one step; run it from the `examples/hf_ptq` directory of the Model-Optimizer repository (named `examples/llm_ptq` in older releases) with the model's Hugging Face name or local path.

```bash
scripts/huggingface_example.sh --model <hf_model_or_path> --quant fp8
scripts/huggingface_example.sh --model <hf_model_or_path> --quant nvfp4 --kv_cache_quant nvfp4
scripts/huggingface_example.sh --model <hf_model_or_path> --quant int4_awq
```

Pipelines that need control over the calibration data or the excluded layers call ModelOpt directly. Listing 26.6 quantizes the running example's model class to FP8 with an FP8 KV cache, the starting scheme Chapter 24 chose for the H100, using domain prompts for calibration, and exports the checkpoint.

```python
import torch
import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

def quantize_llm(model_id, prompts, export_dir, w_cfg=mtq.FP8_DEFAULT_CFG, kv_cfg=mtq.FP8_KV_CFG):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    cfg = mtq.update_quant_cfg_with_kv_cache_quant(w_cfg, kv_cfg["quant_cfg"])  # copy + k/v
    cfg["quant_cfg"].append({"quantizer_name": "*lm_head*", "enable": False})   # LM head in BF16

    @torch.no_grad()
    def forward_loop(m):                                   # a few hundred domain prompts,
        for p in prompts:                                  # including long ones (Chapter 22)
            ids = tok(p, return_tensors="pt", truncation=True, max_length=4096).input_ids
            m(ids.cuda())

    model = mtq.quantize(model, cfg, forward_loop)
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=export_dir)  # safetensors + hf_quant_config.json
```

*Listing 26.6 — FP8 W8A8 with FP8 KV-cache quantization of a Hugging Face LLM in ModelOpt and export of a unified checkpoint. Full code: `code/ch26/modelopt_llm_ptq.py`.*

Swapping the two configuration arguments for `NVFP4_DEFAULT_CFG` and `NVFP4_KV_CFG` produces the Blackwell variant of Chapter 24's walkthrough, and `INT4_AWQ_CFG` the single-user W4A16 variant. The calibration prompts carry Chapter 24's advice: take them from the serving domain and include long ones, because the static per-layer `k_scale` and `v_scale` of the KV cache (Chapter 22) are calibrated on them, and Calibration Drift in those scales appears only at the positions short prompts never reach. NVIDIA also publishes pre-quantized checkpoints in these formats on Hugging Face.

### Recipes by GPU

TensorRT-LLM's support matrix in December 2026 decides which of Chapter 24's schemes each generation can serve. Table 26.4 summarises it.

| GPU | FP8 W8A8 (per tensor) | FP8 block or row-wise | NVFP4 / MXFP4 | INT4 AWQ or GPTQ | KV cache |
|---|---|---|---|---|---|
| Blackwell (10.0, 10.3) | Yes | Block | Yes | W4A16, W4A8 | FP8, NVFP4 |
| Blackwell (12.0) | Yes | No | Yes | No | FP8 |
| Hopper | Yes | Block and row-wise | W4A16 NVFP4 via Marlin | W4A16, W4A8 | FP8 |
| Ada Lovelace | Yes | No | W4A16 NVFP4 via Marlin | W4A16, W4A8 | FP8 |
| Ampere | No | No | No | W4A16 | FP8 |

*Table 26.4 — Quantization formats served by TensorRT-LLM's PyTorch backend, by GPU generation (support matrix of December 2026).*

The table reproduces Chapter 24's hardware table in software, with two gaps worth knowing. INT8 W8A8 with SmoothQuant, Chapter 24's prefill-heavy recipe for Ampere, belonged to the removed TensorRT backend and is absent from the current matrix; on Ampere, TensorRT-LLM serves W4A16 with an FP8 KV cache, and INT8 W8A8 for LLMs runs in vLLM (compressed-tensors INT8 checkpoints from llm-compressor, Appendix A) or as a TensorRT engine from a Q/DQ graph. INT8 KV caches are likewise absent; FP8 storage with conversion inside the attention kernel serves every generation from Ampere onward.

### Serving and the KV Cache

The `LLM` object loads a checkpoint, reads its quantization configuration and selects kernels. The KV-cache format and memory share are runtime settings, passed through `KvCacheConfig`. FP8 storage can be enabled for a checkpoint that did not quantize the cache, though calibrated `k_scale` and `v_scale` from the checkpoint are the accurate choice, and NVFP4 storage requires ModelOpt-calibrated scales.

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig

llm = LLM(model="./llama-8b-fp8",                      # unified checkpoint from Listing 26.6
          kv_cache_config=KvCacheConfig(dtype="fp8", free_gpu_memory_fraction=0.85))
out = llm.generate(["Explain per-channel scales."], SamplingParams(max_tokens=128))
print(out[0].outputs[0].text)
```

`free_gpu_memory_fraction` gives the KV pool that share of the memory left after weights and activations, and it decides concurrency. For the running example on an 80 GB H100, Chapter 24 computed 8.0 GB of FP8 weights and 64 KiB of FP8 cache per token; with about 60 GB in the pool, the server holds roughly 900,000 cached tokens, which covers the 16 sequences of 32,768 tokens in that walkthrough with room for in-flight prefill. The same deployment as an OpenAI-compatible endpoint uses `trtllm-serve`, with the capacity limits that bound the scheduler set on the command line:

```bash
trtllm-serve ./llama-8b-fp8 --host 0.0.0.0 --port 8000 \
    --kv_cache_dtype fp8 --kv_cache_free_gpu_memory_fraction 0.85 \
    --max_batch_size 64 --max_num_tokens 8192 --max_seq_len 32768 \
    --tp_size 1 --config extra_options.yaml
```

`--max_num_tokens` caps the tokens processed in one step across prefill chunks and decode, which bounds the activation memory and the step latency; `--max_seq_len` caps prompt plus output per request; the YAML file passed through `--config` sets any other LLM API argument. Benchmark with `trtllm-bench` on representative prompt and output lengths, and report time to first token and inter-token latency separately: the weight format moves the first and the KV format the second (Chapter 24).

### Triton for LLMs

Triton serves TensorRT-LLM through the `llmapi` model in the `triton_backend` directory of the TensorRT-LLM repository. Its `model.yaml` maps directly onto the `LLM` constructor arguments, plus a `triton_config` block for the Triton side; streaming responses require `decoupled: true`, which lets one request return many responses, one per generated token group.

```text
# triton_backend/all_models/llmapi/tensorrt_llm/1/model.yaml
model: /models/llama-8b-fp8
backend: "pytorch"
tensor_parallel_size: 1
max_num_tokens: 8192
max_seq_len: 32768
kv_cache_config:
  dtype: fp8
  free_gpu_memory_fraction: 0.85
triton_config:
  max_batch_size: 0
  decoupled: true
```

Triton's own dynamic batcher plays no role here: TensorRT-LLM's in-flight batching assembles every step, and Triton routes requests, streams responses and exports metrics. Use the `nvcr.io/nvidia/tritonserver:<YY.MM>-trtllm-python-py3` container whose bundled TensorRT-LLM version matches the repository tag the model files come from, and launch with `triton_backend/scripts/launch_triton_server.py --model_repo=<path>`.

### Multi-GPU Serving

Models that exceed one GPU, or latency targets that one GPU misses, use parallelism. **Tensor parallelism** splits each linear layer's weights across GPUs and all-reduces partial results twice per layer; its degree must divide the number of attention heads and KV heads, and its communication needs NVLink (900 GB/s per H100, counting both directions) to be practical, since a PCIe 5.0 x16 link carries about 128 GB/s, seven times less. **Pipeline parallelism** places consecutive layers on different GPUs or nodes; it adds pipeline bubbles but crosses the slower links only once per stage. Quantization interacts with both: FP8 halves the per-GPU weight footprint, so a 70B model whose 140 GB of BF16 weights are usually spread over four H100s fits its 70 GB of FP8 weights, with room for a KV pool, on two. Fewer GPUs per replica means fewer all-reduces per token, which is often a larger latency gain than the kernels' own. Check the interconnect before blaming the quantized kernels for a multi-GPU slowdown: `nvidia-smi topo -m` must show `NV#` links between the GPUs of a tensor-parallel group, and NCCL's log (`NCCL_DEBUG=INFO`) shows which transport each communicator uses.

## Validation, Profiling and Troubleshooting

Chapter 16's diagnostic order applies to the NVIDIA stack unchanged, and each step has a tool. The three-way comparison uses the float PyTorch model, the ModelOpt simulated model and the TensorRT engine or TensorRT-LLM deployment. The runtime-graph step uses the engine's layer information. Numerical localisation uses Polygraphy on the TensorRT path and Chapter 24's KL and agreement measurement (Listing 24.1) on the LLM path.

### Correctness with Polygraphy

Polygraphy runs the same inputs through several backends and compares their outputs. Run it in three stages, because each stage isolates one cause. First, the FP32 ONNX graph in ONNX Runtime against a TensorRT build of the same graph: a failure here is an export or parser problem, independent of quantization. Second, the Q/DQ graph in ONNX Runtime, which executes Q/DQ nodes literally and is therefore a reference for the simulated numerics, against the TensorRT engine built from it: a failure here is an implementation difference in TensorRT's fused kernels or a graph that TensorRT lowered differently. Third, the task metric of the engine against the simulated model's metric from Listing 26.2. The commands for the first two stages use real preprocessed inputs, loaded through a data-loader script that calls the preprocessing of Listing 26.1:

```bash
polygraphy run resnet50.onnx --onnxrt --trt --atol 1e-3 --rtol 1e-3 \
    --data-loader-script calib_loader.py
polygraphy run resnet50.int8.onnx --onnxrt --trt --atol 5e-2 --rtol 5e-2 \
    --data-loader-script calib_loader.py --save-outputs int8_outputs.json
```

The tolerances express what each stage should achieve. Stage one compares two float implementations, which agree to about \\(10^{-3}\\) on FP32 logits. Stage two compares two implementations of the same quantized graph that differ in accumulation order and in where fused epilogues round (Chapter 9 explains why runtimes agree only to within one code), so element-wise differences of a few hundredths are normal, and output-level agreement (top-1 match for classifiers, box overlap for detectors) is the better judge. For LLMs, next-token KL divergence and top-1 agreement (Listing 24.1) replace element-wise logit tolerances.

When stage two fails, localise the first divergent tensor. Marking every tensor as an output (`'*'`, which replaced the older `mark all` in Polygraphy 0.50) compares the backends layer by layer, at the cost of disabling most fusions in the TensorRT build, so it localises numerics and says nothing about the fused engine's performance. When the failure only appears in the fused engine, `polygraphy debug reduce` bisects the graph to the smallest subgraph that still fails the check command; fold constants first, as its documentation recommends, so that the bisection works on the graph TensorRT sees. Use a Polygraphy release that supports TensorRT 11 (0.50 or later, and 0.53 or later for `inspect capability`); with TensorRT 11 Polygraphy always builds strongly typed networks and rejects its own `--fp16`, `--int8` and calibration options.

```bash
polygraphy run resnet50.int8.onnx --onnxrt --trt --onnx-outputs '*' --trt-outputs '*' \
    --atol 5e-2 --rtol 5e-2 --data-loader-script calib_loader.py
polygraphy surgeon sanitize resnet50.int8.onnx --fold-constants -o folded.onnx
polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --check polygraphy run polygraphy_debug.onnx --onnxrt --trt --atol 5e-2 --rtol 5e-2
```

Preprocessing differences cause more "quantization failures" than quantization does, and they appear in stage three as a deployed model worse than its simulation with no numerical difference in stage two. Before investigating the quantized numerics, check that calibration, evaluation and serving share these properties:

- normalization mean and standard deviation;
- channel order (OpenCV loads BGR, torchvision expects RGB);
- value range (\\([0, 1]\\) after dividing by 255, or \\([0, 255]\\));
- resize interpolation, crop and letterboxing, and their order;
- memory layout (NCHW from a PyTorch export, never NHWC from an image library);
- input data type (FP32 or FP16 as the engine expects, never UINT8 pixels).

### Profiling Engines

`trtexec --dumpProfile` prints per-layer times of a built engine, and `--exportLayerInfo` (with an engine built at detailed profiling verbosity) writes, for each fused layer, its name, which lists the ONNX nodes fused into it, the selected tactic, and the format and data type of every input and output. Read the layer information in three passes. First, count layers whose inputs are INT8 or FP8 where the Q/DQ graph says they should be; a GEMM or convolution with FP16 inputs behind a Q/DQ pair is a fusion that failed. Second, find standalone reformat, quantize, dequantize or scale layers; each is a tensor round trip through memory that the fused graph should not have, and their share of total time measures the Fusion Loss. Third, check the tactic names: tensor-core kernels carry names with `xmma`, `hmma`, `imma`, `gemm` or `sm90`/`sm100` CUTLASS prefixes and Myelin-generated fused kernels, while generic or CUDA-core fallbacks show the layer ran outside the tensor cores, usually because of an alignment or type rule.

Reformats have four causes, each with its own fix. A precision boundary in the middle of a fusible chain is fixed by moving or removing the Q/DQ pair, or by keeping contiguous regions in one precision. A layout disagreement between adjacent kernels, such as a plugin that accepts only linear NCHW next to tensor-core kernels that prefer channel-blocked layouts, is fixed by widening the plugin's supported formats. A Q/DQ pair on a tensor TensorRT cannot propagate through, such as the output of an unsupported operator, is fixed in the graph. A conversion at the engine's own inputs and outputs is expected: the engine quantizes FP32 input once and dequantizes the result once, and this cost belongs to the model. Reformat time under about 5% of the total is normal; above 10% it is worth the investigation.

Nsight Systems shows what the per-layer profile hides: gaps between kernels, host-side overhead, memory copies and overlap between streams. Capture a timeline of the benchmark run and print the kernel summary:

```bash
nsys profile --trace=cuda,nvtx,osrt -o int8_profile \
    trtexec --loadEngine=resnet50.int8.plan --shapes=input:16x3x224x224 --duration=5
nsys stats --report cuda_gpu_kern_sum int8_profile.nsys-rep
ncu --set full -k regex:gemm --launch-count 5 -o gemm_kernels \
    trtexec --loadEngine=resnet50.int8.plan --shapes=input:16x3x224x224 --iterations=10
```

The `ncu` capture profiles individual kernels: achieved DRAM bandwidth against the GPU's peak tells whether a quantized GEMM is memory-bound, as weight-only kernels at small batch should be, and tensor-pipe utilization tells whether a compute-bound kernel uses the INT8 or FP8 rate it should. A W4A16 GEMM at batch 1 that reaches 85% of peak bandwidth is already as fast as its bytes allow; the same kernel at batch 256 with low tensor-pipe utilization is spending its time unpacking weights, which is the Dequantization Overhead of Chapter 20 and the signal to move compute-bound traffic to FP8 W8A8.

### Failure Patterns on the NVIDIA Stack

Table 26.5 maps the symptoms seen on NVIDIA deployments onto Chapter 16's canonical patterns, with the check that confirms each and the fix that the stack offers. Chapter 24's table of LLM-specific symptoms applies to TensorRT-LLM unchanged and is not repeated here.

| Symptom | Pattern | Confirming check | Fix on the NVIDIA stack |
|---|---|---|---|
| Engine accuracy matches the simulated model, both below budget; activation ranges set by a few large values | Resolution Collapse | Outlier ratio of the failing layer's input (Chapter 13); Q/DQ scale far above its neighbours | SmoothQuant (`INT8_SMOOTHQUANT_CFG`); FP8 on Ada or later; that layer excluded from quantization |
| Accuracy loss after switching to entropy calibration; rare large activations saturate | Tail Clipping | Saturation rate at the layer's Q node on calibration data | `max` calibration for that tensor; percentile or MSE search in PyTorch PTQ |
| Simulated accuracy good on calibration data, worse on production traffic | Calibration Drift | Range-exceedance test (Chapter 12) on logged production inputs | Recalibrate on production samples; rebuild the engine |
| Deployed worse than simulated; Polygraphy stage two passes | Implementation bug in preprocessing (not a quantization pattern) | Preprocessing checklist; compare client tensors with calibration tensors | One shared preprocessing function |
| Deployed worse than simulated; Polygraphy stage two fails at a merge or concat | Merge Scale Mismatch | Per-tensor diff at the add or concat; input scales differ | Shared scale for both branches in the Q/DQ graph (Chapter 9) |
| Q/DQ graph calibrated on a model whose structure differs from the exported one (BN unfolded, different fusion) | Graph Mismatch | Compare quantizer names in the ModelOpt summary with ONNX node names | Fold and fuse before calibration (Chapter 10); re-export |
| NaN or Inf in FP16 or FP8 regions | Numerical Overflow | Polygraphy per-tensor outputs; FP16 values beyond 65,504; FP8 scale spikes | Keep the layer in FP32 or BF16 (AutoCast exclusion); saturating casts; recalibrated FP8 scales |
| Quantized engine no faster than FP16; standalone quantize, dequantize or reformat layers in the layer info | Fusion Loss | `--exportLayerInfo` layer formats; reformat share of `--dumpProfile` time | Move Q/DQ to fusible boundaries; widen plugin formats |
| Layer expected in INT8 runs in FP16 or FP32 (TensorRT 10.x weakly typed builds, Torch-TensorRT fallback segments) | Silent Fallback | Layer info data types; Torch-TensorRT partition summary | Strongly typed build; supported operators; check partition |
| INT4 or NVFP4 weights slower than FP8 at high batch | Dequantization Overhead | `ncu` tensor-pipe utilization versus batch size | FP8 W8A8 or W4A8 for compute-bound serving (Chapter 24) |
| Quantized scheme no faster than BF16 on an older GPU (FP8 stored, executed in BF16) | Silent Fallback | Table 26.1 and the kernel names in an Nsight trace | The scheme native to that generation (Table 26.4) |

*Table 26.5 — NVIDIA deployment symptoms mapped to Chapter 16's failure patterns.*

The table follows the diagnostic order: the first three rows are quantization error, found in the gap between float and simulated models; the next four are implementation and graph problems, found in the gap between simulated and deployed models; the last four are runtime patterns, found in the profile. A Q/DQ scale review before building catches several rows early. Listing 26.7 scans a Q/DQ ONNX graph for the scale values that signal a broken calibration.

```python
import numpy as np
import onnx
from onnx import numpy_helper

def audit_qdq_scales(path, tiny=1e-8, ratio=100.0):
    """Report Q/DQ scales that are zero, non-finite, tiny, or far above the activation median."""
    g = onnx.load(path).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    scales, acts = {}, []
    for n in g.node:
        if n.op_type == "QuantizeLinear" and n.input[1] in init:
            scales[n.name] = init[n.input[1]].astype(np.float64).ravel()
            if n.input[0] not in init and scales[n.name].size == 1:
                acts.append(float(scales[n.name][0]))          # activation, not weight
    if not acts:
        print("no activation scales in initializers (Constant nodes?)"); return
    med = np.median(acts)
    for name, s in scales.items():
        if not np.all(np.isfinite(s)):   print(f"{name}: non-finite scale (overflow in calibration)")
        elif np.any(s == 0):             print(f"{name}: zero scale (calibrator saw no data)")
        elif s.max() < tiny:             print(f"{name}: tiny scale {s.max():.2e} (near-constant tensor)")
        elif s.size == 1 and s[0] > ratio * med:
            print(f"{name}: scale {s[0]:.3g} is {s[0] / med:.0f}x the activation median (outlier range)")
    if len(acts) > 1 and len(set(acts)) == 1:
        print("all activation scales identical: calibration loop did not run on varied inputs")
```

*Listing 26.7 — Auditing the scales of a Q/DQ ONNX graph before building. Full code: `code/ch26/audit_qdq_scales.py`.*

A per-tensor activation scale a hundred times its neighbours is the signature of an outlier-dominated range, the precondition for Resolution Collapse, and identifies the layer to check first. A zero or identical set of scales means the calibration loop never ran on real data, and a non-finite scale means an activation overflowed during calibration. Each of these is cheaper to find in the ONNX file than in the engine's accuracy.

### Environment and Build Failures

Many failures on the stack are configuration errors that never reach the numerics. Table 26.6 collects them.

| Symptom | Cause | Fix |
|---|---|---|
| `nvidia-smi` fails on the host | Driver missing or mismatched after a kernel update | Reinstall the driver; check `lsmod \| grep nvidia` |
| `docker run --gpus all` fails with "could not select device driver" | NVIDIA Container Toolkit missing or Docker not restarted | Install the toolkit, run `nvidia-ctk runtime configure`, restart Docker |
| `unauthorized` when pulling from `nvcr.io` | No NGC login | `docker login nvcr.io` with user `$oauthtoken` and an NGC API key |
| CUDA "insufficient driver" in the container | Host driver older than the container's CUDA | Upgrade the driver or use an older container release |
| ONNX parse error naming an operator or opset | Unsupported operator or opset | Re-export with a supported opset; operator remedies in "Unsupported Operators and Plugins" |
| trtexec exits on `--fp16`, `--int8` or `--calib` | TensorRT 11 removed weak-typing options | Table 26.3 |
| Engine deserialization fails | Engine built with another TensorRT version or for another compute capability | Rebuild in the serving container on the target GPU, or use compatibility options |
| Plugin creator not found at load | Plugin library not loaded or built against another TensorRT | Load with `--dynamicPlugins` or `LD_PRELOAD`; rebuild the plugin for the engine's version |
| Triton model `UNAVAILABLE` | I/O name, type or shape mismatch; batch above the profile maximum | Compare `config.pbtxt` with the engine's I/O tensors and profile |
| Requests rejected for shape | Engine built without a dynamic profile, or shape outside it | Rebuild with `--minShapes`/`--optShapes`/`--maxShapes` |

*Table 26.6 — Environment, build and serving errors on the NVIDIA stack.*

The first five rows concern the host and container and are settled once per machine image. The last four have one root: the engine is a compiled artifact tied to a TensorRT version, a GPU architecture and a shape range, and every component that loads it must agree with all three.

## Production Concerns

### Engine Portability

An engine is specific to the GPU architecture and the TensorRT version that built it. Fleets with several GPU types or rolling upgrades have four options, compared in Table 26.7.

| Strategy | Build option | Runs on | Cost |
|---|---|---|---|
| Rebuild per target (default) | None | Same compute capability, same TensorRT version | One build per GPU type and TensorRT version |
| Same-compute-capability compatibility | `--hardwareCompatibilityLevel=sameComputeCapability` (TensorRT 10.9 and later) | Any GPU with the build GPU's compute capability | Small; better than `ampere+` |
| Cross-generation compatibility | `--hardwareCompatibilityLevel=ampere+` | Any GPU of compute capability 8.0 or newer | Restricts tactics; measurable throughput loss |
| Version compatibility | `--versionCompatible` | Newer TensorRT runtimes of the same major version; a TensorRT 10 engine on the TensorRT 11 runtime | Larger plans (a runtime copy per plan, or the lean runtime); loading requires marking the engine trusted |

*Table 26.7 — Engine portability options.*

Start with a rebuild per target, because CI builds are cheap compared with the throughput lost to generic kernels. Use the compatibility levels when the fleet changes faster than the build pipeline, and measure their cost on the real workload. Version-compatible engines embed or load a lean runtime and execute code from the plan, which is why TensorRT requires the application to mark them trusted; treat that as a security boundary and load only engines produced by the pipeline.

Large engines can also separate structure from weights. `--stripWeights` builds a plan without the refittable weights, and the runtime refits them from the original ONNX file (through the ONNX parser's refitter) at load time; the plan shrinks to a small fraction of its size, and one plan serves several fine-tuned weight sets of the same architecture. Refitting a quantized engine requires weights quantized with the same scales structure, so refit only with checkpoints produced by the same recipe.

### Reproducibility and CI

Treat the engine as a build output whose inputs are all versioned. The inputs are the ONNX file (which carries the quantization), the container tag, the GPU type, the build script with its profiles and memory limits, and the timing cache. Store the engine, timing cache, ModelOpt configuration, calibration-set manifest, layer information and validation results as artifacts of one build, and rebuild on any change to the weights, the calibration data or recipe, the container tag or the target GPU. A hash of every approved engine (`sha256sum model.plan > model.plan.sha256`, verified with `sha256sum -c` before deployment) and a read-only model repository keep a different engine from reaching production unnoticed. Tactic selection depends on timings, so two builds without a shared timing cache can pick different kernels and differ in the last bits of their outputs; the timing cache removes that variation and makes bit-level regression tests on engines meaningful.

### Service Objectives and Observability

Set the objectives before tuning: P50 and P99 latency and throughput per GPU for CNN services; time to first token, inter-token latency, P99 of both, and output tokens per second per GPU for LLM services. Tune one setting at a time against them, using `perf_analyzer` for Triton models and `trtllm-bench` for TensorRT-LLM, with the knobs described earlier: queue delay, preferred batch sizes and instance count for engines; `max_num_tokens`, `max_batch_size`, the KV memory fraction and the parallelism degree for LLMs. Several services that each underuse a GPU can share it through Multi-Instance GPU partitions on A100, H100 and Blackwell data-centre parts (list the profiles with `nvidia-smi mig -lgip` and create instances with `nvidia-smi mig -cgi <profiles> -C`), and each partition gets its own engine, built on that partition's GPU type.

In production, watch the metrics that distinguish the failure patterns. Triton's Prometheus endpoint on port 8002 exports `nv_inference_request_success` and `nv_inference_request_failure`, queue time (`nv_inference_queue_duration_us`) and compute time (`nv_inference_compute_infer_duration_us`): queue time well above compute time calls for more instances or GPUs, compute time above expectation calls for the profiler. `trtllm-serve` exposes iteration statistics on `/metrics` when `enable_iter_perf_stats` is set, including KV-cache block usage; a cache pool near full is the precursor of request queuing and preemption. DCGM or `nvidia-smi` supplies GPU utilization and memory. Accuracy needs monitoring too: Calibration Drift develops after deployment, so log a sample of production inputs, rerun the range-exceedance test of Chapter 12 on them periodically, and recalibrate when the exceedance rate grows.

### Production Readiness Checklist

Before declaring a quantized NVIDIA deployment ready, confirm each item:

1. The container tag is pinned, and the engine was built in the serving image on the target GPU type.
2. The quantization lives in the artifact: a Q/DQ ONNX graph built strongly typed, or a ModelOpt checkpoint with its `hf_quant_config.json`. A remaining TensorRT 10 implicit build stores its calibration cache with the graph that produced it.
3. The Q/DQ scale audit (Listing 26.7) reports no zero, non-finite or identical scales.
4. Polygraphy stages one and two pass with real preprocessed inputs, and the engine's task metric matches the simulated model's within the budget; LLMs pass next-token KL, task suites and position-bucketed long-context checks (Chapters 22 and 24).
5. The layer information shows quantized inputs on every intended GEMM and convolution, and reformat time is below about 5% of the total.
6. Optimization profiles cover production shapes, and the serving configuration's batch limits match them.
7. The Triton parity check (Listing 26.5) passes, and the model loads as `READY` from a read-only repository.
8. The engine hash, timing cache, layer information, recipe and calibration manifest are stored as build artifacts.
9. Service objectives are set and measured; dashboards show queue and compute time, failures, KV-cache usage and GPU memory.
10. A production-input sample is logged for drift checks and recalibration.

## Summary

NVIDIA's stack divides the work of quantized deployment between a producer and an executor. ModelOpt makes every numerical decision: it inserts and calibrates quantizers, runs SmoothQuant, AWQ and QAT, and exports either an ONNX graph with Q/DQ nodes and explicit FP16 regions or a unified Hugging Face checkpoint with per-layer formats and KV-cache scales. TensorRT 11 compiles strongly typed graphs only, having removed implicit calibration and every precision flag, so the Q/DQ graph fully determines an engine's numerics and the builder chooses kernels, layouts and fusions. TensorRT-LLM, now a PyTorch-based runtime with no engine build, loads ModelOpt checkpoints through the LLM API and adds in-flight batching and a paged, quantized KV cache. Triton serves both, with dynamic batching for engines and the `llmapi` model for LLMs.

The hardware decides which recipes exist. INT8 tensor cores run on every supported generation from Turing, FP8 begins at Ada, and Blackwell applies NVFP4 and MX block scales in hardware, while mixed-input kernels carry INT4 and NVFP4 weights to older parts at weight-only speed. TensorRT lowers Q/DQ by propagating the nodes to GEMM and convolution boundaries and fusing them into kernel inputs and requantizing epilogues, so Q/DQ placement decides whether a quantized engine fuses or pays for reformats. For LLMs, the support matrix reproduces Chapter 24's choices: FP8 W8A8 with an FP8 cache on Hopper, NVFP4 on Blackwell, W4A16 on Ampere.

Validation follows Chapter 16's order with the stack's own tools: the simulated model's accuracy as the reference, Polygraphy to separate export, compiler and quantization differences, layer information and Nsight to find Fusion Loss and Dequantization Overhead, and the preprocessing checklist and scale audit to catch the errors that masquerade as quantization failures. In production, engines are compiled artifacts tied to a TensorRT version, a GPU architecture and a shape range, and pinned containers, timing caches, compatibility options and drift monitoring keep them reproducible. This chapter completes the book's path from the representation of a single number to a served model; Appendix A maps the mechanisms onto the wider landscape of tools and runtimes, Appendix B walks a CNN-MLP and an LLM layer through the full pipeline end to end, and Appendices C and D collect the notation and the glossary.

## Further Reading

- NVIDIA. (2026). *TensorRT Developer Guide: Working with Quantized Types and Quantization Workflows*. Documentation.
- NVIDIA. (2026). *TensorRT Migration Guide: Migrating from TensorRT 10.x to 11.x (Python API and trtexec)*. Documentation.
- NVIDIA. (2026). *TensorRT Support Matrix and Engine Compatibility*. Documentation.
- NVIDIA. (2026). *TensorRT 11 Release Notes*. Documentation.
- NVIDIA. (2026). *NVIDIA Model Optimizer: Quantization, ONNX Quantization, AutoCast and Unified Hugging Face Checkpoint Guides*. Documentation.
- NVIDIA. (2026). *TensorRT-LLM: Quantization, trtllm-serve and Migration Guide for the Removed TensorRT Backend*. Documentation.
- NVIDIA. (2026). *Triton Inference Server: Model Configuration, TensorRT Backend and Deploying an LLM with Triton and TensorRT-LLM*. Documentation.
- NVIDIA. (2026). *Polygraphy, Nsight Systems and Nsight Compute User Guides*. Documentation.
- PyTorch. (2026). *Torch-TensorRT: Post-Training Quantization Examples*. Documentation.
- Wu, H., Judd, P., Zhang, X., Isaev, M., and Micikevicius, P. (2020). *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*. arXiv:2004.09602.
- Mishra, A., Latorre, J. A., Pool, J., et al. (2021). *Accelerating Sparse Deep Neural Networks*. arXiv:2104.08378.
- Micikevicius, P., et al. (2022). *FP8 Formats for Deep Learning*. arXiv:2209.05433.
- Kwon, W., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023.
- Yu, G.-I., et al. (2022). *Orca: A Distributed Serving System for Transformer-Based Generative Models*. OSDI 2022.
