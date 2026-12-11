# Chapter 25: Qualcomm Quantization and Deployment

Chapter 24 chose quantization schemes from three questions: what limits the workload, what the target executes natively and how much accuracy the application can give up. Its phone-class NPU example proposes INT4 block-wise weights, INT16 activations and an 8-bit KV cache, compiled ahead of time with separate prefill and decode graphs. This chapter follows those choices through the Hexagon NPU and Qualcomm's deployment toolchain; the exact support is target- and release-dependent.

The software stack and hardware model constrain each quantization decision. AIMET produces encodings; QAIRT converts them into context binaries; QNN, Qualcomm AI Hub, LiteRT and Genie deploy the result. The profiling and debugging sections show how to read an encodings file and map device symptoms to Chapter 16's failure patterns.

> **Note:** Version scope checked against documentation available in December 2026: QAIRT 2.52.0 (October 31, 2026), AIMET 2.x and the Qualcomm AI Hub Workbench documentation. The SoC table and version-sensitive APIs below use this dated snapshot.

## The Qualcomm AI Stack

Qualcomm's **AI Runtime SDK (QAIRT)** bundles its model converters, accelerator backends and runtime APIs. **Qualcomm AI Engine Direct (QNN)** exposes the HTP, Adreno GPU and CPU through backend libraries and compiles graphs into context binaries. The **Snapdragon Neural Processing Engine (SNPE)** remains in the SDK for existing applications; Qualcomm's QAIRT 2.52 release notes document the unified QAIRT tools alongside the `qnn-` family. Examples here use the QNN commands; consult the release-specific migration guide before switching APIs.

Around QAIRT sit three further components. **AIMET** (AI Model Efficiency Toolkit) is Qualcomm's open-source quantization library for PyTorch and ONNX models; it simulates the NPU's quantization, applies the PTQ and QAT techniques of Part III, and exports an encodings file that the converters consume. **Qualcomm AI Hub** is a hosted service that compiles, quantizes, profiles and runs models on real devices in a device farm, and publishes pre-quantized models through the `qai-hub-models` package. **Genie** is the QAIRT runtime for generative models, which runs prefill and decode graphs, manages the KV cache and sampling, and exposes a C API and a command-line tool. Third-party runtimes reach the same NPU through QNN: LiteRT's Qualcomm AI Engine Direct accelerator, the ExecuTorch QNN backend and the ONNX Runtime QNN execution provider all lower a supported subgraph to the HTP backend (Appendix A).

Table 25.1 summarizes these components and their documented status in
December 2026.

<img src="diagrams/ch25_fig_1.svg" alt="Qualcomm QAIRT deployment pipeline from model quantization to a Hexagon context binary and runtime." style="width:100%; height:auto; display:block;" />
*Figure 25.1 — The QAIRT deployment pipeline. AIMET owns the quantization decisions; the converter, quantizer and context-binary generator turn them into an executable for one Hexagon architecture. Qualcomm AI Hub runs the same pipeline as a hosted service.*

Figure 25.1 traces the conversion from model encodings through the compiled
context binary to runtime.

| Component | Role | Inputs and outputs | Status (December 2026) |
|---|---|---|---|
| QAIRT SDK | Converters, quantizer and backends | Framework → DLC → context | Monthly; 2.52 (Oct. 2026) |
| QNN (AI Engine Direct) | Low-level engine and backends | DLC or context | Ships with QAIRT |
| SNPE | Runtime for existing applications | DLC | Ships with QAIRT; check API guidance |
| AIMET | Quantization simulation; PTQ/QAT | FP32 → ONNX + encodings | Open source; v2 |
| Qualcomm AI Hub | Hosted compile, quantize and profile | Model → DLC, ONNX or LiteRT | Client: `qai-hub` |
| Genie | QAIRT LLM runtime | Context, config and tokenizer | `genie-t2t-run`; C API |

*Table 25.1 — Components of the Qualcomm AI stack.*

The table separates two kinds of artifact. AIMET and the AI Hub quantize job decide the numbers, the scales and bit widths; the converter, quantizer and context-binary generator decide the program that consumes them. Accuracy problems usually originate in the first group, and performance problems in the second.

## The Hexagon NPU Execution Model

### Compute Units and Memory

The Hexagon NPU combines scalar, vector and matrix execution units with shared on-chip memory. Scalar VLIW threads run control code and scalar operators. **HVX** (Hexagon Vector eXtensions) executes 1024-bit (128-byte) SIMD instructions; **HMX** (Hexagon Matrix eXtensions) executes convolution and matrix multiplication. **VTCM** (Vector Tightly Coupled Memory) is software-managed SRAM used to exchange tiles. QAIRT calls the NPU backend **HTP** (Hexagon Tensor Processor).

<img src="diagrams/ch25_fig_2.svg" alt="Hexagon NPU architecture showing DMA, VTCM, HMX, HVX, and scalar threads." style="width:100%; height:auto; display:block;" />
*Figure 25.2 — The Hexagon NPU. The compiler tiles each operator so that its working set fits in VTCM, and DMA streams tiles between DDR and VTCM.*

Figure 25.2 shows the memory and execution units that determine tile
placement. Three properties shape quantized execution. The compiler builds
graphs for fixed input shapes and schedules tiles, VTCM allocations and DMA
transfers; variable sequence lengths therefore use multiple fixed-shape
graphs. Integer requantization uses the fused multiply-and-shift operation
of Chapter 9. Floating-point types and operator placement depend on the
target SoC, QAIRT release and operator; check the supported-operator
documentation and profile the compiled graph before relying on a particular
path. When graph partitioning places an unsupported operator on the CPU,
transfers at the partition boundaries contribute to **Silent Fallback**
(Chapter 16).

### Generations and Data Types

Each Snapdragon generation carries a Hexagon architecture version, and the compiled code is selected by that version. QAIRT identifies a target by its architecture (`dsp_arch`, for example `v75`) and its SoC model ID, and AIMET ships matching simulation configurations named `htp_v73` through `htp_v81` and newer. Table 25.2 records the platform-to-architecture mapping from the October 2026 supported-SoC table.

| Platform | SoC | Hexagon arch | QNN SoC model ID |
|---|---|---|---|
| Snapdragon 865 | SM8250 | V66 | 21 |
| Snapdragon 888 | SM8350 | V68 | 30 |
| Snapdragon 8 Gen 1 | SM8450 | V69 | 36 |
| Snapdragon 8 Gen 2 | SM8550 | V73 | 43 |
| Snapdragon 8 Gen 3 | SM8650 | V75 | 57 |
| Snapdragon 8 Elite | SM8750 | V79 | 69 |
| Snapdragon 8 Elite Gen 5 | SM8850 | V81 | 87 |
| Snapdragon X Elite (compute) | SC8380XP | V73 | 60 |
| Snapdragon X2 Elite Extreme (compute) | SC8480XP | V81 | 88 |

*Table 25.2 — Hexagon architecture by Snapdragon platform, from the QAIRT 2.52 supported-SoC table (October 2026).*

Operator data types vary by HTP generation, operator and SDK release. Qualcomm's product documentation lists INT4, INT8, INT16 and FP16 for Snapdragon 8 Gen 3, while the HTP backend documentation describes additional operator- and target-specific constraints. The QAIRT HTP examples expose a per-graph VTCM budget through `vtcm_mb`; this setting is a compiler configuration, not a measurement of physical capacity. Profile the compiled model to measure its behavior.

### What the Envelope Implies for Quantization

Chapter 7 showed that a nonzero weight zero-point adds a correction term proportional to the sum of the input codes, which must be computed at run time. Symmetric weights remove it, and the remaining activation zero-point term folds into the INT32 bias at compile time. Qualcomm's HTP configuration examples and QNN quantization schema support symmetric weight encodings and asymmetric activation encodings; exact granularity and allowed combinations depend on the operator configuration. Chapter 4 showed why asymmetric activations matter for one-sided tensors such as ReLU, softmax and SiLU outputs. Check the target configuration and operator documentation before assuming a signedness or per-channel scheme.

Qualcomm's naming follows Chapter 17's WxAy notation: **A16** means 16-bit integer activations. W8A16 pairs INT8 weights with UINT16 activations; W4A16 pairs INT4 weights with 16-bit integer activations. Across the same real interval, UINT16 offers about 257 times finer steps than UINT8. The throughput effect depends on the selected operator and kernel, so profile the target before promoting a layer. Mixed-precision assignments can combine UINT8 or UINT16 activations with INT4, INT8 or supported INT16 weights; each precision boundary adds conversion work (Chapter 11).

## Producing Encodings with AIMET

AIMET turns an FP32 model into two artifacts: the model graph and an **encodings file** that records the scale, offset and bit width of every quantized tensor. It runs on a workstation GPU with the training framework, and its central object is the **QuantizationSimModel**, or QuantSim, a copy of the model with fake-quantization nodes (Chapter 14) at every boundary the target quantizes. Install it with `pip install aimet-torch` or `pip install aimet-onnx`; the 2.x series supports PyTorch and ONNX, and the TensorFlow variant belongs to the 1.x line. The project lives at `github.com/qualcomm/aimet`, the successor to the earlier `quic/aimet` location.

### QuantSim and Target Configurations

The QuantSim constructor takes the model, a dummy input for tracing, a quantization scheme, default bit widths and a configuration file: `QuantizationSimModel(model, dummy_input, quant_scheme, default_output_bw=8, default_param_bw=8, in_place=False, config_file=None, default_data_type=QuantizationDataType.int)`. The configuration file states the target's rules: which operators are fused before quantization (Chapter 10), which tensors receive quantizers, whether weights are symmetric and per-channel, and which data types are legal. AIMET accepts aliases for the HTP generations (`htp_v73`, `htp_v75`, `htp_v79`, `htp_v81` and later) so the simulation matches the compiler's fusion and quantizer placement. A QuantSim built with the default configuration and deployed to HTP measured a different graph, the **Graph Mismatch** pattern.

The quantization scheme chooses the observer of Chapter 12. AIMET's names come from its TensorFlow heritage and apply to every framework. `post_training_tf` is the MinMax observer. `post_training_tf_enhanced`, the default, searches candidate ranges for the one that minimizes quantization noise, an MSE-style search that clips outliers when doing so lowers the total error. `post_training_percentile` clips at a percentile. Weights are frozen by the same observers when `compute_encodings` runs; activations are observed over the calibration batches that the forward-pass callback feeds through the simulated model.

### PTQ Techniques

AIMET implements the PTQ techniques of Chapter 13 as functions that act on the model or the QuantSim. **Cross-layer equalization** (`aimet_torch.cross_layer_equalization.equalize_model(model, input_shapes=None, dummy_input=None)`) folds batch norms, rescales consecutive layers in place and absorbs high biases; it needs no data and helps CNNs with depthwise convolutions most. **AdaRound** (`Adaround.apply_adaround` with `AdaroundParameters(data_loader, num_batches, default_num_iterations)`) learns the rounding direction of each weight against the layer's output on calibration data, and writes the resulting parameter encodings to disk; its default parameter bit width is 4, so pass `default_param_bw=8` for an INT8 model. **Sequential MSE** (`aimet_torch.seq_mse.apply_seq_mse(sim, data_loader, num_candidates=20)`) searches each layer's weight-scale candidates for the one that minimizes the layer's output error, using inputs produced by the already-quantized preceding layers; it is cheaper than AdaRound and is the default weight technique in Qualcomm's LLM recipes. **QAT** trains `sim.model` directly, since the fake-quant nodes pass gradients through the straight-through estimator of Chapter 14.

The order follows the escalation ladder of Chapter 24: fold and equalize the float model, build the QuantSim with the target configuration, set weight encodings with Sequential MSE or AdaRound, calibrate activations, evaluate, and fine-tune only if the gap persists. Listing 25.1 implements the PTQ part for a CNN targeting Snapdragon 8 Gen 3.

```python
import itertools, torch
from aimet_torch import QuantizationSimModel
from aimet_torch.common.defs import QuantScheme
from aimet_torch.cross_layer_equalization import equalize_model
from aimet_torch.seq_mse import apply_seq_mse

dummy = torch.randn(1, 3, 224, 224)
model = load_fp32_model().eval()
equalize_model(model, dummy_input=dummy)         # BN fold + CLE, in place

sim = QuantizationSimModel(model, dummy_input=dummy,
                           quant_scheme=QuantScheme.post_training_tf_enhanced,
                           default_param_bw=8, default_output_bw=8,
                           config_file="htp_v75")  # Snapdragon 8 Gen 3 rules
apply_seq_mse(sim=sim, data_loader=calib_loader, num_candidates=20)

def calibrate(m):                                 # activation observers
    with torch.no_grad():
        for x, _ in itertools.islice(calib_loader, 64):
            m(x)

sim.compute_encodings(calibrate)
print("QuantSim top-1:", evaluate(sim.model, val_loader))
sim.onnx.export(args=(dummy,), f="export/net.onnx", input_names=["image"],
                output_names=["logits"], encoding_version="1.0.0")
```

*Listing 25.1 — AIMET PTQ for an HTP V75 target: CLE, a QuantSim with the target configuration, Sequential MSE weight encodings, activation calibration and ONNX export with encodings. Full code: `code/ch25/aimet_ptq.py`.*

The export writes the ONNX graph and its encodings; the older `sim.export(path, filename_prefix, dummy_input)` is deprecated in favor of `sim.onnx.export`. The QuantSim accuracy printed before export is the "simulated" leg of Chapter 16's three-way comparison, and the deployment must later be checked against it.

### Sensitivity and Mixed Precision

When the simulated accuracy falls short, localize before escalating. Chapter 16's per-layer SQNR diffing works unchanged on a QuantSim, because every quantizer in `sim.model` is a module that can be disabled. AIMET packages the same analysis as QuantAnalyzer, which reports per-layer sensitivity with weights or activations quantized in isolation, along with per-layer encoding ranges. A **Concentrated Sensitivity** profile, a few layers carrying most of the loss, is fixed by promoting those layers' activations to 16 bits or, on SoCs that support A16W16, their weights to INT16, and AIMET's automatic mixed precision searches such assignments against an accuracy target using the sensitivity method of Chapter 15. INT16 weights must be symmetric and, because of a Hexagon hardware limit, span codes −32,768 to 32,639 (0x8000 to 0x7F7F), which the quantizer's `--restrict_quantization_steps "-0x8000 0x7F7F"` option enforces. A **Broad Sensitivity** profile points to QAT, or for transformers to the outlier transforms of Chapter 18, applied to the float model before the QuantSim is built so the encodings describe the transformed weights.

### Block-Wise INT4 Weights: LPBQ

Chapter 20 showed that per-channel INT4 is too coarse for transformer weight rows and that group-wise scales fix it. The HTP kernels, however, are built for per-channel weight scales. Qualcomm's **low-power blockwise quantization (LPBQ)** bridges the two, as Chapter 24 outlined. Each block of \\(B\\) input elements in an output row gets its own scale, and LPBQ constrains that scale to a small integer multiple of one floating-point per-channel scale:

\\[ S_{n,j} = s_{n,j}\, \sigma_n, \qquad s_{n,j} \in \{1, 2, \dots\}, \\]

where \\(\sigma_n\\) is the per-channel scale of output row \\(n\\), \\(s_{n,j}\\) the small unsigned integer scale of block \\(j\\), \\(b\\) the stored weight bit width (4) and \\(b_d\\) the "decompressed" bit width (8). Multiplying a 4-bit code by \\(s_{n,j}\\) yields a code on the 8-bit grid of scale \\(\sigma_n\\); for the product to stay on that grid, \\(s_{n,j}\\) is at most \\(2^{b_d - b} = 16\\), and the block with the largest range sets \\(\sigma_n\\). The kernel therefore expands the INT4 block to INT8 with an integer multiply and runs the existing per-channel INT8 datapath. The storage cost is one small integer per block plus one float per row, close to the group-wise metadata of Chapter 5.

Listing 25.2 configures LPBQ on every linear layer of a decoder model with blocks of 64 inputs, 16-bit activations and the V81 configuration, then sets weight encodings with Sequential MSE.

```python
import torch
from aimet_torch import QuantizationSimModel
from aimet_torch.common.defs import QuantScheme
from aimet_torch.quantsim.config_utils import (
    set_grouped_blockwise_quantization_for_weights)
from aimet_torch.seq_mse import apply_seq_mse

sim = QuantizationSimModel(llm, dummy_input=dummy_inputs,
                           quant_scheme=QuantScheme.post_training_tf,
                           default_param_bw=8, default_output_bw=16,
                           config_file="htp_v81")   # Snapdragon 8 Elite Gen 5
set_grouped_blockwise_quantization_for_weights(
    sim=sim, arg=[torch.nn.Linear], bitwidth=4, symmetric=True,
    decompressed_bw=8, block_size=64, block_grouping=-1)

apply_seq_mse(sim=sim, data_loader=calib_loader, num_candidates=20)
sim.compute_encodings(run_calibration)              # activation ranges
sim.onnx.export(args=dummy_inputs, f="export/decoder.onnx",
                encoding_version="1.0.0")           # LPBQ needs >= 1.0.0
```

*Listing 25.2 — LPBQ INT4 weights with INT16 activations for a decoder model. `block_grouping=-1` groups all blocks of a row under one per-channel scale. Full code: `code/ch25/aimet_lpbq.py`.*

The block size must divide the input dimension, blocks span input channels only, and blockwise quantizers apply to weights only. Exclude the LM head and the embedding from the INT4 configuration when Chapter 24's budget keeps them at INT8; the function can be called several times with different module lists and settings.

### The Encodings File

The encodings file is the quantization contract of Chapter 4 in serialized form: for every tensor, its data type, bit width, symmetry, scale and offset. The 1.0.0 schema, which blockwise and LPBQ encodings require, stores two lists, `activation_encodings` and `param_encodings`, each entry keyed by tensor name with an encoding type (`enc_type`: `PER_TENSOR`, `PER_CHANNEL`, `PER_BLOCK` or `LPBQ`). QNN stores the zero-point as an **offset** of opposite sign, so a tensor with zero-point \\(Z\\) has `offset` \\(= -Z\\) and \\(\hat r = S(q + \text{offset})\\); a UINT16 activation carries its offset in exactly the same way. The running activation of Part I, the range \\([-2.3, 5.1]\\) in UINT8, appears as follows next to a per-channel weight.

```text
{ "version": "1.0.0",
  "activation_encodings": [
    { "name": "linear1.output", "dtype": "INT", "enc_type": "PER_TENSOR",
      "bw": 8, "is_sym": false, "scale": [0.0290196], "offset": [-79] } ],
  "param_encodings": [
    { "name": "linear1.weight", "dtype": "INT", "enc_type": "PER_CHANNEL",
      "bw": 8, "is_sym": true, "scale": [0.0061, 0.0048, ...],
      "offset": [-128, -128, ...] } ] }
```

Exporters differ in how they write the offset of a symmetric 8-bit weight. QNN's quantization documentation gives per-channel weights an offset of \\(-2^{b-1}\\), −128 for 8 bits, describing the signed codes as unsigned codes shifted by 128; other exporters write 0 with signed codes. Both forms place the real value 0 on a code. LPBQ entries add `block_size`, `compressed_bw` and `per_block_int_scale`, and their effective block scale is `per_block_int_scale` times the per-channel float scale. Older pipelines produce the 0.6.1 schema, a dictionary keyed by tensor name with `min`, `max`, `scale`, `offset`, `bitwidth` and `is_symmetric` fields; the converters read both.

Table 25.3 summarizes the encoding fields used in the example and the checks they enable.

| Field | Meaning | Check |
|---|---|---|
| `bw` / `bitwidth` | Code width: 4, 8 or 16 | Confirm 16-bit entries match promoted layers |
| `is_sym` | Symmetric (zero-point at 0) | Weights true; one-sided activations false |
| `scale` | Step size \\(S\\), per channel or block | Check for a 10× jump vs. neighbors |
| `offset` | \\(-Z\\) | ReLU/softmax activations: 0; symmetric weights: −128 or 0 |
| `enc_type` | Granularity | `PER_CHANNEL` or `LPBQ` for weights the kernel expects per-channel |
| `min`, `max` (0.6.1) | Range covered by the scale | Wide range, near-zero values: Resolution Collapse |

*Table 25.3 — Encodings fields and what to check in each.*

Reading the file is the fastest accuracy triage on this stack. A symmetric encoding on a ReLU output wastes half the codes (Chapter 4); a scale that jumps by an order of magnitude between adjacent layers marks an outlier range that stretches the grid, **Resolution Collapse**; and a tensor present in the deployed graph but missing from the file will be calibrated by the quantizer from whatever input list it receives, which is where a **Graph Mismatch** most often hides.

## Converting and Compiling

### The Converter and Quantizer

The QAIRT converters translate a framework model into a **DLC** (Deep Learning Container), the serialized graph format shared by QNN and SNPE. `qairt-converter` accepts ONNX, PyTorch, TensorFlow and TFLite inputs; the framework-specific `qnn-onnx-converter` and its siblings remain in the SDK and emit QNN C++ model sources that `qnn-model-lib-generator` compiles into a model library, a path the unified QAIRT API no longer accepts. `qairt-quantizer` then turns a float DLC into a quantized one. Convert an AIMET export by passing its encodings as overrides, which pin every listed tensor's encoding, then run the quantizer, which applies them and calibrates any tensor the file leaves out from the `--input_list` samples. When the encodings are complete, `--enable_float_fallback` replaces the input list: the quantizer propagates encodings across range-preserving operators and leaves any tensor still without one in floating point.

```bash
qairt-converter --input_network export/net.onnx \
    --quantization_overrides export/net.encodings \
    --output_path build/net_float.dlc
qairt-quantizer --input_dlc build/net_float.dlc \
    --input_list calib/input_list.txt \
    --output_dlc build/net_quant.dlc
```

The QAIRT 2.52 quantizer documentation describes a converter-based PTQ path. Without overrides, it observes activation ranges on the input list and quantizes the graph; `--act_bitwidth`, `--weights_bitwidth`, `--bias_bitwidth` and `--use_per_channel_quantization` select the scheme, while `--act_quantizer_calibration` and `--param_quantizer_calibration` select documented observers (Chapter 12). The input list is a text file of raw tensor files, one inference per line, using the deployed layout and preprocessing. For workflows needing CLE, AdaRound, Sequential MSE, sensitivity analysis or QAT, AIMET provides additional documented APIs; this is a distinction between the two tools, not a claim that those methods are unavailable in every QAIRT release. In an illustrative transformer layer whose calibration range is \\([-3, 62]\\) because of one outlier channel, the UINT8 scale is \\(65/255 = 0.255\\), and values in the typical range \\([-3, 3]\\) receive about 24 of the 256 codes, the Resolution Collapse that Chapter 18's transforms address.

### Context Binaries

The context-binary generator compiles a quantized DLC for a selected HTP architecture. It runs on the host, performs graph optimization, operator lowering, tiling and VTCM allocation, and serializes the result, with weights, into a **context binary**. Loading a DLC directly on the device can trigger compilation at load time; use the release-specific deployment guide to choose the appropriate artifact.

```bash
qnn-context-binary-generator \
    --backend $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
    --model   $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnModelDlc.so \
    --dlc_path build/net_quant.dlc \
    --config_file htp_backend_ext.json \
    --binary_file net_v75 --output_dir build/
```

Target-specific settings travel in a backend-extensions configuration. The top-level file names the HTP extensions library and a backend configuration; the backend configuration holds per-graph options such as `vtcm_mb` and optimization level, plus per-device options such as architecture and SoC model. Use the option names and limits documented for the selected QAIRT release.

```text
htp_backend_ext.json:
{ "backend_extensions": {
    "shared_library_path": "libQnnHtpNetRunExtensions.so",
    "config_file_path": "htp_v75.json" } }

htp_v75.json:
{ "graphs":  [ { "graph_names": ["net_quant"], "vtcm_mb": 8, "O": 3 } ],
  "devices": [ { "dsp_arch": "v75", "soc_model": 57 } ] }
```

A context binary is tied to its Hexagon architecture and, in practice, to the QAIRT version that produced it: the documentation warns that a binary loaded on a different HTP architecture gives indeterminate results, and the on-device runtime libraries should come from the same SDK release as the generator. Two compilation features matter for LLMs. Several graphs can share one context binary, and with **weight sharing** a prefill graph and a decode graph read the same weight buffers, so the binary stores the weights once. Graph switching keeps several graphs in one binary while only the active one occupies memory.

### Custom Operator Packages

An operator that the HTP backend does not implement, such as a model-specific activation or a nonstandard RoPE layout, either fails conversion or falls back. The first remedy is a graph rewrite into supported operators; QAIRT's operator definitions list what each backend supports. When no rewrite exists, an **op package** adds a native kernel. Describe the operator's inputs, outputs, parameters and quantized data types in an XML definition, generate a C++ skeleton with `qnn-op-package-generator`, implement the kernel with HVX intrinsics against the quantized tensors' scales and offsets, and build it with the Hexagon SDK toolchain for the target architecture.

```bash
qnn-op-package-generator -p CustomRoPE.xml -o build/oppkg   # HTP skeleton
make -C build/oppkg        # targets per the generated Makefile (HTP, CPU)
qairt-converter --input_network model.onnx \
    --op_package_config CustomRoPE.xml --output_path build/model.dlc
qnn-context-binary-generator ... \
    --op_packages build/oppkg/<lib>.so:<InterfaceProvider>
```

A custom kernel owns its own numerics. It receives integer codes with their encodings and must requantize its output to the output encoding (Chapter 9); dequantizing to float internally is correct but slow on HVX, and an INT16 intermediate in a long reduction risks **Numerical Overflow**. Register the package at every stage that loads the graph; the `--op_packages` argument pairs the compiled library with its interface-provider function, which the generated skeleton names `<package_name><backend>InterfaceProvider`. A package missing from one stage either fails loudly or leaves the operator on the CPU, so profile after every change to the package.

## Deploying and Running

### Running on a Device with qnn-net-run

`qnn-net-run` executes a DLC or context binary on any backend and writes every output tensor to disk. It is the reference harness for accuracy checks and the first profiler. Push the binary, the backend libraries for the target architecture (`libQnnHtp.so`, the matching `libQnnHtpV75Stub.so` and `libQnnHtpV75Skel.so`) and the input files, then run with the context binary.

```bash
adb push build/net_v75.bin calib \
  $QAIRT_SDK_ROOT/bin/aarch64-android/qnn-net-run /data/local/tmp/net/
adb push $QAIRT_SDK_ROOT/lib/aarch64-android/libQnnHtp*.so /data/local/tmp/net/
adb push $QAIRT_SDK_ROOT/lib/hexagon-v75/unsigned/ \
  libQnnHtpV75Skel.so /data/local/tmp/net/
adb shell "cd /data/local/tmp/net && \
  export LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. && \
  ./qnn-net-run --backend libQnnHtp.so --retrieve_context net_v75.bin \
  --input_list calib/input_list.txt --output_dir out --perf_profile burst"
adb pull /data/local/tmp/net/out device_out/
```

Each inference writes `Result_<i>/<tensor>.raw` files, dequantized to FP32 by default. Running the same input list through the simulated model gives the comparison of Chapter 16, step 3; Listing 25.4 in Section 'The Simulation-to-Device Gap' computes it. A host-side run adds a cheap reference point: the CPU backend executes the float DLC on the x86 workstation, so a wrong output there implicates the conversion, before any HTP numerics are involved.

```bash
qnn-net-run --backend $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnCpu.so \
    --model $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnModelDlc.so \
    --dlc_path build/net_float.dlc \
    --input_list calib/input_list.txt --output_dir host_cpu_out
```

### Application Integration

Production applications link the runtime directly. The QNN C API loads `libQnnHtp.so`, creates a context from the binary (`contextCreateFromBinary`), retrieves the graphs, registers input and output tensors and calls `graphExecute`. The tensors carry their quantization encodings, so the application can feed quantized codes and read quantized outputs, or let thin wrappers convert at the boundary. The unified QAIRT API offers the same operations with a stable ABI and header-only C++ bindings, and it uses DMA-BUF file descriptors for zero-copy buffers shared with the camera or the GPU.

Three higher-level runtimes save that integration work. LiteRT's Qualcomm AI Engine Direct accelerator runs a LiteRT model on the HTP through the CompiledModel API, compiled ahead of time on the host per SoC or on the device at first load; ahead-of-time models ship through Google Play AI Packs, which deliver the right binary per device, with runtime libraries split by Hexagon version (V69 to V81). The older LiteRT QNN delegate remains for existing apps. The ExecuTorch QNN backend lowers PT2E-quantized graphs (Appendix A) through QNN with a quantizer that encodes the HTP rules, and the ONNX Runtime QNN execution provider runs QDQ models and partitions the rest to the CPU. All three inherit the HTP envelope: an operator outside it falls back, and quantization encodings come from their own quantizers unless AIMET encodings are imported.

### Qualcomm AI Hub

Qualcomm AI Hub runs the conversion, quantization, compilation and measurement steps as hosted jobs against real devices. Install the client with `pip install qai-hub` and configure an API token once with `qai-hub configure`. A compile job converts a PyTorch (`torch.export`) or ONNX model for a target runtime (`--target_runtime` of `qnn_dlc`, `onnx` or `tflite`, now produced through LiteRT); a quantize job calibrates an ONNX model to INT8 weights and INT8 or INT16 activations; a link job combines compiled graphs into one weight-shared context binary; and an inference job runs inputs on a farm device and, with `profile=True`, returns per-operator timing and placement. Listing 25.3 runs the full loop.

```python
import numpy as np, torch, qai_hub as hub

device = hub.Device("Samsung Galaxy S25 (Family)")     # Snapdragon 8 Elite
example = torch.randn(1, 3, 224, 224)
exported = torch.export.export(model.eval(), (example,))

onnx_job = hub.submit_compile_job(model=exported, device=device,
    input_specs={"image": (1, 3, 224, 224)}, options="--target_runtime onnx")
quant_job = hub.submit_quantize_job(model=onnx_job.get_target_model(),
    calibration_data={"image": calib_samples},          # list of float32 arrays
    weights_dtype=hub.QuantizeDtype.INT8,
    activations_dtype=hub.QuantizeDtype.INT8)
dlc_job = hub.submit_compile_job(model=quant_job.get_target_model(),
    device=device, options="--target_runtime qnn_dlc --quantize_io")

run = hub.submit_inference_job(model=dlc_job.get_target_model(),
    device=device, inputs={"image": [example.numpy()]}, profile=True)
outputs = run.download_output_data()
profile = run.download_profile()                         # per-op time, unit
```

*Listing 25.3 — AI Hub compile, quantize, compile-to-DLC and profiled inference. The current documentation also shows the same calls as methods of `hub.Client()`. Full code: `code/ch25/ai_hub_loop.py`.*

AI Hub's interface moves quickly, and several older idioms are gone. The `--quantize_full_type` compile option gave way to the quantize job; the `qnn_context_binary` target runtime was removed in favor of DLC compilation followed by a link job (`submit_compile_and_link_jobs`); `submit_profile_job` is deprecated because inference jobs now profile; and TorchScript inputs are deprecated in favor of `torch.export` programs. Check the release notes before reusing older scripts. The quantize job is the converter-only PTQ path run as a service, with additional passes available as configuration objects: Sequential MSE, AdaScale (a learned optimization of LLM weight scales on a dataset) and, for LLMs, SpinQuant rotations; it serves model selection and baselines well, and AIMET remains the tool when a model needs per-layer control or QAT. A compiled DLC or binary downloads with `download_target_model` and deploys through `qnn-net-run`, the QNN API or the runtimes of Section 'Application Integration'. Compile jobs also accept an AIMET export directory, the ONNX model with its encodings, which puts AIMET's encodings on AI Hub's devices without a local SDK.

## Deploying LLMs

### The Static LLM Graph

An LLM on the HTP is a set of static graphs. The compiler needs fixed shapes, so Qualcomm's flow exports at least two graphs per model: a prefill graph that consumes a fixed chunk of prompt tokens (for example 128) and a decode graph that consumes one token, both against a KV cache of fixed maximum context length, with masks marking the valid positions. Weight sharing lets both graphs read one copy of the weights. Large models are further split into several parts, each a context binary holding a range of decoder layers, and Genie chains the parts. Chapter 22's cache formula sets the KV footprint: for the running Llama-style 8B model with 8 KV heads, an INT8 cache costs \\(2 \times 32 \times 8 \times 128 = 65{,}536\\) bytes per token, 256 MiB at 4,096 tokens, which lives in DDR and is updated in place by the decode graph.

The quantization scheme is Chapter 24's proposed recipe: LPBQ INT4 weights (block 64 in published AI Hub examples) for decoder projections, INT8 per-channel weights for the LM head, UINT16 activations for selected tensors, and an 8-bit KV cache. AI Hub's LLM configuration exposes `kv_cache_type`, `backbone_weight_type` and `lm_head_weight_type`, including `INT4_LPBQ64`, `INT8` and `INT16` weight choices. Its public cache setting identifies the format as 8-bit but does not state scale granularity here; inspect the exported model metadata and target recipe before making a static/per-token cache claim. The rotations of Chapter 18 must be representable in the compiled graph; check each recipe's graph and operator support.

### Why Decode Is Bandwidth-Bound Here

VTCM holds working tiles. At decode, model weights are read from external memory; estimate traffic from the actual checkpoint and profile the deployed model rather than treating a bandwidth calculation as a latency result. Prefill can reuse weights across a prompt chunk. For a 128-token chunk, one example projection has \\(X\\) shaped \\([128, 4096]\\) at 16 bits (1 MiB), \\(W\\) shaped \\([4096, 4096]\\) at 4 bits (8 MiB), and \\(Y\\) shaped \\([128, 4096]\\) at 16 bits (1 MiB). A 256-column weight tile holds \\(4096 \times 256 \times 0.5\\) bytes, or 512 KiB; the INT32 partial output tile is \\(128 \times 256 \times 4\\) bytes, or 128 KiB. Sixteen weight tiles span the layer. Keeping \\(X\\), one output tile and two weight buffers resident for double buffering requires about 2.13 MiB, before metadata and other working storage. This is a working-set estimate, not a claim about physical VTCM capacity; check whether the selected `vtcm_mb` budget and compiler schedule accommodate it. A different budget or concurrent workload may change tile sizes or data reuse, which should be confirmed in the generated profile.

The 4-bit weights must also be consumed by a compatible kernel. Whether expansion is fused or materialized is implementation-dependent; profile the compiled graph for **Dequantization Overhead** (Chapter 20) rather than assuming a particular expansion path.

### Running with Genie

The quickest path to a running LLM uses AI Hub's model zoo and Genie. The export script of a supported model quantizes it with the scheme of Section 'The Static LLM Graph', compiles the prefill and decode graphs per part for a chipset, and writes a `genie_bundle` directory with the context binaries, the tokenizer and a Genie JSON configuration. The configuration names the binaries, the context length, the sampler settings and the HTP backend options; push the bundle with the QAIRT runtime libraries from the same SDK version that compiled it.

```bash
pip install "qai-hub-models[llama-v3-2-3b-instruct]"
python -m qai_hub_models.models.llama_v3_2_3b_instruct.export \
    --chipset qualcomm-snapdragon-8-elite-gen5 \
    --skip-profiling --output-dir genie_bundle      # --context-length to shrink
adb push genie_bundle /data/local/tmp/
adb shell "cd /data/local/tmp/genie_bundle && \
  ./genie-t2t-run -c genie_config.json -p '<prompt in the model chat template>'"
```

`genie-t2t-run` prints the generated text and, with `--profile <file>`, writes timing for prefill and per-token decode. Applications use the Genie C API, which exposes a dialog object with the same configuration, prefix caching, LoRA adapters and a standalone tokenizer. Genie supports a curated list of architectures; a model outside it needs the AIMET-plus-export flow, which Qualcomm documents per model family, or a CPU or GPU runtime such as llama.cpp. Measure tokens per second over a realistic generation length, separately for prefill (time to first token) and decode, because the two graphs have different bottlenecks.

## Profiling and Troubleshooting

### Profiling

Profiling on this stack answers two questions in order: where every operator ran, and what each cost. `qnn-net-run --profiling_level basic` reports load, finalize and execute times; `detailed` adds per-operator cycle counts from the HTP backend, written to a binary log that `qnn-profile-viewer` converts into a CSV table; HTP-specific reader libraries passed with `--reader`, such as the optrace reader, add finer per-operator traces. AI Hub inference jobs with `profile=True` produce the same per-operator breakdown, including the compute unit, NPU or CPU, of each layer. Benchmark with `--perf_profile burst` for a repeatable upper bound, and measure production latency under the profile the application will set, typically `sustained_high_performance` or `balanced`, after the device has warmed up, because thermal throttling changes the clocks within seconds.

```bash
./qnn-net-run --backend libQnnHtp.so --retrieve_context net_v75.bin \
    --input_list input_list.txt --profiling_level detailed \
    --perf_profile burst --output_dir prof
qnn-profile-viewer --input_log prof/qnn-profiling-data_0.log \
    --output prof/ops.csv          # default reader writes CSV
```

Read the per-operator table against the expected graph, as Chapter 16's step 2 prescribes. Every operator should run on the HTP; convolutions and matrix multiplications should account for most of the time in a CNN or a prefill graph; and softmax, normalization and elementwise operators, which run on HVX, should take a modest share. Conversion operators between UINT8 and UINT16, or between integer and FP16, mark precision boundaries, and each one costs a pass over its tensor.

### The Simulation-to-Device Gap

Chapter 16's three-way comparison splits accuracy loss into quantization error, the float-versus-QuantSim gap, and implementation error, the QuantSim-versus-device gap. On this stack the second gap has specific sources. QuantSim computes in FP32 with fake quantization, while the HTP applies fixed-point requantization (Chapter 9), integer approximations of nonlinear operators and its own fusions, so small differences per layer are expected and compound with depth. Large differences mean the device computed a different graph: encodings that failed to apply, a tensor calibrated by the quantizer because the encodings file named it differently, a fusion the simulation lacked, or an input in a different layout or range. Listing 25.4 compares the device outputs with QuantSim outputs for the same inputs, per output tensor.

```python
import numpy as np, pathlib

def sqnr_db(ref, test):
    err = ref - test
    return 10 * np.log10((ref ** 2).mean() / max((err ** 2).mean(), 1e-30))

def compare(sim_dir, dev_dir, shapes, floor_db=30.0):
    """Both dirs hold Result_<i>/<tensor>.raw float32 files."""
    for run in sorted(pathlib.Path(dev_dir).glob("Result_*")):
        for name, shape in shapes.items():
            dev = np.fromfile(run / f"{name}.raw", np.float32).reshape(shape)
            sim = np.fromfile(pathlib.Path(sim_dir) / run.name / f"{name}.raw",
                              np.float32).reshape(shape)
            s = sqnr_db(sim, dev)
            flag = "" if s >= floor_db else "  <-- implementation gap"
            print(f"{run.name} {name}: SQNR {s:5.1f} dB{flag}")
```

*Listing 25.4 — Per-output SQNR between QuantSim and on-device outputs. The 30 dB floor is illustrative; calibrate it on a model known to deploy correctly. Full code: `code/ch25/compare_device_sim.py`.*

When the outputs disagree, localize inside the graph. `qairt-accuracy-debugger` (formerly `qnn-accuracy-debugger`) runs the framework model and the converted model on the same inputs, dumps intermediate tensors from both, and reports per-layer error, which is Chapter 16's per-layer SQNR diffing applied across the simulation-to-device boundary. The first layer whose error jumps is where the device stopped computing what the simulation promised.

### Symptoms and Patterns

The common on-device symptoms map onto Chapter 16's canonical patterns. Table 25.4 lists them with the check that confirms each and the stack-specific remedy.

Table 25.4 groups accuracy symptoms with targeted checks; Table 25.5 covers
execution and custom-kernel symptoms.

| Accuracy symptom | Pattern and check |
|---|---|
| Constant device output; QuantSim is correct | Tail Clipping; compare inputs with the encoding range. |
| QuantSim is correct; device differs | Graph Mismatch or missing encodings; compare tensors and DLC names. |
| Large error in a few layers | Concentrated Sensitivity; check QuantAnalyzer or per-layer SQNR. |
| Error after add or concat | Merge Scale Mismatch; compare input encodings. |
| Field accuracy degrades | Calibration Drift; compare production and calibration ranges. |

*Table 25.4 — Accuracy symptoms, canonical patterns and confirming checks.*

| Execution symptom | Pattern and check |
|---|---|
| Latency differs; accuracy is normal | Silent Fallback; inspect placement and runtime profile. |
| Batch-norm, activation or requantize are separate | Fusion Loss; compare with expected fused operators. |
| INT4 decode is slow | Dequantization Overhead; compare op time and weight traffic. |
| Large custom-op error | Numerical Overflow; compare higher precision and intermediate ranges. |

*Table 25.5 — Execution symptoms, canonical patterns and confirming checks.*

The first two rows need more than a table cell: one gets a worked example and the other a triage order.

**Input preprocessing mismatch.** A classifier calibrated on ImageNet-normalized inputs has an input encoding covering about \\([-2.118, 2.640]\\), the extremes of the normalized channels. In UINT8 that gives \\(S = 4.758/255 = 0.018659\\) and \\(Z = \mathrm{round}(2.118/0.018659) = 114\\), stored as offset −114. An application that feeds raw camera pixels in \\([0, 255]\\) through the float input path sends a pixel value of 128 to code \\(\mathrm{round}(128/0.018659) + 114 = 6974\\), which clamps to 255. Every pixel value of 3 or more lands on code 255, so the network sees an almost constant image and returns nearly the same class for every input. The lesson is that the input encoding is part of the contract: fold normalization into the graph before quantization, so the calibrated input range is the raw pixel range, or apply exactly the calibrated preprocessing in the application. A model whose input is quantized on the host (`--quantize_io` on AI Hub, or quantized input buffers in the QNN API) must also receive codes computed with the same scale and offset.

**Latency differs from the estimate.** Use the profile to inspect CPU placement, precision-conversion operators, layout operations, VTCM allocation, performance profile and thermal state. Measure at the application's actual batch and shape; do not infer latency from peak hardware rates.

## Production Concerns

A deployment may need distinct artifacts for different Hexagon architectures or backend configurations. Record the SDK version, `dsp_arch`, SoC model and VTCM setting with each artifact. Qualcomm's deployment guidance ties context binaries to their target configuration and recommends using matching runtime libraries. Choose a distribution mechanism that selects the artifact for the device, and define an explicit fallback path where required.

The runtime configuration also belongs in the release. Choose the performance profile for the product, `burst` for short interactive bursts and `sustained_high_performance` or `balanced` for continuous work, and validate latency under thermal load. Allocate input and output buffers once and reuse them; use shared DMA-BUF buffers to hand camera frames to the NPU without copies. When several models share the NPU, assign context priorities through the backend configuration so a background model yields to the interactive one, and budget VTCM between them, because each model's tiling assumed its own budget. Keep a QuantSim reference and a fixed device test set for every model version, and rerun the Listing 25.4 comparison and the accuracy suite on every SDK upgrade, since compiler changes alter fusions and tiling.

The following checklist consolidates the deployment gates for a Snapdragon target.

1. Shapes are static: fixed input sizes, and fixed prefill chunk, decode and context lengths for LLMs.
2. The QuantSim uses the `htp_vXX` configuration of the target, built after BN folding and any equivalence transforms.
3. Check weight and activation quantizers against the target's AIMET/HTP configuration; verify bias width and the compiled encodings.
4. The encodings file covers every quantized tensor of the converted DLC, with no names left to default calibration.
5. Preprocessing is folded into the graph or reproduced exactly in the application.
6. The profile shows zero CPU operators and no unintended precision conversions.
7. Device outputs match QuantSim within the floor calibrated for the model (Listing 25.4).
8. Accuracy on the device test set is within the budget of Chapter 24; LLMs are measured for time to first token and decode tokens per second over realistic lengths.
9. Binaries, runtime libraries and SDK version are recorded together per architecture.

## Summary

Qualcomm's stack separates quantization from compilation. AIMET or AI Hub's quantize job produces model encodings; QAIRT converts the graph and compiles artifacts for a target configuration. Applications can use the QNN or QAIRT API, LiteRT's QNN accelerator, ExecuTorch or ONNX Runtime; supported LLM flows use prefill and decode graphs under Genie.

The hardware and selected backend configuration constrain the scheme. The Hexagon NPU runs compiled graphs with tiles and memory configured for the target; HMX and HVX execute different operator classes. A16 denotes 16-bit integer activations in Qualcomm's naming. Profile the deployed model to identify memory traffic, arithmetic and operator placement; do not assume all operators use the same path.

Diagnosis follows Chapter 16 with stack-specific tools. The encodings file helps identify range and symmetry issues; `qnn-net-run` and its profiler report operator behavior; comparing device outputs with QuantSim and localizing with `qairt-accuracy-debugger` separates implementation error from quantization error. Chapter 26 follows the same workflow on NVIDIA GPUs; formats and compiler behavior depend on GPU generation and software release.

## Further Reading

- Nagel, M., van Baalen, M., Blankevoort, T., Welling, M. (2019). *Data-Free Quantization Through Weight Equalization and Bias Correction*. ICCV.
- Nagel, M., Amjad, R. A., van Baalen, M., Louizos, C., Blankevoort, T. (2020). *Up or Down? Adaptive Rounding for Post-Training Quantization*. ICML.
- Siddegowda, S., et al. (2022). *Neural Network Quantization with AI Model Efficiency Toolkit (AIMET)*. arXiv:2201.08442.
- Liu, Z., et al. (2024). *SpinQuant: LLM Quantization with Learned Rotations*. arXiv:2405.16406.
- Qualcomm. (2026). [*Qualcomm AI Runtime SDK (QAIRT): QNN HTP Backend, Tools and Migration Guide*](https://docs.qualcomm.com/nav/home/index_Genie.html?product=924033590759186372&version=2.52.0). Documentation.
- Qualcomm. (2026). [*Qualcomm AI Engine Direct SDK Release Notes, version 2.52.0 (October 31, 2026)*](https://docs.qualcomm.com/nav/home/release_notes.html?product=1601111740010412). Documentation.
- Qualcomm. (2026). [*QNN HTP Backend Configuration: VTCM and Graph Options*](https://docs.qualcomm.com/doc/80-63442-10/topic/htp_auto_optimization.html?product=895724676033554725&latest=true&facet=QualcommAIEngineDirectSDK). Documentation.
- Qualcomm. (2026). [*QNN Supported SoCs and Architecture IDs, QAIRT 2.52.0*](https://docs.qualcomm.com/doc/80-63442-10/topic/QNN_general_overview.html?product=1601111740010412&version=2.52.0). Documentation.
- Qualcomm. (2026). [*AIMET Documentation: Quantization Simulation, Sequential MSE, Low-Power Blockwise Quantization and Encoding Format Specification*](https://github.com/qualcomm/aimet/blob/develop/Docs/index.rst). Documentation.
- Qualcomm. (2026). [*Qualcomm AI Hub Workbench API Documentation*](https://workbench.aihub.qualcomm.com/docs/hub/generated/qai_hub.Client.html). Documentation.
- Qualcomm. (2026). [*Genie `genie-t2t-run` Tool Documentation*](https://docs.qualcomm.com/nav/home/genie-t2t-run.html?product=924033590759186372&version=2.52.0). Documentation.
- Google. (2026). *Qualcomm NPU (AI Engine Direct) with LiteRT*. Documentation.
