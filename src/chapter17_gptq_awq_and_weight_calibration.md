# Chapter 17: GPTQ, AWQ, and Weight Calibration

Weight-only quantization at int4 requires better integer assignment than independent rounding. This chapter covers GPTQ and AWQ, two offline algorithms that reduce layer output error while preserving weight-only deployment.

## Output-Aware Weight Quantization

Group-wise scales define each quantization range, then an algorithm maps each weight to an integer level. Independent rounding maps every weight to the nearest level. At int8, 256 levels often absorb this approximation. At int4, 16 levels amplify rounding accumulation across large matrices. GPTQ and AWQ select integer assignments that target output reconstruction rather than per-weight proximity.

---

## Output Error Under Independent Rounding

Per-weight nearest rounding minimizes local error, while inference depends on matrix outputs:

$$y = Wx$$

Each output value is a dot product between one weight row and input \\(x\\). Output error depends on activation-weighted sums of many rounding terms. A small weight error on a large activation can dominate a larger error on a low-magnitude activation. GPTQ and AWQ optimize this output-facing behavior through different mechanisms.

---

## GPTQ: Error Redistribution

GPTQ quantizes weights sequentially and uses second-order sensitivity from calibration activations to redistribute rounding residuals across remaining weights in the same row.

### GPTQ Reconstruction Objective

For layer weights \\(W\\) and calibration inputs \\(X\\), GPTQ minimizes reconstruction error:

$$\min_{\hat{W}} \| WX - \hat{W}X \|_2^2$$

The objective emphasizes output reconstruction over direct weight-distance minimization \\(\|W - \hat{W}\|\\). The Hessian term \\(H = 2XX^T\\) captures second-order output sensitivity. GPTQ uses a blockwise sequential approximation derived from Optimal Brain Surgeon because joint optimization over full layers exceeds practical offline budgets. Calibration sets often use 128-256 samples, with model-dependent variation.

### GPTQ Residual-Redistribution Example

A row of four weights being quantized to int4 with step size \\(S = 0.1\\):

| Weight | Float value | Naive int4 | Naive error |
|---|---|---|---|
| \\(w_1\\) | 0.37 | 0.4 | +0.03 |
| \\(w_2\\) | 1.82 | 1.8 | -0.02 |
| \\(w_3\\) | 0.54 | 0.5 | -0.04 |
| \\(w_4\\) | -0.28 | -0.3 | -0.02 |

**Independent rounding:** each weight rounds independently. Output error follows the sum of (weight error x input).

**GPTQ:** \\(w_1\\) rounds to 0.4 (error = +0.03). If the Hessian marks \\(w_2\\) as low-sensitivity, GPTQ adjusts \\(w_2\\) before quantization:

\\(1.82 - 0.03 \times h_{12}/h_{22} = 1.84\\)

Then \\(w_2\\) rounds from 1.84 to 1.8, compensating part of \\(w_1\\)'s residual in output space.

**Detailed walkthrough with calibration inputs.** Suppose calibration produces average input \\(x = [2.5, 1.0, 0.3, 1.8]\\). The target output for this row:

$$y_{\text{float}} = 0.37 \times 2.5 + 1.82 \times 1.0 + 0.54 \times 0.3 + (-0.28) \times 1.8 = 0.925 + 1.82 + 0.162 - 0.504 = 2.403$$

Naive rounding: \\(y_{\text{naive}} = 0.4 \times 2.5 + 1.8 \times 1.0 + 0.5 \times 0.3 + (-0.3) \times 1.8 = 1.0 + 1.8 + 0.15 - 0.54 = 2.41\\). Error: \\(|2.403 - 2.41| = 0.007\\).

GPTQ processes \\(w_1\\) first. Error = +0.03. The Hessian \\(H = 2XX^T\\) tells us \\(w_2\\) has the lowest sensitivity. GPTQ adjusts \\(w_2\\): \\(1.82 - 0.03 \times (2.5 \times 1.0) / (1.0^2) = 1.82 - 0.075 = 1.745\\). Rounds to 1.7. Then \\(w_3\\): adjusted from 0.54 by the accumulated residual, rounds to 0.5. Then \\(w_4\\): adjusted from -0.28, rounds to -0.3.

GPTQ output: \\(0.4 \times 2.5 + 1.7 \times 1.0 + 0.5 \times 0.3 + (-0.3) \times 1.8 = 1.0 + 1.7 + 0.15 - 0.54 = 2.31\\). Error: \\(|2.403 - 2.31| = 0.093\\).

In this example, redistribution moves \\(w_2\\) too far and increases error. Across many output rows and wide dot products, Hessian-guided redistribution generally lowers total reconstruction error relative to naive rounding.

The row pass continues left to right, redistributing each new residual to remaining columns. GPTQ runs layer by layer with calibration-derived Hessian statistics. Offline runtime ranges from minutes to hours by model size.

---

## AWQ: Protecting Salient Weights

AWQ uses saliency-driven channel scaling before quantization.

### AWQ Scaling Objective

AWQ optimizes per-channel scaling factors \\(s\\) before rounding:

$$\min_{s} \| WX - Q(s \cdot W) \cdot (X / s) \|_2^2$$

\\(Q(\cdot)\\) denotes nearest-grid quantization with per-channel scaling and compensation. AWQ estimates channel saliency from calibration activations:

\\(\text{saliency}_k = \mathbb{E}[|x_k|]\\)

High-saliency channels receive larger scales, which increases effective resolution where output sensitivity concentrates. This approach avoids GPTQ-style sequential residual updates and uses lower offline compute.

**Worked example: AWQ saliency-driven scaling.** A layer with 4 input channels. Calibration dataset (100 samples) produces mean activation magnitudes:

| Channel | Mean \\(|x|\\) | Saliency rank | AWQ scale \\(\beta\\) |
|---|---|---|---|
| 0 | 0.5 | 3rd | 0.8 |
| 1 | 3.2 | 1st (most salient) | 2.0 |
| 2 | 0.1 | 4th | 0.3 |
| 3 | 0.8 | 2nd | 1.2 |

Channel 1 (rank 1) gets \\(\beta = 2.0\\): AWQ multiplies its weights by 2.0 before quantization. With int4 step size 0.067, channel 1 effective step size becomes \\(0.067 / 2.0 = 0.034\\), giving 2x finer precision in the highest-saliency channel. Channel 2 (\\(\beta = 0.3\\)) gets effective step size \\(0.067 / 0.3 = 0.223\\), about 3x coarser, with limited output impact because mean activation stays low (0.1).

This mechanism relates to SmoothQuant (Chapter 15) through scaling, while the target differs: SmoothQuant addresses activation outliers; AWQ prioritizes weight-channel precision. AWQ scale factors apply per weight input channel with matching activation-channel compensation.

### AWQ Saliency-Weighted Scaling

For high-saliency channel \\(k\\), AWQ scales \\(W_k\\) by \\(\beta > 1\\):

$$\tilde{W}_k = \beta \cdot W_k$$

After quantization, compensation divides the corresponding input channel:

$$y = \hat{W} \cdot (x / \beta_{\text{per-channel}})$$

Salient channels receive finer effective precision, while low-saliency channels absorb coarser precision.

---

## Quantization Algorithms, Formats, and Runtimes

Quantization workflows separate three independent concerns:

**Algorithm** (GPTQ, AWQ, naive rounding): defines how weight values map to integer levels during offline quantization.

**Format** (GGUF, GPTQ-format, AWQ-format, safetensors): defines checkpoint layout for quantized weights, scales, group size, and metadata.

**Runtime** (llama.cpp, vLLM, TensorRT-LLM, ExLlamaV2): executes inference kernels, including load, dequantization, and matmul paths.

These concerns remain independent:
- GPTQ (algorithm) can produce weights stored in GGUF (format) and executed by llama.cpp (runtime).
- The same GPTQ weights can be stored in a different format and executed by a different runtime.
- AWQ (algorithm) and GPTQ (algorithm) can both target the same format and runtime.

In this chapter, "GPTQ" and "AWQ" denote offline assignment algorithms.

---

## GPTQ and AWQ Calibration Data

GPTQ and AWQ use representative calibration sets, commonly 128-256 samples, and consume this data differently from Chapter 9 observers:

- Chapter 9 observers estimate activation ranges and scale widths.
- GPTQ estimates Hessian sensitivity from activation statistics.
- AWQ estimates channel saliency from activation magnitude.

Calibration mismatch degrades all three approaches (Chapter 13, Pattern 4). The same validation checks from Chapter 9 remain useful: scale stability across subsets and range exceedance on held-out data.

**Canonical categories addressed:** GPTQ and AWQ primarily mitigate Resolution Collapse (weights) at int4 through improved assignments. They also reduce Distribution Mismatch / Budget Waste (weights) when channel influence varies strongly. Their target stays on weight-side error patterns, while activation-side patterns (Tail Clipping, Cumulative Rounding Noise) remain outside scope.

**Choosing between GPTQ and AWQ:** GPTQ uses higher offline compute for Hessian-guided redistribution and often reaches higher fidelity. AWQ uses lower offline cost and serves as a strong default. Final selection depends on validation accuracy and offline compute budget.

---

## GPTQ and AWQ Design Principles

GPTQ and AWQ improve weight-only int4 assignment over independent rounding. GPTQ uses Hessian-guided residual redistribution for output reconstruction. AWQ uses saliency-weighted channel scaling to allocate effective precision. Both run offline on calibration data and produce checkpoints whose format and runtime stay independent from the assignment algorithm.

**Choosing between GPTQ and AWQ.** AWQ provides an efficient first pass. GPTQ fits cases where validation metrics require additional reconstruction quality and offline runtime remains acceptable.

### Runtime and Checkpoint Compatibility

Deployment depends on runtime-specific kernel and checkpoint constraints:

| Runtime | Supports GPTQ? | Supports AWQ? | Common Pitfalls |
|---|---|---|---|
| **vLLM** | Yes (via Marlin/GPTQ kernels) | Yes (via AWQ kernels) | Older GPTQ checkpoints may use incompatible group sizes; verify `quantize_config.json` |
| **TensorRT-LLM** | Yes (via weight-only plugin) | Limited | Custom calibration pipeline; GPTQ checkpoint conversion required |
| **llama.cpp / GGUF** | GPTQ -> GGUF conversion available | AWQ -> GGUF conversion available | Quality depends on quantization type (Q4_K_M vs Q4_0); group-size support varies |
| **ExLlamaV2** | Yes (native GPTQ) | Unavailable | Optimized for GPTQ specifically; fastest for GPTQ inference |
| **HuggingFace Transformers** | Yes (via `auto-gptq`) | Yes (via `autoawq`) | Lower throughput than specialized runtimes; useful for validation and pre-production checks |

Algorithm-format-runtime separation enables cross-runtime deployment when format support aligns. Group size, bit width, and packing support differ across runtimes, so checkpoint compatibility checks remain mandatory.

These methods operate inside the same framework as earlier chapters: grid definition (Chapter 2), scale contract (Chapter 3), and hardware constraints (Chapter 4). They improve integer assignment within that fixed representational budget.

---

## Weight Dequantization Overhead

Weight-only inference adds a dequantization stage that converts packed int4 weights to compute-ready float values before matmul.

For each group of \\(g\\) weights, the kernel loads packed int4 values, unpacks nibbles, loads group scale (and zero-point for asymmetric schemes), applies scale and offset, and writes dequantized values to registers or shared memory.

Modern GPUs often overlap this work with compute and remain memory-bandwidth bound on weight loads. Mobile GPUs, NPUs, and older accelerators can shift bottlenecks into dequantization compute.

Small group sizes increase metadata frequency. Group size 32 loads one scale per 32 weights; group size 128 loads one scale per 128 weights. Frequent scale fetches raise overhead.

A practical profiling rule: dequantization above about 20% of matmul time signals significant erosion of int4 bandwidth gains.

**Worked example: dequantization overhead.** For a [4096 x 4096] matmul with int4 weights and group size 128:

- Weight data: \\(4096 \times 4096 \times 0.5 = 8.35\\) MB. At 2 TB/s bandwidth: load time \\(\approx 4.2\\) us.
- Scale metadata: 131,072 scales x 2 bytes = 0.26 MB. Load time \\(\approx 0.13\\) us.
- Dequant kernel (unpack 4-bit, multiply by scale, store float16): ~8-12 us (hardware-dependent, including scale lookups every 128 weights).
- Float16 matmul: ~25 us.
- Total: ~37-41 us. Dequant fraction: \\(10 / 39 \approx 26\%\\).

At 26%, decompression consumes a substantial share of end-to-end time. Better kernel fusion can reduce this fraction; weaker hardware can increase it. Profile target hardware before locking group size.

High dequant fractions align with the Dequant Launch Overhead pattern: bandwidth savings stay real, while unpack and conversion overhead reduces net throughput gains.

---

## NF4 Non-Uniform Weight Quantization

Previous chapters used uniform grids with equal level spacing. Weight distributions often follow bell-shaped density around zero, so equal spacing underuses resolution near high-probability regions.

NormalFloat4 (NF4), introduced in QLoRA, uses a non-uniform grid placed at standard-normal quantiles. The 16 levels are:

$$\{-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0\}$$

These levels cluster near zero and spread in the tails. For bell-shaped weights, this allocation reduces average quantization error versus uniform int4.

NF4 dequantization uses a lookup table instead of a pure multiply-add path, which can raise cost on hardware with limited LUT support. NF4 values also bypass integer MAC paths and require float-domain dequantization before compute, so deployments use NF4 as a weight-only format.

Within this book's framework, NF4 changes the Chapter 2 grid from uniform to distribution-matched while keeping the Chapter 3 scaling contract. Chapter 5 error categories still apply, with lower typical rounding error where density stays highest.

Chapter 19 covers FP8 formats (E4M3 and E5M2), which extend this idea further.

