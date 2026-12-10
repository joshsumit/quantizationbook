# Concept Ledger

Each concept is defined in its **home** chapter. Earlier chapters may only mention it with a one-clause gloss and a pointer. Later chapters refer back.

## Part I — Representation Foundations

| Concept | Home |
|---|---|
| quantization (informal definition), weights, activations, KV cache (one-line gloss) | 1 |
| memory-bound vs compute-bound, arithmetic intensity, roofline, ridge point | 1 |
| prefill vs decode (one-paragraph gloss; full detail ch17), decode-bandwidth arithmetic (the single home) | 1 |
| data-movement energy (Horowitz numbers) | 1 |
| weight-only vs full-integer (W8A8-style) execution (concept only; WxAy notation in 17) | 1 |
| end-to-end pipeline roadmap figure | 1 |
| fixed point vs floating point | 2 |
| sign / exponent / mantissa (significand), bias, implicit leading 1, normal/subnormal, ∞/NaN | 2 |
| ULP, relative precision, FP32/FP16/BF16/TF32 field layouts and ranges | 2 |
| rounding modes (RNE, half-away-from-zero, truncation, stochastic) | 2 |
| two's complement, signed/unsigned integer ranges, \\(L = 2^b\\) | 2 |
| FP8 preview (one paragraph; full in 19) | 2 |
| quantization grid, codes vs steps, real interval \\([r_{\min}, r_{\max}]\\), step size | 3 |
| range–resolution (range–precision) trade-off (single home) | 3 |
| clipping (concept), saturation | 3 |
| uniform vs non-uniform grids | 3 |
| calibration (one-sentence gloss → 12) | 3 |
| scale S, zero-point Z, quantize/dequantize, clamp, \\(\hat r\\) | 4 |
| affine quantization, exact-zero invariant (padding, ReLU, sparsity) | 4 |
| symmetric vs asymmetric, restricted range [-127,127], signedness vs symmetry | 4 |
| endpoint shift, many-to-one mapping | 4 |
| quantization parameters as a contract; static vs dynamic (gloss → 15) | 4 |
| granularity: per-tensor, per-channel (axis), per-group/group size, per-token, per-block | 5 |
| absmax scaling | 5 |
| scale metadata overhead | 5 |
| channel-local vs token-dynamic activation ranges (preview; full in 17) | 5 |
| rounding error, S/2 bound, clipping error, grid–distribution mismatch | 6 |
| additive noise model, variance \\(S^2/12\\), noise in dot products | 6 |
| MSE, SQNR (dB), cosine similarity as metrics | 6 |
| error propagation across layers (introductory; arithmetic detail in 9) | 6 |
| map of arithmetic error sources (forward pointers to Part II) | 6 |

## Part II — Integer Execution

| Concept | Home |
|---|---|
| MAC, GEMM, GEMV, dot product in integers | 7 |
| bit growth, accumulator width, INT32 accumulation, overflow/wraparound, saturation | 7 |
| s8×s8, u8×s8, −128×−128 corner case | 7 |
| four-term zero-point expansion, correction terms and their cost (single home) | 7 |
| accumulator scale \\(S_x S_w\\), INT32 bias at accumulator scale | 7 |
| folding zero-point corrections into bias | 7 |
| quantization domain (dtype, S, Z), quantization boundary | 8 |
| QDQ vs QOperator graph forms, fake-quant/simulated graph | 8 |
| scale-preserving ops (reshape, transpose, maxpool, concat, ReLU-as-clamp) | 8 |
| lowering, numerical contract, MLIR quant dialect, TFLite quantized types | 8 |
| Linear→ReLU→Linear boundary walkthrough (single home) | 8 |
| requantization (formula; single home), output zero-point | 9 |
| fixed-point multiplier M and shift n, Q31 normalisation, SRDHM, rounding right shift | 9 |
| bit-exactness across runtimes | 9 |
| per-channel requantization | 9 |
| fused activation as clamp bounds (ReLU, ReLU6) | 9 |
| integer elementwise add with different scales, concat scale unification | 9 |
| residual merge error, scale alignment (single home), shared observer at merges | 9 |
| compounding error across depth (single home, with numeric example) | 9 |
| int16 activations | 9 |
| operator fusion, fused vs unfused execution, fusion recipe | 10 |
| batch-norm folding (offline rewrite) | 10 |
| epilogue fusion (requant in GEMM epilogue) | 10 |
| graph rewriting / pattern matching passes | 10 |
| fuse-before-calibrate rule | 10 |
| ISA primitives: VNNI vpdpbusd, vpmaddubsw saturation, ARM SDOT/SMMLA, dp4a, IMMA/tensor cores | 11 |
| capability envelope, fallback, conversion round-trip cost | 11 |
| packing, alignment, NHWC/blocked layouts, weight pre-packing | 11 |
| precision-boundary cost (mixed precision overhead) | 11 |

## Part III — Producing Quantized Models

| Concept | Home |
|---|---|
| observer, calibration (full), calibration dataset | 12 |
| MinMax, Percentile, MSE-search, Entropy/KL, Moving-Average observers | 12 |
| observer freezing | 12 |
| calibration insufficiency tests (variance, range-exceedance, domain-shift) | 12 |
| static quantization (formal) | 12 |
| PTQ pipeline (single home, includes timeline figure) | 13 |
| cross-layer equalization, bias correction, AdaRound | 13 |
| keeping first/last layers in higher precision; round-to-nearest (RTN) baseline | 13 |
| deployed-model layout and metadata | 13 |
| book-wide outlier heuristic (max/p99.9 ratio) | 13 |
| fake quantization (single home) | 14 |
| STE, clipped STE, LSQ, PACT, learnable scale | 14 |
| BN folding/freezing during QAT, observer freeze schedule | 14 |
| QAT cost and conversion to deployable graph | 14 |
| dynamic quantization (full), per-token dynamic activation quant | 15 |
| static vs dynamic comparison table (single home) | 15 |
| mixed precision, sensitivity analysis (single home), HAWQ / greedy search | 15 |
| **canonical failure taxonomy** (names below), diagnostic order, per-layer SQNR diffing, bisection | 16 |

### Canonical failure names (defined in Chapter 16; do not use the labels before it)

Accuracy (mechanism) patterns:
- **Rounding Noise**: step size too coarse for the signal; error spread evenly.
- **Cumulative Rounding Noise**: many boundaries, each adding rounding error.
- **Tail Clipping**: range set too narrow, so large values saturate.
- **Resolution Collapse**: an outlier stretches the range, leaving few levels for typical values.
- **Distribution Mismatch**: the grid spends its levels where the data is sparse.
- **Calibration Drift**: production data falls outside the calibrated ranges.
- **Graph Mismatch**: calibration was run on a different graph than the one deployed (for example, unfused).
- **Merge Scale Mismatch**: branches with different scales meet at an add or concat.
- **Concentrated Sensitivity**: a few layers cause most of the loss.
- **Broad Sensitivity**: loss is spread across most layers.
- **Numerical Overflow**: the accumulator or an intermediate value wraps or saturates.

Runtime (performance) patterns:
- **Silent Fallback**: an op runs in float without warning.
- **Fusion Loss**: expected fusion did not happen.
- **Dequantization Overhead**: unpack/convert costs eat the bandwidth gain.

LLM-specific signals: diagnosed in Chapter 23, using these same names.

## Part IV — Transformers and LLMs

| Concept | Home |
|---|---|
| transformer anatomy: attention, Q/K/V, MLP, LayerNorm, RMSNorm, residual stream | 17 |
| prefill/decode (full), perplexity, autoregressive decoding | 17 |
| WxAy notation (W8A8, W4A16, W4A8) | 17 |
| systematic activation outliers, massive activations, attention sinks | 17 |
| LLM.int8() decomposition | 17 |
| attention matmul (QKᵀ, PV) quantization, softmax quantization, GELU/SiLU | 17 |
| SmoothQuant, smoothing factor s, migration strength α | 18 |
| rotation methods (Hadamard, QuaRot, SpinQuant) | 18 |
| FP8 E4M3/E5M2 (full), E4M3FN vs E4M3FNUZ, OCP | 19 |
| FP8 scaling recipes: per-tensor amax, delayed vs current, per-row, block-wise | 19 |
| microscaling: MXFP8/MXFP6/MXFP4 (E8M0 shared scale), NVFP4 | 19 |
| FP8 training (master weights, amax history) | 19 |
| weight-only quantization (full), on-the-fly dequantization, mixed-input GEMM, Marlin | 20 |
| group-wise quantization (full), group size, double quantization | 20 |
| INT4 packing / nibble layout | 20 |
| NF4, lookup-table dequantization | 20 |
| dequantization overhead analysis | 20 |
| GPTQ, OBS, Hessian, act-order, AWQ, saliency (RTN is defined in 13; 21 refers back) | 21 |
| SpQR, QuIP#, HQQ, OmniQuant (survey) | 21 |
| KV-cache size formula, GQA/MQA, PagedAttention | 22 |
| KIVI (per-channel K / per-token V), pre/post-RoPE, FP8 KV scales | 22 |
| strategy decision guide, technique × failure matrix, LLM diagnosis | 23 |

## Appendices

| Concept | Home |
|---|---|
| tool profiles, device→runtime matrix, algorithm/format/runtime split, K-quants, GGUF | A |
| end-to-end CNN-MLP and LLM-layer walkthroughs | B |
| notation, conventions | C |
| glossary of all terms | D |
