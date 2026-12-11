# Appendix D: Glossary

This glossary collects the terms the book defines. Each entry gives a short definition consistent with the chapter that develops the concept, followed by that home chapter in parentheses. Where a concept is previewed early and developed later, the entry names both. Abbreviations either carry the definition themselves or point to the spelled-out entry. Symbols are listed in Appendix C.

## A

**A16W8**: see INT16 activations.

**Absmax**: The largest absolute value in a granule. The absmax rule maps it to the largest code, giving the symmetric scale \\(S = \max \lvert r_i \rvert / q_{\max}\\). (Chapter 5)

**Absmean quantization**: Weight quantization normalized by the mean absolute weight magnitude. (Chapter 14)

**Accumulated profile**: A per-layer SQNR profile in which each quantized layer receives the quantized model's own input, so its SQNR includes the error of every earlier layer. Compare isolated profile. (Chapter 16)

**Accumulator**: The register that holds the running sum of a dot product. For 8-bit operands it is usually INT32. (Chapter 7)

**Accumulator domain**: The quantization domain of an integer accumulator: scale \\(S_x S_w\\) (one value per output channel with per-channel weights) and zero-point 0, because the zero-points are subtracted inside the sum. (Chapter 7)

**Accumulator-aware quantization (A2Q)**: A method that constrains weight-code row norms to guarantee a selected accumulator width under a stated activation bound. (Chapter 7)

**Accuracy standard error**: Estimated sampling uncertainty in an accuracy proportion. (Chapter 16)

**Act-order**: A GPTQ option (`desc_act` in many toolkits) that quantizes columns in order of decreasing \\(H_{kk}\\), the energy of each input channel, so the weights on the loudest channels are rounded while the most columns remain free to compensate. With group-wise scales it requires a per-column group index, `g_idx`. (Chapter 21)

**Activations**: The intermediate tensors that flow between layers. They depend on the input and exist only while a request is processed. (Chapter 1)

**AdaRound**: Adaptive rounding, a PTQ method that chooses for every weight whether to round down or up so that the layer's output error is small, using a few hundred to a thousand unlabeled calibration samples. (Chapter 13)

**Additive noise model**: The approximation \\(\hat r = r + \varepsilon\\) in which rounding error is uniform on \\([-S/2, S/2]\\) and uncorrelated with the values, giving error variance \\(S^2/12\\). It holds when values span many grid steps and have no special alignment with the grid. (Chapter 6)

**Additive quantization (AQLM)**: A method that represents a weight vector as a sum of codewords selected from multiple learned codebooks. (Chapter 21)

**Affine mapping (affine quantization)**: The quantization rule defined by a scale \\(S\\) and a zero-point \\(Z\\): \\(q = \mathrm{clamp}(\mathrm{round}(r/S) + Z, q_{\min}, q_{\max})\\) and \\(\hat r = S(q - Z)\\). It is called affine because \\(\hat r\\) is a linear function of \\(q\\) plus a constant offset. (Chapter 4)

**AIMET**: AI Model Efficiency Toolkit, Qualcomm's open-source quantization library for PyTorch and ONNX models. It simulates the NPU's quantization with a QuantSim, applies PTQ and QAT techniques, and exports the model with an encodings file that the QAIRT converters consume. (Chapter 25)

**Algorithm, format and runtime**: The three separate choices of a quantized deployment: the method that chooses codes and scales (RTN, GPTQ, AWQ), the on-disk layout of codes and metadata (safetensors variants, GGUF, ONNX QDQ), and the engine that executes the model. (Appendix A)

**amax**: The absolute maximum of a tensor. For E4M3 an FP8 scale is set as \\(s = \mathrm{amax}/448\\). (Chapter 19)

**Amax history**: A short record of the amax values of a tensor in previous training iterations, used by delayed scaling to choose the current scale. (Chapter 19)

**Active experts**: Distinct experts reached by at least one request in a decode batch. With \\(E\\) experts, top-\\(k\\) routing and batch \\(B\\), uniform independent routing touches \\(E[1-(1-k/E)^B]\\) experts in expectation. (Chapter 1)

**Arithmetic intensity**: The number of operations a kernel performs per byte it moves from off-chip memory. It decides whether the kernel is memory-bound or compute-bound, and halving the bytes per weight doubles it. (Chapter 1)

**Arithmetic saturation**: see Saturation.

**Asymmetric quantization**: Affine quantization in which the zero-point takes whatever value the range dictates, so the grid can sit off-center and fit a lopsided range such as a ReLU output. (Chapter 4)

**Asynchronous copy**: A transfer from global to shared memory that overlaps other work; a barrier or wait must complete before the tile is consumed. (Chapter 11)

**ATen graph**: An exported graph represented with PyTorch operators. (Chapter 26)

**Attention**: The transformer operation in which each query scores every earlier key through \\(QK^\top/\sqrt{d_h}\\), normalizes the scores with softmax, and averages the values with the resulting weights. An attention head is one parallel group of query, key and value vectors. (Chapter 1; full treatment in Chapter 17)

**Attention head**: One parallel query, key and value vector group in a transformer. (Chapter 17)

**Attention query, key and value**: Vectors used to score prior tokens and combine their stored representations. (Chapter 17)

**Attention sink**: A token, usually the first of the sequence, on which many attention heads place a large fraction of their probability mass regardless of its content. Sink tokens are linked to massive activations and are often kept in FP16 in a quantized KV cache. (Chapter 17; KV treatment in Chapter 22)

**AutoCast**: A ModelOpt tool (`python -m modelopt.onnx.autocast`) that converts an FP32 ONNX graph to FP16 or BF16 and keeps numerically sensitive nodes in FP32 by rule. TensorRT 11 needs this step for any FP16 model, because it no longer lowers precision by itself. (Chapter 26)

**AutoQuantize**: A ModelOpt search that chooses per-layer formats under an effective-bits budget, an automated form of sensitivity-driven mixed precision. (Chapter 26)

**Autoregressive decoding**: Generation that produces one token, appends it to the input and runs the model again; also called autoregressive generation. It creates the prefill and decode phases. (Chapter 1; full treatment in Chapter 17)

**Autoregressive generation**: Predicting one token and feeding it back as input for the next generation step. (Chapter 1)

**AWQ**: Activation-aware weight quantization. AWQ multiplies the weight columns of salient input channels by per-channel factors \\(s = \bar x^{\alpha}\\), with the scaling exponent \\(\alpha\\) chosen by grid search, folds the inverse factors into the preceding operator, and then rounds the weights group-wise. (Chapter 21)

**Axis rule**: For an integer GEMM, scales may vary along the output dimension of the weights and the token dimension of the activations, and must be constant along the reduction dimension, so that they factor out of the integer sum. (Chapter 5)

## B

**Babai nearest-plane algorithm**: Sequential lattice decoding that rounds one coordinate at a time while compensating remaining coordinates. (Chapter 21)

**Batch invariance**: A property where a request’s output is unchanged by the other requests sharing its batch and reduction order. (Chapter 26)

**Batch-norm folding (BN folding)**: An offline rewrite that scales each output-channel row of the preceding convolution or linear weight and absorbs the batch-norm mean and shift into the bias, which removes the batch-norm operator and its intermediate tensor. (Chapter 10; QAT variant in Chapter 14)

**Batch-norm freezing**: The QAT step that stops updating batch-norm running statistics, so the folded weights that fake quantization sees become stable. It is the second phase of the observer and batch-norm schedule. (Chapter 14)

**BF16 (bfloat16)**: A 16-bit floating-point format with 1 sign, 8 exponent and 7 mantissa bits. It has the range of FP32 and an ULP of 1/128 at 1.0, about 2.4 decimal digits. (Chapter 2)

**Bias absorption**: A PTQ rewrite that accompanies cross-layer equalization. For each channel it picks an offset \\(c_i\\) that the input of a ReLU exceeds on almost every input, subtracts \\(c\\) from the first layer's bias \\(b_1\\) and adds \\(W_2 c\\) to the second layer's bias \\(b_2\\). The pair computes the same function wherever the ReLU is in its linear region, and the intermediate activation's range shrinks by \\(c_i\\). (Chapter 13)

**Bias correction**: A PTQ step that measures the systematic shift that weight rounding error produces in each output channel, given non-zero-mean inputs, and subtracts it from that channel's bias. (Chapter 13)

**Bias errors**: Implementation bugs that produce per-channel output offsets, such as a bias quantized at the weight scale in place of the accumulator scale \\(S_x S_w\\), or a bias missing the folded zero-point correction. (Chapter 16)

**Bias (exponent)**: The fixed offset added to the true exponent before it is stored, 127 for FP32, so the exponent field is an unsigned integer. (Chapter 2)

**Bisection**: A diagnostic that toggles quantization per block, measures the end-to-end metric, and halves the suspect region at each step. It works on compiled engines that hide intermediate tensors. (Chapter 16)

**Bit-exactness**: Bit-for-bit agreement between two integer implementations of the same model. Integer inference is bit-exact within one runtime on one target. Across runtimes, differing rounding modes produce disagreements of one code at a small fraction of positions. (Chapter 9)

**Bit growth**: The widening that integer arithmetic requires: a product of two \\(b\\)-bit integers needs up to \\(2b\\) bits, and summing \\(K\\) products adds up to \\(\lceil \log_2 K \rceil\\) bits. It sets the accumulator width. (Chapter 7)

**Bit width**: The number of bits \\(b\\) per stored value. A \\(b\\)-bit integer format has \\(L = 2^b\\) codes. (Chapter 2)

**BitNet b1.58**: A language-model approach trained with ternary weights whose alphabet carries \\(\log_2 3\\) bits per weight. (Chapter 14)

**Block-wise scaling**: FP8 scaling that assigns scales to tiles along the summation axis, such as 1 × 128 activation tiles and 128 × 128 weight blocks. Each block's partial sum is rescaled and accumulated in higher precision. (Chapter 19)

**Bottleneck block**: A convolution block with 1×1, 3×3, then 1×1 convolutions. (Chapter 11)

**BRECQ**: A post-training quantization method that reconstructs adjacent-layer blocks using Fisher-weighted output error. (Chapter 13)

**Broad Sensitivity**: The failure pattern in which quantization loss is spread across most layers. Its signature is a flat sensitivity sweep with a large combined loss. (Chapter 16)

## C

**Calibration**: The process that runs representative inputs through a model, records activation statistics at every quantization boundary, and converts those statistics into frozen \\((S, Z)\\) pairs. (Chapter 12; named in Chapter 3)

**Calibration cache**: A small text file of per-tensor scales keyed by tensor name, written by a TensorRT 10.x implicit-quantization calibrator and read by later builds (trtexec `--calib`) to skip calibration. It is valid only for the graph and preprocessing that produced it; a stale cache loads silently. (Chapter 26)

**Calibration dataset**: The representative unlabeled inputs used for calibration. Representativeness of the deployment data matters more than size. (Chapter 12)

**Calibration Drift**: The failure pattern in which production data falls outside the calibrated ranges, so offline validation passes and production accuracy degrades. (Chapter 16)

**Calibration starvation**: Insufficient naturally routed calibration vectors to estimate one expert’s quantization parameters. (Chapter 23)

**Cancellation**: The case in which positive and negative products in a dot product cancel, leaving a small true output while the quantization error keeps its size, so the output SQNR falls. (Chapter 6)

**Capability envelope**: The set of operators, input and output types, granularities, layouts and fusion recipes that a target executes natively. Operators outside it fall back or are rejected. (Chapter 11)

**Cayley map**: A map from a skew-symmetric matrix to an orthogonal matrix for learned rotations. (Chapter 18)

**Channel contrast**: The ratio between one channel’s percentile magnitude and the median percentile magnitude of peer channels. (Chapter 16)

**Channel-local**: Activation range variation in which a small number of fixed input channels carry values tens of times larger than the rest, for nearly every token. (Chapter 5; full treatment in Chapter 17)

**Channel outlier ratio**: The largest per-channel absmax of a linear layer's input divided by the median per-channel absmax, as measured by Listing 17.1 (key `ch_ratio`). It is a per-channel relative of the outlier ratio \\(\rho\\) of Chapter 13 and locates systematic outlier channels. (Chapter 17)

**Chat template**: A serialization format that arranges roles and content into model input. (Appendix A)

**Clamp**: The function \\(\mathrm{clamp}(x, a, b) = \min(\max(x, a), b)\\), which limits a value to an interval. Quantization clamps codes to \\([q_{\min}, q_{\max}]\\). (Chapter 4)

**Class margin**: The difference between the largest and second-largest class logits. (Chapter 16)

**Classifier-free guidance**: A combination of conditional and unconditional denoiser predictions controlled by a guidance scale. (Chapter 23)

**CLE**: see Cross-layer equalization.

**Clipped STE**: The straight-through estimator variant that passes the gradient through only where the value landed inside \\([q_{\min}, q_{\max}]\\) and sets it to zero where the clamp was active. PyTorch's `FakeQuantize` uses it. (Chapter 14)

**Clipping**: Mapping a value outside the grid's range to the nearest endpoint, which loses the information about how far beyond the range it lay. (Chapter 3)

**Clipping error**: The quantization error of values outside the range. It grows with the distance beyond the endpoint and has no upper bound. (Chapter 6)

**Code**: One of the \\(2^b\\) bit patterns of a \\(b\\)-bit integer format, used as the stored representation of a quantized value. (Chapter 2; introduced informally in Chapter 1)

**Codebook**: A finite set of reconstruction levels from which a quantizer selects a representative for each input value or vector. (Chapter 3; applications in Chapter 21)

**Codebook grid**: A non-uniform grid that stores an arbitrary list of levels, for example levels learned by k-means clustering of a weight tensor. (Chapter 3)

**Compressed-tensors**: The checkpoint format written by llm-compressor and loaded by vLLM. A configuration block describes each layer's scheme, so one checkpoint can mix schemes. (Appendix A)

**Computational invariance**: The property that a normalization without a per-channel gain commutes with an orthogonal matrix, \\(\lVert xR \rVert = \lVert x \rVert\\), which lets rotation methods keep the whole residual stream in a rotated basis. (Chapter 18)

**Compute-bound**: A kernel whose speed is limited by the arithmetic units. It has arithmetic intensity above the ridge point. (Chapter 1)

**Concentrated Sensitivity**: The failure pattern in which a few layers cause most of the quantization loss. Its signature is a sensitivity sweep with a few large outliers. (Chapter 16)

**Context binary**: A quantized DLC compiled on the host for one Hexagon architecture, with the operator lowering, tiling, VTCM allocation and weights serialized, so the device loads it without recompiling. It is tied to its architecture and, in practice, to the QAIRT version that produced it. (Chapter 25)

**Correction terms**: The three terms of the four-term expansion that involve zero-points. The weight-only and constant terms fold into the bias, and the activation-sum term costs one row sum per input row. (Chapter 7)

**Correctness discordance rate**: The fraction of paired items for which two models differ in correctness. (Chapter 16)

**Correlated error**: Rounding errors that share a sign, such as those of a biased rounding mode. In a dot product of length \\(K\\) their sum grows in proportion to \\(K\\). (Chapter 6)

**Cosine similarity**: The cosine of the angle between the original and reconstructed tensors, flattened to vectors. It measures how well the direction of the tensor survives quantization. (Chapter 6)

**Cross-layer equalization (CLE)**: A PTQ rewrite that rescales the channels of two consecutive layers, joined by a piecewise-linear activation such as ReLU, so that each channel's range is balanced between them while the pair computes the same function. (Chapter 13)

**CTA**: A CUDA thread block that owns a kernel output tile. (Chapter 20)

**Cumulative Rounding Noise**: The failure pattern in which many boundaries each add rounding error and later layers propagate it. Accumulated SQNR falls steadily with depth while every isolated SQNR stays healthy. (Chapter 16)

**Current scaling**: FP8 scaling that computes the amax of the current tensor and uses it for the cast. The scale is always correct, at the cost of an extra memory pass. (Chapter 19)

## D

**Damping**: The regularization \\(H \leftarrow H + \lambda I\\), with \\(\lambda\\) a small fraction (by default 1%) of the mean diagonal of \\(H\\), that GPTQ applies so the Hessian can be factorized when it is singular or badly conditioned. (Chapter 21)

**Data-movement energy**: The energy spent moving operands. In Horowitz's 45 nm estimates, an 8-bit integer multiply costs about 0.2 pJ, an FP32 multiply about 3.7 pJ, and a 32-bit off-chip DRAM read about 640 pJ. Fewer bytes per value therefore save energy as well as time. (Chapter 1)

**Decode**: The LLM generation phase that produces one new token per step. At small batch sizes every linear layer becomes a GEMV with intensity near 1 FLOP/byte, so decode is memory-bound. (Chapter 1; full treatment in Chapter 17)

**Delayed scaling**: FP8 scaling that takes the current scale from an amax history of previous iterations and records the current amax as a by-product of the cast, which fuses the reduction into one pass. A tensor that exceeds its history overflows. (Chapter 19)

**Depthwise convolution**: A grouped convolution with one spatial filter per input channel, optionally with a channel multiplier. (Chapter 7)

**Dequantization**: The map from a code back to a real value, \\(\hat r = S(q - Z)\\). (Chapter 4)

**Dequantization Overhead**: The runtime failure pattern in which unpack and convert work, or the extra memory traffic it causes, cancels the bandwidth saving of low-bit weights. (Chapter 16; analysis in Chapter 20)

**Dequantize-in-kernel**: Converting KV-cache codes to floating point inside the attention kernel as they are read, so the cache is never materialised at full precision in memory. (Chapter 22)

**Deterministic algorithm**: An operation that returns the same output for the same input on a given software and hardware configuration when supported. (Chapter 16)

**Dialect**: A named set of operations and types within an intermediate representation. (Chapter 8)

**Diffusion timestep**: The noise level in a denoising schedule at which the denoiser processes the current latent. (Chapter 23)

**Distribution Mismatch**: The failure pattern in which the grid spends its levels where the data is sparse, leaving large blocks of codes unused although no single outlier exists. (Chapter 16)

**DLC**: Deep Learning Container, the serialized graph format shared by QNN and SNPE. The QAIRT converters write a float DLC, and the quantizer turns it into a quantized one. (Chapter 25)

**Dot product**: A chain of \\(K\\) multiply-accumulates that starts from zero or from a bias. Each output element of a linear layer is one dot product. (Chapter 7)

**Double quantization**: Quantizing the per-group scales themselves, for example to 8 bits with one FP32 second-level scale per 256 first-level scales, to cut metadata cost at small group sizes. (Chapter 20)

**Double rounding**: Rounding a result twice, as the gemmlowp requantization pipeline does in SRDHM and again in the rounding right shift. It is one source of one-code disagreement between runtimes. (Chapter 9)

**dp4a**: An NVIDIA GPU instruction (compute capability 6.1 onward) that computes a four-way INT8 dot product and adds it to an INT32 value per thread. (Chapter 11)

**dsp_arch**: A QAIRT target identifier for a Hexagon architecture, such as `v75`. (Chapter 25)

**Dyadic scaling**: Scaling constrained to powers of two. (Chapter 9)

**Dynamic quantization**: Quantization that keeps weights statically quantized and computes activation parameters at inference time from the values present, per tensor or per token. (Chapter 15; named in Chapter 4)

## E

**E2M1**: A 4-bit floating-point element format with 2 exponent bits and 1 mantissa bit, used by MXFP4 and NVFP4. (Chapter 19; preview in Chapter 2)

**E2M3**: A 6-bit floating-point element format with 2 exponent bits and 3 mantissa bits, used by MXFP6. (Chapter 2; full treatment in Chapter 19)

**E3M2**: A 6-bit floating-point element format with 3 exponent bits and 2 mantissa bits, used by MXFP6. (Chapter 2; full treatment in Chapter 19)

**E4M3**: An FP8 format with 4 exponent bits and 3 mantissa bits. Its largest finite value is \\(1.75 \times 2^8 = 448\\), and it has more precision and less range than E5M2. Three variants exist in hardware: OCP E4M3FN (largest value 448), E4M3FNUZ (240, exponent bias 8) and the E4M3 of Intel Gaudi 2 (range ±240). (Chapter 19; preview in Chapter 2)

**E4M3FN**: The OCP E4M3 variant with no infinity ("finite") and 254 finite codes, spelled `torch.float8_e4m3fn` in software. (Chapter 19; preview in Chapter 2)

**E4M3FNUZ**: An FP8 variant with exponent bias 8, no infinity and a negative-zero bit pattern reserved for NaN; its largest finite value is 240. (Chapter 2; full treatment in Chapter 19)

**E5M2**: An FP8 format with 5 exponent bits and 2 mantissa bits, largest finite value 57,344 and 248 finite codes. Training uses it for gradients, which need range more than precision. (Chapter 19; preview in Chapter 2)

**E8 lattice / E8P**: An eight-dimensional lattice codebook / QuIP# compact representation of many lattice codewords using lookup, sign, and shift information. (Chapter 21)

**E8M0**: An 8-bit scale format with 8 exponent bits, no sign and no mantissa. It encodes powers of two from \\(2^{-127}\\) to \\(2^{127}\\), so applying it is an exponent addition. MX formats use it as the shared block scale. (Chapter 19; preview in Chapter 2)

**EAQuant**: A research method for post-training quantization of mixture-of-experts models; its name does not imply runtime support. (Chapter 23)

**EfficientQAT**: A reported approach combining block-wise parameter reconstruction with end-to-end quantization-parameter optimization. (Chapter 14)

**Encodings file**: The file AIMET exports next to the model graph, recording the data type, bit width, symmetry, scale and offset of every quantized tensor: the quantization contract in serialized form. The 1.0.0 schema, which block-wise and LPBQ encodings require, stores lists of activation and parameter encodings with an encoding type per entry. (Chapter 25)

**Endpoint-aligned grid**: A uniform grid whose first point sits at \\(r_{\min}\\) and last point at \\(r_{\max}\\), giving step size \\((r_{\max} - r_{\min})/(L - 1)\\). (Chapter 3)

**Endpoint shift**: The displacement of the reconstructed grid relative to the requested range, caused by rounding the zero-point to an integer. It is at most half a step. (Chapter 4)

**Engine (TensorRT)**: The serialized output of the TensorRT builder, also called a plan (`.plan` or `.engine`), holding the selected kernels, the weights in their final precision and the memory plan. It runs only on the GPU architecture and TensorRT version that built it unless compatibility options are set. (Chapter 26)

**Entropy observer (KL calibration)**: Also called entropy/KL calibration; it selects a histogram threshold by minimizing divergence between the clipped reference and its quantized reconstruction. TensorRT recommended it for its implicit INT8 workflow; TensorRT 10.1 deprecated the calibrator classes and TensorRT 11.0 removed them. (Chapter 12)

**Epilogue**: The phase of a GEMM kernel that runs once per output element after the main loop, where the accumulator is converted and stored. (Chapter 10)

**Epilogue fusion**: Performing bias addition, per-channel requantization, the output zero-point and the activation clamp in the GEMM epilogue while the accumulator is still in registers, so the kernel stores one 8-bit tensor. (Chapter 10)

**Error function (erf)**: The Gaussian error function used in the GELU definition. (Chapter 9)

**Exact-zero invariant**: The guarantee that real zero quantizes to the zero-point and the zero-point dequantizes to real zero with no error. Padding, ReLU and sparsity depend on it. (Chapter 4)

**EXL2**: The ExLlamaV2 checkpoint format, which mixes bit widths within and across layers to reach a target average bit rate. (Appendix A)

**EXL3**: The ExLlamaV3 checkpoint format, the successor of EXL2, which adapts the QTIP trellis-coded quantizer. (Appendix A)

**Expert parallelism**: Distributing expert weights across devices and dispatching each token to the device that owns its selected expert. (Chapter 23)

**Explicit Q/DQ graph**: A graph with quantize/dequantize operators and parameters at chosen boundaries. (Chapter 26)

**Explicit quantization**: The TensorRT quantization mode in which the ONNX graph carries Q/DQ nodes with their scales and TensorRT executes exactly the boundaries they define. It is the only mode TensorRT 11 supports. Compare implicit quantization. (Chapter 26)

**Exponent**: The floating-point field that stores the power of two, offset by the exponent bias. (Chapter 2)

**Export errors**: Implementation bugs introduced when a quantized model is written out, such as per-channel scales applied along the wrong axis or a weight transposed between [out, in] and [in, out]. (Chapter 16)

## F

**Fake quantization**: A quantize-dequantize pair simulated in floating point. It gives a tensor the rounding and clipping of its integer domain while all arithmetic stays in float, and QAT trains through it. (Chapter 14)

**Fallback**: The runtime response to an operator outside the capability envelope: dequantize its inputs, run a float kernel and quantize its outputs, which adds two boundaries and splits fusion chains. (Chapter 11)

**Fast Walsh–Hadamard transform**: The butterfly algorithm that multiplies a vector by an \\(n \times n\\) Hadamard matrix in \\(n \log_2 n\\) additions. (Chapter 18)

**Fixed-point multiplier**: The integer pair \\((M, n)\\), a Q31 mantissa and a shift, that approximates a real rescale factor so requantization runs on an integer datapath. (Chapter 9)

**Fixed-point number**: An integer with an implicit scale, typically a power of two, so every representable value is a multiple of the same step. (Chapter 2)

**FlatBuffer**: A compact binary serialization format used for TensorFlow Lite models. (Chapter 8)

**Floating-point number**: A number stored as sign, exponent and mantissa, so its absolute spacing grows with magnitude and its relative precision stays nearly constant. (Chapter 2)

**Flush-to-zero**: Representing a multiplier too small for the supported right-shift range as zero. (Chapter 9)

**FNUZ**: FP8 variants (E4M3FNUZ, E5M2FNUZ) that are finite and have no negative zero. Pattern 0x80 is the only NaN and the exponent bias is one larger than in the OCP formats. AMD MI300 implements them. (Chapter 19)

**FP4 stochastic rounding**: A probabilistic choice between adjacent FP4 codes that preserves the input expectation. (Chapter 19)

**Fragment**: A matrix tile distributed among participating threads as register or shared-memory operands. (Chapters 11, 20)

**Free-running generation**: Generation that feeds each model its own previous predictions. (Chapter 24)

**FTZ and DAZ**: Flush-to-zero replaces subnormal results with zero; denormals-are-zero treats subnormal inputs as zero. Which policy applies depends on the instruction and conversion path. (Chapter 2)

**Folded bias**: The INT32 constant per output channel that combines the quantized bias with the input-independent zero-point correction terms, so the kernel adds one value. (Chapter 7)

**Four-term expansion**: The expansion of a quantized dot product \\(\sum_k (q_x - Z_x)(q_w - Z_w)\\) into the integer dot product, a weight-sum term, an activation-sum term and a constant. Every quantized linear and convolution kernel computes some arrangement of these four terms. (Chapter 7)

**FP16**: IEEE half precision, with 1 sign, 5 exponent and 10 mantissa bits. Its largest finite value is 65,504. (Chapter 2)

**FP32**: IEEE single precision, with 1 sign, 8 exponent and 23 mantissa bits. The implicit leading 1 gives it 24 bits of precision, about seven decimal digits. (Chapter 2)

**FP8**: An 8-bit floating-point format with a sign bit and seven bits split between exponent and mantissa. The standard variants are E4M3 and E5M2. (Chapter 19; preview in Chapter 2)

**FP8 KV cache**: A KV cache stored in E4M3 with static per-layer scales `k_scale` and `v_scale`, calibrated as amax/448. It halves the cache relative to BF16. (Chapter 22)

**Full-integer execution**: A deployment style that quantizes both weights and activations and runs the matrix product itself on integer (or FP8) units, which speeds up compute-bound work. (Chapter 1)

**Fuse before calibrate**: The rule to apply every rewrite the deployment compiler will apply, including BN folding, activation fusion and scale-preserving propagation, before calibrating, so observers see the tensors that will exist at deployment. (Chapter 10)

**Fused activation**: An activation that is a clamp in real terms, such as ReLU or ReLU6, implemented as the clamp bounds of the preceding requantization at no extra cost. (Chapter 9)

**Fusion Loss**: The runtime failure pattern in which an expected fusion does not happen, leaving extra kernels and boundaries. (Chapter 16)

**Fusion recipe**: A fusible operator pattern that a backend supports, such as convolution, batch norm and ReLU. Each backend has a fixed set. (Chapter 10)

**FWHT**: Fast Walsh–Hadamard transform, computed through \\(\log_2 n\\) pairwise add/subtract passes. (Chapter 18)

## G

**GELU**: The Gaussian error linear unit, \\(x[1+\\mathrm{erf}(x/\\sqrt{2})]/2\\). (Chapter 9)

**GEMQ**: A research method for global expert-level mixed-precision quantization of MoE models; its name does not imply runtime support. (Chapter 23)

**Genie**: The QAIRT runtime for generative models. It runs the prefill and decode graphs, manages the KV cache and sampling, and exposes a C API and the `genie-t2t-run` command-line tool. (Chapter 25)

**g_idx**: The per-input-column group index that a GPTQ checkpoint stores when act-order permutes the columns, so the kernel can find each column's group scale. (Chapter 21)

**GEMM**: General matrix-matrix multiply, \\(Y = XW^\top\\) over a batch of \\(T\\) rows, which reuses each weight across the rows. (Chapter 7)

**GEMV**: Matrix-vector multiply, the \\(T = 1\\) case of GEMM. It reads every weight once per row and is memory-bound. (Chapter 7)

**GGUF**: The single-file model format of llama.cpp, holding tensors, quantization types and model metadata. (Appendix A)

**GPTQ**: An output-aware weight-rounding method that quantizes the columns of \\(W\\) in a fixed order and, after each column, updates the not-yet-quantized columns with the OBS rule, using the inverse of \\(H = 2X^\top X\\), to compensate for the rounding error. (Chapter 21)

**GQA**: see Grouped-query attention.

**Granularity**: The choice of which elements of a tensor share a scale: per-tensor, per-channel, per-token, per-group or per-block. (Chapter 5)

**Granule**: A set of tensor elements that share one scale and, for asymmetric schemes, one zero-point. (Chapter 5)

**Graph Mismatch**: The failure pattern in which calibration ran on a different graph than the one deployed, for example an unfused graph, so deployed ranges differ from the frozen scales. (Chapter 16)

**Graph rewriting**: The compiler mechanism behind fusion: a pass finds a subgraph that matches a pattern, checks side conditions and replaces it with an equivalent operator. (Chapter 10)

**Greedy cumulative search**: A mixed-precision search that quantizes layers in order of increasing sensitivity, measures the combined model after each addition, and returns any layer that breaks the budget to high precision. (Chapter 15)

**Grid–distribution mismatch**: The way a tensor's rounding error depends on where its values fall on the grid. When sparse tails set the scale, the dense center sees a grid that is coarse relative to its own spread. (Chapter 6)

**Group-max side effect**: In AWQ, scaling a salient weight helps only while it stays below its group's absmax. Once it becomes the maximum, further scaling coarsens the other weights in the group. (Chapter 21)

**Group size**: The number \\(g\\) of consecutive elements along the input dimension that share one scale in per-group quantization, typically 32, 64 or 128. (Chapter 5; full treatment in Chapter 20)

**Group-wise quantization**: see Per-group quantization.

**Grouped convolution**: A convolution that partitions input channels into groups, with each output channel reading one group. (Chapter 7)

**Grouped GEMM**: A matrix-multiplication operation that processes multiple expert matrices with separate row counts and scales. (Chapter 23)

**Grouped-query attention (GQA)**: Attention in which each group of query heads shares one key head and one value head, which shrinks the KV cache. The running example has 32 query heads and 8 KV heads. (Chapter 22; glossed in Chapters 1 and 17)

## H

**Hadamard matrix**: An \\(n \times n\\) matrix with entries \\(\pm 1\\), scaled by \\(1/\sqrt n\\), whose rows are mutually orthogonal. Rotation methods use it to spread outliers across all channels. (Chapter 18)

**HAWQ**: Hessian-aware quantization, a family of mixed-precision methods that rank layer sensitivity with second-order information: the top Hessian eigenvalue (HAWQ), the average Hessian trace (HAWQ-V2) or an integer-programming formulation (HAWQ-V3). (Chapter 15)

**HBM**: High-bandwidth memory, stacked DRAM mounted beside a GPU's compute package. (Chapter 1)

**Hessian**: The matrix of second derivatives of a loss. The book uses two of them. The task-loss Hessian, taken with respect to one layer's weights, measures sensitivity for HAWQ (Chapter 15). The layer-wise reconstruction Hessian \\(H = 2X^\top X\\), the second-derivative matrix of the layer-wise reconstruction objective, drives GPTQ (Chapter 21); it depends only on the layer's calibration inputs. (Chapters 15 and 21)

**HMX**: Hexagon Matrix eXtensions, the matrix unit of the Hexagon NPU, which executes the tensor core of convolutions and matrix multiplications with wide integer accumulation. (Chapter 25)

**HQQ**: Half-quadratic quantization, a calibration-free method that keeps each group's scale fixed and optimizes its zero-point to minimize an outlier-tolerant \\(\ell_p\\) norm (\\(p < 1\\)) of the weight error, solved by half-quadratic splitting with closed-form sub-problems. (Chapter 21)

**HTP**: Hexagon Tensor Processor, QAIRT's name for the backend that drives the Hexagon NPU's scalar, HVX and HMX units; the documentation uses it for the NPU as a whole. (Chapter 25)

**Hutchinson trace estimator**: A randomized estimate of the Hessian trace from Hessian-vector products, used by HAWQ-V2 to score layer sensitivity. (Chapter 15)

**HVX**: Hexagon Vector eXtensions, the 1024-bit (128-byte) SIMD units of the Hexagon NPU. Elementwise operators, reductions, softmax, normalization and lookup-table activations run on them. (Chapter 25)

## I

**I-BERT**: A set of integer-only BERT quantization methods for nonlinear operators. (Chapter 9)

**im2col**: A convolution lowering that materializes each sliding input patch as a matrix row for GEMM. (Chapter 7)

**Implicit GEMM**: A convolution implementation that computes patch addresses during tile loads without materializing im2col. (Chapter 7)

**Implicit leading 1**: The leading 1 of a normalized binary floating-point number, which IEEE 754 does not store. It gives FP32 24 bits of precision from 23 stored mantissa bits. (Chapter 2)

**Implicit quantization**: The TensorRT quantization mode in which a builder flag enabled INT8, a calibrator class chose per-tensor scales, and the builder decided layer by layer between INT8 and FP16 kernels. TensorRT 10.1 deprecated it and TensorRT 11.0 removed it. Compare explicit quantization. (Chapter 26)

**Implicit-quantization graph**: A floating-point operator graph whose precisions are selected during engine building. (Chapter 26)

**In-flight batching**: The TensorRT-LLM scheduling method that admits new requests and retires finished ones at every decode step, mixing prefill chunks and decode tokens in one batch. (Chapter 26)

**Inductor**: A PyTorch compiler backend that lowers supported graph patterns to kernels. (Chapter 26)

**INT16 activations**: 16-bit integer activations with INT8 weights, for tensors that need more resolution than 8 bits. The encoding depends on the runtime: TFLite's 16×8 mode uses symmetric INT16 with zero-point 0, while Qualcomm's toolchain, which calls the combination A16W8 or W8A16, defaults to asymmetric UINT16 with an offset. (Chapters 9, 25)

**INT32 bias**: A bias quantized at the accumulator scale \\(S_x S_w\\), which needs 32 bits because that scale is small. (Chapter 7)

**INT4**: A 4-bit integer format with 16 codes. The book's symmetric convention uses \\(S = \alpha/7\\) with codes in \\([-7, 7]\\). The asymmetric convention uses UINT4 codes 0 to 15 and an integer zero-point. (Chapter 20)

**Intermediate representation (IR)**: A compiler-readable program form rewritten through compiler passes. (Chapter 8)

**Interpolated LUT**: A sparse lookup table whose neighboring entries are combined to approximate outputs between stored knots. (Chapter 9)

**Isolated profile**: A per-layer SQNR profile in which each quantized layer receives the float model's input to that layer, so it measures only the error that layer adds. Compare accumulated profile. (Chapter 16)

## K

**K-quants**: The two-level block formats of llama.cpp's GGUF, which group 256 weights into a super-block of sub-blocks with quantized sub-block scales. Mixture names such as Q4_K_M are recipes over these types. (Appendix A)

**KIVI**: A KV-cache scheme that quantizes keys per channel over groups of 32 tokens and values per token. Recent keys and values sit in an FP16 residual window of up to 128 tokens; keys are quantized when the window fills, and values are quantized per token as they leave it. (Chapter 22)

**KL calibration**: see Entropy observer.

**KV cache**: The stored attention keys and values of every previous token. It grows with context length and is read at every decode step. (Chapter 22; glossed in Chapters 1 and 17)

**KV-cache size**: \\(2 \times n_{\text{layers}} \times n_{\text{kv}} \times d_{\text{head}} \times b \times T \times B\\) bytes for \\(B\\) sequences of \\(T\\) tokens at \\(b\\) bytes per element. (Chapter 22)

## L

**Large language model (LLM)**: A model that processes a sequence of tokens and predicts the next token. (Chapter 1; full treatment in Chapter 17)

**Latent weights**: The float weights that the optimizer updates during QAT. Only their fake-quantized codes reach the device. (Chapter 14)

**Layer normalization (LayerNorm)**: A normalization that centers a row by its mean and scales it by its variance. (Chapter 9)

**Layer-wise reconstruction objective**: The problem \\(\min_{\hat W} \lVert XW^\top - X\hat W^\top \rVert_F^2\\) with every row of \\(\hat W\\) on its grid, which GPTQ and AWQ approximately solve layer by layer. (Chapter 21)

**LayerNorm**: A normalization that subtracts each token's mean across channels, divides by its standard deviation, and applies a learned per-channel gain \\(\gamma\\) and offset \\(\beta\\). (Chapter 17)

**Lazy batch updates**: The GPTQ optimization that applies updates within blocks of 128 columns and propagates the accumulated update to the remaining columns with one matrix multiply per block. (Chapter 21)

**Learned Step Size Quantization (LSQ)**: A QAT method that makes the step size \\(S\\) a trained parameter, with a gradient derived through the STE that includes a term from clamped values. (Chapter 14)

**LightEval**: A language-model evaluation framework. (Appendix A)

**Linear SQNR**: The signal-to-quantization-error power ratio before conversion to decibels. (Chapter 6)

**LLM API**: The current TensorRT-LLM interface: a Python `LLM` object, the OpenAI-compatible `trtllm-serve` server and the `trtllm-bench` benchmark, which load a Hugging Face model directory, quantized or not, with no conversion or build step. (Chapter 26)

**LLM-QAT**: Quantization-aware fine-tuning of a large language model, often using teacher-generated targets. (Chapter 14)

**LLM.int8()**: A method that splits each linear layer at runtime into an FP16 product over input channels with any value above a threshold (6.0 by default) and an INT8 product over the rest. (Chapter 17)

**LM head**: The final model projection that produces a score (logit) for each vocabulary item. (Chapter 1; full treatment in Chapter 17)

**lm-evaluation-harness**: A task-suite harness for evaluating language models. (Appendix A)

**LoftQ**: A method that jointly initializes quantization and low-rank adapters for fine-tuning. (Chapter 20)

**Logits**: The unnormalized score (logit) for each vocabulary item produced by a language model before softmax. (Chapter 1)

**LongBench**: A benchmark suite for evaluating long-context language models. (Appendix A)

**Lookup table (LUT)**: A precomputed set of outputs indexed by quantized inputs. (Chapter 9)

**Lookup-table dequantization**: Dequantization of a non-uniform format such as NF4 by indexing a small table of levels with each code and multiplying by the block scale. (Chapter 20)

**LOP3**: A 32-bit instruction that evaluates a three-input Boolean truth table per bit. (Chapter 20)

**Loss scaling**: The FP16 training technique that multiplies the loss by a constant so small gradients move up into the representable range, and divides the constant out before the weight update. FP8 training replaces it with per-tensor scales. (Chapter 2; FP8 in Chapter 19)

**Lowering**: The staged compilation that replaces graph operators with lower-level operators closer to the target's instructions. With quantization, each stage must preserve the numerical contract of every tensor. (Chapter 8)

**LPBQ**: Low-power blockwise quantization, Qualcomm's implementation of block-wise INT4 weights, which stores a small integer factor per block and expands it onto a per-channel scale grid so that existing per-channel kernels run it. (Chapters 24, 25)

**LSQ**: see Learned Step Size Quantization.

## M

**MAC**: see Multiply-accumulate.

**Main loop**: The phase of a GEMM kernel that iterates over the reduction dimension and accumulates a tile of outputs in registers. (Chapter 10)

**Mantissa (significand)**: The floating-point field that holds the fractional digits of a number. The book uses "mantissa" for the stored bits. (Chapter 2)

**Many-to-one mapping**: The property of quantization that every real value within half a step of a grid point maps to that point's code, so an interval of width \\(S\\) collapses onto one code. (Chapter 4)

**Marlin**: A mixed-input FP16 × INT4 GEMM kernel design for NVIDIA Ampere-class GPUs that reaches close to the ideal speedup over FP16 for small batches through asynchronous pipelining, offline weight permutation and fast dequantization. (Chapter 20)

**Massive activations**: A few individual values in the residual stream, thousands of times larger than the median, located in one or two fixed channels and only at specific tokens such as the first token. (Chapter 17)

**Master weights**: The FP32 copy of the parameters that the optimizer updates during FP8 or BF16 training, kept because individual updates are smaller than one low-precision step. (Chapter 19)

**McNemar's test**: An exact paired test of whether the two directions of correctness change are equally likely. (Chapter 16)

**Mean squared error (MSE)**: The average squared quantization error over the elements of a tensor. (Chapter 6)

**Memory-bound**: A kernel whose speed is limited by memory bandwidth. It has arithmetic intensity below the ridge point. (Chapter 1)

**Merge Scale Mismatch**: The failure pattern in which branches with different scales meet at an add or concat. SQNR drops at the merge nodes. (Chapter 16)

**MHA**: Multi-head attention, the case of one KV head per query head. (Chapter 22)

**Microscaling (MX)**: The OCP block-scaling specification. Each block of 32 elements shares one E8M0 scale. The element formats are MXFP8, MXFP6, MXFP4 and MXINT8. (Chapter 19; preview in Chapter 5)

**Migration strength**: The SmoothQuant exponent \\(\alpha\\) that controls how much range moves from activations to weights. The smoothing factor is \\(s_j = x_j^{\alpha} / w_j^{1-\alpha}\\). Compare scaling exponent. (Chapter 18)

**MinMax observer**: An observer that sets the range to the smallest and largest values seen across all calibration batches. It never clips a calibration value. (Chapter 12)

**Mixed-input GEMM**: A GEMM kernel that multiplies operands of different types, such as FP16 activations and INT4 weights, unpacking and scaling the weights in registers before tensor-core MMA instructions. (Chapter 20)

**Mixed precision**: Assigning each layer its own precision, high where the layer needs it and low elsewhere. (Chapter 15)

**Mixture of experts (MoE)**: A model layer that routes each token to a selected subset of expert networks; only the selected experts process that token. (Chapter 1; full treatment in Chapter 23)

**MLA**: See Multi-head latent attention. (Chapter 22)

**MLIR quant dialect**: The MLIR dialect that records a tensor's quantization domain in its type: storage type, expressed float type, scale, zero-point and, for per-axis types, the quantized dimension. (Chapter 8)

**MMA**: Matrix multiply-accumulate, \\(D=AB+C\\). (Chapter 11)

**ModelOpt**: NVIDIA Model Optimizer (package `nvidia-modelopt`, formerly TensorRT Model Optimizer), the producer of quantized models on the NVIDIA stack. It inserts and calibrates quantizers in PyTorch or ONNX models, applies SmoothQuant, AWQ and QAT, and exports a Q/DQ ONNX graph or a unified Hugging Face checkpoint. (Chapter 26)

**Model repository**: The directory Triton loads models from, with one subdirectory per model that holds a `config.pbtxt` configuration and numbered version subdirectories with the model files, such as `1/model.plan`. (Chapter 26)

**MoE**: See Mixture of experts. (Chapters 1, 23)

**Moving-Average MinMax observer**: An observer that tracks an exponential moving average of each batch's minimum and maximum. QAT uses it. (Chapter 12)

**MQA**: Multi-query attention, the case of a single KV head shared by all query heads. (Chapter 22)

**MSE**: see Mean squared error.

**MSE-search observer**: An observer that sweeps candidate clipping thresholds and keeps the one that minimizes the mean squared error between the values and their quantize-dequantize reconstruction. (Chapter 12)

**Multi-head latent attention (MLA)**: An attention design that caches a compressed shared KV latent and a separate rotary-key component instead of full per-head keys and values. (Chapter 22)

**Multiply-accumulate (MAC)**: Multiplying two numbers and adding the product to a running sum, \\(a \leftarrow a + x \cdot w\\). One MAC counts as two operations. (Chapter 7)

**MX**: see Microscaling.

**MXFP4, MXFP6, MXFP8, MXINT8**: MX formats with E2M1, E3M2 or E2M3, E4M3 or E5M2, and 8-bit integer elements respectively, costing 4.25, 6.25, 8.25 and 8.25 bits per element including the shared scale. (Chapter 19)

## N

**NaN and infinity**: The special floating-point values encoded by an all-ones exponent. Infinity results from overflow and NaN from invalid operations such as \\(0/0\\). Integer formats have neither. (Chapter 2)

**NCHW / NHWC**: Tensor layouts ordered batch-channel-height-width / batch-height-width-channel. (Chapter 11)

**nChw16c**: A blocked tensor layout with channels split into blocks of 16, each block innermost. (Chapter 11)

**Next-token softmax**: The operation that converts vocabulary logits into a probability distribution for the next token. (Chapter 17)

**NF4**: NormalFloat4, a 4-bit non-uniform format whose 16 levels sit at quantiles of a standard normal distribution normalized to \\([-1, 1]\\), introduced with QLoRA. (Chapter 20)

**Nibble packing**: Storing two 4-bit codes per byte, element \\(2i\\) in the low nibble and element \\(2i + 1\\) in the high nibble. Interleaved orders let one mask-and-shift extract the codes a tensor-core fragment needs together. (Chapter 20)

**Non-saturating cast**: An FP8 conversion that turns values beyond the largest finite number into NaN (E4M3) or infinity (E5M2). PyTorch casts are non-saturating. (Chapter 19)

**Non-uniform grid**: A grid whose spacing varies, placing more levels where values are dense. Logarithmic grids, codebooks, NF4 and floating-point formats are non-uniform. (Chapter 3)

**Numerical contract**: The agreement between a tensor's producer and its consumers on its quantization domain. Lowering must preserve it, because consumers precompute constants from it. (Chapter 8)

**Numerical Overflow**: The failure pattern in which the accumulator or an intermediate value wraps or saturates, producing rare, input-dependent, very large errors. (Chapter 16)

**NVFP4**: NVIDIA's 4-bit format with E2M1 elements, blocks of 16 elements, unsigned UE4M3 local block scales and a second per-tensor FP32 scale. (Chapter 19)

**NVFP4 global scale**: The FP32 tensor-wide scale multiplied by each NVFP4 block’s UE4M3 local scale. (Chapter 19)

**NVIDIA Model Optimizer**: see ModelOpt.

## O

**OBS**: see Optimal Brain Surgeon.

**Observer**: A stateful module attached to a tensor during calibration that summarizes the values flowing through it and converts the summary into \\((S, Z)\\). Conversion removes it. (Chapter 12; glossed in Chapter 3)

**Observer and batch-norm freeze schedule**: The three QAT phases: warm-up with observers and batch-norm statistics updating, batch-norm freeze, then observer freeze, after which training continues against a fixed grid. (Chapter 14)

**Observer freezing**: Stopping all further observer updates so the quantization parameters become constants. Freezing is what makes quantization static. (Chapter 12)

**OCP**: The Open Compute Project, which publishes the 8-bit floating-point (E4M3, E5M2) and Microscaling specifications. (Chapter 19)

**Offset (QNN)**: QNN's form of the zero-point, stored with the opposite sign: offset \\(= -Z\\) and \\(\hat r = S(q + \text{offset})\\). QNN writes symmetric 8-bit weights with offset \\(-2^{b-1} = -128\\); other exporters write 0 with signed codes. (Chapter 25)

**OmniQuant**: A method that learns weight clipping thresholds and SmoothQuant-style equivalent transforms by gradient descent, one transformer block at a time. (Chapter 21)

**ONNX PTQ**: The ModelOpt entry point that quantizes an exported FP32 ONNX model with a file of calibration inputs and writes a Q/DQ graph, with no PyTorch code. It replaces the INT8 calibrators that TensorRT removed. Compare PyTorch PTQ. (Chapter 26)

**Operator fusion**: Replacing a chain of operators with one operator that computes the whole chain, keeping intermediates in registers or on-chip memory. It removes intermediate tensors and their boundaries. (Chapter 10)

**Op package**: A QNN package that adds a native kernel for an operator the HTP backend does not implement: an XML definition, a C++ skeleton generated by `qnn-op-package-generator` and a kernel built for the target architecture. It must be registered at every stage that loads the graph. (Chapter 25)

**Optimal Brain Surgeon (OBS)**: A pruning method that computes the optimal change to the remaining weights when one weight is forced to a given value under a quadratic loss. GPTQ applies it with "forced" meaning "rounded to the grid". (Chapter 21)

**Optimization profile**: The range of input shapes (min, opt and max) that a TensorRT engine accepts, with kernels tuned for the opt shape. (Chapter 26)

**Orthogonal invariance**: The identity \\(XW^\top = (XR)(WR)^\top\\) for any orthogonal \\(R\\), which lets rotation methods transform activations and weights while leaving the layer output unchanged. (Chapter 18)

**Oscillation**: The QAT behavior in which a latent weight near a rounding decision boundary flips between two codes at every step. (Chapter 14)

**Outlier ratio**: The book-wide outlier heuristic \\(\rho = \max \lvert x \rvert / P_{99.9}(\lvert x \rvert)\\), measured over the scope that shares one scale. A ratio above 10 leaves the bulk of the tensor fewer than 26 of 255 UINT8 steps. Compare channel outlier ratio. (Chapter 13)

**Overflow**: An integer result that exceeds the type's range. Two's-complement arithmetic wraps around and some instructions saturate, and neither raises an exception. (Chapter 7; type behavior in Chapter 2)

## P

**PACT**: Parameterized Clipping Activation, a QAT method that replaces ReLU with a clamp to \\([0, \alpha]\\) and learns the clipping level \\(\alpha\\). (Chapter 14)

**PagedAttention**: The vLLM KV-cache layout that stores the cache in fixed-size blocks allocated from a pool, with a per-sequence block table mapping logical to physical blocks. (Chapter 22)

**Paired accuracy difference**: For each evaluation item, reference-model correctness minus quantized-model correctness. (Chapter 16)

**Paired bootstrap confidence interval**: A percentile uncertainty interval formed by resampling paired item indices jointly. (Chapter 16)

**Paired sample-size planning**: A normal-approximation estimate using target difference, pilot discordance, type-I error, and power. (Chapter 16)

**ParetoQ**: A unified quantization-aware training framework for binary, ternary, and two- through four-bit models. (Chapter 21)

**Per-block quantization**: A granularity that assigns one scale to each tile of a tensor, such as 128 × 128 weight blocks or the 32-element blocks of MX formats. (Chapter 5)

**Per-channel quantization**: A granularity that names one axis of a tensor, the channel axis, and gives each index along it one scale shared across all other axes. For weights the channel axis is the output channel (axis 0 in [out, in] layout), the only choice the axis rule permits for an integer GEMM, and per-channel is the default for INT8 weights. Per-channel keys in a KV cache use the head dimension as the channel axis, with one scale per key channel shared across a group of tokens (Chapter 22). (Chapter 5)

**Per-group quantization**: A granularity that splits each weight row along the input dimension into groups of \\(g\\) elements, each with its own scale and optionally its own zero-point. (Chapter 5; full treatment in Chapter 20)

**Per-layer SQNR diffing**: Running the float and simulated models on the same inputs, capturing each layer's output in both, and computing SQNR and cosine similarity per layer to localize where error enters. (Chapter 16)

**Per-row scaling**: FP8 scaling with one scale per token for activations and one per output channel for weights. Both factor out of the GEMM and apply in the epilogue. (Chapter 19)

**Per-tensor quantization**: A granularity with one scale and zero-point for the whole tensor. (Chapter 5)

**Per-token quantization**: A granularity that gives each row of an activation matrix its own scale, usually computed at run time with absmax. It is a form of dynamic quantization. (Chapter 5; dynamic treatment in Chapter 15)

**Percentile observer**: An observer that builds a histogram and sets the range endpoints to chosen percentiles, such as 99.99, clipping the stated fraction of the tail on purpose. (Chapter 12)

**Perplexity**: The exponential of the mean negative log-likelihood of each actual next token on held-out text. Lower is better. (Chapter 17)

**Pipeline parallelism**: Placing consecutive layers on different GPUs or nodes. It adds pipeline bubbles but crosses the slower links only once per stage. (Chapter 26)

**Post-training quantization (PTQ)**: The workflow that converts a trained floating-point model into an integer model without further training, using a few hundred unlabeled inputs for calibration. (Chapter 13)

**Pre-RoPE and post-RoPE keys**: Keys cached before or after the rotary position embedding. Quantizing pre-RoPE keys preserves stable per-channel ranges, at the cost of applying RoPE after dequantization in the attention kernel. (Chapter 22)

**Precision boundary**: A transition between an integer region and a floating-point region of a mixed-precision graph, implemented by a quantize or dequantize operation with its own conversion and memory cost. (Chapter 11)

**Prediction-flip rate**: The fraction of inputs for which the predicted label or answer changes between two models; also called flip rate. (Chapter 16)

**Prefill**: The LLM phase that processes the whole prompt in one pass. Each weight is reused across all prompt tokens, so prefill is compute-bound. (Chapter 1; full treatment in Chapter 17)

**Progressive group quantization**: A method that quantizes weights per channel to INT8, then quantizes those codes per group to INT4. (Chapter 20)

**Prompt**: The input sequence of tokens that a language model processes before generating its next token. (Chapter 1)

**PT2E**: The PyTorch 2 export quantization flow, which captures the model with `torch.export`, lets a backend quantizer annotate tensors, and emits a QDQ graph through `prepare_pt2e` and `convert_pt2e`. (Chapter 13)

**PTQ**: see Post-training quantization.

**PTQ4DM**: A diffusion-model post-training quantization method with timestep-aware calibration. (Chapter 23)

**PTQ4ViT**: A post-training quantization method for vision transformers that uses twin uniform quantization. (Chapter 23)

**PV-Tuning**: Fine-tuning for extreme vector-quantized models without the straight-through estimator. (Chapter 21)

**PyTorch PTQ**: The ModelOpt entry point that quantizes the model in PyTorch with `mtq.quantize` and exports the fake-quantized model to a Q/DQ ONNX graph; the path to take when the same model also goes through QAT. Compare ONNX PTQ. (Chapter 26)

## Q

**Q-Diffusion**: A diffusion-model quantization method that uses timestep-aware calibration. (Chapter 23)

**Q30 arithmetic**: Fixed-point arithmetic with 30 fractional bits. (Chapter 9)

**Q31**: A 32-bit integer read as a fraction with 31 bits after the binary point. The fixed-point multiplier \\(M\\) of requantization is a Q31 value in \\([2^{30}, 2^{31})\\). (Chapter 9)

**Q31 multiplier**: A normalized signed INT32 encoding of a positive rescale factor, paired with a power-of-two exponent. (Chapter 9)

**QA-LoRA**: Quantization-aware low-rank adaptation designed to retain a quantized merged model. (Chapter 14)

**QAIRT**: Qualcomm AI Runtime SDK, the umbrella SDK that bundles the QNN and SNPE engines with a shared set of converters, a quantizer, backends and tools. (Chapter 25)

**QAT**: see Quantization-aware training.

**QDQ form**: A graph form that keeps floating-point operators and surrounds them with `QuantizeLinear` and `DequantizeLinear` nodes. Its semantics are defined by the float reference, and backends fuse DQ → op → Q patterns into integer kernels. (Chapter 8)

**Q/DQ fusion**: The TensorRT rewrite that absorbs the DQ nodes on the weights and activation inputs into a GEMM or convolution, which then reads INT8 codes, and the following Q node into its epilogue, which writes INT8 codes through requantization. (Chapter 26)

**Q/DQ propagation**: The TensorRT rewrite that moves DQ nodes later and Q nodes earlier through scale-preserving operators, so each DQ sits directly in front of a GEMM or convolution and each Q directly behind one. (Chapter 26)

**QDrop**: A reconstruction method that randomly bypasses activation quantization during optimization. (Chapter 13)

**QNN**: Qualcomm AI Engine Direct, the lower-level QAIRT engine. It exposes each accelerator as a backend library (`libQnnHtp.so` for the NPU) and compiles graphs into backend-specific context binaries. (Chapter 25)

**QOperator form**: A graph form in which every quantized operator is a distinct integer operator, such as ONNX `QLinearMatMul`, whose inputs include the quantization parameters. (Chapter 8)

**QoQ**: QServe’s progressive quantization method for W4A8KV4. (Chapter 20)

**QServe**: An LLM-serving system using QoQ and fused low-bit kernels. (Chapter 20)

**QTIP**: Trellis-coded vector quantization with incoherence processing for low-bit language-model weights. (Chapter 21)

**Qualcomm AI Engine Direct**: see QNN.

**Qualcomm AI Hub**: A hosted service that compiles, quantizes, profiles and runs models on real devices in a device farm, and publishes pre-quantized models through the `qai-hub-models` package. (Chapter 25)

**Quantization**: Replacing a value from a wide, finely spaced set with a code from a small, coarsely spaced set plus shared metadata that interprets the codes. Formally, the map \\(q = \mathrm{clamp}(\mathrm{round}(r/S) + Z, q_{\min}, q_{\max})\\). (Chapter 1 informally; Chapter 4)

**Quantization-aware training (QAT)**: Training or fine-tuning with fake quantization in the forward pass, so every weight is optimized for the quantized model the device will run. (Chapter 14)

**Quantization boundary**: A point in the graph where a value moves from one quantization domain to another, such as the INT32 accumulator of a GEMM becoming an 8-bit tensor. Each one is implemented by requantization. (Chapter 8)

**Quantization domain**: The full description that turns a stored integer into a real number: the integer type, the scale and the zero-point, plus the axis for per-channel tensors. (Chapter 8)

**Quantization error**: The difference \\(\varepsilon = \hat r - r\\) between a reconstructed value and the original. (Chapter 6)

**Quantization grid**: The finite set of real values, one per code, laid across a chosen interval. (Chapter 3)

**Quantization parameters**: The scale and zero-point of a tensor, which form a contract between the producer of the codes and every consumer. (Chapter 4)

**Quantization saturation**: see Saturation.

**QuantizationSimModel**: see QuantSim.

**Quantize-on-write**: Quantizing new keys and values in the kernel that writes them to the KV cache, after the K and V projections and RoPE; also called quantize-on-store. (Chapter 22)

**QuantSim**: AIMET's QuantizationSimModel, a copy of the model with fake-quantization nodes at every boundary the target quantizes. A target configuration such as `htp_v75` makes its fusions and quantizer placement match the compiler's. (Chapter 25)

**QuaRot**: A rotation method that folds the norm gains into the following linear layers, rotates the residual stream offline with a randomized Hadamard matrix, and adds three online Hadamard transforms where a rotation cannot be folded: on the input of down_proj, across heads on the input of o_proj, and on queries and keys after RoPE so the KV cache stores rotated keys. (Chapter 18)

**QuIP#**: A 2-bit weight method that applies randomized Hadamard transforms to weights and inputs and quantizes groups of eight weights jointly to points of the E8 lattice codebook. (Chapter 21)

## R

**Randomized Hadamard transform**: A Hadamard transform preceded by random sign flips to spread coordinate outliers. (Chapter 18)

**Range–resolution trade-off (range–precision trade-off)**: At a fixed bit width, widening the interval makes every step larger, and narrowing it makes steps smaller at the cost of clipping values outside it. (Chapter 3)

**Rank-one rescale**: The outer product of per-token activation scales and per-output-channel weight scales applied after an integer GEMM. (Chapter 7)

**Rate-distortion bound**: The minimum mean-squared error achievable at a specified bit rate for a source distribution. For a Gaussian source, \\(D(R)=\\sigma^2 2^{-2R}\\). (Chapter 3)

**Reader rotation**: The basis change \\(W\\mapsto WR\\), paired with activation transform \\(X\\mapsto XR\\). (Chapter 18)

**Reconstructed value**: The real value \\(\hat r = S(q - Z)\\) that dequantization returns for a code. (Chapter 4)

**reduce_range**: A PyTorch x86 option that quantizes activations to 7 bits, [0, 127], so `vpmaddubsw` pair sums fit in INT16, at the cost of one bit of resolution. (Chapter 11)

**Relax / Relay QNN**: TVM high-level graph IR / Relay explicit quantized operator set. (Chapter 8)

**RepQ-ViT**: A vision-transformer post-training quantization method based on scale reparameterization. (Chapter 23)

**Requantization**: Converting a value from one quantization domain to another: multiply by the ratio of scales, round, add the output zero-point, and clamp to the output type. (Chapter 9)

**Residual stream**: The sequence of token vectors, shape [tokens, hidden], that every transformer layer reads and adds its update to. (Chapter 17)

**Resolution**: The step size of a grid. Two values closer than one step can land on the same code. (Chapter 3)

**Resolution Collapse**: The failure pattern in which an outlier stretches the range and leaves few levels for typical values. Its signature is an outlier ratio above 10 with low saturation. (Chapter 16)

**Restricted range**: The INT8 code range \\([-127, 127]\\) used by symmetric quantization, which makes the grid exactly symmetric and avoids the \\((-128) \times (-128)\\) product. (Chapter 4)

**Ridge point**: The arithmetic intensity \\(I_{\mathrm{ridge}} = P/B\\) at which a roofline changes from memory-bound to compute-bound. (Chapter 1)

**RMSNorm**: A normalization that divides each token's vector by its root mean square and applies a per-channel gain, with no mean subtraction or offset. Llama-style models use it. (Chapter 17)

**RNE**: see Round half to even.

**Roofline model**: The bound \\(\min(P, I \cdot B)\\) on attainable throughput for a kernel of intensity \\(I\\) on a machine with peak compute \\(P\\) and bandwidth \\(B\\). (Chapter 1)

**RoPE**: Rotary position embeddings, which rotate each pair of query and key channels by an angle that depends on the token position. (Chapter 22)

**Rotation methods**: Methods such as QuaRot and SpinQuant that multiply activations and weights by an orthogonal matrix to spread every outlier across all channels. (Chapter 18)

**Round half away from zero**: Rounding to the nearest value with ties broken away from zero, the behavior of C's `round()`. (Chapter 2)

**Round half to even (RNE)**: Rounding to the nearest value with ties broken toward the neighbor whose last digit is even. It is the IEEE 754 default and the book's meaning of \\(\mathrm{round}(\cdot)\\). (Chapter 2)

**Round-to-nearest (RTN)**: The baseline weight quantizer \\(q = \mathrm{clamp}(\mathrm{round}(w/S), q_{\min}, q_{\max})\\), applied to each weight independently with the scale that covers it (per channel, per group or other) and the code range of the target format. It needs no data and minimizes each weight's own error, which differs from minimizing the layer's output error. (Chapter 13; group scales in Chapters 20 and 21)

**Rounding error**: The quantization error of values inside the range, bounded by \\(S/2\\) under round-to-nearest. (Chapter 6)

**Rounding mode**: The rule that decides which neighbor a value between two representable values converts to. (Chapter 2)

**Rounding Noise**: The failure pattern in which the step size is too coarse for the signal and error spreads evenly over all values. Layer SQNR sits close to the \\(S^2/12\\) prediction. (Chapter 16)

**Rounding right shift**: A right shift that adds a rounding offset first, dividing by a power of two with round-to-nearest and ties away from zero. It is the second step of integer requantization. (Chapter 9)

**Router**: The network that scores experts and selects the top-k experts for a token. (Chapter 23)

**RTN**: see Round-to-nearest.

**RULER**: A benchmark suite for evaluating long-context language models. (Appendix A)

## S

**Saturating cast**: An FP8 conversion that clamps values beyond the largest finite number to ±448 (E4M3) or ±57,344 (E5M2). (Chapter 19)

**Saturating rounding doubling high multiply (SRDHM)**: The first step of gemmlowp-style requantization. It computes \\(\mathrm{round}(A \cdot M / 2^{31})\\) from the 64-bit product of the accumulator and the Q31 multiplier, with ties rounded toward \\(+\infty\\) as the Arm NEON `SQRDMULH` instruction does, and saturates the single overflow case. (Chapter 9)

**Saturation**: Clamping a value to the nearest end of a representable range. The book uses two senses. Quantization saturation clamps the computed code to \\([q_{\min}, q_{\max}]\\) when a real value is encoded, and its clipping error is part of the representation (Chapter 3). Arithmetic saturation is the behavior of integer instructions that clamp an overflowing result to the extremes of the register type, an alternative to wraparound (Chapter 2; Chapters 7 and 11). (Chapter 3)

**Scale**: The real-valued width \\(S\\) of one grid step, which converts codes back to real values. (Chapter 4)

**Scale alignment**: Giving both inputs of an elementwise add one shared domain, so the add combines codes without rescaling its inputs. The rescales move into the producers' output stages. (Chapter 9)

**Scale metadata**: The scales and zero-points a quantized tensor stores alongside its codes. Its cost grows as granules shrink. (Chapter 5)

**Scale reparameterization**: Folding channel-wise quantization scales into model parameters to use a simpler inference scale. (Chapter 23)

**Scale-preserving operator**: An operator that moves or selects values without computing new ones, such as reshape, transpose, max-pool, concat with a shared domain, or ReLU as a clamp, so its output can stay in the input's domain. (Chapter 8)

**Scale unification**: Assigning the output's domain to every input of a concat, so each producer requantizes into that domain. Narrower inputs lose resolution. (Chapter 9)

**Scaling exponent**: The AWQ exponent \\(\alpha\\) in the channel scale \\(s_k = \bar x_k^{\alpha}\\), chosen by grid search over \\([0, 1)\\) to minimize the layer's output error. It shares the symbol with SmoothQuant's migration strength and plays a different role. (Chapter 21)

**SDOT and UDOT**: Arm dot-product instructions (Armv8.2-A onward) that multiply groups of four signed or unsigned bytes and add each group's sum to a 32-bit lane. (Chapter 11)

**Sensitivity analysis**: Measuring how much each layer contributes to the quantization loss, usually by quantizing one layer at a time against a float baseline. It is the input to every mixed-precision decision. (Chapter 15)

**Sequential calibration**: Calibrating layer by layer with the upstream layers already fake-quantized, so each observer sees the error that earlier boundaries inject. It matters most at low bit widths. (Chapter 12)

**Sequential MSE**: An AIMET weight technique that searches each layer's weight-scale candidates for the one that minimizes the layer's output error, using inputs produced by the already-quantized preceding layers. It is cheaper than AdaRound and the default weight technique in Qualcomm's LLM recipes. (Chapter 25)

**Shared memory**: Programmer-managed on-chip storage shared by threads in a block. (Chapter 11)

**Sign**: The floating-point bit that is 0 for positive values and 1 for negative ones. (Chapter 2)

**Signal-to-quantization-noise ratio (SQNR)**: The ratio of signal power to quantization-error power, expressed in decibels. (Chapter 6)

**Signed and unsigned integers**: Integer formats whose codes denote \\(0\\) to \\(2^b - 1\\) (unsigned) or, in two's complement, \\(-2^{b-1}\\) to \\(2^{b-1} - 1\\) (signed). (Chapter 2)

**Signedness**: Which integers a format's codes denote, such as [0, 255] for UINT8 or [-128, 127] for INT8. It is a separate decision from symmetry. (Chapter 4)

**Signedness errors**: Implementation bugs in which codes written in one signedness are read in the other, producing wrap-around for half the values. (Chapter 16)

**Scalar quantization**: Quantizing each value independently to one of a fixed set of scalar levels. (Chapter 3)

**Shape gain**: The reduction in quantization error from codebook cells shaped to fit the source distribution rather than axis-aligned scalar cells. (Chapter 3)

**Silent Fallback**: The runtime failure pattern in which an operator runs in float without warning. (Chapter 16)

**Simulated graph**: A QDQ graph executed entirely in floating point. Every quantized tensor carries the rounding and clipping of its integer domain while the arithmetic stays in float. (Chapter 8)

**SMMLA and USDOT**: Arm I8MM instructions. `SMMLA` performs a 2 × 8 by 8 × 2 INT8 matrix multiply-accumulate, and `USDOT` a mixed-sign dot product. (Chapter 11)

**Smoothing factor**: The per-input-channel factor \\(s_j\\) by which SmoothQuant divides column \\(j\\) of \\(X\\) and multiplies column \\(j\\) of \\(W\\). (Chapter 18)

**SmoothQuant**: A method that rescales each input channel to move range from the activations into the weights, \\(XW^\top = (X\,\mathrm{diag}(s)^{-1})(W\,\mathrm{diag}(s))^\top\\), and folds the rescaling into neighbouring operators so it costs nothing at runtime. (Chapter 18)

**SNPE**: Snapdragon Neural Processing Engine, the older, higher-level QAIRT engine with its own runtime API. It loads the same DLC format as QNN and is legacy for new projects. (Chapter 25)

**Softmax**: The operation that converts a set of scores (logits) into probabilities that sum to one. (Chapter 1; full treatment in Chapter 17)

**Softmax quantization**: Representing the softmax output, a probability in \\([0, 1]\\), on a fixed UINT8 grid with scale \\(1/256\\) and zero-point 0. Long contexts push small probabilities below the first step. (Chapter 17)

**Space-filling gain**: The improvement over scalar quantization when a multidimensional codebook fills vector space more efficiently; its high-rate Gaussian limit is about 1.53 dB. (Chapter 3)

**Speculative decoding**: A decoding method that verifies several draft-model token proposals with a target model. (Chapter 23)

**SpinQuant**: A rotation method that learns the offline rotations on a small calibration set, using the Cayley parametrization to keep them orthogonal. (Chapter 18)

**Split-K reduction**: A GEMM strategy that partitions the reduction dimension among thread blocks and combines their partial sums. (Chapters 16, 20)

**SpQR**: Sparse-quantized representation, which keeps the weights with the largest quantization error in FP16 as a sparse matrix and quantizes the rest in very small groups of 16 weights whose scales and zero-points are themselves quantized to 3 bits. (Chapter 21)

**SQNR**: see Signal-to-quantization-noise ratio.

**SRDHM**: see Saturating rounding doubling high multiply.

**StableHLO**: A portable specification of high-level tensor operations used by OpenXLA. (Chapter 8)

**Static quantization**: Quantization that fixes every parameter, including every activation scale and zero-point, before inference starts, typically from calibration. (Chapter 12; named in Chapter 4)

**Stationary point**: A point where the first derivative of the loss with respect to the weights is zero, permitting a local second-order loss approximation. (Chapter 6)

**STE**: see Straight-through estimator.

**Step size**: The distance between neighbouring points of a uniform grid. Chapter 4 renames it the scale. (Chapter 3)

**Stochastic rounding**: Rounding up with probability equal to the fractional part and down otherwise, so the expected result equals the input. Low-precision training uses it to keep small, consistent updates. (Chapter 2; usage in Chapter 19)

**Straight-through estimator (STE)**: The QAT gradient rule that treats the derivative of rounding as 1 in the backward pass while keeping true rounding in the forward pass. (Chapter 14)

**Stream-K**: A scheduling strategy that distributes reduction work units across thread blocks to improve utilization of short-M GEMMs. (Chapter 20)

**Streaming multiprocessor (SM)**: A GPU execution unit that schedules thread groups and provides registers and on-chip storage. (Chapter 11)

**Strongly typed network (strong typing)**: A TensorRT network in which the type of each tensor follows from the types of the inputs, weights and explicit Cast and Q/DQ operations, so the builder never lowers precision on its own. Every TensorRT 11 network is strongly typed; TensorRT 10.x enables it with the `STRONGLY_TYPED` creation flag or `--stronglyTyped`. Compare weak typing. (Chapter 26)

**Subnormal**: A floating-point value with an all-zeros exponent field and a nonzero mantissa. Subnormals fill the gap between zero and the smallest normal number with evenly spaced values of falling relative precision. (Chapter 2)

**SVDQuant**: A diffusion quantization method that isolates outliers in a higher-precision low-rank branch. (Chapter 23)

**SwiGLU**: The gated MLP of Llama-style models, \\(\mathrm{SiLU}(XW_{\text{gate}}^\top) \odot XW_{\text{up}}^\top\\) followed by the down projection. (Chapter 17)

**Symmetric quantization**: Affine quantization with the grid centered on zero: it covers \\([-\alpha, \alpha]\\) with \\(\alpha\\) the largest magnitude and fixes \\(Z = 0\\) on a signed format. (Chapter 4)

**Symmetry**: Whether the real-valued grid is centered on zero. It is a separate decision from signedness. (Chapter 4)

**Systematic outlier features**: A small, fixed set of hidden channels whose values in the inputs to linear layers are tens to hundreds of times larger than the other channels. They emerge in transformer language models from about 6.7 billion parameters. (Chapter 17)

## T

**Tactic**: TensorRT's name for a candidate kernel implementation. The builder times the tactics of every fused layer on the build GPU and keeps the fastest. (Chapter 26)

**Tail Clipping**: The failure pattern in which the range is too narrow and large values saturate. The saturation rate sits far above the observer's nominal clipped fraction. (Chapter 16)

**Teacher model**: A full-precision reference model that supplies target outputs for distillation. (Chapter 14)

**Teacher-forced evaluation**: An evaluation that compares next-token predictions while feeding both models the same reference tokens. (Chapter 24)

**Tensor core**: An NVIDIA matrix unit that operates on whole matrix fragments at warp level, for example the Ampere `mma.sync` m16n8k32 INT8 instruction with INT32 accumulation. (Chapter 11; glossed in Chapter 1)

**Tensor parallelism**: Splitting each linear layer's weights across GPUs and all-reducing the partial results twice per layer. Its degree must divide the numbers of attention heads and KV heads, and it needs NVLink-class links to be practical. (Chapter 26)

**TensorQuantizer**: The ModelOpt module that `mtq.quantize` places on a layer's inputs, weights and optionally outputs: the fake-quantization node of the simulated model. (Chapter 26)

**TensorRT**: NVIDIA's compiler and runtime for general networks. It parses an ONNX graph, fuses operators and Q/DQ pairs into kernels, times candidate kernels on the target GPU, and serializes the result as an engine. (Chapter 26)

**TensorRT-LLM**: NVIDIA's runtime for large language models. Since releases 1.2 and 1.3 it is a PyTorch-based library with hand-written attention, GEMM and mixture-of-experts kernels, a paged KV-cache manager and in-flight batching, which loads ModelOpt checkpoints directly and builds no TensorRT engine. (Chapter 26)

**TF32**: An internal format of NVIDIA tensor cores that rounds FP32 inputs to a 10-bit mantissa before multiplication and accumulates in FP32. It combines the range of FP32 with the precision of FP16. (Chapter 2)

**TFLite delegate**: A backend that receives supported TensorFlow Lite subgraphs for execution. (Chapter 11)

**Timing cache**: A file of tactic timings that TensorRT reuses when it rebuilds on the same GPU and TensorRT version. It shortens builds and makes tactic selection, and therefore the engine's output bits, repeatable. (Chapter 26)

**Token**: A word or subword unit in the sequence processed by a language model. (Chapter 1)

**Token-dynamic**: Activation range variation along the token dimension, in which some tokens produce much larger values than others and the magnitudes change from input to input. Per-token scales computed at run time absorb it. (Chapter 5; full treatment in Chapter 17)

**Tokenizer**: A mapping from text to model token IDs. (Chapter 1)

**Torch-TensorRT**: A compiler that runs PyTorch programs through TensorRT with no ONNX step; operators TensorRT cannot run stay in PyTorch. (Chapter 26)

**TOSA**: Tensor Operator Set Architecture, a portable accelerator-oriented operator set. (Chapter 8)

**Trellis-coded vector quantization**: A method that encodes a sequence of vector choices through state-dependent transitions in a trellis. (Chapter 21)

**Triton Inference Server**: NVIDIA's model server. It hosts models behind HTTP and gRPC endpoints with dynamic batching, model versioning and metrics, through a TensorRT backend for engines and a TensorRT-LLM backend for LLMs. (Chapter 26)

**trtexec**: TensorRT's command-line tool that builds an engine from an ONNX file and benchmarks it with synthetic inputs. In TensorRT 11 it keeps only the options for shapes, memory, caching and benchmarking; the precision options are removed. (Chapter 26)

**Truncation**: Rounding toward zero by discarding the fractional part, the behavior of a C cast from float to integer. (Chapter 2)

**Twin uniform quantization**: PTQ4ViT’s use of two uniform quantization ranges for challenging activation distributions. (Chapter 23)

**Two's complement**: The signed integer encoding in which the top bit has weight \\(-2^{b-1}\\). Addition, subtraction and multiplication use the same circuits as unsigned arithmetic. (Chapter 2)

## U

**UE4M3**: Unsigned 8-bit E4M3 encoding used for NVFP4 local block scales. (Chapter 19)

**UE8M0**: The OCP 1.1 name for the unsigned exponent-only E8M0 microscaling format. (Chapter 19)

**ULP**: see Unit in the last place.

**Unified Hugging Face checkpoint**: ModelOpt's LLM export format: safetensors files with the quantized weights and their scales, plus an `hf_quant_config.json` that records the format of each layer and of the KV cache. TensorRT-LLM, vLLM and SGLang load it. (Chapter 26)

**Uniform grid**: A grid with one step size across its whole interval. Deployed integer kernels use uniform grids almost exclusively. (Chapter 3)

**Unit in the last place (ULP)**: The distance between adjacent representable floating-point values in a binade. It grows in proportion to the value. (Chapter 2)

**Unit roundoff**: The largest relative error of round-to-nearest in a floating-point format with \\(p\\) mantissa bits, \\(u = 2^{-(p+1)}\\), which is \\(2^{-24}\\) for FP32. (Chapter 2)

## V

**Vector quantization**: Assigning a code from a multidimensional codebook to a group of values, rather than quantizing each value independently. (Chapter 3; applications in Chapter 21)

**Vision transformer (ViT)**: A transformer that treats image patches as a token sequence. (Chapter 23)

**VNNI (`vpdpbusd`)**: The x86 AVX-512 VNNI instruction that multiplies four UINT8 values by four INT8 values and adds the products directly to a 32-bit lane. INT8 activations need a +128 offset and a matching correction to use it. (Chapter 11)

**`vpmaddubsw`**: The pre-VNNI x86 instruction that multiplies UINT8 by INT8 bytes and adds adjacent pairs of products into 16-bit lanes with signed saturation. Full-range UINT8 activations can saturate it. (Chapter 11)

**VTCM**: Vector Tightly Coupled Memory, the software-managed on-chip SRAM of a few megabytes through which the Hexagon NPU's HVX and HMX units exchange tiles. The compiler takes its budget as a configuration value (`vtcm_mb`). (Chapter 25)

**vtcm_mb**: A per-graph VTCM compiler budget; it does not measure physical VTCM capacity. (Chapter 25)

## W

**W8A8-FP8**: Inference with E4M3 weights and E4M3 activations, the common FP8 configuration on Hopper-class and newer GPUs. (Chapter 19)

**Warp**: A group of 32 NVIDIA CUDA threads scheduled together. (Chapter 11)

**Weak typing**: The TensorRT mode in which precision flags let the builder choose each layer's precision on timing, the setting under which Silent Fallback occurred. TensorRT 10.12 deprecated it and TensorRT 11.0 removed it. Compare strongly typed network. (Chapter 26)

**Weight-and-activation quantization**: Schemes such as W8A8 and W4A4 that run the matrix multiplication itself in low precision and therefore must quantize activations. They speed up compute-bound prefill. (Chapter 17)

**Weight headroom**: The spare range in a weight row available to absorb SmoothQuant factors. Layers whose weights already have outlier rows or columns lack it. (Chapter 18)

**Weight-only quantization**: Storing only the weights in low precision. The kernel converts them to FP16 or BF16 in registers and multiplies in floating point, which cuts the memory traffic of decode. (Chapter 1; full treatment in Chapter 20)

**Weight pre-packing**: Reordering a weight tensor once, at load or compile time, into the order a specific instruction consumes, padding each dimension to a multiple of its block. (Chapter 11)

**Weights**: The learned parameters of a model, fixed after training and known before deployment. (Chapter 1)

**Weight sharing**: A context-binary feature in which several graphs, such as an LLM's prefill and decode graphs, read the same weight buffers, so the binary stores the weights once. (Chapter 25)

**Weight stripping and refit**: Building a TensorRT plan without its refittable weights (`--stripWeights`) and refitting them from the original ONNX file at load time. One small plan then serves several fine-tuned weight sets of the same architecture; a quantized engine needs weights quantized with the same scales structure. (Chapter 26)

**wgmma**: Hopper asynchronous matrix-multiply-accumulate instruction family for a 128-thread warpgroup. (Chapters 11, 20)

**Winograd convolution**: A convolution transform that reduces multiplications for small spatial kernels. (Chapter 7)

**Wraparound**: Two's-complement overflow behavior in which the result is the true value modulo \\(2^{\text{bits}}\\), so INT8 \\(127 + 1\\) yields \\(-128\\). It raises no exception. (Chapter 7; type behavior in Chapter 2)

**Writer rotation**: The transform \\(W\\mapsto R^\\top W\\), which expresses the output in the rotated residual basis. (Chapter 18)

**WxAy notation**: The naming of a scheme by the precision of the weights (W) and the activations (A) that enter the matrix multiplications, for example W8A8 or W4A16. On GPUs A16 denotes 16-bit floating-point activations; on Qualcomm NPU stacks it denotes 16-bit integer activations, UINT16 with an offset by default. (Chapters 17, 25)

## Z

**Zero-point**: The integer code \\(Z\\) that represents real zero, which fixes the position of the grid. (Chapter 4)

**Zero-point errors**: Implementation bugs in which a producer and a consumer disagree on the zero-point, shifting every reconstructed value by \\(Z \cdot S\\). (Chapter 16)

**ZeroQ**: A data-free calibration method that synthesizes inputs to match stored batch-normalization statistics. (Chapter 13)
