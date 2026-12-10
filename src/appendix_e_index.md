# Appendix E: Subject Index

The index points to sections that define or explain each subject.

## A

- **Accumulator width** — [Bit growth and accumulator width](ch07_integer_arithmetic.md#bit-growth-and-accumulator-width).
- **Activation outliers** — [The W8A8 baseline and its asymmetry](ch18_activation_outliers.md#the-w8a8-baseline-and-its-asymmetry).
- **AdaRound** — [AdaRound](ch13_post_training_quantization.md#adaround).
- **Additive quantization** — [Vector, lattice, and trellis quantization](ch21_gptq_awq.md#vector-lattice-and-trellis-quantization).
- **Affine mapping** — [Scale and zero-point](ch04_affine_mapping.md#scale-and-zero-point).
- **AWQ** — [AWQ](ch21_gptq_awq.md#awq).

## B

- **Batch-normalization folding** — [Batch-norm folding](ch10_operator_fusion.md#batch-norm-folding).
- **Bit growth** — [Bit growth and accumulator width](ch07_integer_arithmetic.md#bit-growth-and-accumulator-width).
- **Block-wise scaling** — [Granularity: per-tensor, per-row and block-wise](ch19_fp8_formats_and_scaling.md#granularity-per-tensor-per-row-and-block-wise).
- **Bootstrap evaluation** — [Statistical significance and long generations](ch24_choosing_a_strategy.md#statistical-significance-and-long-generations).

## C

- **Calibration** — [The calibration process](ch12_calibration_and_observers.md#the-calibration-process).
- **Capability envelope** — [The capability envelope](ch11_hardware_execution_constraints.md#the-capability-envelope).
- **Channel outliers** — [Systematic outlier channels](ch17_transformer_challenges.md#systematic-outlier-channels).
- **Codebook** — [Scalar and vector quantization](ch03_quantization_grids.md#scalar-and-vector-quantization).
- **Compiler stacks** — [Compilers and evaluation tools](appendix_a_tools_and_runtimes.md#compilers-and-evaluation-tools).
- **Convolution lowering** — [Convolution as a matrix product](ch07_integer_arithmetic.md#convolution-as-a-matrix-product).
- **Cross-layer equalization** — [Cross-layer equalization](ch13_post_training_quantization.md#cross-layer-equalization).

## D

- **Depthwise convolution** — [Convolution as a matrix product](ch07_integer_arithmetic.md#convolution-as-a-matrix-product).
- **Diffusion models** — [Diffusion models](ch23_moe_vision_diffusion.md#diffusion-models).
- **Double rounding** — [Rounding modes and bit-exactness](ch09_requantization.md#rounding-modes-and-bit-exactness).
- **Dynamic quantization** — [Dynamic quantization](ch15_dynamic_and_mixed_precision.md#dynamic-quantization).

## E

- **E4M3** — [E4M3](ch19_fp8_formats_and_scaling.md#e4m3).
- **Entropy/KL calibration** — [Entropy (KL) calibration](ch12_calibration_and_observers.md#entropy-kl-calibration).
- **Evaluation harnesses** — [Compilers and evaluation tools](appendix_a_tools_and_runtimes.md#compilers-and-evaluation-tools).
- **Expert routing** — [Calibration coverage and router stability](ch23_moe_vision_diffusion.md#calibration-coverage-and-router-stability).

## F

- **Fake quantization** — [Fake quantization](ch14_quantization_aware_training.md#fake-quantization).
- **FP4 and microscaling** — [FP4 and MX training](ch19_fp8_formats_and_scaling.md#fp4-and-mx-training).
- **FP8 scaling** — [Scaling FP8 tensors](ch19_fp8_formats_and_scaling.md#scaling-fp8-tensors).

## G

- **GELU** — [Integer nonlinear operators](ch09_requantization.md#integer-nonlinear-operators).
- **GPTQ** — [GPTQ](ch21_gptq_awq.md#gptq).
- **Group-wise quantization** — [Group-wise quantization](ch20_weight_only_and_groupwise.md#group-wise-quantization).
- **Grouped GEMM** — [Grouped expert computation](ch23_moe_vision_diffusion.md#grouped-expert-computation).

## H

- **Hadamard transforms** — [Hadamard transforms](ch18_activation_outliers.md#hadamard-transforms).
- **Hardware capability envelope** — [The capability envelope](ch11_hardware_execution_constraints.md#the-capability-envelope).

## I

- **im2col** — [Convolution as a matrix product](ch07_integer_arithmetic.md#convolution-as-a-matrix-product).
- **INT8 classifier walkthrough** — [Walkthrough 1](appendix_b_end_to_end_walkthroughs.md#walkthrough-1-an-int8-classifier).
- **Integer addition** — [Integer addition with different scales](ch09_requantization.md#integer-addition-with-different-scales).
- **Integer nonlinear operators** — [Integer nonlinear operators](ch09_requantization.md#integer-nonlinear-operators).
- **Intermediate representation** — [Lowering and the numerical contract](ch08_quantized_computation_graphs.md#lowering-and-the-numerical-contract).

## K

- **KV cache** — [The KV cache](ch22_kv_cache_quantization.md#the-kv-cache).
- **KV quantize-on-write** — [Quantize-on-write and dequantize-in-kernel](ch22_kv_cache_quantization.md#quantize-on-write-and-dequantize-in-kernel).

## L

- **Layer normalization** — [Normalization: LayerNorm and RMSNorm](ch17_transformer_challenges.md#normalization-layernorm-and-rmsnorm).
- **LLM projection walkthrough** — [Quantize projection activations](appendix_b_end_to_end_walkthroughs.md#step-2b-quantize-projection-activations-chapters-18-and-19).
- **Logits** — [A transformer primer for quantization](ch17_transformer_challenges.md#a-transformer-primer-for-quantization).
- **LSQ** — [LSQ](ch14_quantization_aware_training.md#lsq).

## M

- **Mixed precision** — [Mixed precision](ch15_dynamic_and_mixed_precision.md#mixed-precision).
- **Mixture of experts** — [Mixture-of-experts models](ch23_moe_vision_diffusion.md#mixture-of-experts-models).
- **Multi-head latent attention** — [Multi-head latent attention](ch22_kv_cache_quantization.md#multi-head-latent-attention).

## N

- **Next-token softmax** — [Softmax](ch17_transformer_challenges.md#softmax).
- **NVFP4** — [NVFP4](ch19_fp8_formats_and_scaling.md#nvfp4).

## O

- **Observer algorithms** — [Observer algorithms](ch12_calibration_and_observers.md#observer-algorithms).
- **Outlier ratio** — [The outlier ratio](ch13_post_training_quantization.md#the-outlier-ratio).

## P

- **Paired accuracy evaluation** — [Measuring accuracy reliably](ch16_diagnosing_failures.md#measuring-accuracy-reliably).
- **Per-token quantization** — [Per-token quantization](ch05_quantization_granularity.md#per-token-quantization).
- **Post-training quantization** — [The PTQ pipeline](ch13_post_training_quantization.md#the-ptq-pipeline).
- **Prefill and decode** — [Prefill and decode](ch01_why_quantize.md#prefill-and-decode).

## Q

- **Q/DQ graphs** — [Two graph forms: QOperator and QDQ](ch08_quantized_computation_graphs.md#two-graph-forms-qoperator-and-qdq).
- **QAT** — [What QAT optimizes](ch14_quantization_aware_training.md#what-qat-optimizes).
- **QServe and W4A8** — [W4A8 and QServe](ch20_weight_only_and_groupwise.md#w4a8-and-qserve).
- **Quantization error** — [Measuring error: MSE, SQNR and cosine similarity](ch06_quantization_error.md#measuring-error-mse-sqnr-and-cosine-similarity).
- **Quantization granularity** — [What granularity means](ch05_quantization_granularity.md#what-granularity-means).

## R

- **Rate-distortion bound** — [Scalar and vector quantization](ch03_quantization_grids.md#scalar-and-vector-quantization).
- **Requantization** — [The requantization operation](ch09_requantization.md#the-requantization-operation).
- **RMSNorm** — [Normalization: LayerNorm and RMSNorm](ch17_transformer_challenges.md#normalization-layernorm-and-rmsnorm).
- **Rotation methods** — [Rotation methods](ch18_activation_outliers.md#rotation-methods).

## S

- **Scale and zero-point** — [Scale and zero-point](ch04_affine_mapping.md#scale-and-zero-point).
- **Softmax** — [Integer nonlinear operators](ch09_requantization.md#integer-nonlinear-operators).
- **Speculative decoding** — [Quantized drafts in speculative decoding](ch23_moe_vision_diffusion.md#quantized-drafts-in-speculative-decoding).
- **Split-K reduction** — [Mixed-input GEMM kernels](ch20_weight_only_and_groupwise.md#mixed-input-gemm-kernels).
- **SQNR** — [Measuring error: MSE, SQNR and cosine similarity](ch06_quantization_error.md#measuring-error-mse-sqnr-and-cosine-similarity).
- **StableHLO** — [Lowering and the numerical contract](ch08_quantized_computation_graphs.md#lowering-and-the-numerical-contract).

## T

- **Tensor cores** — [NVIDIA GPUs: dp4a and Tensor Cores](ch11_hardware_execution_constraints.md#nvidia-gpus-dp4a-and-tensor-cores).
- **TFLite delegate** — [The capability envelope](ch11_hardware_execution_constraints.md#the-capability-envelope).
- **Tools and runtimes** — [Tools that produce quantized models](appendix_a_tools_and_runtimes.md#tools-that-produce-quantized-models).
- **TOSA** — [Lowering and the numerical contract](ch08_quantized_computation_graphs.md#lowering-and-the-numerical-contract).
- **Transformer anatomy** — [A transformer primer for quantization](ch17_transformer_challenges.md#a-transformer-primer-for-quantization).

## U

- **UE4M3** — [NVFP4](ch19_fp8_formats_and_scaling.md#nvfp4).

## V

- **Vector quantization** — [Scalar and vector quantization](ch03_quantization_grids.md#scalar-and-vector-quantization).
- **Vision transformers** — [Vision transformers](ch23_moe_vision_diffusion.md#vision-transformers).

## W

- **Warp and MMA** — [NVIDIA GPUs: dp4a and Tensor Cores](ch11_hardware_execution_constraints.md#nvidia-gpus-dp4a-and-tensor-cores).
- **Weight-only quantization** — [Weight-only quantization](ch20_weight_only_and_groupwise.md#weight-only-quantization).
- **wgmma** — [Mixed-input GEMM kernels](ch20_weight_only_and_groupwise.md#mixed-input-gemm-kernels).
- **Winograd convolution** — [Convolution as a matrix product](ch07_integer_arithmetic.md#convolution-as-a-matrix-product).
