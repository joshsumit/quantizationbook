# Chapter Number Remap (old → new)

Chapters 24–25 (Qualcomm, NVIDIA; files `chapter20_*` and `chapter21_*`) still cite the old numbers. Use this table when updating them.

| Old | Old title | New | New file |
|---|---|---|---|
| 1 | Quantization Objectives and System Benefits | 1 | ch01_why_quantize.md |
| App C | Floating-Point Representation | 2 | ch02_number_representation.md |
| 2 | Quantization Grids and Representational Limits | 3 | ch03_quantization_grids.md |
| 3 | Scale and Zero-Point | 4 | ch04_affine_mapping.md |
| — | (new) Quantization Granularity | 5 | ch05_quantization_granularity.md |
| 5 | Quantization Error Sources | 6 | ch06_quantization_error.md |
| 6 (accumulators, bias) + 2 §5 | — | 7 | ch07_integer_arithmetic.md |
| 6 | Quantized Computation Graphs | 8 | ch08_quantized_computation_graphs.md |
| 7 | Requantization and Scale Conversion | 9 | ch09_requantization.md |
| 8 | Operator Fusion and Boundary Reduction | 10 | ch10_operator_fusion.md |
| 4 | Hardware Constraints on Quantized Inference | 11 | ch11_hardware_execution_constraints.md |
| 9 | Calibration and Observer Design | 12 | ch12_calibration_and_observers.md |
| 10 | Post-Training Quantization Workflow | 13 | ch13_post_training_quantization.md |
| 11 | Quantization-Aware Training | 14 | ch14_quantization_aware_training.md |
| 12 | Dynamic and Mixed Precision | 15 | ch15_dynamic_and_mixed_precision.md |
| 13 | Quantization Failure Diagnosis | 16 | ch16_diagnosing_failures.md |
| 14 | Transformer Quantization Challenges | 17 | ch17_transformer_challenges.md |
| 15 | SmoothQuant and Activation Outliers | 18 | ch18_activation_outliers.md |
| 19 | FP8 Formats and Scaling | 19 | ch19_fp8_formats_and_scaling.md |
| 16 | Weight-Only and Group-Wise Quantization | 20 | ch20_weight_only_and_groupwise.md |
| 17 | GPTQ, AWQ, and Weight Calibration | 21 | ch21_gptq_awq.md |
| 18 | KV-Cache Quantization | 22 | ch22_kv_cache_quantization.md |
| — | (new) Choosing a Quantization Strategy | 23 | ch23_choosing_a_strategy.md |
| 20 | Qualcomm Quantization and Deployment | 24 | chapter20_qualcomm_quantization_and_deployment.md |
| 21 | NVIDIA Quantization and Deployment | 25 | chapter21_nvidia_quantization_and_deployment.md |
| App A | Tools and Runtimes | App A | appendix_a_tools_and_runtimes.md |
| App B | End-to-End Example | App B | appendix_b_end_to_end_walkthroughs.md |
| — | (new) Notation and Conventions | App C | appendix_c_notation_and_conventions.md |
| — | (new) Glossary | App D | appendix_d_glossary.md |

Failure-pattern names used in chapters 24–25 ("Resolution Collapse", etc.) should be mapped to the canonical taxonomy in Chapter 16.
