# Preface

Quantization changes how a model represents and computes with numbers. Instead of carrying every value in a high-precision format, a quantized model represents selected values with a smaller set of discrete levels, often using 8-bit integers or newer low-precision floating-point formats. The result can be substantially lower memory traffic, smaller model storage, and faster inference. The distributions of the model's weights and activations, the operators in the model, and the instructions supported by the target processor determine the benefits a deployment can achieve.

This book develops a hardware-aware understanding of quantization, from its numerical foundations to its behavior in production systems. It explains how quantized representations work, where error enters a computation, how common methods behave under different conditions, and how to diagnose their outcomes. This book focuses on developing models with predictable accuracy, latency, memory consumption, and energy use on their target hardware.


## What This Book Covers

The book is organized in six parts:

**Part I (Chapters 1–4)** builds the foundations: what quantization represents, how scale and zero-point define the mapping, and why the capabilities of the target hardware constrain the formats and operations a deployment can use.

**Part II (Chapters 5–8)** traces the anatomy of quantization error: where it is introduced, how it propagates through an operator graph, how requantization changes its effect, and how operator fusion changes both the graph and the available implementation choices.

**Part III (Chapters 9–12)** covers the practitioner's core toolkit: calibration and observers, post-training quantization, quantization-aware training, and dynamic or mixed-precision strategies.

**Part IV (Chapters 13–15)** covers diagnostics. It catalogs recurring failure patterns, examines why transformer workloads present distinctive quantization challenges, and explains methods such as SmoothQuant for managing outlier distributions.

**Part V (Chapters 16–19)** covers current approaches to large-model inference: weight-only and group-wise quantization, GPTQ and AWQ, the KV-cache bottleneck in large language models, and FP8 formats used in modern data-center systems.

**Part VI (Chapters 20–21)** follows two vendor stacks from model preparation to deployment: Qualcomm for on-device inference and NVIDIA for data-center inference. The examples make the central point concrete: quantization is a deployment result only when the compiled model runs correctly and efficiently on its target hardware.

Two appendices close the book: a toolkit map linking every major framework to its quantization capabilities, and a full numeric walkthrough that traces a single model from floating-point training to quantized deployment.

## Who This Book Is For

This book is for engineers who take models from training into production. It is useful to practitioners who need to choose a representation, prepare calibration data, interpret accuracy changes, or understand why a nominally quantized model falls short of its latency or memory target. It is equally useful to researchers and model developers who want to account for deployment constraints during model development and evaluation.

No prior knowledge of quantization is assumed. Familiarity with deep learning fundamentals — tensors, layers, loss functions, gradient descent — is expected.

---

*Sumit Joshi*
*2026*
