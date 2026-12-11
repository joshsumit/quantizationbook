# Preface

Quantization changes how a model represents and computes with numbers. A quantized model stores selected tensors as small integer codes, or as narrow floating-point values, together with a little metadata that says how to read them. The result is lower memory traffic, smaller model storage, lower energy per operation and, on hardware with the right instructions, faster inference. How much of that a deployment achieves depends on three things: the distributions of the model's weights and activations, the operators in its graph, and the instructions the target processor supports.

This book develops a mechanical, hardware-aware understanding of quantization, from the bit fields of a floating-point number to the kernels that serve large language models. It explains how quantized representations work, where error enters a computation, how integer arithmetic carries that error through a graph, how the common methods behave under different conditions, and how to diagnose the results. The goal is a model whose accuracy, latency, memory footprint and energy use on its target hardware are predictable before it ships.

## Who This Book Is For

The book is written for software engineers and compiler engineers who take models from training into production and want to know exactly what happens to every number along the way. It suits the engineer who must choose a representation, prepare calibration data, interpret an accuracy drop, or explain why a nominally quantized model misses its latency target. It equally suits the compiler or kernel developer who lowers quantized graphs onto integer and low-precision hardware, and the model developer who wants deployment constraints in view during design.

The book assumes fluency in programming, basic computer architecture (registers, caches, memory bandwidth, SIMD), linear algebra at the level of matrix multiplication, and basic probability. It assumes no prior knowledge of quantization, numerical analysis or optimization theory. Floating-point formats, rounding modes, error models and the small amount of calculus that quantization-aware training and Hessian-based methods need are all developed in the text, with the intuition first and the formula second. Familiarity with deep learning fundamentals (tensors, layers, loss functions and gradient descent) helps in Parts III and IV, and Chapter 17 includes a self-contained primer on the transformer decoder layer.

## How to Read This Book

The chapters build on one another in order. Each concept has one home chapter where it is fully explained, and later chapters refer back to it in a sentence that restates the result they need. Each chapter opens by stating what the previous chapter established and what problem it solves, and closes with a prose summary that leads into the next. Readers who already know the number formats can skim Chapter 2, and readers interested mainly in large language models can move from Part II to Part IV and return to Part III as its methods are cited.

Three running examples carry numbers across chapters, so a value computed once is recognized later. Chapters 3, 4 and 6 follow one activation tensor with observed range [−2.3, 5.1]. Part II follows one `Linear1 → ReLU → Linear2` block through integer execution. Part IV follows one decoder layer of a Llama-style 7B/8B model with hidden size 4096. Worked examples show every intermediate value, and numbers marked "illustrative" are synthetic values chosen to demonstrate a mechanism.

## Roadmap

**Part I, Representation Foundations (Chapters 1–6)**, explains why quantization pays off and how a quantized value is defined. Chapter 1 frames the problem in terms of memory bandwidth, arithmetic intensity and energy, including the prefill and decode phases of language models. Chapter 2 is the book's reference for floating-point and integer formats. Chapters 3 and 4 build the quantization grid and the affine mapping with its scale and zero-point, Chapter 5 covers granularity, and Chapter 6 measures quantization error with MSE, SQNR and cosine similarity.

**Part II, Integer Execution (Chapters 7–11)**, follows quantized values into the arithmetic. Chapter 7 covers multiply-accumulate, accumulator width and the zero-point correction terms. Chapter 8 describes how quantized graphs are represented and lowered, Chapter 9 derives requantization and its fixed-point implementation, and Chapter 10 covers operator fusion and graph rewrites. Chapter 11 maps these mechanisms onto the integer instructions of x86, Arm and NVIDIA GPUs and the constraints they impose.

**Part III, Producing Quantized Models (Chapters 12–16)**, covers the workflows that turn a trained model into a quantized one. Chapter 12 covers calibration and observers, Chapter 13 the post-training quantization pipeline with cross-layer equalization, bias correction and AdaRound, and Chapter 14 quantization-aware training. Chapter 15 treats dynamic quantization and mixed precision. Chapter 16 defines the book's canonical taxonomy of failure patterns and a diagnostic procedure for locating them.

**Part IV, Transformers and Large Language Models (Chapters 17–24)**, applies the foundations to the models that dominate current deployment. Chapter 17 introduces the transformer layer and the activation outliers that make it hard to quantize. Chapter 18 covers the activation-outlier methods, SmoothQuant and rotations, and Chapter 19 covers FP8 and microscaling formats with their scaling recipes. Chapters 20 and 21 cover weight-only and group-wise quantization and the GPTQ and AWQ algorithms. Chapter 22 quantizes the KV cache. Chapter 23 applies quantization to mixture-of-experts, vision and diffusion models; Chapter 24 brings the material together into a guide for choosing a quantization strategy.

**Part V, Vendor Deployment Stacks (Chapters 25 and 26)**, follows two toolchains from model preparation to deployment: Qualcomm for on-device inference and NVIDIA for data-center inference. They represent complementary deployment constraints—a static-integer mobile NPU and a GPU serving stack—while Appendix A surveys other toolchains and runtimes. These chapters show the mechanisms of Parts I to IV at work in production compilers and runtimes, where success means a quantized model that runs correctly and efficiently on its target hardware.

Six appendices close the book. Appendix A maps the mechanisms onto current tools, checkpoint formats and runtimes. Appendix B traces end-to-end walkthroughs, a small classifier head and one LLM layer, through every step of quantization. Appendix C collects the notation and conventions, Appendix D is a glossary of the book's terms, Appendix E is a subject index, and Appendix F consolidates the further reading cited throughout the chapters. An About the Author page follows the appendices.

## Expert Reading Path

Readers who know the model formats can use Chapter 2 as a reference, then read
Chapters 3–11 for the quantization grid and its execution, Chapters 12–16 for
model conversion and diagnosis, and the workload chapters they need. Keep
Chapters 6, 9 and 16 in that sequence: they establish the error, integer
requantization and evaluation methods used by the later chapters.

## Notation and Conventions

The symbols used throughout, \\(r\\), \\(q\\), \\(S\\), \\(Z\\), \\(\hat r\\), \\(q_{\min}\\) and \\(q_{\max}\\), are introduced in context and collected in Appendix C, which also fixes the matrix convention \\(Y = XW^\top\\) with weights shaped [out, in], the meaning of \\(\mathrm{round}(\cdot)\\) as round-half-to-even, and the counting rule that one multiply-accumulate equals two operations. When a term reappears many chapters after its definition, Appendix D gives a one-sentence reminder and the chapter to return to.

## Using Code Examples

The source and runnable examples are at
<https://github.com/joshsumit/quantizationbook>, in the repository's `code/`
directory. The examples were tested with Python 3.12, NumPy 2.x, PyTorch 2.10
and GCC 13. Run `code/run_all.sh` from the repository root to execute the
companion programs. Listings in the text are short excerpts of at most 25
lines; each caption names the full file under `code/chNN/`.

## Conventions Used in This Book

Code, commands, filenames and symbols use monospaced type. The book uses
three callouts: **Note**, **Hardware note** and **Compiler note**. A value
marked "illustrative" is synthetic and demonstrates a mechanism; other
worked-example values follow from the stated inputs.

*Sumit Joshi*
*2026*
