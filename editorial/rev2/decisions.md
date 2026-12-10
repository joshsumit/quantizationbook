# Book-wide decisions for revision 2

## Single homes for new or expanded topics
Each topic is explained fully in its home chapter only. Other chapters give a one-sentence back-reference that restates the needed result.

| Topic | Home | Notes |
|---|---|---|
| Token, autoregressive generation, logits, LM head, next-token softmax | Ch1 gloss (one clause each); full treatment in Ch17 | Ch1 shows the KV-per-token arithmetic explicitly (2 × layers × kv_heads × head_dim × bytes). |
| E4M3's lack of infinities (why the max is 448, not 240) | Ch2 (preview paragraph); full in Ch19 | |
| Reading a deployed model's quantization parameters (worked example) | Ch4 | Must deliver the chapter's promise. |
| MX / E8M0 / NVFP4 in the granularity discussion | Ch5 gives one-clause glosses pointing to Ch19 | No unexplained names. |
| SQNR independence of dot-product length K for independent errors | **Ch6 is authoritative** | Ch13 and Ch15 must not claim that short reductions get "little error averaging"; give the correct reason for first/last-layer sensitivity (no downstream averaging across the network, input/output distribution shape, few channels → coarse per-tensor grids, and so on) consistent with Ch6. |
| Quantized convolution: im2col / implicit GEMM, padding with Z_x, depthwise and grouped conv, Winograd interplay | Ch7 | Worked example plus listing. |
| Narrow accumulators (A2Q, INT16 accumulation) | Ch7 | |
| Compiler stacks: MLIR quant/TOSA/linalg, StableHLO, IREE, TVM, XLA, PT2E lowering | Ch8 | Define IR, dialect, flatbuffer at first use. |
| Why requantization uses a 31-bit high multiply plus a shift; double-rounding numeric example | Ch9 | |
| Integer non-linearities: LUTs for INT8 unary ops, INT16 LUTs, integer softmax / GELU / LayerNorm (I-BERT style) | Ch9 (new section) | Ch17 refers back for softmax/GELU. |
| Q/DQ rewrite identities (DQ→Q with equal params is the identity on codes; Q→DQ is fake-quant, not removable) | Ch10 | Fix the existing error. |
| GPU execution vocabulary: SM, warp, shared memory, registers, tensor core, MMA, fragment, `wgmma`, async copy | **Ch11** | Ch20 refers back. |
| Integer kernel design: cache/register blocking, packing, micro-kernels, CPU and GPU | Ch11 | |
| Worked "read a target's support table → partitions → fallback cost" example | Ch11 | With listing. |
| Saturation counting on unsigned ReLU grids (exclude genuine zeros at q_min = Z = 0); 0.1% exceedance rule stated as a rule | Ch12 | Ch16's Tail Clipping test follows Ch12. |
| KL/entropy calibration step by step | Ch12 | |
| AdaRound full formulation (rectified sigmoid, regularizer, β annealing); block reconstruction (BRECQ) | Ch13 | With listing. |
| BN during QAT (formula); QAT toy example fixed and scripted | Ch14 | |
| LLM QAT (LLM-QAT data-free distillation, EfficientQAT), LoRA-based QAT; BitNet b1.58 ternary training | Ch14 | |
| QLoRA (LoRA on an NF4 base) | Ch20 (with NF4) | Ch14 refers to it. |
| Evaluation statistics: standard error, paired tests, bootstrap CIs, flip rate, sample-size planning | **Ch16** (new section) | Ch15's sensitivity decisions must respect it. Ch24 extends it to LLM evals (perplexity pitfalls, long-generation/reasoning evals, harness hygiene). |
| Numerical determinism (TF32 defaults, split-K, atomics, cross-device bit-exactness) | Ch16 | Ch9 keeps bit-exactness of integer requantization. |
| Worked diagnosis end to end; the S²/12-predicted SQNR written down | Ch16 | Use `code/ch16/per_layer_sqnr.py` and App B §B3. |
| QuaRot derivation (R, Rᵀ folding, online Hadamards), invariance demo | Ch18 | With listing. |
| Symbols: the attention-logit matrix is **A = QKᵀ/√d**, the probabilities **P = softmax(A)**; S is never the attention scores. The FP sign bit is written \\(\mathrm{sgn}\\) or a word, never s, where s is a scale. The MX shared scale is \\(X_{\mathrm{E8M0}}\\) or "the E8M0 scale", never bare X. | Ch17–19 | Record App C changes in notes. |
| Reading an FP8 checkpoint's scale metadata (worked example) | Ch19 | Delivers that chapter's promise. |
| FP4/MX training; NVFP4 vs MXFP4 model-level comparison; rotation × block-scale interaction | Ch19 | |
| Mixed-input GEMM kernel internals: tiling, fragment-layout packing, lop3/magic-number dequant, split-K, Hopper wgmma, W4A8 (QServe) | Ch20 | |
| OBS/GPTQ derivation (Lagrange multiplier, Cholesky-row argument) | Ch21 | |
| Codebook / vector / lattice quantization: AQLM, QuIP# E8 lattice, QTIP; ternary inference pointer to Ch14; current GPTQ vs AWQ evidence | Ch21 | |
| MLA latent KV cache (DeepSeek-style) and its quantization | Ch22 | |
| MoE quantization: expert calibration starvation, router precision, grouped GEMM, decode bandwidth with active vs total params, expert offloading. ViT quantization (post-LayerNorm/softmax distributions, PTQ4ViT twin uniform, RepQ-ViT). Diffusion quantization (timestep-dependent activations, Q-Diffusion, SVDQuant). Speculative decoding with quantized drafts. | **New Ch23** | |
| Strategy synthesis, LLM-eval methodology | Ch24 | Integrate Ch23 workloads into the decision guide and the technique × failure matrix. |

## Running examples (unchanged)
- Part I: range [−2.3, 5.1], S = 0.0290196, Z = 79.
- Part II: Linear1 (512→256) → ReLU → Linear2 (256→64).
- Part IV: a Llama-style 8B layer (hidden 4096, 32 layers, 32 heads, head_dim 128, 8 KV heads).

New Ch23 examples: a Mixtral-style MoE (8 experts, top-2) and a ViT-B/16.

## Canonical failure names
These are defined in Ch16 and must be used exactly. A new failure mode that does not fit any of them goes into Ch16's taxonomy only if the Ch16 editor adds it; editors of later chapters may only propose new names in their notes.
