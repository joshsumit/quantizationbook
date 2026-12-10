# Revision e07 — Chapters 14–15

## Findings

| Report | Finding | Status |
|---|---|---|
| novice3 | The two-weight QAT example lacked a runnable script, a stated freeze threshold, and an honest account of whether it reaches the best enumerated codes. | Partially fixed: `qat_toy.py` states the `0.02` threshold and distinguishes latent candidate transitions from effective forward-code changes. It reproducibly ends at (3,3), not the enumerated (2,3); the text no longer implies it finds the best codes. The assessment's (2,4) endpoint is not reproduced by the supplied draft, which reaches (3,3). |
| novice3 | Batch-norm folding during QAT lacked a forward formula and gradient explanation. | Fixed: added the folded-weight forward expression and explained the output rescale's role in preserving batch-statistic gradients. |
| novice3 | LSQ omitted a product-rule step; the \(S_0\) initialization, detach terms, initial \(S=0.00784\), and teacher were unexplained or introduced too late. | Fixed: added the product-rule line, identified \(S_0\) as empirical, explained forward-value versus gradient terms, derived the initial step from \(2/255\), and defined the teacher at first use. |
| novice3 | Ch14 roadmap/meta filler and Ch15's “single comparison” meta sentence. | Fixed: removed the roadmap and both meta statements (three targeted filler passages). |
| novice3 | Ch15's “few weights per output” explanation conflicted with Chapter 6; traffic omitted one activation read; token-0 cancellation, Hessian/ILP/Hutchinson notation, RMSNorm, and prefill needed explanation. | Fixed: replaced the short-reduction rationale with distributional/downstream explanations and Chapter 6's \(K\)-independent result; counted both reads; explained cancellation, the Hessian terms and trace identity, RMSNorm, and prefill. |
| expert1 | LLM-QAT coverage was thin; BitNet b1.58 was absent; signed activations needed LSQ+. | Fixed: added sourced, scoped sections on LLM-QAT, EfficientQAT, QA-LoRA versus QLoRA, Gemma 3 QAT, and BitNet b1.58; added LSQ+ for signed activations. |
| expert1 | Practical QAT recipe pitfalls omitted weight decay, scale learning rates, and EMA/SWA interactions. | Partially fixed: covered latent-weight decay, scale/offset decay, separate scale learning rates, and weight EMA across code boundaries. SWA is not separately discussed. |
| expert1 | Small Ch15 accuracy drops were described as robust without paired uncertainty. | Fixed in Ch15's framing: the table is explicitly illustrative, the small drops are not statistically established, and same-example proxies plus held-out uncertainty analysis are recommended. The paired test/CI methods remain assigned to e08 / Chapter 16. |
| expert1 | Ch15's legacy dynamic-quantization API lacked a migration note; peak-rate cost comparison needed qualification. | Fixed: added the torchao migration note and described the 36% value as a roofline upper-bound comparison, not measured latency; actual kernel rates need benchmarking. |
| publisher | Ch15 sensitivity table was too wide. | Fixed: transposed it into a two-column table with a caption. |
| publisher | Ch15 began with a UTF-8 BOM. | Fixed: BOM removed. |

The expert's suggested torchao QAT-flow and standalone `TernaryLinear`
listings were not part of this row's assigned code deliverables; the new
listing is the requested two-weight QAT toy.

## Sections and additions

- **QAT for Large Language Models:** summarizes LLM-QAT, EfficientQAT,
  ParetoQ, QA-LoRA, and Gemma 3 QAT with claims tied to their reported setups.
- **Ternary Training: BitNet b1.58:** gives the absmean mapping, activation
  quantization, and training-from-scratch scope.
- **Recipe Pitfalls:** covers latent-weight decay, scale learning rates, and
  weight EMA around code boundaries.
- Ch14's QAT toy now reports candidate-code transitions separately from
  changes in the effective forward codes.
- Ch15's dynamic traffic arithmetic counts two FP16 activation reads, an
  INT8 write, and scale writes: 41,951,232 bytes (40.0078 MiB / 41.9512 MB),
  12.5228 µs at 3.35 TB/s, versus 34.7243 µs peak-rate GEMM time (36.06%).

## Glossary and notation proposals

Add or verify these entries during the shared glossary/notation pass:

| Entry | Definition |
|---|---|
| Teacher model | A full-precision reference model that supplies target outputs for distillation. |
| LLM-QAT | Quantization-aware fine-tuning of a large language model, often using teacher-generated targets. |
| EfficientQAT | Block-wise parameter reconstruction followed by end-to-end quantization-parameter optimization, as reported by its authors. |
| QA-LoRA | Quantization-aware adaptation that combines grouped quantization with low-rank updates. |
| BitNet b1.58 | A language-model approach trained with ternary weights whose alphabet carries \(\log_2 3\) bits per weight. |
| Absmean quantization | Weight mapping normalized by the mean absolute weight magnitude. |
| Hutchinson trace estimator | A randomized estimate of \(\mathrm{Tr}(H)\) using \(v^\top H v\) for independent Rademacher probes. |
| Prefill | The initial processing of a prompt's input tokens before autoregressive decoding. |
| RMSNorm | Normalization by root-mean-square magnitude, without subtracting the mean. |
| \(S_0\) | Empirical LSQ step-size initialization, \(2\mathbb{E}|r|/\sqrt{Q_P}\). |
| \(Q_N, Q_P\) | The negative and positive integer endpoints of a quantizer's code range. |
| \(H\) | The Hessian of task loss with respect to a layer's weights. |
| \(n_i\) | Number of weights in layer \(i\), used to normalize its Hessian trace. |
| \(v\) | A probe vector with independent entries taking values \(-1\) and \(+1\) with equal probability. |
| \(\alpha\) | BitNet absmean weight scale, the mean absolute value of the weights. |

## Listing manifest rows

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch14/fake_quant_ste.py` | Ch14 / Listing 14.1 | Clipped straight-through fake quantization. |
| `code/ch14/lsq.py` | Ch14 / Listing 14.2 | Learnable-step-size quantizer. |
| `code/ch14/qat_toy.py` | Ch14 / Listing 14.3 (new) | Two-weight QAT toy and separate candidate/forward flip counts. |
| `code/ch14/qat_loop.py` | Ch14 / Listing 14.4 | QAT loop with batch-norm and observer freezing. |
| `code/ch15/per_token_dynamic.py` | Ch15 / Listing 15.1 | Per-token dynamic activation quantization. |
| `code/ch15/quantize_dynamic.py` | Ch15 / Listing 15.2 | PyTorch and ONNX Runtime dynamic quantization. |
| `code/ch15/sensitivity.py` | Ch15 / Listing 15.3 | Sensitivity sweep and greedy cumulative assignment. |
| `code/ch15/hawq_trace.py` | Ch15 / Listing 15.4 | Hutchinson trace estimate and HAWQ-V2 sensitivity. |

## Cross-file coordination

- **e08 / Chapter 16:** Ch15 now treats small per-layer accuracy changes as
  unresolved and points final selection to paired uncertainty analysis.
  Implement the assigned standard-error, McNemar, bootstrap-CI, flip-rate,
  and sample-size methods there; do not promote Ch15's illustrative values
  to statistically supported results.
- **Step 4:** merge the listing rows above into the shared code manifest and
  glossary/Appendix C proposals into their shared files. Ch14 now numbers
  listings sequentially in reading order.
- Chapter 13's separate sensitivity rationale is outside e07; Ch15 cites
  Chapter 6 directly and no longer attributes sensitivity to short \(K\).
- The matching legacy-API migration note in Chapter 4 remains outside e07.
  Chapter 14 distinguishes QA-LoRA from the QLoRA discussion in Chapter 20.

## Word counts

Whitespace-separated Markdown word counts, including code blocks:

| Chapter | Before | After |
|---|---:|---:|
| Chapter 14 | 4,225 | 4,807 |
| Chapter 15 | 3,634 | 3,538 |
