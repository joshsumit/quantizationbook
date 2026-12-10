# Revision 2 editor notes: e12

## Assessment findings

| Report finding | Status | Notes |
|---|---|---|
| Novice 4: strategy matrix has unexplained or disputable cells | Partially fixed | Explained the FP8/FP4 unpacking, act-order gather, weight-only merge/overflow, and cross-layer-equalization cells. The 13-column table still needs a print-layout decision and a complete cell audit. |
| Novice 4: teacher-forced/free-running, greedy decoding, chat template, and tokenizer are undefined | Fixed | Defined these at first use in the LLM evaluation section. |
| Novice 4: bisection arithmetic for 32 blocks is wrong | Fixed | Replaced the claim with five halvings and at most ten half-model evaluations. |
| Novice 4: NPU W4A16 explanation repeats Chapter 17 and Appendix C | Fixed | Replaced the repeated definition with pointers to Chapter 17 and Appendix C. |
| Novice 4: historical format paragraph does not support the decision procedure | Fixed | Removed the dates and retained the edge-versus-server deployment distinction. |
| Novice 4: “The matrix gives one view” is filler | Fixed | Replaced it with a direct description of Table 24.4. |
| Novice 4: prose/code KL demo prints identical values for synthetic domains | Fixed | Removed the misleading per-domain demo output; the helper remains for real domain prompt sets. |
| Novice 4: GPU and NPU walkthrough arithmetic is useful and correct | Retained | Kept the examples and added references to their numbered tables. |
| Expert 2: LLM evaluation lacks statistical rigor | Fixed | Added accuracy standard errors, sample-size planning, exact paired McNemar example, bootstrap guidance, harness settings, and long-generation checks. |
| Expert 2: workload section omits MoE, ViT, and diffusion | Fixed | Added Chapter 23 with numerical examples, calibration guidance, kernel trade-offs, evaluation methods, and citations. |
| Expert 2: strategy chapter has fragile negative runtime-support claims | Fixed here; cross-file follow-up | Replaced the INT8 KV/runtime assertion with release-specific support guidance. The NVIDIA chapter's separate negative claims remain for e13 to verify. |
| Expert 2: add Kumar et al. precision scaling law | Fixed | Added the finding and citation to Chapter 24. |
| Expert 2 G1: MoE calibration and expert quantization | Partially fixed | Added top-2 assignment counts, rank deficiency, router margins, grouped GEMM, and precision budgeting. The requested measured GPTQ-versus-RTN output-error comparison is not yet included. |
| Expert 2 G10: ViT and diffusion coverage | Fixed | Added post-softmax and LayerNorm distributions, PTQ4ViT, RepQ-ViT, timestep calibration, guidance error, and SVDQuant. |
| Publisher: strategy comparison table is too wide | Fixed | Split the seven-column comparison into Tables 24.1 and 24.2. |
| Publisher: strategy tables need numbers/captions and in-text citations | Fixed | Numbered and cited the strategy chapter's tables as Tables 24.1–24.6. |
| Publisher: pattern matrix and symptom table are too wide for print | Unresolved | The matrix remains 13 columns; the symptom table has long cells. A print layout or definition-list conversion is still needed. |

## Sections added

- Chapter 23: MoE routing, calibration starvation, expert precision allocation, grouped GEMM, ViT quantization, diffusion quantization, and quantized speculative drafts.
- Chapter 24: statistical significance and long-generation evaluation.

## New terms for glossary / Appendix D

- **Mixture-of-experts (MoE):** A model layer that routes each token to a selected subset of feed-forward experts.
- **Router:** The network that scores experts and selects the top-k experts for a token.
- **Calibration starvation:** Too few naturally routed calibration vectors to estimate one expert's quantization parameters.
- **Grouped GEMM:** A matrix-multiplication operation that processes multiple expert matrices with separate row counts and scales.
- **Expert parallelism:** Distributing expert weights across devices and dispatching each token to the device that owns its selected expert.
- **Vision transformer (ViT):** A transformer that treats image patches as a token sequence.
- **Twin uniform quantization:** PTQ4ViT's use of two uniform quantization ranges for challenging activation distributions.
- **Scale reparameterization:** Folding channel-wise quantization scales into model parameters to use a simpler inference scale.
- **Diffusion timestep:** The noise level in a denoising schedule at which the denoiser processes the current latent.
- **Classifier-free guidance:** A combination of conditional and unconditional denoiser predictions controlled by a guidance scale.
- **SVDQuant:** A diffusion quantization method that isolates outliers in a higher-precision low-rank branch.
- **Speculative decoding:** A decoding method that verifies several draft-model token proposals with a target model.
- **Teacher-forced evaluation:** Comparing next-token predictions while feeding both models the same reference tokens.
- **Free-running generation:** Generating tokens by feeding each model its own previous predictions.
- **Flip rate:** The fraction of benchmark items whose outcomes change between two model versions.
- **McNemar's test:** A paired test that compares items where only one of two models is correct.
- **Bootstrap confidence interval:** An uncertainty interval estimated by resampling independent prompts or documents.
- **Class margin:** The difference between the largest and second-largest class logits.
- **Tokenizer:** A mapping from text to model token IDs.
- **Chat template:** A serialization format that arranges roles and content into model input.

## New symbols for Appendix C

- \(T\): calibration tokens; \(E\): number of experts; \(k\): top-k experts or draft-window length, as specified by context.
- \(H=X^\top X\): uncentered second-moment matrix of expert calibration inputs.
- \(S(x)\): selected expert set for input \(x\); \(g_e(x)\): normalized router weight for expert \(e\); \(f_e(x)\): expert output.
- \(m\): score gap between the kth and next expert; \(\delta\): bound on router-score quantization error.
- \(w\): classifier-free guidance scale; \(\epsilon_{\mathrm{guided}}\): guided denoiser prediction; \(e_u,e_c\): unconditional and conditional quantization errors.
- \(n\): number of independent evaluation items; \(\hat p\): measured accuracy; \(\mathrm{SE}(\hat p)\): estimated standard error; \(\Delta\): target accuracy difference.
- \(\alpha\): speculative token acceptance probability; \(c\): draft cost per token relative to one target step.

## New or changed listings

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch23/moe_calibration_coverage.py` | Ch 23 / Listing 23.1 | Check the rank bound on the second-moment matrix for a starved expert. |
| `code/ch24/logit_agreement.py` | Ch 24 / Listing 24.1 (changed) | Removed an uninformative synthetic per-domain output line; kept the real-domain helper. |
| `code/ch24/eval_significance.py` | Ch 24 / Listing 24.2 | Estimate accuracy margins, sample size, changed-answer count, and a paired McNemar p-value. |

## Cross-file issues

- Merge the two new listing rows into `editorial/code_manifest.md` during Step 4.
- Add the listed concepts and symbols to `editorial/concept_ledger.md`, Appendix C, and Appendix D during Step 6.
- Chapter 22 should identify which runtime releases implement its INT8 KV-cache row; the strategy chapter no longer asserts a universal runtime absence.
- The new MoE example does not yet compare measured GPTQ and RTN output error; a future code pass can add this comparison if it can be grounded in representative model data.
- The NVIDIA chapter's old numbering references to INT8 KV support and SmoothQuant support require a dated e13 verification.

## Word counts

| File | Before | After |
|---|---:|---:|
| New `src/ch23_moe_vision_diffusion.md` | 0 | 5,007 |
| Renumbered `src/ch24_choosing_a_strategy.md` | 6,400 | 7,201 |
