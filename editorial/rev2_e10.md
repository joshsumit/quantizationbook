# Revision notes — e10

## Assessment findings

| Finding | Status | Change or reason |
|---|---|---|
| Novice 4: Chapter 20 mixed-input section uses undefined GPU vocabulary; “copy engine” and the tile pipeline are unclear. | Fixed | Added a concise hierarchy refresher with a Chapter 11 pointer, defined CTA/warp/SM/MMA/fragments at use, replaced “copy engine,” and explained the three-stage/t+2 pipeline. |
| Novice 4: Figure 20.2 does not match the two-code magic-number conversion or the book's signed INT4 convention. | Fixed | Replaced the diagram with a bit trace for `0x0003000B`, showed the two FP16 lanes and subtract, and explained XOR 0x8 from two's-complement to offset-8 codes. Added a runnable exhaustive emulation. |
| Novice 4: groupwise worked example compares with tensor-wide, not per-channel scales. | Fixed | Added row-0 per-channel scale and its error; stated the assumed row absmax and computed the per-row/group error ratio. |
| Novice 4: per-channel INT4 code occupancy lacks a number. | Fixed | Added the Gaussian-row absmax/step estimate and the five codes used by the central ±1σ values. |
| Novice 4: NF4 codebook origin and its 7-negative/8-positive split are unexplained. | Fixed | Explained its normal-quantile levels, exact zero, and endpoint normalization. |
| Novice 4: fetching tile `t + 2` lacks pipeline depth context. | Fixed | Explained the two-to-four-stage pipeline and the three-stage example. |
| Expert 2 blocker / G3: mixed-input GEMM has no kernel-level depth beyond scalar GEMV. | Mostly fixed | Added CTA/warp/MMA tiling, 128-bit fragment packing, `lop3` bit logic, FP16 group-scale placement and register pressure, staged shared-memory accounting, split-K/stream-K, Hopper `wgmma` operand behavior, and an inline CUDA-like loop sequence. Listing 20.4 tests the two-code dequantization path. No standalone tensor-core listing was added because the companion-code brief requires CPU-runnable listings and this environment has no GPU kernel runner. |
| Expert 2: explain W4A8 and QServe/QoQ, including progressive quantization and subtract-after-multiply. | Fixed | Added the INT8-to-INT4 progressive path, protected range, integer reconstruction and separate Hopper FP8-activation note; distinguished implementation behavior from performance claims. |
| Expert 2: add published LLaMA3-8B W4A16 results. | Fixed | Added the sourced WikiText2 perplexity and PIQA table for RTN, GPTQ and AWQ at group size 128; explicitly qualified evaluation scope and absent confidence intervals. |
| Expert 2: explain embedding/LM-head trade-offs and give head-only KL measurement. | Partially fixed | Added memory arithmetic, access patterns, tied-weight handling, candidate granularities and a reproducible measurement protocol. The cited published comparison does not isolate the LM head, and no model checkpoint/prompt set was supplied, so no model-specific KL value is claimed. |
| Expert 2: cover FP4/MXFP4 and 3-bit packing. | Fixed | Added Chapter 19 pointers, the gpt-oss MXFP4 example, and 3-bit word/bit-plane layouts. |
| Expert 2: explain QLoRA deployment workflow beyond NF4. | Fixed | Added frozen-base/adapter behavior, serving and merge/requantization distinction, plus LoftQ and QA-LoRA. |
| Expert 2 / publisher: add the missing NumPy import in Listing 20.1. | Fixed | Added `import numpy as np` to the excerpt. |
| Publisher: table captions/citations, American spelling, BOM, and incomplete Further Reading entries. | Fixed for Chapter 20 | Added captions and prose citations for all four tables; cited both figures and all four listings; removed the BOM and normalized “centered”; completed sources with verified year/venue or arXiv identifier. |
| Publisher: avoid unsupported hardware-performance claims. | Fixed | Labeled roofline timing as illustrative, expressed byte ratios as ideal ceilings, tied Marlin's measured result to the paper's A10 setup, and removed the unsubstantiated fixed bandwidth threshold. |

## Sections added

- **Anatomy of a Mixed-Input GEMM:** maps CTA/warp/MMA tiles to packed B fragments, group scales, shared-memory stages, split-K/stream-K, and Hopper WGMMA.
- **W4A8 and QServe:** explains QoQ's progressive INT8/INT4 weight quantization and its integer GEMM path.
- **QLoRA: Adapting an NF4 Base:** describes frozen-base adapter training, serving, merge/requantization, LoftQ, and QA-LoRA.
- **Other Packed Weight Formats:** adds MXFP4/NVFP4 and 3-bit packing context.
- **Published W4 Evaluation:** records published LLaMA3-8B results for RTN, GPTQ and AWQ.
- **Embeddings and the LM Head:** compares access and storage costs and gives a head-only evaluation procedure.

## Glossary and notation candidates

Terms:

- **CTA:** a CUDA thread block that owns a kernel output tile.
- **Fragment:** a matrix tile distributed across thread registers for a tensor-core MMA.
- **LOP3:** a 32-bit instruction that evaluates a three-input Boolean truth table per bit.
- **Progressive group quantization:** quantize weights per channel to INT8, then quantize those codes per group to INT4.
- **QoQ:** QServe's progressive quantization method for W4A8KV4.
- **QServe:** an LLM-serving system using QoQ and fused low-bit kernels.
- **QLoRA:** low-rank adapter fine-tuning through a frozen NF4-quantized base model.
- **LoftQ:** joint quantization and low-rank adapter initialization for fine-tuning.
- **QA-LoRA:** quantization-aware low-rank adaptation designed to retain a quantized merged model.
- **Split-K:** partition a GEMM reduction dimension among CTAs and combine partial sums.
- **Stream-K:** schedule reduction work units across CTAs to improve utilization of short-M GEMMs.
- **Warpgroup MMA (`wgmma`):** Hopper asynchronous matrix multiply shared by a 128-thread warpgroup.

Symbols:

- \\(M_t,N_t,K_t\\): M, N and K extents of an illustrative GEMM tile.
- \\(q_w^{(0)}\\): per-channel INT8 weight code in QoQ's first quantization level.
- \\(q_w^{(4)}\\): per-group UINT4 weight code in QoQ's second level.
- \\(s_g,z_g\\): integer group step and zero-point used to reconstruct the INT8-domain code.
- \\(u\\): offset-8 unsigned INT4 code used by the FP16 magic-number conversion.
- \\(\\Delta W=BA\\): low-rank update represented by adapter matrices B and A.

## Listing manifest row

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch20/lop3_dequant.py` | Chapter 20 / Listing 20.4 | CPU emulation of packed INT4-to-FP16 magic-number conversion; exhaustively tests all 256 signed-code pairs. |

Chapter 20's existing C and NF4 companion files were only line-wrapped to match their listings. Merge the new row into `editorial/code_manifest.md` during the later manifest pass; that file is outside this revision's scope.

## Cross-file issues

- Chapters 23 and 25 mention W4A8/QServe; keep Chapter 20 as their detailed home and add a back-reference in the later cross-file pass.
- Add the terms and symbols above to Appendix D and Appendix C during the back-matter pass.
- Consolidate Chapter 20's new citations into the book bibliography in the later bibliography pass.

## Verification and word count

Word count uses whitespace-independent word tokens in Markdown prose, with fenced code and table rows excluded and headings/captions included: **3,660 before; 5,297 after**. Two redundant one-sentence summaries were removed.

- `TMPDIR=/home/sesa500059/systems-lab/gits/quantizationbook/code/ch20 bash code/run_all.sh ch20` — **4 passed, 0 failed**.
- `TMPDIR=/home/sesa500059/systems-lab/gits/quantizationbook/code/ch20 bash code/run_all.sh` — **91 passed, 0 failed**.
- `mdbook build -d code/ch20/.e10-build` — **passed**, HTML written to that path; output removed after verification. The requested `/tmp` destination was not used because writes to temporary directories are prohibited.
- `git diff --check` — **passed**.

## Remaining issue

The assessment's requested real-model LM-head-only KL result remains unmeasured. The chapter states why it is absent and gives the measurement protocol; it avoids substituting a synthetic number or an unsupported benchmark claim.
