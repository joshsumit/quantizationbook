# Revision e11: Chapters 21–22

## Assessment findings

### Chapter 21

- **Expert2, AWQ-vs-GPTQ evidence and unsupported “AWQ first” guidance — fixed.**
  Added a scoped published comparison for Llama 3.1 8B/70B Instruct at W4A16,
  group size 128, and separated academic from real-world task averages. The
  chapter now says the measured results do not establish a universal winner.
  Corrected the chronology: GPTQ's 2022 preprint preceded AWQ's 2023 name and
  2024 MLSys publication.
- **Expert2 G5, codebooks and sub-3-bit methods — fixed for this chapter.**
  Added an equal-rate scalar/VQ numeric example, AQLM, QuIP# E8/E8P, QTIP,
  PV-Tuning, ParetoQ, and a cross-reference to BitNet b1.58 in Chapter 14.
- **Expert2, Babai connection — fixed.** Derived the OBS constrained update and
  loss increase, explained the inverse-Hessian Cholesky/Schur-complement
  downdate, and scoped the Babai equivalence to the cited back-to-front
  ordering rather than implying it describes GPTQ's practical sweep.
- **Expert2, calibration sample count and MoE sensitivity — fixed.** Clarified
  sequence/token counts, correlation and rank-deficiency risks, and pointed to
  Chapter 23's MoE discussion.
- **Novice4, OBS and Cholesky derivations — fixed.** Both derivations now show
  their steps and retain a numerical check.
- **Novice4, error-sign inconsistency — fixed.** The GPTQ error definition and
  compensation update now use one convention.
- **Novice4, row-vector calibration notation — fixed.** Defined the
  second-moment accumulation using token rows.
- **Novice4, AWQ fold-position duplication — partially fixed.** Chapter 21 is
  the designated detailed explanation; Chapter 18 still duplicates fold
  positions and requires a separate cross-file edit.
- **Novice4, Chapter 12 insufficiency-test names — fixed.** Uses the named
  variance, range-exceedance, and domain-shift checks.
- **Novice4, unexplained C4/Pile and codebook terms — fixed.** Glosses the
  corpora and defines E8, E8P, trellis coding, and half-quadratic splitting.
- **Publisher, Figure 21.1 citation — fixed.** The figure is cited by number.
- **Publisher, chapter references — fixed for new and existing Chapter 21
  entries.** Further Reading entries include the paper venue or arXiv
  identifier; a book-wide bibliography pass remains separate.
- **Publisher, Chapter 21 code-line length — fixed.** Shown listing lines are
  at most 80 columns.
- **Publisher, Chapter 21 length — fixed within scope.** Added derivations and
  required method coverage without changing other chapters.

### Chapter 22

- **Expert2, MLA cache dimensions, implications, and quantization — fixed.**
  Added the latent-plus-rotary-key storage formula, GQA comparison, error-path
  caveat, and scoped FP8/FP4 implementation examples.
- **Expert2, NVFP4 — fixed.** Added its effective bits-per-element estimate
  alongside INT4 and describes the documented Blackwell cache path and
  conversion before attention math.
- **Expert2 G9, SageAttention — fixed.** Specifies mean subtraction across
  tokens before INT8 key quantization and distinguishes SageAttention2's
  lower-bit path.
- **Expert2, prefix sharing and speculative rollback — fixed.** Describes
  immutable completed blocks and rollback of quantization-group metadata.
- **Expert2, KIVI/KVQuant accuracy values — fixed.** Reports the same-paper
  15-task LongBench averages for LLaMA-2-7B-32K: FP16 31.96, KIVI-2 30.04,
  and KVQuant-3bit-1% 31.21, with the tested context limit and a scope warning.
- **Novice4, format-selection rule — fixed.** Added the cache-format decision
  ladder.
- **Novice4, RoPE range example — fixed.** Added a four-position rotation
  example with explicit channel ranges.
- **Novice4, named retrieval tests — fixed.** Describes hiding and retrieving
  a number or sentence at controlled depths.
- **Novice4, INT8 runtime scope — fixed locally.** States runtime support for
  the illustrative per-token, per-head layout varies by framework and release.
  The contradictory Chapter 23 claim still needs verification outside this
  row.
- **Publisher, Figure 22.1 and 22.2 citations — fixed.** Both figures are
  cited by number.
- **Publisher, Chapter 22 code-line length — fixed.** Shown listing lines are
  at most 80 columns.
- **Publisher, Chapter 22 references — fixed for cited methods and vendor
  documentation.** Entries carry venues or documentation publishers/years.

## New sections

- **Chapter 21, “Vector, Lattice, and Trellis Quantization”:** explains the
  equal-rate VQ example and the distinct representations and trade-offs of
  AQLM, QuIP#, QTIP, PV-Tuning, ternary training, and ParetoQ.
- **Chapter 22, “Multi-Head Latent Attention”:** derives MLA cache storage,
  compares it numerically with GQA, and discusses latent-cache quantization.
- **Chapter 22, SageAttention coverage:** distinguishes attention-compute
  quantization from KV-cache quantization and explains key mean subtraction.

## New glossary terms

- **Additive quantization (AQLM):** represents a weight vector as a sum of
  codewords selected from multiple learned codebooks.
- **Babai nearest-plane algorithm:** sequential lattice decoding that rounds
  one coordinate at a time while compensating the remaining coordinates.
- **E8 lattice / E8P:** an eight-dimensional lattice codebook / QuIP#'s
  compact representation of many lattice codewords using lookup, sign, and
  shift information.
- **Multi-head latent attention (MLA):** attention architecture that caches a
  compressed shared KV latent and a separate rotary-key component instead of
  full per-head keys and values.
- **ParetoQ:** a unified quantization-aware training framework for binary,
  ternary, and two- through four-bit models.
- **PV-Tuning:** fine-tuning for extreme vector-quantized models without the
  straight-through estimator.
- **QTIP:** trellis-coded vector quantization with incoherence processing for
  low-bit language-model weights.
- **Trellis-coded vector quantization:** encodes a sequence of vector choices
  through state-dependent transitions in a trellis.
- **Vector quantization (VQ):** maps a vector of values to one codeword from a
  shared codebook rather than quantizing each scalar independently.

## New symbols for Appendix C

- \\(c_t^{KV}\\): compressed KV latent for token \\(t\\) in MLA.
- \\(d_c\\): dimension of the MLA compressed KV latent.
- \\(d_R\\): dimension of MLA's separate rotary-key component.
- \\(k_t^R\\): rotary-key component cached for token \\(t\\) in MLA.

## Listing manifest rows

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch21/vq_vs_scalar.py` | Chapter 21 / Listing 21.3 | Asserted equal-rate scalar and vector quantization MSE comparison. |

`code/ch22/kv_size.py` was extended to assert MLA storage arithmetic and the
NVFP4 metadata estimate; it remains Listing 22.1.

## Cross-file issues

- Chapter 18 repeats the AWQ fold locations now treated in detail in Chapter
  21; retain a brief cross-reference there.
- Chapter 23's negative claim about INT8 KV cache support conflicts with
  Chapter 22's scoped implementation example and needs a dated runtime check.
- Chapter 23's MoE discussion could point to Chapter 21's warning that sparse
  expert routing can leave calibration Hessians rank-deficient.
- `editorial/code_manifest.md` has a Chapter 21 placeholder from an earlier
  code pass; updating that manifest is explicitly outside this row.

## Word counts

Counts exclude fenced code blocks and use the same word-token regex on `HEAD`
and the revised files.

| Chapter | Before | After |
|---|---:|---:|
| 21 | 4,325 | 5,094 |
| 22 | 3,532 | 4,529 |

## Validation

- Chapter 21 scripts: GPTQ and AWQ assertions passed; VQ MSE was 0.08927867
  for scalar quantization and 0.00601067 for vector quantization.
- Chapter 22 scripts: cache-size and paged-write assertions passed; MLA
  arithmetic printed 2,048 versus 576 values per layer/token; NVFP4 estimate
  printed 4.5 bits/element.
- Full companion-code coverage: 84 Python files and 8 C files passed when run
  manually; C used `gcc -std=c11 -Wall -Wextra -Werror -O2`. The requested
  `bash code/run_all.sh` was not run because it unconditionally invokes
  `mktemp -d`, which is prohibited in this environment.
- `mdbook build -d .e11-build/book` succeeded. The requested `/tmp` output
  path was not used because writes to temporary directories are prohibited.
- `git diff --check` passed.
