# Revision 2: status and exact resume plan

This file is self-contained. A new session (human or Claude) can resume from it without the earlier conversation. All paths are relative to the repository root, and the links are relative to this file.

## 1. Goal

The author's acceptance criteria for the whole book:

1. **No filler.** No stand-alone, no-value sentences: "X is important", announcements, restatements, throat-clearing.
2. **A fresher becomes an expert.** A competent software engineer with no quantization background becomes an expert by reading in order. The flow explains everything, with enough worked examples and runnable code.
3. **Expert depth.** Experts find the book deep and current as of December 2026.
4. **Publisher-ready.** A technical publisher would accept it as a complete manuscript.

## 2. Current state (branch `book-rewrite`)

| Commit | Contents |
|---|---|
| `decc8f7` | Rewrite of Ch1–23, Appendices A–D and the preface |
| `9857fba` | Part V rewrite (Ch24 Qualcomm, Ch25 NVIDIA) and the companion code (`code/`, 67 programs, all passing) |
| `60f8bba` | Trial renumbering for a new Ch23, plus the licensing and front-matter fixes |
| `8237910` | Renumbering undone (Ch23 not written); licensing and front matter kept; five confirmed errors fixed (Ch2, Ch10 ×2, Ch12, Ch13); this plan saved |
| `ff88f6c` | Added the new MoE/vision/diffusion Ch23, renumbered Strategy and vendor chapters to Ch24–26, and added the e12 evaluation and calibration examples |

The book currently has **26 chapters**: Ch23 covers MoE, vision, and diffusion; Ch24 is Strategy; Ch25 is Qualcomm; Ch26 is NVIDIA. The earlier 25-chapter state persisted because commit `8237910` reverted the trial renumbering in `60f8bba` while the new chapter had not been written; `ff88f6c` adds it and completes the renumbering. The current tree builds cleanly (`mdbook build`) and `code/run_all.sh` passes 69 programs. Nothing is pushed.

## 3. Decisions already made by the author

| Topic | Decision | Status |
|---|---|---|
| Licence | Text: all rights reserved. Code: Apache-2.0 (`code/LICENSE`) | Done |
| Spelling | American throughout (API and paper names stay as published) | To do (step 6) |
| Figures | Convert every ASCII figure to SVG in `src/diagrams/`, keeping the caption | To do (step 5) |
| Back matter | Build an Index and a consolidated Bibliography, plus an About the Author page with a marked placeholder for the author | To do (step 6) |
| Structure | Add a new Ch23 "Mixture-of-Experts, Vision, and Diffusion Models"; Strategy, Qualcomm and NVIDIA become Ch24–26 | Done (commit `ff88f6c`) |

Open author item: `.github/workflows/deploy.yml` publishes `main` to GitHub Pages. Decide whether to turn that off before merging, since the text is now "all rights reserved".

## 4. Files in this folder

| File | What it is |
|---|---|
| [assessments/assess_novice1.md](assessments/assess_novice1.md) | Fresher reader: Preface, Ch1–6 (0 blocker, 9 major, 27 minor) |
| [assessments/assess_novice2.md](assessments/assess_novice2.md) | Fresher reader: Ch7–11 (0 / 7 / 27) |
| [assessments/assess_novice3.md](assessments/assess_novice3.md) | Fresher reader: Ch12–16 (0 / 12 / ~40) |
| [assessments/assess_novice4.md](assessments/assess_novice4.md) | Fresher reader: Ch17–23 (0 / 11 / 46) |
| [assessments/assess_expert1.md](assessments/assess_expert1.md) | Expert: Parts I–III, with ranked coverage gaps |
| [assessments/assess_expert2.md](assessments/assess_expert2.md) | Expert: Parts IV–V and App A/B, with 14 ranked gaps |
| [assessments/assess_publisher.md](assessments/assess_publisher.md) | Publisher's editor: "accept with revisions" (8 blocker, 12 major, 13 minor) |
| [editor_brief.md](editor_brief.md) | The instructions every revision editor follows |
| [decisions.md](decisions.md) | The single home chapter for every new or expanded topic; symbol fixes; running examples |
| [code_brief.md](code_brief.md) | Rules for writing companion code files |
| [assess_brief.md](assess_brief.md) | The brief the assessors used, for the final re-check (step 7) |
| `draft_code/` | Unreviewed code drafts from the stopped editors (`ch01/roofline_batch.py`, `ch02/minifloats.py`, `ch03/vector_quant.py`, `ch04/read_qparams.py`, `ch09/int_softmax.py`, `ch09/lut_int8.py`, `ch09/lut_int16.py`, `ch14/qat_toy.py`, `ch16/accuracy_stats.py`, `ch21/vq_vs_scalar.py`). Editors may reuse them after checking. |

Project rules that also apply: [../style_guide.md](../style_guide.md), [../concept_ledger.md](../concept_ledger.md), [../code_manifest.md](../code_manifest.md), [../../src/appendix_c_notation_and_conventions.md](../../src/appendix_c_notation_and_conventions.md).

**Note on numbering.** The assessment reports use the **pre-insertion** numbering (Strategy = 23, Qualcomm = 24, NVIDIA = 25). [editor_brief.md](editor_brief.md) and [decisions.md](decisions.md) use the **post-insertion** numbering (new Ch23; Strategy = 24, Qualcomm = 25, NVIDIA = 26), which matches the book after commit `ff88f6c`.

## 5. Exact steps to finish

Run the revision rows in table order and commit after each row. Steps 1 and 2 are complete; resume at Step 3. After a row passes its checks and is committed, continue directly to the next row without waiting for another author prompt.

### Step 1: Checkpoint
```bash
git checkout book-rewrite && git status    # must be clean
code/run_all.sh | tail -1                  # expect: failed: 0
```

### Step 2: Insert Chapter 23 and renumber (one session)
**Status: complete in commit `ff88f6c`.** The checks below passed: mdBook build (output outside the repository), all 69 companion-code programs, and code-caption path checks.
1. Rename the later chapters, highest first: `ch25_nvidia_deployment.md → ch26_…`, `ch24_qualcomm_deployment.md → ch25_…`, `ch23_choosing_a_strategy.md → ch24_…`. Rename `code/ch25 → ch26`, `code/ch24 → ch25` and `code/ch23 → ch24` the same way (`git mv`).
2. In `src/*.md`, `editorial/code_manifest.md`, `editorial/concept_ledger.md`, `code/**` and `code/NOTES_*.md`, map the chapter numbers 23→24, 24→25 and 25→26 in **one simultaneous pass**. Cover "Chapter N", "Chapters N and M", "Ch N", "Figure/Table/Listing N.M" (including ranges) and the H1 lines.
3. **Pitfall seen before:** a `\bch23` pattern also matches inside `code/ch23/`, which double-shifts code paths. Fix the code paths last, by looking up the directory where each file actually lives.
4. Add `- [Mixture-of-Experts, Vision, and Diffusion Models](../../src/ch23_moe_vision_diffusion.md)` to [src/SUMMARY.md](../../src/SUMMARY.md) before Strategy.
5. Write `src/ch23_moe_vision_diffusion.md` as editor **e12** in the table below, in the same session, so the book never has a stub chapter.
6. Verify: `mdbook build` creates no stub files, `code/run_all.sh` passes, and every `code/…` path in a caption exists.

### Step 3: Revision editors (the main work)
For each row, start one agent with this prompt:

> Read and follow editorial/rev2/editor_brief.md. Your tag: **eNN**. Your files: **(files)**. Major items: **(items)**. Use your own session scratchpad for scratch work.

| Tag | Files (and their `code/chNN`) | Major items (details in [decisions.md](decisions.md)) |
|---|---|---|
| e01 | 00_preface, ch01–ch03 | Preface: code-download location (github.com/joshsumit/quantizationbook, `code/`), tested versions (Python 3.12, NumPy 2.x, PyTorch 2.10, GCC 13), Ch23 in the roadmap, an expert reading path. Ch1: token, logits and KV arithmetic. Ch2: E4M3 detail (448 is already fixed). |
| e02 | ch04–ch06 | Ch4: worked "read a deployed model's qparams" example. Ch5: gloss MX/E8M0/NVFP4. Ch6: an airtight statement of SQNR vs K. |
| e03 | ch07–ch08 | Ch7: quantized convolution (im2col, padding with Z_x, depthwise, Winograd); narrow accumulators (A2Q). Ch8: compiler stacks (MLIR/TOSA/StableHLO/IREE/TVM/XLA/PT2E), defining IR, dialect and flatbuffer. |
| e04 | ch09 | Why a 31-bit high multiply plus a shift; a double-rounding example; 2·max(S1,S2); new section on integer non-linearities (INT8/INT16 LUTs, I-BERT softmax/GELU/LayerNorm). |
| e05 | ch10–ch11 | Ch11: home of the GPU vocabulary (SM, warp, shared memory, tensor core, MMA, fragment, wgmma); integer kernel design (blocking, packing, micro-kernels); a worked support-table → partitions → fallback-cost example. (The Ch10 errors are already fixed.) |
| e06 | ch12–ch13 | Ch12: state the 0.1% exceedance rule; KL calibration step by step. Ch13: full AdaRound (rectified sigmoid, regularizer, β annealing) with a listing; BRECQ. |
| e07 | ch14–ch15 | Ch14: the QAT toy fixed and scripted (draft: `draft_code/ch14/qat_toy.py`); the BN-during-QAT formula; LLM-QAT, EfficientQAT, LoRA-QAT; BitNet b1.58. Ch15: respect the Ch16 statistics section. |
| e08 | ch16 | New section "Measuring Accuracy Reliably" (standard error, McNemar, bootstrap CI, flip rate, sample size); determinism (TF32, split-K, atomics); the S²/12-predicted SQNR; a worked end-to-end diagnosis. |
| e09 | ch17–ch19 | Ch17: LM head, logits, next-token softmax; symbols A = QKᵀ/√d and P = softmax(A). Ch18: QuaRot derivation plus an invariance demo. Ch19: symbol fixes, reading an FP8 checkpoint's scales, FP4/MX training, NVFP4 vs MXFP4, rotation × block scales. |
| e10 | ch20 | Mixed-input GEMM internals (tiling, fragment packing, lop3/magic-number dequant, split-K, wgmma), W4A8/QServe, QLoRA. |
| e11 | ch21–ch22 | Ch21: OBS/GPTQ derivation, codebook/VQ (AQLM, QuIP# E8, QTIP), corrected "AWQ first" claim. Ch22: MLA latent KV. |
| e12 | ch23 (new), ch24 Strategy | Write Ch23 (MoE: calibration starvation, router, grouped GEMM, active vs total params; ViT: PTQ4ViT, RepQ-ViT; diffusion: Q-Diffusion, SVDQuant; speculative decoding with quantized drafts; ~5–7k words). Ch24: integrate Ch23 and add LLM evaluation methodology. **Done**; notes: [rev2_e12.md](../rev2_e12.md). |
| e13 | ch25, ch26, appendix_a, appendix_b | App B: activation quantization in the LLM walkthrough. Ch25: replace the "unofficial device log" source. Ch25/26: re-verify the negative support claims, wrap code lines over 80 columns, split wide tables, add table captions. App A: Ch23 tools. |

Each editor writes `editorial/rev2_eNN.md` (findings status, new terms, new listings as manifest rows, cross-file issues). After each row, run `code/run_all.sh` and `mdbook build`, then commit.

### Step 4: Cross-file fixes
Collect the "cross-file issues" sections of every `editorial/rev2_eNN.md` and apply them. Merge every new-listing row into `editorial/code_manifest.md`, and check that each `Full code:` caption matches a row and an existing file.

### Step 5: Figures to SVG
For every fenced ```text figure with a `*Figure N.M — …*` caption (about 35):
- create `src/diagrams/chNN_fig_M.svg`: theme-neutral, readable on the light and navy themes, with no external fonts;
- replace the code block with `<img src="diagrams/chNN_fig_M.svg" alt="(one-line description)">` and keep the caption;
- keep the original ASCII in `editorial/figures_ascii/chNN_fig_M.txt` as the source for redraws;
- validate each SVG with `python3 -c "import xml.dom.minidom as m; m.parse('file.svg')"`.

### Step 6: Back matter and sweeps
- **Glossary** (`src/appendix_d_glossary.md`) and **Appendix C**: add every new term and symbol listed in the `rev2_eNN.md` files.
- **Index**: new `src/appendix_e_index.md`. Seed the key terms from the glossary, and link each one to the chapter and section that defines it, using a relative target such as `chNN_file.md#section-anchor`. Add it to [src/SUMMARY.md](../../src/SUMMARY.md).
- **Bibliography**: new `src/appendix_f_bibliography.md`, consolidating every chapter's Further Reading. Deduplicate, sort by author, and use the style guide's citation format. Add it to SUMMARY.md.
- **About the Author**: new `src/00_about_the_author.md` (or back matter), holding `**[Author to supply: 100–150-word biography]**`. Add it to SUMMARY.md.
- **American spelling**: sweep the prose only, skipping code blocks, inline code, URLs and published titles (quantise→quantize, normalise→normalize, behaviour→behavior, centre→center, modelling→modeling, licence (noun)→license, and so on).
- **Publisher leftovers** from [assessments/assess_publisher.md](assessments/assess_publisher.md):
  - every table captioned `*Table N.M — …*` and cited in the text;
  - no listing or command line over 80 columns;
  - every Further Reading entry with a year and venue (verify online; never invent);
  - every numbered item cited by number.

### Step 7: Final acceptance check
Re-run two assessors with [assess_brief.md](assess_brief.md):
- one fresher reader over a sample (Ch1, Ch9, Ch16, Ch20, the new Ch23);
- the publisher's editor over the whole book.

Fix what they find, then run:
```bash
mdbook build && code/run_all.sh
grep -rnP '(?<!\\)\\\(|(?<!\\)\\\[' src/*.md     # expect no output
```
Commit, then ask the author whether to push and open a PR.

## 6. Cost guidance

The full plan launched 13 editors at once and was stopped for budget. Continue sequentially, with only one revision row in progress at a time; do not pause between completed rows or launch all rows in parallel. Steps 5 and 6 are each about one session.
