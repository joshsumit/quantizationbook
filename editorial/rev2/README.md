# Revision 2: status and how to resume

**Goal.** The author's four criteria:
1. zero filler;
2. a fresher becomes an expert by reading in order;
3. expert depth;
4. a manuscript a publisher would accept.

**Done:**
- Seven assessments, in `assessments/`:
  - 4 fresher readers: `assess_novice1`–`assess_novice4`;
  - 2 experts: `assess_expert1`, `assess_expert2`;
  - the publisher's editor: `assess_publisher`.
- Licensing: text all rights reserved, code Apache-2.0 (`code/LICENSE`). Trademark notice and title page fixed.
- Confirmed errors fixed:
  - Ch10: the Q/DQ identity and the accumulator-scale sentence;
  - Ch13: the "error averaging" claim, which contradicted Ch6;
  - Ch2: why the E4M3 maximum is 448;
  - Ch12: saturation counting on ReLU grids.

**Not done (stopped for budget).** The per-chapter revision. Use `editor_brief.md` + `decisions.md`, one editor per chapter group. `decisions.md` assumes a new Chapter 23 (MoE / ViT / diffusion) with Strategy, Qualcomm and NVIDIA renumbered to 24–26. Do that renumbering only together with writing Ch23. Commit 60f8bba holds a working renumber script approach; map code paths by the file's actual directory to avoid double-shifting.

**After the editors:**
- SVG figures (author choice);
- glossary, App C, index and bibliography, plus an About-the-Author stub (author choice);
- American-spelling sweep (author choice);
- a final fresher and publisher re-check.

`draft_code/` holds unreviewed code drafts from the stopped editors. They may be reused after checking them.
