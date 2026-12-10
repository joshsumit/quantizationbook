# Revision-editor brief

Repo: /home/sesa500059/systems-lab/gits/quantizationbook (branch `book-rewrite`). This is a technical book on neural-network quantization in mdBook. Execute directly; do not delegate. A new Chapter 23 (MoE, vision, diffusion) was inserted; the old Ch23–25 are now Ch24–26, and all references are already renumbered.

## The author's acceptance criteria (all four are mandatory)
1. **Zero filler.** Delete or rewrite every sentence or word that adds no information. That includes:
   - "X is important / key / essential" with no reason given;
   - announcements ("This section explains…", "The rest of this chapter…", "Next we turn to…");
   - restating the previous sentence;
   - mid-section mini-summaries;
   - throat-clearing openers ("In practice,", "Note that", "It turns out");
   - intensifiers ("very", "significantly" with no number);
   - one-sentence paragraphs that only point somewhere;
   - generic closing lines ("This makes quantization a powerful tool").

   The only exceptions are the chapter-opening bridge and the Summary, which the style guide requires. Even those must carry content. When in doubt, cut. Read **every** sentence of your chapters with this test.
2. **A software engineer new to quantization becomes an expert by reading in order.**
   - Fix every finding the fresher readers logged for your chapters.
   - Every term and symbol is defined at first use, or glossed with a pointer.
   - Every derivation shows its steps.
   - Every mechanism that matters has a worked numeric example, and the important ones have a runnable listing.
   - Every promise in the chapter opening is delivered, ideally as a worked example or listing.
3. **Experts find it deep.** Add the depth and coverage the expert reviewers assigned to your chapters: derivations, quantified trade-offs, kernel- and compiler-level detail, failure modes, and current (December 2026) methods. New sections must be written to the same standard as the rest: prose that teaches, an intuition, then a definition, then a worked example, then the pitfalls. Do not write bullet dumps.
4. **Publisher-ready.** Apply the publisher's findings for your chapters.

## Inputs (read first)
- editorial/style_guide.md, editorial/concept_ledger.md and src/appendix_c_notation_and_conventions.md.
- The assessment reports in /tmp/claude-1000/s/130280229267/scratchpad/:
  - assess_novice1.md (Preface, Ch1–6), assess_novice2.md (Ch7–11), assess_novice3.md (Ch12–16), assess_novice4.md (Ch17–23, which are now Ch17–22 and Ch24);
  - assess_expert1.md (Ch1–16), assess_expert2.md (Ch17–26, App A/B);
  - assess_publisher.md (all).

  The reports use the **old** numbering for the old Ch23–25 (Strategy = now 24, Qualcomm = now 25, NVIDIA = now 26). Read every finding that concerns your files; grep the reports for your chapter numbers and file names.
- /tmp/claude-1000/s/130280229267/scratchpad/decisions.md, the book-wide decisions. It says which chapter is the single home for each new topic. Follow it exactly.

## Rules
- **Edit only your assigned files** (and your code directories, below). Other editors are working on the other chapters in parallel. For cross-file issues, write them in your notes file and do not edit.
- Do not edit Appendix C, Appendix D (glossary), SUMMARY.md, or the code manifest. List new terms, symbols and listings in your notes file; a back-matter pass merges them.
- **Style:** follow the style guide. Use American spelling (quantization, normalize, behavior, center, modeling). Keep code lines ≤ 80 columns in listings and command blocks. Use `\\( \\)` / `\\[ \\]` math only. Keep figures as fenced ```text ASCII art with an italic caption; an SVG pass comes later, so make the ASCII clear and well labeled.
- **Numbering:** every table gets a caption line `*Table N.M — Description.*` directly below it, and every figure, table and listing is cited by number in the prose. Renumber sequentially after your edits. Split tables that are too wide for a print page (more than about 6 columns, or long cell text) or restructure them.
- **Citations:** every Further Reading entry reads `- Author, A., Author, B. (Year). *Title*. Venue.` Vendor docs read `- Vendor. (Year). *Title*. Documentation.` Verify any missing year or venue online; never invent one. Add a source for each new method you introduce.
- **Verification:** recompute every number you add or touch with python3 in /tmp/claude-1000/s/130280229267/scratchpad/edit_<tag>/. Verify new factual claims about recent methods, hardware or APIs online (WebSearch/WebFetch or the web-fetch agent).
- **New listings:** you write both the listing and its full code file, following /tmp/claude-1000/s/130280229267/scratchpad/code_brief.md (runs on CPU, asserts the book's numbers, ≤ 25 lines shown). Put files in `code/chNN/` for your chapters; existing files there are yours to update if your edits change a listing. Run `code/run_all.sh chNN` for your chapters before finishing; everything must pass.
- **Length:** add what the criteria require, and cut what filler removal and de-duplication allow. Do not pad.
- Do NOT run `mdbook build` into the repo's `book/`. Do not commit.

## Notes file (required)
Write `editorial/rev2_<tag>.md` with:
- each finding from the reports for your files, marked fixed, partially fixed (and why) or rejected (and why; for example, the finding was wrong);
- new sections added (a one-line summary each);
- new terms and symbols for the glossary and Appendix C, each with a one-line definition;
- new or changed listings and code files, as manifest rows (`| Path | Chapter / Listing | Purpose |`);
- cross-file issues for other chapters;
- word count before and after.

Final message: ≤ 200 words, giving the headline additions, the filler-cut count, the code status, and the unresolved items.
