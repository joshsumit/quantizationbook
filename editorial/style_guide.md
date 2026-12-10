# Editorial Style Guide

Audience: software engineers and compiler engineers who want a deep, mechanical understanding of quantization. Readers are fluent in programming, computer architecture basics, linear algebra at the level of matrix multiply, and basic probability. Assume no formal numerical-analysis or optimization background. Calculus appears only where it is necessary (STE, Hessian) and is explained intuitively first.

## 1. Voice and construction

1. **Affirmative construction.** State what a thing is and what it does. Do not use contrastive-negative framing:
   - Banned: "X is not Y; it is Z", "not X but Y", "not just/not only … but also", "rather than" as framing, "instead of" as framing, "isn't about", "unlike X, Y …" openers, "goes beyond", "more than just", "far from".
   - Rewrite pattern: "Quantization is not just compression; it changes arithmetic" → "Quantization changes both the storage format and the arithmetic that consumes it."
   - Allowed: negation that states a technical fact. "INT8 cannot represent 200." "The accumulator wraps on overflow and raises no exception."
2. **No negation-scrubbed stiffness.** Write natural sentences. Avoid "omits", "Unavailable", "remains outside scope" as substitutes for plain statements.
3. **Precise, single hedges.** State the condition once: "During decode at batch size 1, the layer is memory-bound." Do not stack "can", "may", "often", "depends on".
4. **No exclamation marks, no inflated adjectives** (massive, ubiquitous, dramatic, crucial, critical, key, vital), no "simply/just/obviously".
5. Do not use "we". Use the imperative in procedures ("Run the calibration set through the fused graph"). Use third person elsewhere ("The compiler assigns …").
6. Prefer concrete subjects and active verbs: "The observer records the running minimum" beats "The running minimum is recorded".

## 2. Flow

1. **Introduce before use.** Introduce each concept with one intuitive sentence, then define it, at or before its first use. The concept ledger (`concept_ledger.md`) gives each concept's home chapter. A chapter may mention a later concept only with a one-clause gloss and a pointer ("dynamic quantization, which computes scales at runtime (Chapter 15)"). Do not use failure-pattern names before Chapter 16. Before then, describe the mechanism in plain words.
2. **One home per concept.** Explain each concept fully in its home chapter only. Elsewhere use a one-sentence back-reference that restates the result needed ("Chapter 6 showed that rounding error has variance \\(S^2/12\\)").
3. **Chapter opening.** One or two paragraphs. Say what the previous chapter established, what problem this chapter solves, and what the reader will be able to do afterwards. Do not use a bulleted list of contents.
4. **Chapter closing.** A `## Summary` section in prose (2–4 paragraphs) that introduces nothing new. Its last sentence bridges to the next chapter. An optional `## Further Reading` list of sources follows the summary.
5. **Paragraphs.** Each paragraph develops one idea in 3–6 sentences. Avoid one-sentence paragraphs except for a deliberate emphasis, at most once per chapter. Do not write rhetorical-question paragraphs.
6. **Lists.** Use lists for enumerable items only (procedural steps, checklists, option sets). Write reasoning, causes and trade-offs as prose.
7. **Headings.** H1 = chapter title, H2 = sections, H3 = subsections. Avoid H4. No `---` rules between sections.
8. **Worked examples.** Introduce each one with its purpose, show the arithmetic, then state the lesson. Recompute every number. Label synthetic results "illustrative".
9. **Running examples** (reuse their numbers so the reader recognises them):
   - Part I: an activation tensor with observed range [-2.3, 5.1]. UINT8 asymmetric: S = 7.4/255 = 0.0290196, Z = 79.
   - Part II: one block `Linear1 → ReLU → Linear2`, INT8 symmetric per-channel weights, UINT8 or INT8 activations as defined in Chapter 7.
   - Part IV: a Llama-style 7B/8B decoder layer. Hidden size 4096, 32 layers, 32 query heads, head dimension 128. Use 8 KV heads when discussing GQA. FP16/BF16 baseline.

## 3. Conventions

- **H1:** `# Chapter N: Title`. The title matches SUMMARY.md.
- **Math:** inline `\\( … \\)`, display `\\[ … \\]`, with a double backslash because markdown strips one. Do not use `$`, `$$`, or single-backslash `\(` / `\[`. Inside math, escape underscores in subscripts only where needed, and prefer `q_{\min}`.
- **Notation** as given in Appendix C (`src/appendix_c_notation_and_conventions.md`). Key items: r, q, S, Z, \\(\hat r\\), \\(q_{\min}, q_{\max}\\), \\(\mathrm{clamp}(x, a, b)\\), \\(\mathrm{round}(\cdot)\\) = round-half-to-even unless stated, and \\(Y = XW^\top\\) with W shaped [out, in].
- **Datatypes:** uppercase in prose (INT8, UINT8, INT4, INT32, FP32, FP16, BF16, FP8, E4M3, E5M2). In code, use the library's spelling (`torch.int8`).
- **Figures:** embed theme-neutral SVGs from `src/diagrams/` with descriptive alt text, followed by an italic caption `*Figure N.M — Description.*`. Keep ASCII redraw sources under `editorial/figures_ascii/`. Number figures per chapter.
- **Tables:** use valid GFM tables (one line per row). Number every table per chapter and place an italic caption `*Table N.M — Description.*` directly below it. Cite each table by number in the prose and follow it with a sentence that interprets it. Split tables with more than about six columns or long cell text.
- **Callouts:** `> **Note:** …`, `> **Hardware note:** …`, `> **Compiler note:** …`, each a single blockquote paragraph.
- **Code listings:** ≤ 25 lines, ` ```python ` (PyTorch/NumPy) or ` ```c ` (kernel pseudo-C). Precede each with a sentence explaining what it shows. Follow it with an italic caption: `*Listing N.M — Description. Full code: \`code/chNN/file_name.py\`.*` Add one row per listing to `editorial/code_manifest.md`. Do not create the code files themselves.
- **Command blocks (Part V):** shell commands and configuration files (` ```bash `, ` ```text ` for `config.pbtxt` and similar) may appear inline, unnumbered and uncaptioned, at ≤ 15 lines each. Precede each with a sentence that says what it does and when to run it. Any Python longer than about 10 lines is a numbered Listing with a full code file, as above.
- **Cross-references:** "Chapter 7" or "Section 'Requantization' in Chapter 9". Do not use "above" or "below" across sections.
- **Numbers:** use thin, plain formatting: 4,096 or 4096 consistently within a chapter. Units: GB = 10^9 bytes, GiB = 2^30 bytes. Use GiB whenever powers of two are involved. 1 MAC = 2 FLOPs/OPs. State this when throughput is quoted.
- **Sources:** collected in `## Further Reading` at the end. Cite papers as `- Author, A., Author, B. (Year). *Title*. Venue.` Cite vendor documents as `- Vendor. (Year). *Title*. Documentation.` Do not put URLs in body text.
