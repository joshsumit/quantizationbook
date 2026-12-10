# Review Inputs (collected during the rewrite, for the review passes)

## Terminology inconsistencies (from the glossary pass)
1. **Outlier ratio**: Ch13 defines \\(\rho = \max|x| / P_{99.9}\\). Ch17 (around line 150, Listing 17.1) uses the same name for max channel max / median channel max. Rename one (suggest "channel outlier ratio" in Ch17).
2. **RTN**: Ch21 ("Round-to-Nearest and Its Blind Spot") re-defines RTN. RTN is homed in Ch13, so Ch21 should refer back and only extend it to group scales.
3. **Axis rule**: homed in Ch5. Ch17 (around line 210) re-derives it without citing Ch5. Ch19 (around line 169) credits it to Ch17.
4. **Hessian**: Ch15 means the Hessian of the task loss; Ch21 means \\(H = 2X^\top X\\) (layer-wise reconstruction). Make the distinction explicit in Ch21.
5. **Ch16 taxonomy table**: Distribution Mismatch cites Chapters 3, 4; it should cite Ch6 (home of grid–distribution mismatch).
6. **α** is overloaded: SmoothQuant migration strength (Ch18), AWQ exponent (Listing 21.2 calls it "migration exponent"), absmax (Ch4, Ch20), PACT clip (Ch14). Align with Appendix C; at least avoid calling the AWQ exponent "migration".
7. **Per-channel**: Ch5 = one scale per weight output channel. Ch22's per-channel keys = a scale per key channel shared across a token group. Ch22 should say this explicitly with reference to Ch5.
8. **Saturation**: Ch3 = clipping to code range. Ch2/Ch7 = arithmetic overflow behaviour. Make the two senses explicit (Ch7 refers back).

## Cross-chapter items from writer reports
- Ch20 uses 2.0 TB/s; Ch1 and Ch22 use 3.35 TB/s. Align Ch20 to 3.35 and recompute its timings (16.8/4.3/37.9 µs).
- Ch17 WxAy table: add a note that Qualcomm "W4A16" means INT16 activations (from Ch23 writer).
- Ch22: the KV failure mapping can shrink to a pointer to Ch23's LLM diagnosis table.
- Ch16 should point back to Ch9 for the error-amplification / compounding example.
- Ch20 listing renumbering: the NF4 listing became 20.3 after a C GEMV listing was added.
- Fix-list item 9 recomputed: M = 5,712,162 at n = 31, relative error 1.9e-8 (the plan's estimate differed). Verify.
- Fix-list item 4 recomputed in Ch6 for its own example: 24.6 dB = 289× (17² from 255/15 steps).
- `diagrams/pipeline.svg` labels use the old chapter numbers.
- Part V H1s still say "Chapter 20" / "Chapter 21"; SUMMARY order makes them 24/25. Part V content is out of scope. Decide whether to change only the H1.
- notes_part3 lists "sequential calibration" and "bias absorption" as new concepts, but they do not appear in Ch12/Ch13 text.
- `book.toml`: `smart-punctuation = false` added so ' in math stays a prime. Confirm in the build.

## Facts to verify online (from writer notes; see notes_part*.md for full lists)
- App A tool facts (AutoAWQ → llm-compressor, PT2E in torchao, etc.).
- Ch19 FNUZ hardware entries and citations.
- Ch23: XNNPACK/torchao INT4-weight + dynamic INT8 kernels, Hexagon block-wise INT4, INT16 at about half the INT8 rate, Kurtic 2024 and Dutta 2024 citations.
- Ch12–16 API/paper claims listed in notes_part3.md.
