# Revision notes: e01 — Preface and Chapters 1–3

## Assessment findings

### Fresher-reader assessment

- **Fixed — Preface, running-example scope:** Limited the activation-tensor
  example to Chapters 3, 4 and 6 instead of claiming it continues through
  Chapter 5.
- **Fixed — Preface, code and conventions:** Added the repository/code URL,
  tested versions, run command, typography/callout conventions and expert path.
- **Fixed — Ch1, KV cache and attention terms:** Showed the 512 KiB/token
  product and 2 GiB context result; defined key/value heads and GQA.
- **Fixed — Ch1, missing LLM vocabulary:** Added token, prompt, autoregressive
  generation and attention terminology before the prefill/decode discussion.
- **Fixed — Ch1, duplicate roadmaps:** Kept the roadmap in the Preface and
  removed the two repeated Chapter 1 announcements/roadmaps.
- **Fixed — Ch1, Figure 1.1:** Caption says rounding and clipping affect both
  paths, expands ZP, and says later chapters define the other terms.
- **Fixed — Ch1, hardware terms:** Defined HBM and tensor cores.
- **Fixed — Ch1, Figure 1.2:** Placed the decode marker at the roofline slope.
- **Fixed — Ch1, bandwidth claim:** Identified 900 GB/s as V100 peak and said
  sustained bandwidth is lower.
- **Fixed — Ch1, INT4 metadata:** Explained in the listing that one FP16 scale
  per 128 weights adds 16/128 = 0.125 bits per weight.
- **Fixed — Ch1, unit comparison:** Marked 2 GiB as binary units and
  distinguished decimal GB weight footprints.
- **Fixed — Ch2, E4M3 maximum:** Explained why E4M3FN's 448 maximum departs
  from IEEE special-exponent handling; contrasted E5M2 and E4M3FNUZ.
- **Fixed — Ch2, FP16 overflow:** Derived 65,520 as the midpoint between
  65,504 and 65,536, including the tie-to-even overflow.
- **Fixed — Ch2, encoding 0.1:** Added the exponent, rounded mantissa and
  packed hexadecimal arithmetic.
- **Fixed — Ch2, ordering/terminology:** Explained ties-to-even before its
  formal section and introduced two's complement with its first use.
- **Fixed — Ch2, relative error:** Added the lower bound of \(2^e\) and
  explained that 24 precision bits include the implicit leading bit.
- **Fixed — Ch2, signed range:** Wrote the exact two's-complement range formula.
- **Fixed — Ch2, TF32 subnormal:** Matched the table dash to the code and
  explained that TF32 is not stored and has no stored subnormal.
- **Fixed — Ch2, Figure 2.2:** Widened the high-magnitude tick spacing.
- **Fixed — Ch2, Listing 2.2:** Printed all five rounding modes and included
  the measured bias comparison in the prose.
- **Fixed — Ch3, saturation:** Distinguished quantization saturation from
  arithmetic saturation and removed the repeated explanation's filler closer.
- **Fixed — Ch3, Listing 3.1:** Explained that `argmin` keeps the lower level
  for the exact zero tie.
- **Fixed — Ch3, observers:** Defined calibration observers as code recording
  activation statistics.

### Expert assessment

- **Fixed — Ch1, current hardware:** Added B200 dense FP16/FP8 and HBM3e data,
  with H100 retained as the worked example and both ridge points calculated.
- **Fixed — Ch1, weight-only crossover:** Calculated W16A16/W8A16/W4A16 batch
  crossovers and noted real dequantization can lower them.
- **Fixed — Ch1, MoE traffic:** Added expected distinct experts
  \(E[1-(1-k/E)^B]\), shared/per-expert weights and worked batch bounds.
- **Fixed — Ch2, compact formats:** Added FP4/FP6/FP8/E8M0, including E4M3FN
  versus FNUZ policies and Ch19 pointers.
- **Fixed — Ch2, FTZ/DAZ:** Explained instruction-dependent subnormal flushing.
- **Fixed — Ch3, vector quantization:** Added scalar versus 2-D codebooks,
  Gaussian rate-distortion bound, space-filling/shape gains and seeded SQNR
  comparison (19.2, 20.18 and 20.99 dB versus a 24.08 dB bound).

### Publisher assessment

- **Fixed — Preface:** Supplied the code download location, versions, run
  command and conventions.
- **Fixed — numbering/cross-references:** Numbered and cited e01 tables; added
  prose references to Figures 2.3 and 3.3.
- **Fixed — print width:** Split the wide Chapter 2 format table and checked
  listing and command blocks plus all e01 Python files against 80 columns.
- **Fixed — spelling/openings:** Used American spelling and removed repeated
  Chapter 1 roadmap material; Chapter 2's opening now summarizes three goals.
- **Fixed — references in e01:** Entries used or added in Chapters 1–3 include
  author/vendor, year, title and venue/documentation.
- **Fixed for e01 — figures:** Converted the seven ASCII figures in Chapters
  1–3 to SVG, archived their redraw sources, and checked Figure 1.1 in a
  grayscale, white-background rendering. Figure work in other chapters remains
  for the book-wide Step 5 pass.
- **Deferred to later steps — global production:** Bibliography consolidation,
  index, author page, other chapters' uncited figures/tables and global style
  guide/back-matter fixes are not e01 work.

## Sections added or expanded

- **Preface:** Expert reading path; using code examples; book conventions.
- **Chapter 1:** Minimal language-model and attention primer; current GPU ridge
  comparison; weight-only crossover; MoE decode traffic example.
- **Chapter 2:** FTZ/DAZ note; compact floating-point element and scale formats.
- **Chapter 3:** Scalar and vector quantization with a worked comparison.

## Glossary terms for the back-matter pass

- **Autoregressive generation:** Predicting one token and feeding it back as
  input for the next generation step.
- **Token:** A word piece or other discrete unit processed by a language model.
- **Prompt:** The input token sequence processed before a language model
  generates the next token.
- **Prompt:** The input token sequence processed before a language model
  generates the next token.
- **Large language model (LLM):** A model that predicts and generates token
  sequences.
- **Logits:** Scores over vocabulary items produced by a model's output layer.
- **LM head:** Final output projection that produces logits.
- **Softmax:** Operation that converts logits into next-token probabilities.
- **Attention query, key and value:** Vectors used to score prior tokens and
  combine their stored representations.
- **Attention head:** Parallel query/key/value vector group in a transformer.
- **Grouped-query attention (GQA):** Attention that shares key/value heads
  among multiple query heads.
- **Mixture of experts (MoE):** A model layer that routes each token to a
  selected subset of expert networks.
- **Active experts:** Experts reached by at least one request in a decode
  batch; expected count is \\(E[1-(1-k/E)^B]\\) for uniform independent routing.
- **HBM:** High-bandwidth memory, stacked DRAM mounted beside a GPU package.
- **Tensor core:** NVIDIA matrix-multiply unit.
- **FTZ / DAZ:** Policies that flush subnormal results to zero or interpret
  subnormal inputs as zero.
- **E2M1, E2M3, E3M2, E4M3FN, E4M3FNUZ, E5M2, E8M0:** Compact floating-point
  element and scale formats summarized in Table 2.6.
- **Codebook:** A finite set of reconstruction levels selected for scalar
  values or vectors.
- **Codebook:** A finite set of reconstruction levels selected for scalar
  values or vectors.
- **Scalar quantization:** Quantizing each value independently to a scalar
  level.
- **Vector quantization:** Assigning a code to a group of values from a
  multidimensional codebook.
- **Shape gain:** Error reduction from codebook cells shaped to fit the source
  distribution.
- **Space-filling gain:** Improvement from multidimensional codebooks that
  fill vector space more efficiently than scalar levels.
- **Rate-distortion bound:** Lower bound on achievable mean-squared error at a
  given bit rate for a specified source distribution.

## Symbols for Appendix C

- \\(e\\): True binary exponent; \\(E\\): biased exponent field (Chapter 2).
- \\(m\\): Stored mantissa integer; \\(p\\): stored mantissa-bit count.
- \\(u\\): Unit roundoff, \\(2^{-(p+1)}\\).
- \\(D(R)\\): Gaussian rate-distortion lower bound at \\(R\\) bits per value;
  \\(\\sigma^2\\) is the source variance and \\(d\\) the vector dimension.
- \(E\), \(k\), \(B\): MoE expert count, top-k routes and request batch in
  the Chapter 1 routing formula. Context distinguishes expert count from the
  Chapter 2 exponent field and routing \\(k\\) from attention keys.
- \\(P\\), \\(B\\), \\(I\\): Roofline peak compute, memory bandwidth and arithmetic
  intensity in Chapter 1. (\\(B\\) is overloaded with MoE batch size.)
- \\(\\Delta\\): Uniform-grid step size in Chapter 3.

## Listing and code-manifest rows

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch01/decode_bandwidth.py` | Ch1 / Listing 1.1 | Dense-model decode bandwidth bound with optional KV-cache traffic and scale metadata |
| `code/ch01/roofline_batch.py` | Ch1 / Listing 1.2 | H100/B200 ridge points and weight-only crossover batches |
| `code/ch01/decode_bandwidth.py` | Ch1 / Listing 1.3 | Expected distinct MoE experts and aggregate active-weight traffic |
| `code/ch02/fp_decode.py` | Ch2 / Listing 2.1 | FP32 decode and format limits; TF32 subnormal display |
| `code/ch02/rounding_modes.py` | Ch2 / Listing 2.2 | Five rounding modes and measured bias |
| `code/ch02/minifloats.py` | Ch2 / Listing 2.3 | FP4/FP6/FP8 and E8M0 value checks |
| `code/ch03/grids.py` | Ch3 / Listing 3.1 | Uniform/log grids and zero-tie behavior |
| `code/ch03/vector_quant.py` | Ch3 / Listing 3.2 | Uniform, scalar and vector SQNR comparison |

## Cross-file issues

- **Done:** Merged the e01 terms and symbols into Appendix D and Appendix C.
- **Done:** Merged all eight listing rows for seven code files into
  `editorial/code_manifest.md` and
  checked the `Full code:` captions against the files.
- **Done:** Added the numbered-table/caption/citation rule and SVG convention
  to `editorial/style_guide.md`.
- **Done:** Converted the seven Chapter 1–3 ASCII figures to SVG, archived the
  ASCII sources, and checked the existing Chapter 1 pipeline figure in
  grayscale.
- **Deferred to the book-wide Step 6:** Consolidate and deduplicate all
  chapters' Further Reading entries.

## Word counts

| File | Before | After |
|---|---:|---:|
| `src/00_preface.md` | 1,120 | 1,237 |
| `src/ch01_why_quantize.md` | 3,347 | 3,579 |
| `src/ch02_number_representation.md` | 3,866 | 4,226 |
| `src/ch03_quantization_grids.md` | 2,685 | 2,598 |
| **Total** | **11,018** | **11,640** |

**Filler/repetition removed:** 13 sentences, primarily duplicate roadmaps,
announcements and repeated definitions.
