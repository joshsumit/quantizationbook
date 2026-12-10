# Writer Notes — Part IV, first half (Chapters 17–19)

Files written in full: `src/ch17_transformer_challenges.md`, `src/ch18_activation_outliers.md`, `src/ch19_fp8_formats_and_scaling.md`. Listings recorded in `editorial/code_manifest_part4a.md` (merge into `code_manifest.md`). All arithmetic was recomputed with scratchpad scripts (FP8 grids enumerated from the bit definitions; E4M3 encoder checked bit-for-bit against `torch.float8_e4m3fn`; SmoothQuant fold and FWHT checked numerically).

## New concepts introduced (proposed ledger rows)

| Concept | Home |
|---|---|
| residual stream, SwiGLU / GELU MLP, causal mask, o_proj/gate/up/down naming | 17 |
| GQA (one-clause gloss only; full home stays 22) | 17 → 22 |
| perplexity (formula, nats, limits) | 17 |
| WxAy table incl. W8A8-FP8, W4A8, W4A4, "KV8" naming | 17 |
| systematic outlier channels (~6.7B emergence), massive activations, attention sinks | 17 |
| per-channel activation scales cannot factor out of the GEMM (reduction-axis argument) | 17 (check that Ch5 only previews it) |
| LLM.int8() decomposition (threshold 6.0) | 17 |
| softmax fixed UINT8 grid (scale 1/256, Z=0), long-context underflow | 17 |
| SmoothQuant identity with Y = XWᵀ (column scaling), \\(x/s=(xw)^{1-\alpha}\\), \\(ws=(xw)^{\alpha}\\) | 18 |
| cost of smoothing on per-output-channel weight scales (worked table) | 18 |
| per-layer α sweep (synthetic error table) | 18 |
| fold targets: norm γ (q/k/v, gate/up), v_proj→o_proj (GQA-constrained), up_proj→down_proj | 18 |
| orthogonal invariance, computational invariance of gain-free RMSNorm | 18 |
| Hadamard matrix, fast Walsh–Hadamard transform, randomized Hadamard | 18 |
| QuaRot (offline R + online Hadamard before down_proj and on Q/K), SpinQuant (learned, Cayley) | 18 |
| E4M3FN / E5M2 / E4M3FNUZ / E5M2FNUZ exact definitions, 254/248/255 finite codes, FN→FNUZ reinterpretation (×2 scale) | 19 |
| FP8 scale = amax/448, dequant vs quant scale convention | 19 |
| delayed vs current scaling, amax history | 19 |
| per-row and block-wise FP8 (1×128 / 128×128), in-loop block scaling, FP32 promotion | 19 |
| E8M0, MXFP8/MXFP6/MXFP4/MXINT8, NVFP4 (two-level scale) | 19 |
| saturating vs non-saturating casts (PyTorch casts are non-saturating) | 19 |
| stochastic rounding *usage* in low-precision training (definition home stays Ch2) | 19 |
| FP8 training recipe (hybrid E4M3/E5M2, per-tensor scaling replaces loss scaling, FP32 master weights; memory arithmetic) | 19 |

## Cross-references made (verify targets exist in the parallel rewrite)

- Ch1: prefill/decode gloss, roofline ridge point. Ch2: FP fields, FP8 preview, RNE, stochastic rounding definition. Ch3/Ch6: range–resolution trade-off, SQNR. Ch4: asymmetric grids. Ch5: absmax, per-token/per-channel/block granularity. Ch10: epilogue fusion, BN-folding-style offline rewrites. Ch11: native hardware requirement. Ch12: static calibration. Ch13: max/p99.9 outlier heuristic. Ch15: per-token dynamic activation quantization. Ch16: Resolution Collapse, Tail Clipping, Distribution Mismatch, Calibration Drift, Numerical Overflow.
- Forward: Ch20 (weight-only, bridge at end of Ch19), Ch21 (GPTQ with QuaRot, AWQ fold positions), Ch22 (GQA, KV cache, sink tokens, per-channel K, k_scale/v_scale, rotated keys), Ch23 (LLM evaluation and failure signals).
- Section cross-reference inside Ch19 to "Microscaling: MXFP8, MXFP6 and MXFP4" and inside Ch17 to "Quantizing the Attention Matmuls".

## Fix-list items addressed

- **23** LayerNorm axis: now per token across channels; outliers located in the linear-layer input X (residual stream + γ), not after W.
- **24** Softmax: no contradictory region claims; fixed 1/256 UINT8 grid; codes recomputed ([0,1,1,3,8,38,90,115]); long-context underflow; kept in FP32/FP16 in fused kernels.
- **25** Smoothing cost now applied to per-output-channel (row) scales under Y = XWᵀ; 50^0.7 = 15.46, s = 30.9, act 1.62, weight 3.09; degenerate Layer B removed and explained (x·w = 1 gives 1 for every α); replaced with a synthetic two-layer α sweep.
- **29** OCP vs FNUZ table rebuilt (OCP E4M3 = NVIDIA, max 448; FNUZ max 240); 254/248 finite codes; 1.0625 removed, 0.91 → 0.9375; "≈30 points" replaced by enumerated code counts (5 vs 161) and an SQNR table; SmoothQuant no longer listed as weight-only (old design-space table dropped, Ch18 states W8A8); loss scaling replaced by per-tensor amax scaling; "≈50% savings" corrected with per-parameter byte arithmetic; accumulator issue framed as precision/promotion.

## Moved or dropped

- Old ch14 KV-cache box diagram: dropped (KV belongs to Ch22).
- Old ch14 zero-bucket / nonzero-bucket / reference-grid / 100:1 examples: collapsed into the single channel-local / token-dynamic table; the per-tensor collapse arithmetic is a back-reference to Ch3/Ch6/Ch16.
- Old ch14 "Model-Scale Effects" bullets and "Critical Failure Signals": merged into the outlier section / moved to Ch23.
- Old ch13 L210–222 bridge: absorbed into the Ch17 opening.
- Old ch15 duplicate sections (two intros, two invariance sections, two limits sections, "Operational Principles"): merged; "INSERT DIAGRAM" replaced by fenced Figure 18.1.
- Old ch19 "Precision-Format Evolution", "Quantization Design Space" table and "Runtime Failure Signals": dropped here; belong to Ch23.
- Old ch19 sliding-window FP spacing explanation: reduced to a back-reference to Ch2 plus the E4M3 binade table.
- Old ch19 E5M2 gradient example with loss scaling ×10⁴: dropped (loss scaling is the FP16 AMP technique).

## Open questions / items to verify

1. Plan row 18 called o_proj/down_proj "non-foldable". In a Llama (SwiGLU, GQA) layer both are foldable with constraints (v_proj rows → o_proj columns with one factor per value channel; up_proj rows → down_proj columns). The text says this and notes that GELU-MLP FC2 has no linear producer. Confirm the plan owner accepts the refinement.
2. Ch18 says the SmoothQuant authors use α = 0.5 for OPT/BLOOM and "models with harder activations need larger values" (the paper's GLM-130B setting, ~0.75, was left unquoted). Verify before quoting a number.
3. Ch19 hardware table: MI350/CDNA 4 support for OCP FP8 and MX formats, and Gaudi 2/3 FP8 formats, are stated from memory; re-verify with the App A "verified as of" pass.
4. QuaRot online Hadamard for width 14,336 described as Kronecker of order-28 and order-512 Hadamard matrices; confirm against the QuaRot code for Llama-3 dimensions.
5. Style guide bans "massive" as an adjective; "massive activations" is kept as the published term name (Sun et al., 2024). Confirm this exception, and add it to the glossary (App D).
6. Ch17's reduction-axis argument (per-channel activation scales cannot leave the GEMM) may also appear in Ch5; if so, Ch17 should shorten to a back-reference. Ch19 reuses it for block scaling.
7. GQA is glossed in Ch17 (running example needs it) while its ledger home is Ch22; ledger first-use should record Ch17 as a gloss.
8. Ch17 cites "Chapter 13 (max over 99.9th percentile)" for the book-wide outlier heuristic; confirm the final Ch13 wording.
