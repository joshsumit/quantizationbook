# Chapter 13: Quantization Failure Diagnosis

This chapter covers recurring failures from quantized weights, activations, and boundary conversions.

## Failure Classification

With the core quantization framework in place, you can diagnose post-quantization regressions through a fixed top-down flow.

Quantized model underperforming?
|
+-- Slower than float? (throughput problem)
|   +-- Backend logs show dequant pairs -> Silent Fallback (Pattern 3)
|   `-- Kernel profiler shows unfused ops -> Fusion Loss (Ch.8)
|
`-- Less accurate? (quality problem)
		|
		+-- Uniform degradation across inputs?
		|   +-- Activation histograms show outlier channels -> Outlier Explosion (Pattern 1)
		|   `-- Per-layer sensitivity localizes loss -> Resolution Collapse / Scale Mismatch (Pattern 5)
		|
		+-- Degradation on production data only?
		|   `-- Calibration Drift (Pattern 4)
		|
		+-- Depth-dependent degradation?
		|   `-- Residual Ghost (Pattern 2) -> verify skip-path scale alignment
		|
		`-- PTQ and QAT both miss target?
				`-- Unquantizable Model (Pattern 6) -> raise precision floor

**Annotate:** Run structural and throughput checks first, then run accuracy profiling and sensitivity sweeps.

---

## Diagnostic Order

When accuracy drops after quantization and root cause remains unclear, run this sequence:

1. **Graph boundaries**: Export the post-fusion graph and count requantize and rescale nodes against architectural expectations.
2. **Silent fallbacks**: Verify native int8 execution for each operator on target hardware through backend logs or kernel profilers.
3. **Scale alignment**: Record domain parameters at elementwise operators and count inserted rescale operations.
4. **Calibration**: Compare exceedance and saturation rates between calibration and production telemetry.
5. **Per-layer sensitivity**: Sweep layer precision or disable quantization by block to isolate dominant error sources.

This order prioritizes structural faults before statistical drift and reserves layer-level debugging for the final stage.

---

## Pattern 1: Outlier Explosion

*Canonical category: Distribution Mismatch / Budget Waste; Tail Clipping under outlier clamping.*

**Symptom:** Accuracy drops across the full input set. Each layer loses a small amount of precision, and aggregate loss lowers representational resolution.

**Root cause:** A small set of extreme activation or weight values widens the scale and compresses resolution for the majority range.

**Mechanism:** Suppose 99.9% of activations fall in \([-1.0, 3.0]\) and one channel reaches \(50.0\). A min-max observer spans \([-1.0, 50.0]\), so the range equals 51 and the step size becomes:

\[S = \frac{51}{255} \approx 0.20\]

The common range \([-1.0, 3.0]\) then maps to about 20 grid points, which corresponds to roughly 4-5 bits of effective resolution.

**Diagnostic question:** What ratio links p99.9 and max absolute activation? A ratio below \(0.1\) means max exceeds p99.9 by more than \(10\times\), which signals outlier explosion.

**Fix / Mitigation:**
* Use percentile or histogram observers to improve common-range resolution while accepting bounded clipping.
* Apply per-channel quantization for weights and per-group activation quantization where backend kernels support it.
* Apply outlier-control transforms from Chapter 15 to redistribute extreme magnitude across channels.
* Keep outlier-dense layers at higher precision through mixed-precision scheduling.

---

## Pattern 2: Residual-Path Error

*Canonical category: Cumulative Rounding Noise; may trigger Distribution Mismatch at scale alignment and Fusion Loss at inserted rescale boundaries.*

**Symptom:** Skip-connection architectures lose fine-grained feature quality, and loss grows with depth.

**Root cause:** Independent quantization on main and residual paths creates scale mismatch. Merge points then combine rounding errors and often add rescale boundaries.

**Mechanism:** In a 25-block residual network, each block adds a potential error merge. Scale mismatch at each merge inserts a rescale boundary, and cumulative perturbation distorts deeper representations.

**Worked Example (Error Amplification Through Depth):** Consider a 4-layer network where each layer uses a scalar multiplier \(m\):
* **Layer 1:** Input \(x = 1.000\), multiplier \(m_1 = 1.5\), error \(\epsilon_1 = 0.004\).
	\[\text{Output} = 1.5 \times 1.000 + 0.004 = 1.504 \quad (\text{True Value} = 1.500)\]
* **Layer 2:** Input \(1.504\), multiplier \(m_2 = 2.0\), error \(\epsilon_2 = 0.003\).
	\[\text{Output} = 2.0 \times 1.504 + 0.003 = 3.011 \quad (\text{True Value} = 3.000)\]
	Cumulative error equals \(0.011\).
* **Layer 3:** Input \(3.011\), multiplier \(m_3 = 1.8\), error \(\epsilon_3 = 0.005\).
	\[\text{Output} = 1.8 \times 3.011 + 0.005 = 5.425 \quad (\text{True Value} = 5.400)\]
	Cumulative error equals \(0.025\).
* **Layer 4:** Input \(5.425\), multiplier \(m_4 = 2.5\), error \(\epsilon_4 = 0.004\).
	\[\text{Output} = 2.5 \times 5.425 + 0.004 = 13.567 \quad (\text{True Value} = 13.500)\]
	Final cumulative error reaches **\(0.067\)**.

Each local error stays small, yet downstream multipliers amplify earlier errors by \(m_2 \times m_3 \times m_4 = 9.0\), so Layer 1 error alone contributes \(0.036\) at the output.

**Diagnostic question:** Do main and residual paths share identical \((S, Z)\) at each addition, and how many explicit rescale ops appear in the fused graph?

**Fix / Mitigation:**
* Enforce scale alignment at residual merges during quantizer or compiler passes.
* Increase fusion coverage before merge points to reduce independent requantization.
* Keep merge sites at higher precision when alignment inflates dynamic range.
* Use QAT to train robustness against merge-point quantization noise.

---

## Pattern 3: Silent Fallback

*Canonical category: Silent Fallback (runtime pattern); causes boundary explosion and throughput collapse.*

**Symptom:** Quantized inference runs slower than expected and can drop below float baseline throughput while accuracy remains acceptable.

**Root cause:** Hardware int8 capability omits one or more graph operators, so runtime dispatch routes those operators through float32 with conversion overhead.

**Mechanism:** If GELU lacks native int8 support, each GELU site runs int8 -> float32 dequantization, float compute, and float32 -> int8 requantization. Each fallback adds two conversions and two boundaries. In a 24-layer transformer with GELU after each linear layer, runtime adds 48 extra boundaries.

**Concrete Latency Cost:** For an int8 tensor \([1, 4096]\) (4 KB), each fallback boundary adds:
1. Dequantize int8 \(\rightarrow\) float32 (4 KB \(\rightarrow\) 16 KB; launch overhead \(\approx 5\ \mu\text{s}\)).
2. GELU compute in float32 (\(\approx 20\ \mu\text{s}\)).
3. Requantize float32 \(\rightarrow\) int8 (16 KB \(\rightarrow\) 4 KB; \(\approx 5\ \mu\text{s}\)).

Fallback cost therefore reaches \(\approx 30\ \mu\text{s}\) per layer. If fused int8 Linear-ReLU takes \(\approx 25\ \mu\text{s}\), fallback adds 5 \(\mu\text{s}\) per block. Across 24 layers:

\[24 \times 5\ \mu\text{s} = 120\ \mu\text{s} \text{ of extra latency}\]

In a 2 ms inference budget, this one unsupported activation adds a 6% latency penalty.

**Diagnostic question:** Does every operator execute natively in int8 on target hardware, and do post-fusion logs contain hidden dequantize/requantize pairs?

**Fix / Mitigation:**
* Replace unsupported ops with backend-compatible approximations or fused variants.
* Re-export graphs with fusion-friendly patterns so Conv/Linear plus activation blocks fuse before quantization.
* Gate deployment on profiler-verified backend kernel selection.

---

## Pattern 4: Calibration Drift

*Canonical category: Calibration Mismatch (initial mismatch) and Calibration Drift (time-varying subtype); often leads to Tail Clipping downstream.*

**Symptom:** Offline validation stays stable while production accuracy drops under live traffic.

**Root cause:** Calibration samples miss production distribution properties, so stored \((S, Z)\) values fit lab data and misfit live data.

**Mechanism:** A speech model calibrated on studio audio later processes noisy mobile audio. Live activations exceed calibrated ranges and trigger repeated saturation clipping layer by layer.

**Diagnostic question:** Does calibration data match production distribution, and how often do production activations exceed calibrated bounds?

**Fix / Mitigation:**
* Expand calibration coverage across production segments, including noise level, capture device class, and user cohorts.
* Track production saturation and exceedance telemetry as operational signals.
* Use dynamic activation quantization or scheduled recalibration in high-drift environments.

---

## Pattern 5: Scale Mismatch at Boundaries

*Canonical category: Cumulative Rounding Noise (from extra boundaries); may trigger Fusion Loss and Silent Fallback at inserted rescale ops.*

**Symptom:** The graph contains extra requantization boundaries, latency rises, and quality loss concentrates near branch-merge regions.

**Root cause:** Elementwise ops that merge branches with different scales force rescale insertion, and each insertion adds a boundary.

**Mechanism:** In an FPN, independent branch quantization creates unique scales. Concatenation requires a shared \((S, Z)\) domain, so the compiler inserts rescale ops on mismatched branches. Four pyramid levels can add eight boundaries and corresponding rounding noise.

**Diagnostic question:** Do all branches entering each elementwise op share identical \((S, Z)\), and how many explicit rescale ops appear post-fusion?

**Fix / Mitigation:**
* Run explicit domain-alignment passes across branches that feed elementwise operators.
* Restructure graph topology so concatenation and addition occur where domains already align.
* Fold required rescales into producer-kernel epilogues to reduce intermediate memory traffic.

---

## Pattern 6: Broad Layer Sensitivity

*Canonical category: Resolution Collapse (dominant); may also involve Silent Fallback and capability envelope limits.*

Some architectures reach a precision floor under low-bit quantization and require a higher-precision target or architectural change.

**Canonical Example:** A compact 350M-parameter language model with:
* Pre-attention LayerNorm placement that amplifies structural outliers.
* Heavy GELU usage outside native int8 capability envelopes on common backends.
* Full multi-head attention without Grouped-Query Attention, which increases KV-cache pressure.
* Hidden dimension 1024, which limits dot-product averaging and raises quantization-noise sensitivity.

Standard methods on this model show a clear precision boundary:

| Method | Target Precision | Accuracy Regress | Operational Outcome |
| :--- | :--- | :--- | :--- |
| PTQ (Standard) | int8 | 12% | Total Model Collapse |
| PTQ + Percentile Observer | int8 | 8% | Unacceptable Quality |
| SmoothQuant + PTQ | int8 | 5% | Highly Degraded |
| Quantization-Aware Training (QAT) | int8 | 1.5% | Functional (Requires 3 GPU-days) |
| PTQ (Standard) | int4 | 38% | Complete Functional Collapse |
| GPTQ | int4 | 18% | Incoherent Outputs |
| AWQ | int4 | 15% | Broken Representation |

**The Diagnosis:** At 350M scale, the model carries limited representational redundancy. Each weight carries higher relative information, so equivalent rounding error produces larger task-level loss than in larger models.

**The Engineering Resolution:** Use int8 as the operational floor for PTQ on this architecture. Route highly sensitive layers through mixed precision, and use full QAT for lower-bit targets when compute budget allows.

**Fix / Mitigation:**
* Set a higher precision floor and apply mixed precision to sensitivity hotspots.
* Adjust architecture to reduce structural outliers or widen hidden dimensions for quantization headroom.
* Apply full QAT where project economics support training cost.

---

## Transformer-Specific Failure Characteristics

Engineers derived these six patterns from CNN and feedforward systems with smooth activations, bounded ranges, and stable weight statistics.

Transformers show persistent structural outliers, with channels that reach \(30\times\) to \(100\times\) neighboring magnitude and carry meaningful computation.

Percentile clipping and standard PTQ often lose quality under this regime, while full QAT at large scale carries high resource cost. Transformer quantization therefore relies on methods that redistribute or isolate outlier magnitude.

The next four chapters cover this regime:
* **Chapter 14:** Why transformers break under standard quantization constraints.
* **Chapter 15:** Methods that redistribute outlier burden across channels.
* **Chapter 16:** Weight-only approaches that bypass activation-tracking bottlenecks.
* **Chapter 17:** Offline algorithms that optimize quantized weights beyond naive rounding.

---

## Summary

Quantization failures follow recurring patterns: outlier explosion, residual ghost, silent fallback, calibration drift, scale mismatch, and unquantizable precision floors. Pattern-level diagnosis maps each regression to a specific corrective path.

**Pattern Interactions:** These modes interact. Wider observer ranges that address Outlier Explosion can reduce normal-range resolution and induce Resolution Collapse. Scale alignment can widen shared domains and increase Budget Waste. Rescale insertion that fixes Scale Mismatch can create boundaries that reduce fusion opportunities. Validation should track secondary effects after each intervention.

---

## Pattern Index

| Failure Pattern | Primary Symptom Type | Diagnostic Focal Point | Primary Mitigation Lever |
| :--- | :--- | :--- | :--- |
| **Outlier Explosion** | Accuracy (uniform degradation) | Activation histograms, p99.9-to-max ratios | Observer tuning, per-channel/groupwise scaling, outlier transforms (Ch.15) |
| **Residual Ghost** | Accuracy (depth-scaled loss of fine features) | Scale parameters at merge locations, total rescale count | Scale alignment, kernel fusion, merge-site mixed precision (Ch.7, Ch.8) |
| **Silent Fallback** | Throughput (latency worse than float baseline) | Backend runtime logs, kernel profiler outputs, dequant pairs | Op replacement, fusion-optimized export, backend capability verification (Ch.4) |
| **Calibration Drift** | Accuracy (degradation isolated to production) | Live range exceedance, saturation telemetry metrics | Expanded calibration coverage, dynamic quantization (Ch.12), automated recalibration (Ch.9) |
| **Scale Mismatch** | Accuracy + Latency (localized to boundaries) | Domain settings at elementwise operators, rescale count | Domain alignment passes, graph restructuring, producer epilogue fusion (Ch.8) |
| **Unquantizable Model** | Accuracy floor (cross-method failure at low bits) | Cross-method regressions versus target bit-width | Raise precision floor, mixed precision, architecture updates, full QAT |
