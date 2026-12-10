# Fresher-reader assessment: Chapters 12–16 (tag: novice3)

Persona: software engineer, 3–5 years' experience, new to quantization. I read the Ch1–11 Summaries and Appendix C first, then Chapters 12–16 in full and in order. I ran every companion script. All of them pass: ch12 observers in about 17 s, ch13 ×3, ch14 ×3, ch15 ×4, ch16 ×2. I re-derived every worked example by hand. Scratch file: /tmp/claude-1000/s/130280229267/scratchpad/assess_novice3/qat_toy.py.

Overall, Part III reads well. The arithmetic is correct everywhere I checked: about 40 hand-checked numbers, with no errors found. Most mechanisms have a worked example and runnable code. The weak points are (1) a contradiction with Chapter 6 that appears in Ch13 and Ch15, (2) three dense paragraphs that a newcomer cannot act on (the KL procedure, the AdaRound formula, and batch-norm folding during QAT), and (3) Ch14's two-weight toy and Ch16's diagnosis method, which lack a script and a worked example respectively.

---

## Chapter 12: Calibration and Observers

### Self-test (opening promise: "choose an observer per tensor, explain the scale it will produce, check that the result will hold on production data")

1. **Choose an observer per tensor.** From the text alone, my answer was:
   - weights: per-channel symmetric MinMax;
   - bounded activations (ReLU6, sigmoid, normalised inputs): MinMax;
   - QAT: moving-average MinMax;
   - unbounded CNN activations: 99.99th percentile, MSE or KL;
   - tensors whose large values carry signal: MSE.

   **Partly achieved.** The guidance is spread over five subsections with no single decision table. The deciding criterion, "whether the large values carry signal", has no test the reader can run; it is deferred to Ch17.
2. **Explain the scale it will produce.** By hand I got MinMax S = 0.16980, Z = 14, and the percentile result S = 0.0290196, Z = 79; both match. For MSE I could only use the Gaussian rule of thumb (3.92σ at INT8), and nothing comparable is given for the Laplace case. I could not predict a KL threshold, and I could not explain *why* step 3 spreads mass only over non-empty bins. **Partly achieved.**
3. **Check that the result will hold on production data.** I can run the variance test and the domain-shift test. The exceedance test's pass/fail rule (0.1%) is never stated as a rule; it first appears inside an example. Following the text literally, I would also count every ReLU zero as "saturated" (see the major finding below). **Mostly achieved.**

### Findings
- [major] ch12 "The Range-Exceedance Test" (l.229) — The test counts "codes that land on q_min or q_max". On the unsigned Z = 0 grid that l.36 recommends after ReLU, q_min is real 0.0, so every ReLU zero (often half the tensor) counts as saturated. Ch16's Tail Clipping signature inherits the bug. — Fix: say "count codes at q_max (and at q_min only when q_min ≠ Z)". Better still, count the float values that fall outside the range.
- [major] ch12 l.231 — "Against a 0.1% threshold that passes": the threshold appears here for the first time, in the middle of an example. Appendix B later cites it as "Chapter 12's 0.1% exceedance threshold". — Fix: state the rule before the example, with its rationale. For instance: "flag a boundary whose exceedance rate exceeds max(0.1%, 10× the observer's nominal tail)". Then apply it.
- [major] ch12 l.193 — "costs 9.6 dB of SQNR against the MSE choice". SQNR is MSE's own objective, so MSE wins this comparison by construction, and a reader who knows that will distrust the conclusion that "clipping observers damage LLMs". — Fix: add one sentence acknowledging that SQNR is the MSE objective, and point to Ch17 for task-level evidence. Also print the second table, which observers.py already computes. It shows plain MinMax (22.3 dB) beating KL (13.8 dB) and P99.99 (15.1 dB), which is a sharper lesson than the prose gives.
- [major] ch12 "Entropy (KL) Calibration" steps 2–3 (l.143–146) — Several choices go unexplained:
  - why candidates start at bin 128;
  - why Q is spread only over non-empty bins (otherwise KL is infinite where P > 0 and Q = 0);
  - why P gets the clipped mass while Q is built from the unclipped histogram (the listing uses `hist`, not `p`);
  - why the method is called "entropy".

  This is where I would have stopped reading. — Fix: add a two-line justification for each step, and a tiny worked case, for example 8 bins merged into 2 levels, giving P, Q and the KL value for two candidate thresholds.
- [minor] ch12 l.117 — "fake-quantizes" is used before Ch14 defines it; Ch8 only called it a "simulated graph". — Fix: add a gloss, "(quantize then immediately dequantize, in float; Chapter 14)".
- [minor] ch12 l.107–113 — The asymmetric percentile example does not say which lower percentile gives −2.3. observers.py does not run a percentile observer here at all; it fakes the result with MinMax on the bulk. — Fix: state "99.99th of the upper tail and 0.01th of the lower tail", and add a real `percentile_qparams` function to the code.
- [minor] ch12 l.141 — "implicit INT8 workflow" and "explicit QDQ graphs" are undefined. — Fix: add a one-clause definition of each, or drop the terms.
- [minor] ch12 l.207 — "Histogram observers re-bin as the range grows": the mechanism is unexplained. — Fix: add one sentence, or cut the claim.
- [minor] ch12 l.223 — "Smaller spreads … within the noise of the percentile estimate itself" is an unsupported claim. — Fix: give a number, or cut it.
- [minor] ch12 l.44 — "some toolchains accept it silently" is vague. — Fix: name one, or cut.
- [minor] ch12 l.113 — "Section 'Comparing the Observers' shows" is an awkward cross-reference. — Fix: "the comparison below shows".
- [minor, f] ch12 l.3 and l.5 — The Part II recap and the chapter roadmap ("It defines…, introduces…, compares…") announce the chapter. — Fix: keep the final promise sentence and cut the list.

Code: observers.py helps and reproduces every number. The only gap is the faked percentile result noted above.

**Rating: 8/10.**

---

## Chapter 13: Post-Training Quantization

### Self-test (promise: "run a PTQ flow, predict from a tensor's statistics whether it will quantize well, apply the right repair")

1. **Run a PTQ flow.** I ran ptq_pt2e.py and got 44.1 dB and 100% top-1 agreement. **Achieved**, although "ATen graph", "Inductor" and `freezing = True` were opaque to me.
2. **Predict from statistics.** ρ for the weight example = 5.2/0.05 = 104, which is flagged. For the Ch12 Laplace tensor, ρ = 15.28/6.93 = 2.2, which is not flagged, although MinMax lost 3 dB on it. The text explains that ρ = 10 leaves fewer than 26 steps *at 8 bits*, but never says what threshold applies at INT4, where ρ = 10 leaves 1.5 steps. **Partly achieved.**
3. **Apply the right repair.**
   - CLE: re-derived s = (6.325, 0.707), giving 71 codes and a 9× gain. **Achieved.**
   - Bias correction: re-derived 0.042. **Achieved.**
   - AdaRound: **cannot do it.** The text does not give the regulariser formula, the β annealing schedule, the initial value of V, the learning rate, or any code.
   - Bias absorption: understood only roughly.

### Findings
- [major] ch13 l.85 — "gets little of the error averaging that Chapter 6 showed for long dot products". Ch6 l.166 shows the opposite: "Wide layers therefore tolerate unbiased rounding noise as well as narrow ones do". Ch15 l.120 ("layers with few weights per output") repeats the same claim. — Fix: rewrite the first-layer argument in terms Ch6 supports. For example: raw pixel inputs have a non-zero mean, so any bias in the error adds up coherently; a few large-magnitude inputs dominate the output; or the first layer has a small weight count and per-channel ranges set by a few weights. Alternatively, qualify the Ch6 result. Either way, make the two chapters agree.
- [major] ch13 "AdaRound" (l.222–230) — The paragraph is jargon-dense and not actionable:
  - "stretch constants" ζ, γ are given without the reason, which is that h needs to reach exactly 0 and 1;
  - the regulariser Σ(1 − |2h(V) − 1|^β) is named but not written;
  - "annealed exponent" is undefined;
  - γ clashes with the batch-norm γ two sections earlier;
  - "second-order view of the loss" is claimed, but the formula shown is just the expected squared output error.

  No code exists. — Fix: write the regulariser and the β schedule; say "this is E[(Δwᵀx)²]" instead of "second-order view"; rename the stretch constant (for example ζ, η); and add code/ch13/adaround.py that runs AdaRound on the two-weight example and on one 4-bit layer.
- [minor] ch13 l.213–218 — The rounding labels mix "nearest" with "up/down". For w₂ = 0.33, code 3 is both nearest and down, so "(2,3) down, nearest" reads as two different kinds of choice. — Fix: label every row with up/down only, and mark which row is RTN.
- [minor] ch13 l.149 — "channel 1" is ambiguous between 0-based and 1-based indexing. — Fix: say "the second channel (range 0.5)".
- [minor] ch13 l.135–141 — "The pair computes the same output" is asserted without the one line that shows it. — Fix: add W₂D·ReLU(D⁻¹(W₁x + b₁)) = W₂ReLU(W₁x + b₁).
- [minor] ch13 l.147 — "total relative precision" is undefined. — Fix: define it as the sum over channels of range_i / tensor range, or cut it.
- [minor] ch13 l.171 — Bias absorption: c = max(0, β − 3γ) is unmotivated. (The BN output is roughly N(β, γ²), so this point is 3σ below the mean.) "Wherever the ReLU is in its linear region" needs ReLU(z − c) = ReLU(z) − c for z ≥ c to be written out. — Fix: add both, as two sentences.
- [minor] ch13 l.43 — "ATen graph", "Inductor backend" and `torch._inductor.config.freezing` are undefined. — Fix: add a one-clause gloss for each.
- [minor] ch13 l.129 — The ρ > 10 threshold is justified only for 8 bits. — Fix: give the INT4 equivalent, or a formula such as 2^b/ρ steps.
- [minor] ch13 l.81 — "Section 'AdaRound' shows" is an awkward cross-reference. — Fix: "as the AdaRound section shows".
- [minor, f] ch13 l.5 "The chapter therefore covers the pipeline first, then…" is a roadmap. — Fix: cut it.
- [minor] There is no code for the per-tensor versus per-channel weight example (l.111–117) or for ρ. — Fix: add a 15-line script that computes the codes 1/1 versus 76/89 and ρ = 104.

Code: cross_layer_equalization.py and bias_correction.py match the prose exactly and help. ptq_pt2e.py runs and works as a smoke test.

**Rating: 7/10.**

---

## Chapter 14: Quantization-Aware Training

### Self-test (promise: "set up a QAT run, explain each gradient it computes, check that the deployed model matches what training optimised")

1. **Set up a QAT run.** **Achieved.** I used Listing 14.3 with the Ch13 quantizer; qat_loop.py confirms the BN and observer freeze epochs.
2. **Explain each gradient.**
   - STE: reproduced 0.3475, then 0.355 → code 4.
   - Clipped STE: understood.
   - LSQ ∂r̂/∂S: I derived the middle case myself by the product rule, round(r/S) + S·(−r/S²) = round(r/S) − r/S. The text skips this step.
   - PACT: understood.
   - Folded batch norm during QAT: **cannot explain.** The text says only that it "rescales the output so that batch statistics still drive training".

   **Mostly achieved.**
3. **Check deployment matches.** **Achieved.** The checklist is clear and actionable.

I also tried the two-weight toy. A plain STE run with cosine LR over 2000 steps reproduces the endpoint (3,3) with loss 3.42e-4. With iterative freezing, my result depends on the threshold, which the text does not give. With an EMA flip-rate threshold of 0.02 I ended at (2,4) with loss 3.49e-4, not at the text's 1.01e-4.

### Findings
- [major] ch14 "What QAT Optimises" (l.189–203) — The example promises to show "the strength of the approach", but QAT never reaches the better (2,3) solution. The plain run ends worse than PTQ, and freezing only recovers bias correction. The closing line "the lesson carries over intact" then asks the reader to trust what the toy did not show. No script exists (the manifest confirms this). — Fix:
  - add code/ch14/qat_toy.py that reproduces the table, the single STE step, the oscillation count and the freezing result, with the freezing threshold stated;
  - either find a setting (for example minibatch noise, or a lower learning rate on the bias) where STE reaches (2,3), or reframe the example honestly: STE finds the direction, but finding the best codes needs noise or many weights.
- [major] ch14 "Batch Normalization During QAT" (l.209) — "folds the weights with the running variance…, then rescales the output so that batch statistics still drive training" gives no formula. This is where I would have stopped reading. — Fix: give the forward pass,
  y = conv(x, FQ(γ·w/σ_run))·(σ_run/σ_batch) + (β − γμ_batch/σ_batch),
  and add one sentence on why the output rescale keeps the gradients equal to plain BN.
- [minor] ch14 l.126 — The LSQ derivative is presented as following directly. — Fix: insert the product-rule line.
- [minor] ch14 l.133 — S₀ = 2E|r|/√Q_P is given without rationale. — Fix: add one clause (Esser et al.'s heuristic), or note that it is empirical.
- [minor] ch14 l.139–143 — The `.detach()` tricks are explained only in code comments. — Fix: add one sentence: "the detached term carries the forward value; the attached term carries the gradient".
- [minor] ch14 l.17 — S = 0.00784 is unexplained (it is roughly 2/255 or 1/127.5). — Fix: say where it comes from, or use 1/127.
- [minor] ch14 l.266 — "labels (or a teacher)" comes before distillation is defined at l.270. — Fix: define "teacher" at first use.
- [minor, f] ch14 l.41 "Keeping this distinction in mind removes most of the confusion about what QAT does." — Fix: cut it.
- [minor, f] ch14 l.5 roadmap paragraph. — Fix: cut everything except the promise sentence.

Code: fake_quant_ste.py and lsq.py reproduce the prose and help; lsq.py's demo (S 0.595 → 0.356) is a good addition that the prose could mention. qat_loop.py runs. The two-weight toy, the centrepiece, has no script.

**Rating: 7/10.**

---

## Chapter 15: Dynamic Quantization and Mixed Precision

### Self-test (promise: "choose between static and dynamic activation scales, explain how a runtime implements the dynamic path and what it costs, run a sensitivity analysis, turn its result into a precision assignment")

1. **Choose static or dynamic.** **Achieved** from the table and the "When to Use" section.
2. **Runtime path and cost.**
   - Reproduced codes (53, −127, 32, 85), accumulators 722 and 16,629, and y = 0.02149 and 4.9488.
   - Reproduced 34.7 µs of GEMM time and 7.5 µs of quantization traffic.
   - Using Ch6's noise model, I predicted token 1's SQNR as 10·log10(49.06/(S²/12)) = 48.2 dB against the measured 49.0 dB.

   **Achieved**, apart from the read-count inconsistency below.
3. **Run a sensitivity analysis.** **Achieved** (sensitivity.py).
4. **Precision assignment.** Reproduced 15 units, 1.25× and 1.6×/3.2×, and four transitions. **Achieved.** HAWQ-V3's ILP is not implementable from the text, which is acceptable at this depth.

### Findings
- [major] ch15 l.120 — "layers with few weights per output" is listed as a sensitivity cause. This contradicts Ch6; see the Ch13 l.85 finding. — Fix: align it with whatever explanation Ch13 adopts.
- [minor] ch15 l.35 vs l.110 — l.35 says an unfused implementation reads the activation twice, but the cost estimate counts one read (16 MiB + 8 MiB). — Fix: count 2 × 16 MiB + 8 MiB ≈ 42 MB, which gives about 12.5 µs and about 36%, or drop the "reads twice" claim.
- [minor] ch15 l.53 — Token 0's output 0.02149 against 0.02100 is a 2.3% error despite 51.8 dB input SQNR, and the reader will wonder why. — Fix: add one clause on cancellation in the dot product, with a reference to Ch6.
- [minor] ch15 l.183 — Several terms go unexplained for this persona:
  - "top Hessian eigenvalue", where one clause would do ("the curvature along the steepest direction");
  - "integer linear program";
  - why E[vᵀHv] = Tr(H) for Rademacher v, which follows in one line from E[vvᵀ] = I;
  - n_i, which is undefined.

  — Fix: add the gloss for each.
- [minor] ch15 l.106 — "RMSNorm" and "prefill" are used before Part IV defines them. — Fix: add a gloss, or a pointer to Ch17.
- [minor, f] ch15 l.11 "it is the single comparison of static and dynamic quantization in this book" is editorial meta. — Fix: cut it.

Code: all four scripts help. per_token_dynamic.py matches every number. sensitivity.py also checks the 12-layer table. hawq_trace.py compares Hutchinson with the exact trace, which builds trust.

**Rating: 8/10.**

---

## Chapter 16: Diagnosing Quantization Failures

### Self-test (promise: "take a failing quantized model and name what is wrong with it, where, and which chapter's remedy applies")

1. **Where.** I ran per_layer_sqnr.py: the isolated profile flags fc6 at 1.9 dB, and the accumulated profile stays at about 2–3 dB afterwards. With bisection I found block 21 in 8 evaluations. **Achieved**, but only through the code; the prose shows no profile.
2. **What.**
   - I can separate Tail Clipping, Resolution Collapse, Distribution Mismatch and Merge Scale Mismatch from the statistics.
   - For **Rounding Noise**, the signature is "SQNR close to the S²/12 prediction", but the chapter never writes the predicted-SQNR formula. I had to construct 10·log10(12·E[x²]/S²) myself.
   - My Tail Clipping check would have mis-fired on ReLU boundaries (the q_min issue from Ch12).

   **Partly achieved.**
3. **Which remedy.** **Achieved**; the mapping is clear.

I re-derived the zero-point example (2.2925), the bias example (34.5×), the FP16 subnormal example (1 part in 146, 0.34%), the fallback example (360 µs, 18%), the merge example (9×, 14 codes, 19.1 dB) and the bisection count (10 evaluations). All are correct.

### Findings
- [major] ch16 (whole chapter) — There is no worked diagnosis that walks one failing model through steps 1–8. The chapter is a taxonomy plus a procedure, and the promise is to *do* a diagnosis. Two good examples already exist but are not used: per_layer_sqnr.py builds a ten-layer model with Resolution Collapse at fc6 and prints a revealing profile, and Appendix B §B3 diagnoses Tail Clipping. Ch16 shows neither and does not cite Appendix B. — Fix: print the per_layer_sqnr.py profile table in Step 4, add a short end-to-end case (symptom → three-way comparison → profile → ρ and saturation at fc6 → Resolution Collapse → remedy → re-measure), and cross-reference Appendix B §B3.
- [major] ch16 l.13, l.72, l.188, l.196 — The "S²/12 prediction" is used as a signature four times, but the formula for the predicted SQNR is never stated, and there is no example. — Fix: in Step 6, state SQNR_pred = 10·log10(E[x²]/(S²/12)) and give one number, for example Ch15's token 1: 48.2 dB predicted against 49.0 dB measured. Add a tolerance, for example "within 1–2 dB".
- [major] ch16 l.15, l.69, l.190 — The Tail Clipping signature relies on the saturation rate. It inherits the Ch12 q_min miscount on ReLU (Z = 0) boundaries. — Fix: define the saturation rate as values above r_max (and below r_min only when r_min < 0).
- [minor] ch16 l.112 — "Integer overflow wraps silently" appears in the same paragraph as vpmaddubsw, which *saturates*. — Fix: "wraps or saturates silently".
- [minor] ch16 l.150 — "so the profile falls fastest after the early boundaries" does not follow for a reader. — Fix: explain it, or show it in the profile table.
- [minor] ch16 Listing 16.2 / l.184 — Bisection finds only one failing region, and it prefers the first half. — Fix: add one sentence noting this, and that you should rerun after fixing.
- [minor] ch16 l.102 — Step 3 says to compare deployed and simulated outputs "layer by layer", but Listing 16.1 compares float against simulated, and compiled engines hide intermediate outputs. — Fix: say which tool does deployed-versus-simulated (Polygraphy, qdq_loss_debug), here rather than only in Step 4.
- [minor] ch16 l.198 — "Feature-pyramid networks" is undefined. — Fix: add a gloss, or cut it.
- [minor, f] ch16 l.5 roadmap paragraph. — Fix: trim it to the promise.

Code: both scripts help, and per_layer_sqnr.py is the best diagnostic illustration in Part III, but the prose does not use it.

**Rating: 7/10.**

---

## Cross-chapter

- **Contradiction with Ch6.** The claim that few products per output means more sensitivity (Ch13 l.85, Ch15 l.120) contradicts Ch6's result that SQNR is independent of K. A careful reader notices. Fix it once and make all three chapters agree.
- **Fake quantization sequencing.** It is used in Ch12 (l.117, l.207) and Ch13 before Ch14 defines it. Ch8's "simulated graph" covers the idea, but the term itself needs a gloss at first use.
- **Saturation counting.** Ch12's exceedance test, Ch16's Tail Clipping and Ch13's "Choosing the Next Step" all rely on saturation counts, and none excludes q_min = Z on unsigned grids.
- **Thresholds.** The 0.1% exceedance threshold (Ch12, Appendix B), the 10 dB isolated SQNR (Ch16) and ρ > 10 (Ch13) are heuristics. Only ρ has a derivation, and that holds only at 8 bits. Collect them in one place, for example a table in Ch16 Step 6 with each threshold's rationale and bit-width dependence.
- **Two nearly identical toys.** Ch13 (AdaRound) and Ch14 (QAT) both use w = (0.26, 0.33) and S = 0.1, with different inputs and different winners ((2,4) against (2,3)). Add one sentence in Ch14 linking them: the bias refit changes which codes win.
- **Roadmap openings.** Each chapter opens with a roadmap ("covers X, then Y, then Z"), which the author's no-filler rule forbids. Keep only the "By the end you can…" sentence.
- **Where I would have stopped reading:**
  - Ch12 KL steps 2–3;
  - Ch13 AdaRound formula paragraph;
  - Ch14 batch-norm folding during QAT;
  - Ch15 Hessian paragraph (dense, but survivable).
