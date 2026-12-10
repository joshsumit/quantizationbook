# Chapter 24: Choosing a Quantization Strategy

Chapter 22 completed the inventory of tensors in a large language model: the weights (Chapters 20 and 21), the activations that enter the linear layers (Chapters 17 to 19), and the key–value cache, whose size grows with every token served. Parts III and IV together supply more than a dozen techniques, each with its own cost, accuracy profile and hardware requirement. A deployment uses a few of them at once, and the combination that works on a data-centre GPU usually fails on a phone, and the reverse.

This chapter turns the techniques into a decision procedure. It frames the choice as three questions: where the workload sits on the roofline, what the target executes natively, and how much accuracy the application can give up. It then answers them by workload and by hardware, collects every technique into one comparison table, and maps each technique onto the failure patterns of Chapter 16 in a single matrix. Large language models get their own diagnostic extension, with the same pattern names applied to LLM-specific symptoms. The chapter ends with the Part IV running example deployed twice, on a data-centre GPU and on a mobile NPU. After reading it you can pick a starting scheme for a new model and target, predict its systems gain from first principles, and name the next step when it misses its accuracy budget.

## Three Questions Before Any Technique

Every quantization decision answers three questions, in this order. The first is **what limits the workload**. Chapter 1 placed each kernel on the roofline: below the ridge point it is memory-bound and its time is set by bytes, above it the kernel is compute-bound and its time is set by arithmetic. Shrinking bytes speeds up memory-bound work almost proportionally and leaves compute-bound work unchanged. Speeding up compute-bound work requires low-precision arithmetic, which means quantizing both operands of the matrix multiply. A third limit, capacity, decides whether the model and its cache fit in memory at all, and it can force quantization before speed enters the discussion.

The second is **what the target executes natively**. Chapter 11 defined the capability envelope: the operators, types, granularities and fusion recipes a target runs in low precision. A technique outside the envelope falls back to float or runs through a slow emulation path, and its paper results become irrelevant. FP8 on a GPU without FP8 tensor cores, dynamic per-token scales on an NPU that supports only static scales, and an online Hadamard transform on a runtime without that operator all fail this test.

The third is **the accuracy budget**: the largest drop in the task metric the application accepts. The budget decides how far down the list of techniques to go. Every technique beyond plain post-training quantization costs engineering time, offline compute or training data, so the procedure starts with the cheapest technique that fits the first two answers and escalates only while the budget is missed.

The design space has three axes. The **format** is the grid: INT8, INT4, FP8, FP4, or a mix. The **granularity** is how many values share a scale: per tensor, channel, group, token or block (Chapter 5). The **production method** is how the scales and codes are chosen: calibration, output-aware rounding, equivalence transforms, runtime scaling, or training. Precision-aware scaling laws also predict that post-training quantization loss can grow as a model is trained on more data, so parameter count alone does not predict low-bit robustness (Kumar et al., 2024). Mobile and embedded NPUs commonly use static integer formats, while data-centre GPUs offer integer and floating-point paths; a model can therefore need separate encodings for edge and server deployment.

## The Strategy Comparison

Tables 24.1 and 24.2 separate each strategy's workload effect from its calibration cost and target requirements. Together they extend Chapter 15's comparison with transformer-specific techniques.

| Strategy | Quantized tensors | Primary benefit | Remaining limitation |
|---|---|---|---|
| Static PTQ, INT8 (W8A8, per-tensor activations) | Weights, activations | Compute and bandwidth for compact distributions | Activation outliers; inputs outside the calibrated range |
| Dynamic INT8 (per-tensor or per-token activations) | Weights static, activations per input | Ranges that vary across inputs or tokens; no activation calibration | Channel-consistent outliers under per-token scales; float outputs between layers |
| Weight-only W8A16 | Weights | Decode bandwidth and footprint, 2× | Prefill compute |
| Weight-only W4A16 (RTN, AWQ, GPTQ) | Weights | Decode bandwidth and footprint, up to 3.9× at group 128 | Prefill compute; slows down past the INT4 ridge point; 3-bit and small models |
| W8A8 INT8 with SmoothQuant | Weights, activations (per-token) | Channel-consistent activation outliers; 2× prefill arithmetic | Token-dynamic outliers; weights without headroom; 4-bit |
| FP8 W8A8 (E4M3) | Weights, activations, often the KV cache | Heavy-tailed activations without model transforms; 2× prefill arithmetic; 2× bytes | Compact tensors, where INT8 is more accurate; targets without FP8 |
| 4-bit weights and activations (NVFP4, MXFP4, or INT4 with rotation) | Weights, activations | 4× prefill arithmetic over BF16 | Accuracy: needs rotation, fine block scales or QAT |
| KV-cache FP8, INT4 or INT2 | Keys, values | Long-context and high-concurrency memory and decode traffic | Error grows with context |
| Mixed precision | Chosen per layer | Concentrated Sensitivity | Broad Sensitivity; adds precision boundaries |
| QAT | Weights, activations | Broad Sensitivity; 4-bit and below; static-only targets | Highest production cost |

*Table 24.1 — Workload benefits and limitations of the book's quantization strategies.*

The rows that reduce bytes help memory-bound decode, while rows that reduce arithmetic help compute-bound prefill and convolutional networks.

| Strategy | Offline cost | Target requirement | Chapters |
|---|---|---|---|
| Static PTQ, INT8 | Minutes to hours; a few hundred unlabeled inputs | INT8 units with static scales | 12, 13 |
| Dynamic INT8 | No activation calibration | Fast runtime reduction; CPUs and GPUs, rarely NPUs | 15 |
| Weight-only W8A16 | Minutes; no data needed with RTN | Fused dequantization in the kernel | 20 |
| Weight-only W4A16 | Minutes to hours on one GPU; about 128 calibration sequences | Fused mixed-input GEMM kernels (Marlin-class) | 20, 21 |
| W8A8 INT8 with SmoothQuant | Minutes; calibration set and an \\(\alpha\\) sweep | INT8 tensor cores or dot-product units; per-token epilogue | 18 |
| FP8 W8A8 | Minutes (amax calibration), or none with dynamic scales | FP8 tensor cores: NVIDIA Ada, Hopper, Blackwell; AMD MI300 and later; Intel Gaudi 2 and 3 | 19 |
| 4-bit weights and activations | Hours for rotation calibration or learned rotations | FP4 tensor cores or INT4 tensor cores with online Hadamard kernels | 18, 19 |
| KV-cache FP8, INT4 or INT2 | `k_scale`/`v_scale` calibration, or none with dynamic scales | Quantize-on-write and dequantize inside the attention kernel | 22 |
| Mixed precision | One evaluation per layer or group for the sensitivity sweep | Cheap precision boundaries, contiguous regions | 15 |
| QAT | Training pipeline, data, GPU days; distillation for LLMs | Deployed rounding and fusion that match training | 14 |

*Table 24.2 — Calibration effort, hardware support, and chapter references for each strategy.*

Tables 24.1 and 24.2 narrow the choice before accuracy is considered. On a mobile NPU, dynamic scales and FP8/FP4 rows drop out; on a data-centre GPU without FP8, the FP8/FP4 rows drop out. Select among the remaining rows using the application's accuracy budget.

## Choosing by Workload

The workload fixes the bottleneck, and the bottleneck fixes the family of techniques.

### Convolutional and Vision Models

Convolutional networks run as compute-bound GEMMs at moderate batch sizes, and their batch-normalized, ReLU-bounded activations fit an integer grid well (Chapter 13). The starting point is static INT8 PTQ with symmetric per-channel weights, asymmetric per-tensor activations, BN folding and fusion before calibration (Chapter 10), and a percentile or entropy observer. ResNet-style models typically land within a few tenths of a point of float accuracy. Depthwise-separable networks such as MobileNet are the common exception, because depthwise weight channels vary widely in range; cross-layer equalization and bias correction (Chapter 13) repair most of that loss without training, and QAT closes the rest. Weight-only quantization has little to offer here, because the layers are compute-bound. On a server GPU with FP8 units, FP8 is an option, but INT8 is the more accurate format for bounded tensors (Chapter 19) and runs at the same peak rate.

### Encoder Models

BERT-class encoders process whole sequences at once, so their linear layers are compute-bound GEMMs like prefill. Their activations carry the same outlier channels as decoders, smaller in magnitude at base sizes, and their LayerNorm, GELU and softmax operators sit at the edge of many INT8 envelopes. On CPUs, dynamic INT8 quantization of the linear layers is the low-effort default: no calibration, and most of the available speedup, because the linear layers dominate the time (Chapter 15). On GPUs and NPUs, static INT8 with per-token or smoothed activations is the higher-throughput path, with LayerNorm and softmax kept in FP16 and the precision boundaries grouped. QAT is common for encoders destined for NPUs, because fine-tuning an encoder is cheap compared with fine-tuning an LLM.

### LLM Serving: Prefill-Heavy and Decode-Heavy

An LLM workload is a mix of prefill and decode, and the mix decides the scheme. Long prompts with short answers (summarization, retrieval-augmented generation, classification) and high-concurrency serving spend most of their time in prefill and in batched decode, both near or above the ridge point. Short prompts with long answers at low concurrency (chat for one user, code completion on a workstation) spend almost all their time in memory-bound decode.

The roofline makes the contrast exact. On an H100-class GPU (990 TFLOP/s dense BF16, 1,979 TFLOP/s dense FP8, 3.35 TB/s; Chapter 1), the BF16 ridge point is 295 FLOP/byte and a BF16 linear layer turns compute-bound at about 295 tokens per step. Chapter 20 showed that INT4 weights raise the intensity of the same layer from \\(T\\) to \\(4T\\), so a W4A16 layer reaches the ridge at about 74 tokens. FP8 W8A8 halves the weight bytes and doubles the peak rate, so its intensity of \\(2T\\) meets a ridge of 590 at the same 295 tokens. FP8 W8A8 therefore gains about 2× in every regime: from bytes below the ridge and from arithmetic above it. W4A16 gains up to 3.9× below 74 tokens per step and nothing above, where its dequantization work becomes pure overhead. Decode-heavy, low-concurrency serving favours W4A16; prefill-heavy or high-concurrency serving favours W8A8, in FP8 where the hardware supports it and in INT8 with SmoothQuant where it does not. W4A8 kernels, which unpack INT4 weights into an FP8 or INT8 GEMM, combine both gains at the cost of more complex kernels, and 4-bit weight-and-activation formats double the arithmetic gain again on hardware with FP4 units.

### Long Context

At long context or high concurrency, the KV cache dominates both capacity and decode traffic. Chapter 22 computed that the running example at batch 16 and 32,768 tokens holds 64 GiB of BF16 cache against 16.1 GB of weights, so 81% of the bytes read per decode step are cache. Quantizing the weights alone barely moves such a step; quantizing the cache halves it. The first choice is an FP8 cache with calibrated per-layer scales, which halves the cache at almost no accuracy cost. INT4 caches with per-channel keys and per-token values come next, and 2- to 3-bit caches with sink tokens kept in FP16 are for context lengths where even FP8 does not fit. Evaluate every KV choice with position-bucketed perplexity and retrieval at the served context length (Chapter 22), because short-context benchmarks hide its failures.

## Choosing by Hardware

The target narrows the choice before accuracy does. Table 24.3 gives the native envelope and a starting scheme for each target class; Appendix A lists the runtimes and tools for each.

| Target | Native low-precision arithmetic | Activation scales | CNN or encoder start | LLM start |
|---|---|---|---|---|
| Mobile NPU (Hexagon-class) | INT8 and 16-bit integer activations; INT8 and INT4 weights; FP16 on recent generations | Static, per-tensor | Static INT8 PTQ, then CLE, AdaRound, QAT | INT4 weights with INT16 activations, INT8 KV, all static |
| x86 CPU | INT8 via VNNI (`vpdpbusd`) and AMX; BF16 on AMX | Static or dynamic | Static INT8 (PT2E, OpenVINO); dynamic INT8 for encoders | Weight-only INT4 or K-quants (llama.cpp's block-wise weight formats; Appendix A); INT8 dynamic activations |
| Arm CPU | INT8 via `SDOT` and `SMMLA` | Static or dynamic | Static INT8 through XNNPACK | INT4 weights with dynamic INT8 activations; K-quants |
| Data-centre GPU without FP8 (Ampere, Turing) | INT8 tensor cores, FP16/BF16 | Static or dynamic | INT8 PTQ in TensorRT | W4A16 (AWQ or GPTQ) for decode; W8A8 INT8 with SmoothQuant for prefill-heavy serving (vLLM, or TensorRT from a Q/DQ graph; TensorRT-LLM no longer serves it); FP8 KV storage |
| Data-centre GPU with FP8 (Ada, Hopper, MI300, Gaudi) | FP8 and INT8 tensor cores | Static or dynamic, per-token or block | INT8 or FP8 PTQ | FP8 W8A8 with FP8 KV; W4A16 for low-concurrency decode |
| Data-centre GPU with FP4 (Blackwell, MI350) | FP4, FP8, INT8 | Block scales in hardware | INT8 or FP8 PTQ | FP8 W8A8 first; NVFP4 or MXFP4 when the budget allows 4-bit activations |

*Table 24.3 — Native low-precision envelopes and starting schemes by target class.*

Table 24.3 shows that the target removes unsupported formats before accuracy tuning begins. NPUs run static integer graphs: their pipelines chain layers through constant requantization multipliers (Chapter 9), so dynamic scales and FP8 are outside the envelope, and the accuracy techniques must all happen offline. For the NPU meaning of A16 as UINT16, see Chapter 17 and Appendix C; the GPU meaning uses BF16 activations. CPUs support both static and dynamic paths and have modest compute, so LLMs on CPUs are bandwidth-bound and use weight-only formats. XNNPACK on Arm CPUs and torchao on x86 CPUs also offer INT4 weights with dynamically quantized INT8 activations, which use integer dot-product units for prefill. GPUs split by generation: INT8 W8A8 needs SmoothQuant or rotation on LLMs, while FP8 W8A8 usually needs neither.

## Choosing by Accuracy Budget

Express the budget against the float baseline and in the metric the application cares about. Benchmarks such as MLPerf Inference set targets of 99% and 99.9% of the reference model's score, which correspond to a loose and a tight budget. For LLMs, a perplexity budget alone is insufficient (see "LLM-Specific Diagnosis" later in this chapter); state the budget on task suites as well.

Within a fixed format, escalate through the production methods in order of cost and stop at the first that meets the budget. Figure 24.1 shows the order; each rung is a separate decision, made only after the diagnosis of Chapter 16 has named what the previous rung left behind.

```text
 cost      rung                                              fixes, by pattern name
  low   1  RTN / plain PTQ, per-channel weights               (baseline)
   |    2  better observer, recalibration, domain data        Tail Clipping, Calibration Drift
   |    3  finer granularity: per-token, per-group, blocks    Rounding Noise, Resolution Collapse
   |    4  equivalence transforms: CLE, SmoothQuant,          Resolution Collapse
   |       rotation; or a float grid (FP8) if native
   |    5  output-aware rounding: AdaRound, GPTQ, AWQ         Rounding Noise at 4 bits
   |    6  mixed precision from a sensitivity sweep           Concentrated Sensitivity
   v    7  QAT (distillation-based for LLMs)                  Broad Sensitivity
  high  8  change format: more bits, or a different scheme
```

*Figure 24.1 — Escalation ladder within a chosen format. Each rung is tried only when diagnosis shows the previous rung left a pattern it addresses.*

The ladder is ordered by cost. The rungs are independent, so skip any rung whose pattern the diagnosis did not find. A tight budget on a static-only NPU often reaches rung 7, because the inexpensive dynamic and floating-point remedies are unavailable there; a loose budget on an FP8 GPU often stops at rung 1 with FP8 W8A8.

## Techniques Against Failure Patterns

Earlier chapters described what each technique fixes in their own terms. Table 24.4 maps each technique onto the canonical patterns of Chapter 16. A `+` means the technique addresses the mechanism directly, `~` that it helps partly or only under a condition, `−` that it can cause or worsen the pattern, and `·` that it has no direct effect. The columns are: **Grid**, finer granularity and matched signedness or asymmetry (Chapters 4, 5, 20); **Obs**, observer choice, shared observers and recalibration (Chapter 12); **Rep**, the PTQ repairs CLE, bias correction and AdaRound (Chapter 13); **SQ**, SmoothQuant (Chapter 18); **Rot**, rotations (Chapter 18); **FP**, FP8 or FP4 grids (Chapter 19); **Dyn**, dynamic scales (Chapter 15); **WO**, weight-only quantization (Chapter 20); **OAR**, GPTQ and AWQ (Chapter 21); **MP**, mixed precision (Chapter 15); **QAT** (Chapter 14); and **Graph**, fusion, export and kernel fixes (Chapters 10, 11, 20).

| Pattern | Grid | Obs | Rep | SQ | Rot | FP | Dyn | WO | OAR | MP | QAT | Graph |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rounding Noise | + | ~ | + | · | ~ | − | ~ | · | + | + | + | · |
| Cumulative Rounding Noise | ~ | · | ~ | · | · | · | · | + | ~ | ~ | + | + |
| Tail Clipping | ~ | + | · | ~ | ~ | + | + | + | · | ~ | ~ | · |
| Resolution Collapse | + | ~ | + | + | + | + | ~ | + | ~ | + | ~ | · |
| Distribution Mismatch | + | · | · | · | ~ | + | · | · | · | ~ | ~ | · |
| Calibration Drift | · | + | · | − | · | ~ | + | + | − | ~ | · | · |
| Graph Mismatch | · | ~ | · | · | · | · | ~ | · | · | · | − | + |
| Merge Scale Mismatch | · | + | · | · | · | ~ | · | + | · | + | ~ | · |
| Concentrated Sensitivity | · | · | ~ | ~ | · | · | · | · | ~ | + | ~ | · |
| Broad Sensitivity | ~ | · | · | · | ~ | ~ | · | · | ~ | · | + | · |
| Numerical Overflow | · | · | · | · | · | − | · | + | · | · | · | + |
| Silent Fallback | · | · | · | · | − | − | − | · | · | ~ | · | + |
| Fusion Loss | · | · | · | · | − | · | − | · | · | − | · | + |
| Dequantization Overhead | − | · | · | · | · | + | · | − | − | · | · | + |

*Table 24.4 — Quantization techniques against the canonical accuracy and runtime patterns.*

Table 24.4 shows that techniques that repair accuracy can introduce runtime costs. Several entries cross tensor boundaries: weight-only quantization avoids integer activation-scale mismatches at merges and INT32 accumulator overflow because those paths stay floating point; FP8/FP4 avoids explicit low-bit unpacking only when the target has native support; act-order GPTQ can add a gather or permutation that contributes dequantization overhead; and cross-layer equalization can reduce a range imbalance that causes Resolution Collapse. These entries do not guarantee the pattern will disappear, so verify the relevant output and kernel.

The matrix shows that almost every column that fixes an accuracy pattern carries a `−` somewhere, and most of those sit in the runtime rows. Diagnose first, then pick the cheapest column with a `+` in the diagnosed row, and check the `−` entries of that column before applying it.

Several entries summarise arguments made in earlier chapters. FP8 worsens Rounding Noise on compact tensors because its relative step near the top of the range is \\(1/14\\) of the absmax against INT8's \\(1/127\\) (Chapter 19), and it introduces Numerical Overflow when a non-saturating cast or a delayed-scaling spike produces infinities. Weight-only quantization removes every activation-side pattern at once, because activations and accumulation stay in floating point and no requantization boundary exists (Chapter 20), and pays for that with Dequantization Overhead past the INT4 ridge point. SmoothQuant and GPTQ both carry a `−` for Calibration Drift: SmoothQuant's per-channel factors and GPTQ's Hessian come from the calibration text, and a domain shift mis-sizes them. Rotations and dynamic scales add online operators, so on a target whose envelope lacks them they become Silent Fallback or Fusion Loss. QAT carries a `−` for Graph Mismatch because its fake-quant nodes must sit exactly where the deployed graph keeps its boundaries (Chapter 14).

Two rows deserve a reading across. Resolution Collapse has the most `+` entries, which reflects how much of Parts III and IV it motivated; the right column depends on where the outlier lives (weight channels: Grid or Rep; consistent activation channels: SQ; token-specific activations: Rot or Dyn; either, on capable hardware: FP). Broad Sensitivity has one `+`, QAT, which is why a model with that profile and no training budget must change format: more bits, or a weight-only scheme that leaves activations alone.

## LLM-Specific Diagnosis

The diagnostic order of Chapter 16 applies to LLMs unchanged in structure. Three things change in practice: the metrics, the localisation units, and the symptoms that map onto each pattern.

### Metrics

Perplexity is cheap and sensitive, and it averages. Chapter 17 noted that a move from 5.47 to 5.60 raises the mean negative log-likelihood by about 0.02 nats. The same 0.02-nat increase, which takes a perplexity of 5.47 to 5.58, can come from every token losing 0.02 nats or from 2% of tokens losing a full nat each. A token predicted with probability 0.9 that loses one nat drops to 0.33; if that token is a digit in an arithmetic answer or a closing bracket in code, the task fails. **Perplexity–task divergence**, perplexity within budget while task accuracy is not, is therefore a common LLM-specific surprise. A teacher-forced evaluation feeds both models the same reference tokens and compares their next-token predictions. Free-running generation lets each model feed its own predictions back as later inputs. Measure in a ladder of increasing cost: next-token KL divergence and top-1 agreement on fixed prompts, then perplexity, position-bucketed perplexity, task suites (for example MMLU, GSM8K, a code benchmark and a long-context suite), and finally free-running generations.

Listing 24.1 computes the first rung of that ladder. It runs both models on the same token batches, computes the KL divergence of the quantized next-token distribution from the float one at every position, and reports it with top-1 agreement per position bucket, so the same function serves short-prompt screening and long-context evaluation.

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def logit_agreement(ref_model, q_model, batches, bucket=4096):
    """Next-token KL(ref || quant) and top-1 agreement, bucketed by position."""
    stats = {}
    for ids in batches:                                    # [batch, seq] token ids
        lp_r = F.log_softmax(ref_model(ids).logits.float(), dim=-1)
        lp_q = F.log_softmax(q_model(ids).logits.float(), dim=-1)
        kl = (lp_r.exp() * (lp_r - lp_q)).sum(-1)          # [batch, seq]
        top1 = (lp_r.argmax(-1) == lp_q.argmax(-1)).float()
        for start in range(0, ids.shape[1], bucket):
            s = stats.setdefault(start, [0.0, 0.0, 0])
            s[0] += kl[:, start:start + bucket].sum().item()
            s[1] += top1[:, start:start + bucket].sum().item()
            s[2] += kl[:, start:start + bucket].numel()
    return {b: (k / n, a / n) for b, (k, a, n) in sorted(stats.items())}
```

*Listing 24.1 — Next-token KL divergence and top-1 agreement between a float and a quantized LLM, bucketed by position. Full code: `code/ch24/logit_agreement.py`.*

KL divergence catches damage that perplexity averages away, because it compares whole distributions at every position, including positions where the correct token was already unlikely. Run it on prompts from each target domain separately: a quantized model with low KL on prose and high KL on code has a domain problem. Keep the tokenizer (the text-to-token mapping), chat template (the format used to serialize messages), and greedy decoding rule (choose the highest-scoring token) identical when comparing free-running outputs.

### Statistical Significance and Long Generations

Accuracy on a finite test set is an estimate, not the model's exact success
rate. For \\(n\\) independent items and measured accuracy \\(\hat p\\), the
standard error is approximately
\\[
\mathrm{SE}(\hat p)=\sqrt{\frac{\hat p(1-\hat p)}{n}}.
\\]
At 80% accuracy, GSM8K's 1,319 items give an approximate 95% margin of
\\(1.96\mathrm{SE}=2.16\\) percentage points. A 14,000-item MMLU evaluation
gives about 0.66 points. These intervals describe sampling uncertainty under
the test-set model; they do not capture prompt leakage, benchmark contamination,
or a mismatch between the benchmark and production traffic.

When both models answer the same items, compare paired outcomes rather than
treating the two accuracy estimates as independent. McNemar's test uses the
items where only the reference model is correct and the items where only the
quantized model is correct; items both models get right or both get wrong
do not determine the direction of the difference. A 0.8-point MMLU drop can
fall within the uncertainty of independent accuracy estimates, while a 3%
flip rate means 420 of 14,000 answers changed. The flip rate measures
behavioral change, not whether the accuracy change is statistically
significant; report it with the paired correctness counts and McNemar result.

For example, suppose 266 items change from correct to incorrect and 154
change from incorrect to correct. The quantized model loses 112 of 14,000
answers, a 0.8-point drop, while the 420 changed answers form a 3% flip
rate. Independent accuracy intervals do not resolve that difference, but
the paired exact McNemar test gives \\(p\approx5.1\times10^{-8}\\). The
paired outcomes show a directional loss; the flip rate alone would only
show that the models behave differently.

Perplexity and KL average values over correlated tokens, so a token-level
standard error treats too many observations as independent. Bootstrap
confidence intervals by resampling prompts or documents, keeping each
sequence's tokens together. For task metrics with unequal prompt categories,
stratify the bootstrap by category and publish the item count in each stratum.
For a planned two-model comparison with independent items, a rough sample
size per model for a two-sided 5% test and 80% power is
\\[
n \approx
\frac{2p(1-p)(1.96+0.84)^2}{\Delta^2},
\\]
where \\(p\\) is the baseline accuracy and \\(\Delta\\) is the smallest
difference worth detecting. At \\(p=0.8\\) and \\(\Delta=0.01\\), this gives
about 25,100 items per model; paired designs can require fewer or more
depending on the fraction of discordant answers. A small benchmark cannot
resolve every one-point change, even when its score is reported to two
decimal places.

Listing 24.2 calculates those margins and the item count behind a 3% flip
rate on a 14,000-item suite.

```python
from math import ceil, sqrt
from scipy.stats import binomtest

p = 0.8
gsm8k_margin = 1.96 * sqrt(p * (1 - p) / 1319)
mmlu_margin = 1.96 * sqrt(p * (1 - p) / 14000)
n_per_model = ceil(2 * p * (1 - p) * (1.96 + 0.84) ** 2 / 0.01**2)
flips = round(0.03 * 14000)
paired_p = binomtest(154, n=420, p=0.5).pvalue
print(f"GSM8K 95% margin: {100 * gsm8k_margin:.2f} pp")
print(f"MMLU 95% margin: {100 * mmlu_margin:.2f} pp")
print(f"items per model for 1 pp: {n_per_model}")
print(f"changed answers at 3%: {flips}")
print(f"paired McNemar p-value: {paired_p:.2g}")
assert round(100 * gsm8k_margin, 2) == 2.16
assert round(100 * mmlu_margin, 2) == 0.66
assert n_per_model == 25088 and flips == 420
assert abs(paired_p - 5.1085e-8) < 1e-11
```

*Listing 24.2 — Estimate accuracy uncertainty, plan a sample, and count changed answers. Full code: `code/ch24/eval_significance.py`.*

Long reasoning and generation tests expose another failure mode. A model
can answer short multiple-choice questions correctly while its chain of
reasoning becomes less consistent as the completion grows. Evaluate answer
accuracy by completion-length bucket, and compare free-running generations
token by token to record the first divergence. A changed token does not
automatically imply a worse answer, so score final task outcomes as well as
the divergence rate.

Record the harness version, tokenizer, chat template, few-shot count, maximum
context and completion lengths, stop strings, decoding algorithm, and random
seed with every result. For sampled generation, repeat runs with fixed seeds
and report variability; for greedy decoding, state the tie-breaking rule.
These settings define the measured system just as the quantization format
does.

### Localisation Units

Per-layer SQNR (Listing 16.1) works on the residual stream after each of the 32 blocks. Bisection by block (Listing 16.2) takes five halvings for 32 blocks; testing both halves at each round takes up to ten evaluations. LLMs add three further cuts, each of which quantizes one class of tensor and leaves the rest in BF16. **By tensor role**: quantize only weights, only activations, or only the KV cache, which separates the work of Chapters 18–19, 20–21 and 22. **By projection type**: quantize one of the seven projection types (q, k, v, o, gate, up, down) in all layers at once; down_proj, whose input is the SwiGLU product, is the usual culprit (Chapter 17). **By position**: compare KL in early and late position buckets, which separates cache and context effects from per-token ones. Each cut takes one evaluation, so all of them together cost about as much as a bisection.

### Symptoms and Their Patterns

Table 24.5 maps the LLM symptoms that earlier chapters deferred to this one onto the canonical names, with the first check and the remedy.

| LLM symptom | Pattern | First check | Remedy |
|---|---|---|---|
| Perplexity within budget, task accuracy (math, code) below it | Calibration Drift, when calibration text differs from the task domain; Concentrated Sensitivity in the LM head | Per-domain KL; quantize with disjoint calibration sets and compare | Domain calibration data; AWQ over GPTQ; LM head in 8 or 16 bits (Chapters 20, 21) |
| Perplexity in the tens or thousands under per-tensor W8A8; incoherent text | Resolution Collapse from outlier channels | Channel outlier ratio per linear input with Listing 17.1 | Per-token scales with SmoothQuant, rotation, or FP8 (Chapters 18, 19) |
| Loss concentrated in down_proj across layers | Resolution Collapse with Concentrated Sensitivity | Bisection by projection type | Online Hadamard before down_proj, or down_proj in higher precision (Chapters 15, 18) |
| Large errors on every query, traced to the first tokens | Tail Clipping (static scale excludes the massive activations) or Resolution Collapse (scale includes them) | Per-token absmax record from Listing 17.1 | Sink tokens in FP16, per-token dynamic scales, rotation (Chapters 17, 22) |
| SmoothQuant gains little or makes a layer worse | Resolution Collapse that persists (token-dynamic outliers) or moves into the weights (no headroom) | Top-8 outlier channel overlap across sequences; per-row weight scale growth | Per-layer \\(\alpha\\); rotation; FP8 (Chapter 18) |
| Late position buckets degrade, early ones hold | Tail Clipping or Calibration Drift in static KV scales; Resolution Collapse with per-token keys | Position-bucketed perplexity and retrieval at served context | Recalibrate scales on long prompts; per-channel keys (Chapter 22) |
| Attention quality falls while MLP outputs match | Distribution Mismatch in softmax probabilities on a uniform grid | Precision of \\(P\\) and of the \\(QK^\top\\) inputs | Softmax in FP32 or FP16; FP8 \\(P\\) with Hadamard on Q and K (Chapters 17, 19) |
| Teacher-forced KL low, free-running generation drifts or repeats | Cumulative Rounding Noise compounded through autoregressive feedback | Compare generations token by token; find the first divergence | Finer granularity or more bits in the sensitive layers; QAT by distillation (Chapters 14, 15) |
| NaN or Inf in FP8 inference or training | Numerical Overflow from a non-saturating cast or a delayed-scaling spike | Cast mode; amax history at the failing step | Saturating casts; current scaling (Chapter 19) |
| FP8 checkpoint gives values off by a factor of 2 on a different GPU | Implementation bug: E4M3FN bytes read as E4M3FNUZ | Three-way comparison; format tag in the checkpoint | Convert format and scale on load (Chapter 19) |
| W4A16 faster than BF16 at batch 1, slower at high concurrency | Dequantization Overhead past the INT4 ridge | Latency against batch size; achieved bandwidth | FP8 W8A8 or W4A8 for compute-bound serving (Chapters 19, 20) |
| FP8 or INT4 model no faster than BF16 on an older GPU | Silent Fallback to an upcast or emulated path | Kernel profile | The scheme native to that GPU (this chapter's hardware table) |

*Table 24.5 — LLM symptoms, their diagnostic patterns, first checks, and remedies.*

Table 24.5 shows that LLM symptoms reuse a handful of patterns. Resolution Collapse appears in five rows because the outliers of Chapter 17 reach it by four routes: through activation channels (including the down_proj input), tokens, weights after smoothing, and keys in the cache; the first check differs by route, and the check decides the remedy. Calibration Drift appears twice, once for weight algorithms that fit calibration statistics and once for static KV scales, and both cases are found by changing the calibration data and measuring the change. The diagnostic order of Chapter 16 still governs: a three-way comparison first, with the same tokenizer, chat template and greedy decoding in all three models, then the runtime profile, then localization.

## Worked Walkthrough: The Running Example on Two Targets

This walkthrough applies the procedure to the Part IV running example: 8.03 billion parameters, hidden size 4096, 32 layers, 32 query heads of dimension 128, 8 KV heads, MLP width 14,336, vocabulary 128,256. Its 32 decoder layers hold 6.98 billion parameters and the embedding and LM head 0.525 billion each. BF16 weights occupy 16.1 GB, and the BF16 KV cache costs 128 KiB per token (Chapter 22). Hardware figures are illustrative, taken from Chapter 1 for the GPU.

### Data-Centre GPU with FP8

The target is an H100-class GPU with 80 GB of memory, 3.35 TB/s, and FP8 tensor cores. The workload is chat serving at 16 concurrent sequences of up to 32,768 tokens, with prompts of about 2,048 tokens.

**Bottleneck.** Capacity fails first: 16.1 GB of weights plus 64 GiB (68.7 GB) of cache is 84.8 GB. Decode is memory-bound with a 25.3 ms lower bound per step, 81% of it cache. Like Chapter 22, the decode bounds here count every weight byte once per step; the embedding lookup reads only one row per token, so each bound overstates the time by at most 0.3 ms. Prefill of one 2,048-token prompt performs about \\(2 \times 6.98 \times 10^9 \times 2048 = 28.6 \times 10^{12}\\) FLOPs in the decoder's linear layers, 28.9 ms at the dense BF16 peak, so prefill is compute-bound.

**Envelope.** FP8 W8A8, FP8 KV, W4A16 and INT8 W8A8 are all native.

**Candidates.** Table 24.6 computes footprint and decode-step bounds for four combinations, with every weight quantized as stated.

| Scheme | Weights | KV cache | Total | Decode step bound | Prefill linear layers, 2,048 tokens |
|---|---|---|---|---|---|
| BF16, BF16 KV | 16.1 GB | 68.7 GB | 84.8 GB (does not fit) | 25.3 ms | 28.9 ms |
| W4A16 g128, BF16 KV | 4.1 GB | 68.7 GB | 72.9 GB | 21.7 ms | 28.9 ms or more |
| W4A16 g128, FP8 KV | 4.1 GB | 34.4 GB | 38.5 GB | 11.5 ms | 28.9 ms or more |
| FP8 W8A8, FP8 KV | 8.0 GB | 34.4 GB | 42.4 GB | 12.7 ms | 14.4 ms |

*Table 24.6 — Illustrative GPU memory footprints and latency bounds for four schemes.*

Table 24.6 shows that the KV format decides the decode step and the weight format decides prefill. W4A16 with an FP8 cache wins decode by 10% and leaves prefill at the BF16 rate; FP8 W8A8 with an FP8 cache halves prefill. With 2,048-token prompts and a batch that runs every step at 16 sequences, prefill is a large share of the work, so **FP8 W8A8 with an FP8 KV cache** is the starting scheme. A single-user deployment of the same model would choose W4A16 (AWQ) with an FP8 cache, because its time is almost all decode.

**Accuracy.** Calibrate the activation scales and the per-layer `k_scale` and `v_scale` on a few hundred prompts from the serving domain, including long ones. Keep the LM head and the embedding in BF16, as common FP8 recipes do; that adds about 1.05 GB of footprint and 0.5 GB per decode step. Validate with Listing 24.1, perplexity, task suites and position-bucketed retrieval. If KL concentrates in specific layers, switch their activations to per-token dynamic scales, then keep their down_proj in BF16 (rungs 3 and 6 of Figure 24.1).

**Variants.** On an Ampere GPU without FP8, use W8A8 INT8 with SmoothQuant for prefill when the selected runtime supports that graph, or W4A16 for low concurrency. Select the KV format from the attention kernel's supported formats in the exact runtime release, and measure any conversion cost. On Blackwell, NVFP4 weights and activations can increase prefill throughput; adopt them only after validation shows the 4-bit activations within budget.

### Mobile NPU

The target is a phone SoC with a Hexagon-class NPU, about 12 GB of LPDDR memory shared with the operating system and applications, an illustrative 60 GB/s of sustained bandwidth, and a static INT8/INT16 envelope. The workload is a single-user assistant with a 4,096-token context.

**Bottleneck.** Capacity decides first. The BF16 model needs 16.1 GB and cannot load. INT4 weights at group size 128 cost 4.125 bits per weight; with the 6.98 billion decoder weights in INT4 and the embedding and LM head in INT8, the model occupies 4.6 GB. Decode is bandwidth-bound: each step reads the decoder weights and the LM head, 4.12 GB, for a lower bound of 68.7 ms per token, at most 14.5 tokens per second. An INT8 cache costs 64 KiB per token, 256 MiB at 4,096 tokens, which adds 4.5 ms per step: at this context the weights dominate.

**Envelope.** Dynamic per-token scales, FP8 and online rotations outside the supported operator set are unavailable. The scheme is fully static: INT4 weights, 16-bit integer (UINT16) activations, INT8 KV, each with scales frozen at compile time. INT16 activations carry the outlier channels: with an outlier ratio \\(\rho = 100\\) (Chapter 13), per-tensor 8-bit codes leave the bulk of a tensor about 2.6 of 255 steps, while 16-bit codes leave it 655 of 65,535, a gain of 48 dB.

**Accuracy.** Run the weight rounding offline on a workstation. Per-channel INT4 is too coarse for transformer rows (Chapter 20), so use block-wise INT4 where the toolchain supports it, and AWQ or GPTQ to choose the codes; the NPU toolchain's AdaRound serves the same purpose when it owns the export. Qualcomm's toolchain implements block-wise INT4 weights as low-power blockwise quantization (LPBQ), which stores a small integer factor per block and expands it onto a per-channel scale grid, so the existing per-channel kernels run it. Calibrate the INT16 activation scales on prompts from the assistant's domain. Layers whose activations allow it can drop to INT8 to speed up prefill, which runs at the lower INT16 arithmetic rate; SmoothQuant or a folded rotation lowers their outlier ratio \\(\rho\\) first, and a sensitivity sweep decides which layers qualify.

**Runtime.** Silent Fallback is the first risk on an NPU: RMSNorm, RoPE, softmax and the attention reshapes must all sit inside the envelope, or the graph splits between NPU and CPU. Profile on device, confirm zero CPU operators, and compare the on-device output with the toolchain's simulation (step 3 of the order in Chapter 16) before measuring accuracy. NPU compilers also need static shapes, so the deployment compiles one graph for prefill and one for decode, at fixed context lengths.

The two walkthroughs start from the same model and share almost nothing in the result. The GPU deployment is limited by the cache and by prefill arithmetic and spends 8 bits on floating-point weights and activations; the NPU deployment is limited by capacity and weight bandwidth and spends 4 bits on weights and 16 on integer activations. The procedure, the patterns and the validation ladder are the same.

## Summary

A quantization strategy answers three questions in order: what limits the workload (bytes, arithmetic or capacity), what the target executes natively, and how much accuracy the application can give up. The first question splits the techniques into byte-reducers (weight-only and KV-cache quantization), which speed up memory-bound decode, and arithmetic-reducers (W8A8 and 4-bit weight-and-activation schemes), which speed up prefill, encoders and convolutional networks. On an H100-class GPU, FP8 W8A8 gains about 2× in every regime, while W4A16 gains up to 3.9× below about 74 tokens per step and nothing above. At long context the KV cache dominates, and its format decides the decode step.

The second question removes options before accuracy enters: NPUs run static integer graphs, CPUs are bandwidth-bound for LLMs and use weight-only formats, and GPUs split by generation into INT8, FP8 and FP4 envelopes. Within the remaining options, the escalation ladder runs from plain PTQ through observers, granularity, equivalence transforms, output-aware rounding and mixed precision to QAT, and each rung is justified by a pattern the diagnosis found. The technique-by-pattern matrix records which rung addresses which pattern and which runtime patterns it risks.

For LLMs the diagnostic order of Chapter 16 keeps its structure and adds next-token KL, position buckets, task suites and three localisation cuts: by tensor role, by projection type and by position. The LLM symptoms map onto the same canonical names, with Resolution Collapse reached by four different routes and Calibration Drift by two. The running example showed the result: FP8 weights, activations and cache on a data-centre GPU, and INT4 weights with INT16 activations and an INT8 cache on a phone. Part V follows these choices into the vendor toolchains that implement them, starting with Chapter 25 on Qualcomm's stack for Snapdragon NPUs and continuing with Chapter 26 on NVIDIA's TensorRT, TensorRT-LLM and Model Optimizer.

## Further Reading

- Nagel, M., et al. (2021). *A White Paper on Neural Network Quantization*. arXiv:2106.08295.
- Gholami, A., et al. (2021). *A Survey of Quantization Methods for Efficient Neural Network Inference*. arXiv:2103.13630.
- Reddi, V. J., et al. (2020). *MLPerf Inference Benchmark*. ISCA 2020. (Accuracy targets at 99% and 99.9% of the reference.)
- Micikevicius, P., et al. (2022). *FP8 Formats for Deep Learning*. arXiv:2209.05433.
- Kumar, T., et al. (2024). *Scaling Laws for Precision*. arXiv:2411.04330.
- Kurtic, E., et al. (2024). *"Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization*. arXiv:2411.02355.
- Dutta, A., et al. (2024). *Accuracy is Not All You Need*. arXiv:2407.09141. (Flips and KL divergence as LLM quantization metrics.)
- Lin, J., et al. (2024). *QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving*. arXiv:2405.04532.
- Qualcomm. (2026). *Qualcomm AI Runtime SDK (QAIRT): QNN HTP Backend, Tools and Migration Guide*. Documentation.
- NVIDIA. (2026). *TensorRT-LLM: Quantization*. Documentation.
