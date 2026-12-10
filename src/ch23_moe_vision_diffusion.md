# Chapter 23: Mixture-of-Experts, Vision, and Diffusion Models

Chapter 22 finished the inventory of a decoder model: its weights, activations,
and growing key–value cache. The same quantization decisions reach workloads
with different structure. A mixture-of-experts model activates only a few
large expert networks for each token; a vision transformer concentrates error
in attention probabilities and normalization channels; a diffusion model runs
one denoiser repeatedly across a sequence of noise levels. These structures
change which tensors need calibration, which kernels determine latency, and
which outputs reveal damage.

This chapter derives those differences from small numerical examples. It
calculates the active and stored work of an MoE layer, shows why routed
calibration can leave some experts without enough observations, and traces
the distribution problems that occur in vision and diffusion models. It ends
with quantized draft models in speculative decoding, where the target model
sets the output quality and the draft model sets how much work verification
saves.

## Mixture-of-Experts Models

A mixture-of-experts (MoE) layer replaces one feed-forward network with a
router and a collection of feed-forward networks called experts. For each
input token, the router scores the experts and selects the top \\(k\\); only
those experts process that token. The model stores all expert weights, while
the token's arithmetic uses only the selected experts. Shared attention and
embedding layers still run for every token.

Consider an illustrative MoE layer with width \\(d=4096\\), intermediate width
\\(d_{\mathrm{ff}}=14336\\), eight experts, and top-2 routing. A SwiGLU expert
has gate and up matrices of shape [\\(d_{\mathrm{ff}},d\\)] and a down matrix
of shape [\\(d,d_{\mathrm{ff}}\\)]. Its weight count is
\\[
3 d d_{\mathrm{ff}} =
3 \times 4096 \times 14336 = 176{,}160{,}768.
\\]
The eight experts therefore store \\(1{,}409{,}286{,}144\\) weights, while a
token uses two experts, or \\(352{,}321{,}536\\) expert weights' worth of
matrix products. This is one quarter of the expert arithmetic, not one
quarter of the model storage: the other six experts still occupy memory.
Ignoring scales and alignment, FP16 stores the expert bank in about 2.82 GB
and INT4 in about 0.70 GB. The active expert weights account for about
0.70 GB of FP16 reads or 0.18 GB of INT4 reads per token at batch one if the
kernel streams each selected weight once.

Group size also affects the true storage cost. With 128 INT4 weights and one
FP16 scale per group, each block stores 64 bytes of codes and 2 bytes of
scale, or 4.125 bits per weight before alignment. The 1.409-billion-weight
bank therefore needs about 0.727 GB, roughly 22 MB more than its packed
four-bit payload alone. A kernel that uses a different group size or stores
zero-points changes this overhead; compare bytes from the encoded file with
the payload estimate before predicting capacity.

The active count predicts compute; the stored count predicts capacity. At
batch-one decode, selected expert weights are read for a small number of
tokens, so reducing expert bytes with group-wise INT4 can continue to help
after a dense layer has crossed its compute-bound threshold. The gain depends
on the expert kernel: unpacking, scale loads, and small matrix tiles consume
time that a dense GEMM can amortize over many rows. Chapter 20's weight-only
trade-off therefore applies per expert, with the token count reaching each
expert replacing the dense batch size.

### Calibration Coverage and Router Stability

Calibration starvation occurs when the routed calibration set supplies too
few input vectors to estimate one expert's quantization parameters. The total
number of prompts does not reveal this problem; the relevant count is the
number of token assignments to each expert. With \\(T\\) tokens, \\(E\\) experts,
and top-\\(k\\) routing, balanced routing gives \\(Tk/E\\) token assignments per
expert. Real routing is skewed, so some experts can receive far fewer.

For 512 tokens, eight experts, and top-2 routing, there are 1,024 assignments
and a balanced average of 128 per expert. The following counts are an
illustrative skewed route, not a model measurement; Table 23.1 lists them.

| Expert | Routed calibration tokens |
|---|---:|
| 1 | 320 |
| 2 | 224 |
| 3 | 160 |
| 4 | 128 |
| 5 | 96 |
| 6 | 64 |
| 7 | 24 |
| 8 | 8 |

*Table 23.1 — An illustrative assignment histogram for 512 tokens routed to two of eight experts.*

The counts sum to 1,024. The last expert sees only eight activation vectors.
For a 4,096-feature input, its uncentered second-moment matrix
\\(H=X^\top X\\) has rank at most eight, because \\(X\\) has only eight rows.
That matrix has at least 4,088 zero singular values before damping. An
output-aware method that depends on \\(H^{-1}\\), such as GPTQ, cannot infer
the missing directions from this calibration sample; damping makes the
calculation finite but does not create observations. A small calibration
loss for the first experts therefore says nothing about the starved expert.
Chapter 21 discusses the same rank-deficiency risk when sparse expert routing
leaves too few calibration rows for GPTQ.

Listing 23.1 verifies the rank limit without constructing the full
4,096-by-4,096 second-moment matrix.

```python
import numpy as np

counts = np.array([320, 224, 160, 128, 96, 64, 24, 8])
features = 4096
starved_rows = int(counts[-1])
rng = np.random.default_rng(23)
inputs = rng.standard_normal((starved_rows, features))
rank = np.linalg.matrix_rank(inputs)
print(f"assignments={counts.sum()}, rank={rank}, nullity={features-rank}")
assert counts.sum() == 512 * 2
assert rank <= starved_rows
assert features - rank >= features - starved_rows
```

*Listing 23.1 — Check the upper bound on the rank of a starved expert's second-moment matrix. Full code: `code/ch23/moe_calibration_coverage.py`.*

Use routed token counts and per-expert reconstruction error as separate
checks. Collect prompts from each deployment domain, run the real router,
and continue sampling until per-expert reconstruction error and scale
estimates stabilize across held-out subsets. For output-aware methods, inspect
the damped second-moment spectrum as well as the scalar condition number:
damping limits the inverse but does not restore unobserved directions. A
forced-routing pass can exercise an expert, but its vectors do not follow
the model's natural routing distribution; treat it as a diagnostic or
supplement, not as a replacement for routed in-domain data. When rare
experts remain under-sampled, use a more stable per-channel baseline,
increase damping, or preserve those experts at higher precision. EAQuant
studies balanced expert calibration and routing consistency; GEMQ allocates
expert precision under a model-wide budget and adapts the router after
quantization.

Calibration balance has two distinct meanings. Increasing sample count for
a rare expert improves the estimate of that expert's own weights; replaying
the same few vectors many times does not add independent directions. Balancing
the number of vectors across experts improves coverage, but it can overweight
rare routes relative to production. Keep the naturally routed held-out set
for final quality evaluation, and use balanced or stratified samples only to
fit the quantizer. Report both the natural-route and balanced-set error so
the fitting objective stays visible.

The router can also adapt to quantized experts. A small router update may
redirect a token toward an expert whose quantized weights preserve that
token's output better, but it changes the route distribution that produced
the calibration data. After such an update, rerun the coverage count and
calibration checks; otherwise a previously well-covered expert may become
starved. Compare router adaptation against a frozen-router baseline on the
same prompts and record both task score and assignment changes.

Router precision has a separate failure path. The router maps a token
representation to one score per expert, and a top-\\(k\\) decision changes
discontinuously when two scores exchange order. Let the gap between the
\\(k\\)-th and \\((k+1)\\)-th scores be \\(m\\), and suppose quantization changes
each score by at most \\(\delta\\). The selected set is guaranteed to remain
unchanged when \\(m>2\delta\\): the lower selected score can fall by \\(\delta\\)
while the highest unselected score rises by \\(\delta\\). When the gap is
smaller, a tiny score error can send the token through different expert
weights and change the downstream activation. Keep the router in BF16 or
FP16 for the first deployment, then measure routing agreement and end-to-end
quality before testing a lower precision.

Router agreement is not a substitute for output evaluation. Two experts can
produce similar outputs, so a changed route can have negligible effect; a
single route change can also alter later token generation. Record the
fraction of tokens whose selected expert set changes, the score margin at
the top-\\(k\\) boundary, per-expert activation counts, and output error after
the full layer. If the expert assignments match but layer output error rises,
the expert weights or their activation scales need attention. If assignment
changes concentrate in low-margin tokens, retain router precision before
raising the precision of every expert.

Routing statistics can shift between domains and even between layers. A
calibration set dominated by general prose may rarely select an expert that
handles code, a language, or a particular subject area. Keep per-domain
assignment histograms and evaluate quality on each domain; if only one
domain underperforms, add its naturally routed tokens to calibration before
raising precision across the full expert bank.

For a selected set \\(S(x)\\), the layer output is
\\(y=\sum_{e\in S(x)}g_e(x)f_e(x)\\), where \\(g_e\\) is the router's normalized
weight and \\(f_e\\) is the output of expert \\(e\\). If the route is unchanged,
expert quantization contributes approximately
\\(\sum_e g_e\eta_e\\), where \\(\eta_e\\) is that expert's output error. A small
error in a low-weight expert can therefore matter less than the same error
in a dominant expert; a route change replaces \\(f_e(x)\\) with a different
expert output and is not captured by that fixed-route sum. This decomposition
separates gate error from expert reconstruction error in layer-level tests.

### Grouped Expert Computation

The router creates a variable number of token rows for each expert. A
dispatcher groups rows by expert, runs the expert matrices, multiplies each
output by its router weight, and returns the weighted results to the original
token order. A grouped GEMM applies one matrix-multiplication kernel to
several expert matrices with separate row counts and scale metadata. It
reduces launch overhead and lets the implementation combine small token
groups, while preserving each expert's own weights and quantization scales.

For batch size \\(B\\), top-\\(k\\) routing, and \\(E\\) balanced experts, the
average row count per expert is \\(Bk/E\\). With \\(B=1\\), \\(k=2\\), and \\(E=8\\),
the mean is 0.25 rows per expert; two experts receive a row and six receive
none on that decode step. At \\(B=32\\), the mean rises to eight rows. The
larger batch amortizes scale loads and improves matrix-tile utilization, but
it adds queueing latency and can change which experts are hot. Grouped GEMM
does not make the single-token case dense: its schedule must avoid padding
every tiny expert group to a large tile.

Low-bit expert weights add scale and packing metadata to this schedule.
Group boundaries should match the kernel's K tiles, and scale loads should
be coalesced with the corresponding packed weights. A kernel that dequantizes
each expert into a separate temporary tensor pays an extra write and read;
fused unpack-and-multiply keeps the weight traffic lower. Profile dispatch,
grouped GEMM, and combine separately at the production batch and routing
distribution. Aggregate throughput can hide an expert whose small group
spends most of its time on padding or dispatch.

Expert frequency and expert sensitivity answer different questions. Routing
frequency estimates how often a weight bank is used; sensitivity estimates
how much quantizing it changes the model output. A frequent expert can be
robust, and a rare expert can be critical on a narrow domain. Start with one
format per expert, compare per-expert reconstruction and task loss, and then
spend extra bits where measured sensitivity justifies their storage cost.
Recent mixed-precision MoE work explores global expert budgets and adaptive
precision, but its reported quality and speed depend on the model, router,
calibration data, and serving kernel.

Multi-GPU serving adds communication between the router and the expert
devices. Expert parallelism places different expert weights on different
devices; dispatch sends each token activation and its routing metadata to
the device that owns the selected expert, then combines the returned partial
outputs. Low-bit weights reduce storage and memory traffic on each device,
while activation quantization can also reduce dispatch bytes if the receiving
kernel accepts that format. Quantizing the activation without including its
scale and routing metadata in the communication path can add conversion
work or change the expert input. Profile the all-to-all dispatch and combine
alongside grouped GEMM; a faster local matrix multiplication does not prove a
faster distributed MoE layer.

### Allocate Bits to Experts

A simple storage budget shows how expert-wise precision changes the model
footprint. The eight illustrative experts above contain about 1.409 billion
weights. At four bits per weight they occupy about 0.705 GB before scales
and alignment. Raising two experts from INT4 to INT8 adds
\\(2 \times 176.16\text{M} \times 4/8 = 176.16\\) MB, for about 0.881 GB
total. That is a 25% increase over the all-INT4 expert bank, while the bank
still uses about 31% of its FP16 storage. This arithmetic prices the format
only; a real target also stores per-group scales and may pad each expert's
dimensions to a kernel tile.

The two experts to promote should come from measurements, not simply from
their router counts. A practical allocation pass measures each expert's
output error at candidate bit widths, then evaluates the complete model
under a storage budget. If \\(\Delta L_{e,b}\\) is the task-loss increase for
expert \\(e\\) at bit width \\(b\\), and \\(C_{e,b}\\) is its encoded storage, the
offline choice can be written as minimizing the sum of loss increases
subject to \\(\sum_e C_{e,b_e}\leq C_{\max}\\). The loss terms interact because
tokens can pass through several layers and routes can change after
quantization; test the final allocation with the actual router and full
evaluation set.

Load frequency can still influence the serving allocation when capacity
resides in host memory or experts are prefetched. A hot expert benefits from
being resident or from a faster format because it appears on many decode
steps; a cold expert can remain compressed or be loaded on demand. That
runtime policy is separate from task sensitivity. DynaExq, for example,
studies dynamic precision assignment under a single-GPU memory budget; its
reported results are specific to its models and serving setup. Keep the
offline quality budget and the online residency policy as two explicit
constraints rather than treating hotness as a proxy for accuracy.

## Vision Transformers

A vision transformer (ViT) treats image patches as a token sequence. ViT-B/16
uses 16-by-16 patches, a 768-wide embedding, 12 attention heads, and 12
encoder blocks; a 224-by-224 image contributes 196 patch tokens plus a
classification token. Each block applies attention and an MLP to all tokens.
Unlike a convolutional network with bounded ReLU activations, a ViT includes
LayerNorm outputs, attention probabilities, and GELU outputs whose channels
can have very different ranges.

The post-softmax distribution illustrates why one activation scale can waste
codes. Suppose one attention row has a largest probability of 0.8 and many
probabilities near 0.02. An illustrative unsigned 8-bit uniform grid over
[0, 0.8] has step \\(S=0.8/255\approx0.00314\\); a probability of 0.02 receives
about 6.4 steps. A grid chosen from a larger outlier range, or a signed
symmetric grid, spends still fewer useful codes on the small probabilities.
Errors in these entries change the weighted sum of value vectors, so
calibration should measure attention output error as well as local
probability error.

The attention tensor makes the observation concrete. For one image, each
head produces a [197, 197] probability matrix; the 12 heads contain
\\(12\times197^2=465{,}708\\) probabilities per block. The quantized
probabilities multiply the corresponding value vectors, so a small error
repeated across heads can perturb every output token. Compare the output of
the entire attention operation, not just the accuracy of one isolated row.
The CLS token attends to the patch tokens in the same matrix, so a
head-specific error can affect the final classifier even when most patch
outputs look similar.

PTQ4ViT uses twin uniform quantization for activation distributions such as
post-softmax and post-GELU, then selects scales with a Hessian-guided metric
that better reflects task loss than local reconstruction alone. RepQ-ViT
addresses two different distributions: it begins with channel-wise scales
for post-LayerNorm activations and reparameterizes them into hardware-friendly
layer-wise scales by folding the factors into LayerNorm and the next
projection; for post-softmax values it uses a logarithmic grid that assigns
more resolution near zero. These methods preserve simple inference kernels
by moving some scale work into model parameters.

For a ViT, calibrate the whole path from patch embedding through the
classification head. Record per-channel LayerNorm ranges, attention
probability histograms, GELU tails, and the error after each attention and
MLP residual add. A small classification set can miss image domains with
different resolution, color statistics, or object scale; use held-out images
from each deployment domain. Compare top-1 accuracy and class-margin changes,
and inspect per-layer output error when a global metric hides a failure.

The useful transfer from CNN quantization is the mechanics of PTQ: freeze the
graph, collect calibration data, choose scales, and compare the quantized
output with the reference. The activation assumptions do not transfer
unchanged. ReLU clipping does not describe softmax probabilities or
post-LayerNorm channel variation, and a scale that minimizes tensor MSE need
not minimize attention-output or classification error. Keep softmax and
normalization in higher precision when the target's low-precision path does
not preserve their outputs within the measured budget.

Resolution is part of the quantization workload. At 224 pixels, ViT-B/16
uses 197 tokens; at 384 pixels it uses \\(24^2+1=577\\). Each attention head
then has \\(577^2=332{,}929\\) scores instead of \\(197^2=38{,}809\\), about
8.6 times as many. Larger images expose more patches and alter the
normalization and attention distributions, so calibration at one resolution
does not certify another. Include every deployed resolution and aspect-ratio
path in the calibration and test sets, or compile separate encodings for
each supported shape.

The ViT evaluation set should preserve the image preprocessing path as well
as the labels. Resize and crop rules change patch content; a different
interpolation kernel can change the first projection's range before any
transformer block runs. Compare preprocessing outputs and floating-point
logits first, then compare quantized logits and per-class margins. This
separates input-pipeline differences from losses caused by LayerNorm,
attention, or the classifier head.

The class margin is the difference between the largest and second-largest
class logits. When a quantized model changes that margin's sign, the
predicted class changes; a large reduction that stays positive still signals
less robustness to input perturbations. Track margin changes alongside
top-1 accuracy, especially for images whose reference margin is small.
Calibration should also cover patch embeddings and the classifier head,
because a model can preserve internal block outputs and still perturb the
final decision at the last projection.

## Diffusion Models

A diffusion model generates an image through repeated denoising steps. At
each timestep \\(t\\), a denoiser predicts noise or a related update from the
current latent, the timestep embedding, and often text conditioning. The
latent distribution changes as noise is removed, so the same activation
tensor can have different ranges at early, middle, and late steps. A
calibration set from one timestep can therefore choose scales that clip
another step or waste resolution across most of the schedule.

Consider a denoising network with 1,000 scheduled steps. In an illustrative
layer, assume the activation maximum is 2.0 early, 5.0 in the middle, and
3.0 late. A single symmetric INT8 scale covering the full schedule uses
\\(S=5/127\approx0.0394\\). At the early step, the maximum occupies only about
51 codes; calibrating only to the early maximum would set \\(S=2/127\\) and
clip the middle maximum by 3.0. The full-range scale avoids that clipping
but gives the early-step values 2.5 times fewer codes per unit magnitude.
These numbers are illustrative; measure actual activation histograms over
the scheduler and prompts used in deployment.

Q-Diffusion addresses this shift with timestep-aware calibration: it samples
intermediate timesteps to represent the denoiser's activation distributions,
and treats shortcut concatenations separately when their branches have
different distributions. A practical calibration pass bins the schedule,
captures activations at representative steps in each bin, and chooses either
a shared scale or a small number of timestep-group scales. More scale groups
improve local resolution but add scale metadata and runtime selection. The
best grouping is the coarsest one whose end-to-end image quality stays within
the application budget.

The schedule determines whether timestep scales can run efficiently. A
fixed inference schedule lets a runtime index a small scale table by step;
an interactive schedule with arbitrary step counts may require one shared
scale or an explicit scale-selection operator. Per-timestep activation
quantization can recover resolution, but it does not mean weights need a
different encoding at every step. Keep weight encodings static unless the
deployment has a concrete mechanism for switching them without repacking
the denoiser.

Calibration should cover prompt types as well as timesteps. Text conditioning
changes cross-attention inputs, and classifier-free guidance often evaluates
conditional and unconditional branches with distinct activations. Capture
both branches at early, middle, and late steps. If memory limits prevent
storing every activation, stream range and percentile summaries per layer
and timestep bin; retain a held-out prompt set for choosing the bin count.
The calibration objective should compare denoiser outputs or final image
quality, because matching local ranges alone cannot show whether a scale
change alters the sample.

Choose the number of bins as a measured trade-off. Start with one shared
activation scale, then divide the schedule into a few contiguous groups and
compare denoiser error and final quality on held-out prompts. Add a boundary
where adjacent groups show a persistent range or output-error change; avoid
one scale per step unless its quality gain pays for the runtime selection and
metadata. For a fixed 1,000-step schedule, a 32-entry table requires only 32
scale choices per activation tensor, but the kernel still needs a reliable
step-to-entry mapping. Validate the first and last step in every bin because
those endpoints see the largest change hidden by a shared scale.

Some samplers skip or repeat nominal training timesteps. Calibrate using the
actual inference schedule, not merely the denoiser's training timestep IDs.
When the scheduler rescales its input or changes the prediction parameterization
(for example, noise prediction versus velocity prediction), that transform
changes the activation ranges and should be part of the calibration graph.
A schedule change therefore triggers a scale validation even when the
checkpoint weights and bit widths remain unchanged.

Classifier-free guidance combines unconditional and conditional noise
predictions as
\\[
\epsilon_{\mathrm{guided}} =
\epsilon_{\mathrm{uncond}}+
w(\epsilon_{\mathrm{cond}}-\epsilon_{\mathrm{uncond}}),
\\]
where \\(w\\) is the guidance scale. If quantization adds errors \\(e_u\\) and
\\(e_c\\) to those two predictions, the guided error is
\\(e_u+w(e_c-e_u)\\). For \\(w=7\\) and illustrative errors \\(e_u=0.01\\) and
\\(e_c=-0.01\\), the result is 0.01 + 7(-0.02) = -0.13, thirteen times the
magnitude of either branch error. This worst-case direction shows why a
denoiser's local MSE does not fully predict image quality at high guidance.
Evaluate the guided output at the deployed prompt, guidance scale, scheduler,
and number of steps.

Quantization error also feeds the next denoising step. If \\(z_t\\) is the
current latent and the scheduler computes \\(z_{t-1}=F_t(z_t,\epsilon_t)\\),
the quantized denoiser adds an error to \\(\epsilon_t\\), which changes
\\(z_{t-1}\\) and therefore the input distribution at step \\(t-1\\). Errors
from consecutive steps need not cancel or remain independent. Compare
intermediate latents at fixed steps to locate the first divergence, then
compare final images; a single final metric cannot distinguish a bad
activation scale from later amplification by the sampler.

At four-bit weights and activations, activation outliers can make a single
uniform grid too coarse. SVDQuant shifts activation outliers into weights,
then represents the concentrated weight component with a higher-precision
low-rank branch while the remaining weights use a low-bit branch. The method
trades one difficult low-bit matrix for a quantized matrix plus a smaller
correction; the extra branch needs a fused kernel to preserve the intended
latency and memory gain. Q-Diffusion and SVDQuant target different regimes:
the first corrects timestep and shortcut distribution mismatch in PTQ, while
the second introduces a low-rank path for more aggressive four-bit
quantization.

Measure generated quality with a fixed prompt set and identical seeds, then
report both a distribution-level metric and human- or task-based review when
the application depends on semantic content. Fréchet Inception Distance
(FID) compares feature distributions across image sets; it does not guarantee
that a particular prompt remains faithful. For text-conditioned generation,
also measure prompt alignment and inspect failure cases across the denoising
schedule. A quantized model that matches average FID can still lose fine
details or fail on a rare prompt category.

Use paired prompts and random seeds when comparing formats. For each prompt,
run the same sampler, guidance, and seed on the reference and quantized
models; this controls much of the variation from initial noise. Report the
mean and spread of FID or another set-level score across repeated samples,
and include prompt-alignment or task-specific measurements where they matter.
Keep individual images for review because aggregate feature scores can hide
an occasional semantic failure. A faster model that changes the subject,
misses a requested object, or loses text legibility has not met an output
quality target even if its average score is close.

## Quantized Drafts in Speculative Decoding

Speculative decoding uses a small draft model to propose several tokens and
a larger target model to verify them together. The target's verification rule
preserves the target distribution; draft quality changes the fraction of
proposals accepted and therefore the speed, not the intended target output.
A quantized draft can reduce its memory footprint and draft latency, but
distribution mismatch with the target can reduce acceptance.

Let \\(k\\) be the number of proposed tokens, \\(\alpha\\) the measured
probability that a proposed token passes verification, and \\(c\\) the draft
cost per token as a fraction of one target-token step. Under a constant
acceptance approximation, a verification round returns an expected
\\[
1+\alpha+\alpha^2+\cdots+\alpha^k
=\frac{1-\alpha^{k+1}}{1-\alpha}
\\]
tokens, including the target's next token after a rejection or after all
proposals pass. The round costs approximately \\(1+ck\\) target-step units, so
its approximate speedup over target-only decoding is
\\[
\frac{1-\alpha^{k+1}}{(1-\alpha)(1+ck)}.
\\]
For \\(k=4\\), \\(\alpha=0.8\\), and \\(c=0.25\\), the expected tokens per round
are 3.3616 and the cost is 2, giving a speedup estimate of 1.68. This model
ignores batching, KV-cache traffic, verification kernel shape, and changes
in acceptance over the sequence; measure end-to-end latency before choosing
the draft format.

The quantization target matters. Quantizing only draft weights leaves the
target verifier unchanged; quantizing the target can alter its distribution
and changes the behavior the draft should approximate. A smaller draft
trained or calibrated against the quantized target may achieve higher
acceptance than a larger draft trained against a different reference, but
the comparison must use the same tokenizer, chat template, context, and
sampling rule. Record draft latency, target verification latency, accepted
tokens per round, and total memory for both models and caches.

For sampling, the verifier uses the draft distribution to decide which
proposals to accept and how to correct a rejection; this correction preserves
the target distribution. Replacing the draft with a quantized approximation
changes the acceptance probability, but it does not authorize accepting a
token merely because the draft chose it. Greedy verification has a different
rule from sampled verification, so use the implementation's documented
algorithm and check its output against target-only decoding. Quantizing the
target as well changes the reference distribution itself; state whether the
product's quality target is the original model or the quantized target.

Acceptance rate alone can overstate the benefit. The draft's cost grows with
\\(k\\), and a slow draft can erase the saved target work even when most
proposals pass. At short contexts, target and draft startup costs can
dominate; at long contexts, both KV caches consume memory. Quantize the
draft only while it remains fast enough to propose tokens and accurate
enough to pass verification. Preserve the target's validation suite and
compare generated sequences under the target's exact decoding rule.

Acceptance varies with prefix length and prompt domain, so a single
\\(\alpha\\) is an average for one workload, not a model constant. With
position-dependent acceptance probabilities \\(\alpha_1,\ldots,\alpha_k\\),
the expected returned-token count is
\\(1+\alpha_1+\alpha_1\alpha_2+\cdots+\prod_{i=1}^{k}\alpha_i\\). Measure
acceptance by proposal position and context length before selecting \\(k\\);
the fastest draft window for short code prompts can differ from the best
window for long prose or reasoning prompts.

## Summary

MoE quantization separates stored expert capacity from active expert
arithmetic. Routed calibration counts reveal starvation that an aggregate
sample size hides, router margins predict which top-\\(k\\) decisions can flip,
and grouped GEMM performance depends on the token rows that reach each
expert. Measure routing, per-expert error, and dispatch cost alongside model
quality before assigning mixed precision.

Vision transformers need calibration for post-LayerNorm channels,
post-softmax probabilities, and GELU tails; diffusion models need
representative timesteps and evaluation at the deployed guidance scale.
Speculative decoding adds a separate systems metric: a quantized draft is
useful when the reduction in draft cost outweighs any loss in accepted
proposals. Chapter 24 combines these workload-specific checks with the
book's general strategy procedure.
Across the three workloads, compare latency and model-level quality at the
served batch, resolution, prompt domain, and schedule; tensor-level MSE alone
cannot identify a deployment-ready format.
Record the runtime release and kernel path with each result, because the same
nominal bit width can follow different execution paths across releases.

## Further Reading

- Yuan, Z., Xue, C., Chen, Y., Wu, Q., and Sun, G. (2022). *PTQ4ViT:
  Post-Training Quantization for Vision Transformers with Twin Uniform
  Quantization*. arXiv:2111.12293.
- Li, Z., Xiao, J., Yang, L., and Gu, Q. (2023). *RepQ-ViT: Scale
  Reparameterization for Post-Training Quantization of Vision Transformers*.
  arXiv:2212.08254.
- Li, X., Liu, Y., Lian, L., Yang, H., Dong, Z., Kang, D., Zhang, S., and
  Keutzer, K. (2023). *Q-Diffusion: Quantizing Diffusion Models*. ICCV 2023.
- Li, M., Lin, Y., Zhang, Z., Cai, T., Li, X., Guo, J., Xie, E., Meng, C.,
  Zhu, J.-Y., and Han, S. (2024). *SVDQuant: Absorbing Outliers by Low-Rank
  Components for 4-Bit Diffusion Models*. arXiv:2411.05007.
- Leviathan, Y., Kalman, M., and Matias, Y. (2023). *Fast Inference from
  Transformers via Speculative Decoding*. ICML 2023.
- Chu, K., Xiang, D., Shen, Z., Yang, Y., Liu, Z., and Zhang, W. (2025).
  *Dynamic Expert Quantization for Scalable Mixture-of-Experts Inference*.
  arXiv:2511.15015.
- Fu, Z., Ding, N., Han, K., Yu, X., Li, X., Chen, X., Tang, Y., and Wang, Y.
  (2025). *EAQuant: Enhancing Post-Training Quantization for MoE Models via
  Expert-Aware Optimization*. arXiv:2506.13329.
- Deng, J., Wang, S., Wang, D., Liu, Z., Chen, T., Yang, H., and Hu, J.
  (2026). *GEMQ: Global Expert-Level Mixed-Precision Quantization for MoE
  LLMs*. arXiv:2605.23078.
