# Chapter 17: Transformer Anatomy and Quantization Challenges

Chapter 16 closed Part III with a canonical failure taxonomy and a diagnostic order. Every pattern in it was derived on networks whose activations stay compact: convolutional networks and small feedforward models, where post-training quantization to INT8 typically costs well under one point of accuracy. Large transformers break that expectation. A Llama-class model quantized with the per-tensor static recipe of Chapter 13 can lose most of its quality, and the diagnosis from Chapter 16 points to the same few causes in almost every layer: Resolution Collapse from a handful of activation channels, and Tail Clipping when the range is narrowed to protect everything else.

The decoder layer exposes where the difficulty comes from: a few activation channels dominate the range, while attention and gated nonlinearities add operations that do not look like ordinary linear layers. The running example follows those tensors through prefill, decode, the output head, and the quantization choices used in the next three chapters.

## A Transformer Primer for Quantization

### The Running Example

Part IV uses one layer throughout: a Llama-style decoder layer of a 7B/8B-class model. Its hidden size is 4096, it has 32 layers, 32 query heads, and 8 key/value heads. A head is one channel slice of the projection output: query heads form attention weights, while key/value heads supply the vectors those weights combine. Each head processes 128 channels, called the head dimension \\(d_h\\); each group of four query heads shares one key/value head. The MLP intermediate size is 14,336. The baseline datatype is BF16 (or FP16). These are the dimensions of Llama-3-8B, and every number in Part IV that refers to "the running example" uses them.

A transformer processes a sequence of tokens. Each token is first mapped to a vector of length \\(d\\) by an embedding lookup. The sequence of these vectors, a matrix of shape [tokens, 4096], is the **residual stream**. Each of the 32 layers reads the residual stream, computes an update, and adds the update back. Layers only add to the stream, so a value written into it by layer 3 is still present at layer 30 unless a later layer writes the opposite value. This additive structure matters for quantization: a large value that enters the stream early persists through every subsequent layer.

```text
 residual stream h  [T, 4096]
   |
   +---------------------------+
   |                           |
   |                   RMSNorm (gamma_1)
   |                           |  X  [T, 4096]
   |             +-------------+-------------+
   |          q_proj        k_proj        v_proj
   |         [4096,4096]   [1024,4096]   [1024,4096]
   |             |             |             |
   |          Q [T,32x128]  K [T,8x128]   V [T,8x128]
   |             +---- A = Q K^T / sqrt(d) (per head)
   |                    P = softmax(A)
   |                    O = P V  -------------+
   |                                          |
   |                                    o_proj [4096,4096]
   +<------------------- add -----------------+
   |
   +---------------------------+
   |                   RMSNorm (gamma_2)
   |                           |  X  [T, 4096]
   |                 +---------+---------+
   |             gate_proj            up_proj
   |           [14336,4096]        [14336,4096]
   |                 |                   |
   |              SiLU(.)  --- (*) ------+   elementwise product
   |                           |  [T, 14336]
   |                      down_proj [4096,14336]
   +<------------------- add --+
   |
 residual stream to next layer
   |  (repeat 32 layers)
 final RMSNorm -> LM head [128256,4096] -> logits [128256]
                                      -> softmax -> next-token probabilities
```

*Figure 17.1 — One Llama-style decoder layer of the running example. Weight shapes are [out, in]; T is the number of tokens in the current step.*

Figure 17.1 shows the two halves of one layer and the model's output path. Each half normalizes the stream, runs one or more linear layers, and adds its result back. Every linear layer computes \\(Y = XW^\top\\) with \\(W\\) shaped [out, in], the convention of Appendix C. After the final layer, a final RMSNorm feeds the language-model head (LM head), the output matrix shaped [vocabulary, hidden size]. For the running example it is [128256,4096]. On the last token, the LM head produces one score per vocabulary entry; each score is a **logit**, and the next-token softmax converts the logits \\(z\\) to probabilities \\(\mathrm{softmax}(z)_i = e^{z_i}/\sum_j e^{z_j}\\). The seven weight matrices hold 218,103,808 parameters per layer, so the 32 layers hold about 6.98 billion; the embedding and output matrices add about 1.05 billion, giving the "8B" of the model name.

### MoE and MLA Variants

A **mixture-of-experts (MoE)** layer replaces one dense MLP with a router and several expert MLPs. For each token, the router scores the experts and sends the token to its top \\(k\\); a shared expert may also process every token. DeepSeek-V3 has 256 routed experts, selects 8 per token, and includes a shared expert. Its expert matrices account for more than 90% of the model's parameters, but only the selected experts run for each token (DeepSeek-AI, 2024). With 128 tokens in a batch, top-8 routing distributes about \\(128\\times8/256=4\\) tokens per expert on average. Those small expert batches reuse each weight only a few times, so expert GEMMs can remain memory-bound; grouped GEMM batches work from multiple experts into larger launches. Calibration also needs routed examples for every expert, and a low-precision router can change which expert receives a token.

**Multi-head Latent Attention (MLA)** changes the KV cache. It projects keys and values into a shared compressed latent and caches that latent, plus a smaller positional key, instead of full per-head keys and values. The DeepSeek-V3 configuration stores 512 latent values and 64 positional-key values per token and layer; Chapter 22 derives the cache size and its quantization implications (DeepSeek-AI, 2024).

### Normalization: LayerNorm and RMSNorm

Each half of the layer begins with a normalization. **LayerNorm** takes one token's vector \\(x \in \mathbb{R}^d\\), subtracts its mean, divides by its standard deviation, and applies a learned per-channel gain \\(\gamma\\) and offset \\(\beta\\). Output channel \\(j\\) is

\\[
y_j = \gamma_j \, \frac{x_j - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_j, \qquad \mu = \frac{1}{d}\sum_{k} x_k, \quad \sigma^2 = \frac{1}{d}\sum_k (x_k - \mu)^2 .
\\]

The statistics \\(\mu\\) and \\(\sigma\\) are computed **per token, across the channels** of that token. In the [tokens, channels] layout of Figure 17.1, LayerNorm normalizes each row and leaves the relative sizes of the channels within that row intact: if channel \\(j\\) is large relative to the other channels of a token, it stays large after the row is normalized, and it stays large for every token where that pattern recurs. The gain \\(\gamma\\) then multiplies channel \\(j\\) of every token by the same learned number. A large \\(\gamma_j\\) produces a channel that is large for all tokens.

**RMSNorm**, used by Llama, Mistral, Qwen and most current decoder models, drops the mean subtraction and the offset:

\\[
y_j = \gamma_j \, \frac{x_j}{\sqrt{\frac{1}{d}\sum_k x_k^2 + \epsilon}} .
\\]

Here \\(y = \mathrm{RMSNorm}(x)\\). It is cheaper (one reduction per token in place of two) and has the same axis behaviour: per-token statistics, per-channel gain. For quantization the important facts are the two that both norms share. First, the output \\(X\\) of the norm is the input to the next linear layers, so it is the tensor that the activation quantizer sees. Second, \\(\gamma\\) is a per-channel multiplier applied immediately before that quantizer, which makes it a convenient place to fold per-channel scale factors, as Chapter 18 does.

### Attention

The attention half turns the normalized input \\(X\\) into three projections: queries \\(Q = XW_q^\top\\), keys \\(K = XW_k^\top\\) and values \\(V = XW_v^\top\\). The 4096 query channels are split into 32 heads of 128 channels. In the running example the keys and values have only 8 heads of 128 channels, so \\(W_k\\) and \\(W_v\\) are [1024, 4096]. This is **grouped-query attention (GQA)**: each group of four query heads shares one key/value head, which cuts the size of the KV cache by four. Chapter 22 covers GQA and the cache arithmetic.

For one head, attention computes

\\[
A = \frac{Q_h K_g^\top}{\sqrt d}, \qquad
P = \mathrm{softmax}(A), \qquad O_h = P\,V_g .
\\]

Here \\(A\\) is the attention-logit matrix, \\(g\\) is the key/value head shared by query head \\(h\\), and softmax runs along each row of \\(A\\). The equation uses \\(d=d_h=128\\), the head dimension. For a row vector \\(a\\), \\(\mathrm{softmax}(a)_i=e^{a_i}/\sum_j e^{a_j}\\). Dividing by \\(\\sqrt d\\) keeps dot-product variance near one when query and key components have unit variance; without it, the variance grows with \\(d\\) and softmax becomes sharply peaked. Row \\(i\\) of \\(P\\) is a probability distribution saying how much token \\(i\\) draws from each earlier token, and \\(O_h\\) is the corresponding weighted average of value vectors. A causal mask restricts token \\(i\\) to tokens \\(0\\) to \\(i\\). The 32 head outputs are concatenated into a [T, 4096] tensor and projected by \\(W_o\\) (the o_proj layer).

Two of these products, \\(QK^\top\\) and \\(PV\\), multiply two activation tensors. Neither operand is a weight that can be quantized offline. Section "Quantizing the Attention Matmuls" returns to this.

### The MLP

The second half is the MLP. Llama-style models use the **SwiGLU** form:

\\[
\mathrm{MLP}(X) = \big(\mathrm{SiLU}(XW_{\text{gate}}^\top) \odot XW_{\text{up}}^\top\big)\, W_{\text{down}}^\top, \qquad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}} ,
\\]

where \\(\odot\\) is elementwise multiplication. The gate and up projections expand 4096 channels to 14,336, and the down projection contracts them back. GPT-style and BERT-style models use the older form \\(\mathrm{GELU}(XW_1^\top)W_2^\top\\), with GELU in place of the gated product. The MLP holds 81% of the layer's parameters (176 million of 218 million), so it dominates weight memory and decode bandwidth.

### Prefill, Decode and the KV Cache

A language model generates text **autoregressively**: it produces one token, appends it to the input, and runs again. Chapter 1 introduced the two phases this creates and their bandwidth arithmetic; here is the full picture at the level of tensors.

**Prefill** processes the whole prompt in one pass. With a 2,048-token prompt, \\(X\\) has shape [2048, 4096] and every linear layer is a GEMM with 2,048 rows. Each weight element read from memory is used 2,048 times, so prefill is compute-bound on any current accelerator. Prefill also computes \\(K\\) and \\(V\\) for every prompt token and stores them in the **KV cache**, a per-layer buffer of keys and values for all tokens seen so far.

**Decode** produces one new token per step. \\(X\\) has shape [1, 4096] (or [batch, 4096] across concurrent requests), every linear layer becomes a GEMV or a thin GEMM, and each weight element is used once per sequence in the batch. At batch size 1 the q_proj layer performs \\(4096^2\\) multiply-accumulates while reading \\(4096^2 \times 2\\) bytes of BF16 weights, about one FLOP per byte, far below the ridge point of Chapter 1's roofline. Decode is memory-bound. The new token's query attends over the cached keys and values of all previous tokens, so decode also reads the whole KV cache every step.

The phase determines which quantization pays off. In decode, shrinking the bytes that must be read (weights and KV cache) speeds the step almost proportionally, while faster arithmetic does little. For long prompts, prefill can become compute-bound, and lower-precision matrix math can speed it up when the accelerator and kernel support it. The notation in the next section makes this distinction explicit.

### Perplexity

Language-model quality after quantization is usually reported as **perplexity** on a held-out text such as WikiText-2. The model assigns a probability \\(p(t_i \mid t_{<i})\\) to each actual next token. Perplexity is the exponential of the mean negative log-likelihood:

\\[
\mathrm{PPL} = \exp\Big(-\frac{1}{N}\sum_{i=1}^{N} \log p(t_i \mid t_{<i})\Big).
\\]

A perplexity of 5.47 means the model is, on average, as uncertain as a uniform choice among 5.47 tokens. Lower is better. Because of the exponential, small differences are meaningful: going from 5.47 to 5.60 (illustrative) raises the mean negative log-likelihood by 0.023 natural-log units, or nats, yet such a gap can affect downstream tasks. Perplexity averages over all tokens and can hide failures on long contexts, reasoning or code. Comparisons require the same tokenizer, context length, stride, and beginning-of-sequence handling; different tokenizers produce different token-level denominators. Evaluations therefore pair perplexity with task accuracy (for example MMLU or GSM8K). Chapter 24 discusses LLM-specific evaluation and failure signals.

## WxAy Notation

LLM quantization schemes are named by the precision of the weights (W) and of the activations (A) that enter the matrix multiplications.

| Scheme | Weights | Activations | GEMM runs in | Main benefit |
|---|---|---|---|---|
| W16A16 | BF16/FP16 | BF16/FP16 | BF16 | baseline |
| W8A16, W4A16 | INT8 / INT4, per-group | BF16 | BF16 after on-the-fly dequantization | weight bytes: decode speed, memory |
| W8A8 (INT8) | INT8, per-channel | INT8, per-token | INT8 tensor cores, INT32 accumulation | prefill throughput, weight bytes |
| W8A8-FP8 | FP8 E4M3 | FP8 E4M3 | FP8 tensor cores | prefill throughput, weight bytes |
| W4A8 | INT4 | INT8 or FP8 | INT8/FP8 after weight unpacking | both, at higher kernel complexity |
| W4A4 | INT4 or FP4 | INT4 or FP4 | 4-bit tensor cores | both, needs outlier removal (Chapter 18) |
*Table 17.1 — Weight and activation precision used by common LLM schemes.*

> **Note:** Mobile NPU toolchains use the same letters for integer activations. On Qualcomm's Hexagon NPU stack, "W4A16" and "W8A16" mean INT4 or INT8 weights with **16-bit integer** activations (UINT16 with an offset by default, Chapter 25), executed on the integer datapath, a different scheme from the GPU's W4A16 with BF16 activations. Chapter 24 compares the two.

Table 17.1 contrasts weight-only and weight-and-activation schemes. **Weight-only** schemes (W4A16, W8A16) keep activations in 16-bit floating point and convert weights back to BF16 inside the kernel; they help the memory-bound decode phase and leave the arithmetic unchanged. Chapters 20 and 21 cover them. **Weight-and-activation** schemes (W8A8, W4A4) run the multiplication itself in low precision; they target compute-bound prefill and must quantize activations, which is where the outliers of the next section live. The KV cache is named separately, for example "W4A16 with an FP8 KV cache" or "KV8" (Chapter 22).

## Where Transformer Outliers Live

### Systematic Outlier Channels

Dettmers et al. (2022) observed **systematic outlier features** in OPT near 6.7 billion parameters: a small set of hidden channels whose activations are tens to hundreds of times larger than the other channels. OPT, BLOOM, and Llama are public decoder-only model families. Later work found outlier channels in models well below one billion parameters and showed that weight decay, dropout, gradient clipping, and gating choices affect their emergence; 6.7 billion is an observation about OPT, not a universal threshold (Ahmadian et al., 2023; Bondarenko et al., 2023). Bondarenko et al. connect outliers to attention heads that learn to make a no-op or partial residual update: pushing softmax logits apart can create extreme values elsewhere in the network. Training recipe therefore matters, and models of the same size can have different outlier patterns; measure a checkpoint before choosing a quantizer. The outliers appear in inputs to the linear layers after normalization (q_proj, k_proj, v_proj, gate_proj, and up_proj), often at recurring channel indices. The input to down_proj, which is the product \\(\mathrm{SiLU}(XW_{\text{gate}}^\top) \odot XW_{\text{up}}^\top\\), carries its own and often larger outliers.

The location matters. The outliers sit in \\(X\\), the input to the linear layer, and they are already present before the multiplication by \\(W\\). Two mechanisms put them there. The residual stream carries channels with large values written by earlier layers, which the norm leaves large relative to the rest of the row, and the norm gain \\(\gamma_j\\) for those channels is often large as well, so it amplifies them further. Because both mechanisms act per channel, the outlier pattern is **channel-local**: it belongs to specific columns of \\(X\\). The model depends on these channels: Dettmers et al. (2022) found that zeroing the few outlier features sharply degrades perplexity. A percentile or KL observer (Chapter 12) that clips them to keep resolution for the other channels therefore removes signal the next layers use, which is why clipping calibration that works for CNNs damages large language models.

The weights are different. The rows and columns of \\(W\\) in the same layers are close to Gaussian, with a maximum-to-typical ratio of a few units. This asymmetry between hard activations and easy weights is the starting point of SmoothQuant in Chapter 18.

### Massive Activations and Attention Sinks

A second, rarer phenomenon sits on top of the channel outliers. Sun et al. (2024) found **massive activations**: a few individual values in the residual stream that are thousands of times larger than the median, located in one or two fixed channels and only at specific tokens, typically the first token of the sequence and the first delimiter such as a period or newline. Their values are nearly independent of the input text. They behave like learned bias terms that the model stores in the residual stream.

Massive activations occur alongside **attention sinks**. Xiao et al. (2024) found that many attention heads place a large fraction of their probability mass on the first token regardless of its content. Bondarenko et al. (2023) connected outlier features to heads that learn to contribute little to the output; the softmax still has to assign its probability mass somewhere. The studies identify related behaviors, not a single cause shared by every model. Streaming and cache-eviction methods therefore test whether a sink token must be retained for their target model.

For quantization, these two effects add a second dimension to the outlier problem. Channel outliers are channel-local and present at every token with varying magnitude. Massive activations are both channel-local and **token-dynamic**: the same channel is ordinary for most tokens and enormous for a few. Any scale that is shared by those few tokens and the rest is either far too wide for the rest or far too narrow for them. Chapter 22 returns to sink tokens, whose keys and values are usually kept at high precision in a quantized cache.

### Measuring Outliers

Before choosing any remedy, measure where the outliers are. The probe in Listing 17.1 hooks the inputs of every linear layer and records, per channel, the maximum magnitude over all calibration tokens, and per token, the maximum over channels. From the per-channel record it computes the **channel outlier ratio** of each layer: the largest channel maximum divided by the median channel maximum. It is a per-channel relative of the outlier ratio \\(\rho = \max\lvert x\rvert / P_{99.9}(\lvert x\rvert)\\) of Chapter 13. The book-wide \\(\rho\\) compares the largest value with the bulk of the values that share one scale; the channel outlier ratio compares the loudest input channel with a typical channel, and that comparison decides how many codes a per-token scale leaves for the ordinary channels.

```python
import torch

def probe_linear_inputs(model, batches):
    stats = {}
    def hook(name):
        def fn(mod, inp, out):
            x = inp[0].detach().flatten(0, -2).float().abs()   # [tokens, in]
            ch, tok = x.amax(0), x.amax(1)
            s = stats.setdefault(name, {"ch": torch.zeros_like(ch), "tok": []})
            s["ch"] = torch.maximum(s["ch"], ch)
            s["tok"].append(tok.cpu())
        return fn
    hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
          if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for b in batches:
            model(b)
    for h in hs:
        h.remove()
    for s in stats.values():
        ch = s["ch"]
        s["ch_ratio"] = (ch.max() / ch.median()).item()
        s["top"] = ch.topk(8).indices.tolist()
    return stats
```

*Listing 17.1 — Per-channel and per-token absmax probe for the inputs of all linear layers. Full code: `code/ch17/outlier_probe.py`.*

Running `python3 code/ch17/outlier_probe.py` builds a scaled-down synthetic decoder layer with planted outliers. Its output shows shared outlier channels for q_proj, k_proj, v_proj, gate_proj and up_proj, channel ratios of about 24, 36 and 185 for the q/k/v, gate/up and down_proj groups, respectively, and the first-token spike in the per-token measurements (Listing 17.1).

## Channel-Local and Token-Dynamic: One Worked Table

Chapter 3 established the range–resolution trade-off, Chapter 6 measured its error, and Chapter 16 named the result Resolution Collapse: one large value widens the range and leaves few codes for the typical values. That arithmetic is the same for a transformer. What is new is the shape of the outliers, and the shape decides which granularity from Chapter 5 can help.

Consider a slice of \\(X\\), the input to q_proj, with four tokens and three channels. Channels a and b are ordinary. Channel o is an outlier channel, and token 0 (the first token) carries a massive activation in it. The values are illustrative; the pattern matches what Listing 17.1 reports on real models.

| Token | \\(x_a\\) | \\(x_b\\) | \\(x_o\\) |
|---|---|---|---|
| t0 (first token) | 0.3 | −0.5 | 62.0 |
| t1 | 0.8 | −1.1 | 18.0 |
| t2 | −0.4 | 1.6 | 41.0 |
| t3 | 1.2 | 0.2 | 2.5 |

Quantize the slice to symmetric INT8 with absmax scaling (\\(S = \max\lvert x\rvert / 127\\)) at three granularities. Per-tensor uses one scale, \\(S = 62/127 = 0.488\\). Per-token uses one scale per row: \\(S = 0.488, 0.142, 0.323, 0.0197\\) for t0 to t3. Per-channel uses one scale per column: \\(S = 0.00945, 0.0126, 0.488\\) for a, b and o. The table gives the INT8 code and the absolute reconstruction error \\(\lvert \hat r - r\rvert\\) of each value.

| Value | Per-tensor code (error) | Per-token code (error) | Per-channel code (error) |
|---|---|---|---|
| t0, \\(x_a = 0.3\\) | 1 (0.188) | 1 (0.188) | 32 (0.002) |
| t0, \\(x_b = -0.5\\) | −1 (0.012) | −1 (0.012) | −40 (0.004) |
| t1, \\(x_a = 0.8\\) | 2 (0.176) | 6 (0.050) | 85 (0.003) |
| t1, \\(x_b = -1.1\\) | −2 (0.124) | −8 (0.034) | −87 (0.004) |
| t2, \\(x_b = 1.6\\) | 3 (0.135) | 5 (0.014) | 127 (0.000) |
| t3, \\(x_a = 1.2\\) | 2 (0.224) | 61 (0.001) | 127 (0.000) |
| t3, \\(x_o = 2.5\\) | 5 (0.059) | 127 (0.000) | 5 (0.059) |
*Table 17.2 — INT8 reconstruction error at three activation granularities.*

Table 17.2 shows three different failure patterns. Per-tensor quantization gives every ordinary value one to three codes, so errors of 0.1 to 0.2 on values of size 1 are typical: this is Resolution Collapse, caused by 1 channel out of 4096. Per-token quantization repairs token t3, which happens to have a small outlier value, but leaves token t0 exactly as bad as per-tensor and leaves t1 and t2 mediocre, because the outlier channel is present in every token: the outliers are channel-local. Per-channel quantization fixes all the ordinary channels, but inside channel o it gives t3's value of 2.5 only 5 codes, because the same channel ranges from 2.5 to 62 across tokens: the outliers are token-dynamic.

Per-channel activation scales also break the axis rule of Chapter 5: a scale must be constant along the reduction dimension of an integer GEMM, and the input channels of \\(X\\) are that dimension. Per-token activation scales and per-output-channel weight scales factor out of the sum and are applied once in the epilogue (Chapter 10); a per-input-channel activation scale would force a rescale inside the inner loop. Production W8A8 therefore uses per-token activations with per-channel weights (Chapter 15 covers the per-token dynamic variant), and the outlier channels have to be dealt with before the activations reach the quantizer. Chapter 19 shows that block-wise scaling along the reduction axis is possible in a different form, by accumulating each block separately.

## LLM.int8(): Mixed-Precision Decomposition

The first method that quantized multi-billion-parameter models to INT8 without loss took the channel-local structure literally. **LLM.int8()** (Dettmers et al., 2022) splits each linear layer into two matrix multiplications at runtime. For a batch of tokens, it finds the input channels \\(\mathcal{O}\\) in which any value exceeds a threshold, 6.0 by default. Those columns of \\(X\\) and the matching columns of \\(W\\) (written with subscript \\(\mathcal{O}\\)) are multiplied in FP16. All other channels are quantized, with per-token scales for \\(X\\) and per-output-channel scales for \\(W\\), and multiplied in INT8:

\\[
Y = X_{\mathcal{O}}\, W_{\mathcal{O}}^\top
+ \mathrm{diag}(S_x)\,\big(q_{x,\bar{\mathcal{O}}}\;
q_{w,\bar{\mathcal{O}}}^\top\big)\,\mathrm{diag}(S_w).
\\]

Here \\(\bar{\mathcal{O}}\\) is the set of channels outside the outlier set, and \\(S_x\\) and \\(S_w\\) are vectors of per-token and per-output-channel dequantization scales. Because the outliers occupy a few fixed channels, \\(\mathcal{O}\\) is small, typically well under 1% of 4096, and almost all of the arithmetic runs in INT8 while the outliers keep full precision. Dettmers et al. reported the method on models up to 175 billion parameters.

The cost is in execution. Each layer needs a runtime scan for outlier columns, a gather of those columns, two separate GEMMs and a scatter-add of their results. On GPUs of its time the decomposed layer ran slower than a plain FP16 layer for most model sizes; its practical value was the halved weight memory. LLM.int8() established the two facts the rest of Part IV builds on: the outliers are few and channel-local, and keeping them in higher precision is sufficient. SmoothQuant and the rotation methods of Chapter 18 achieve the same effect with a single dense INT8 GEMM.

## Quantizing the Attention Matmuls

The linear layers are only part of the arithmetic. During prefill, \\(QK^\top\\) and \\(PV\\) together cost \\(2T^2 \times 4096\\) multiply-accumulates per layer (32 heads of 128 channels; GQA shares keys and values but does not reduce this count), against about \\(218 \times 10^6\\) per token, or \\(218 \times 10^6\, T\\) in total, for the linear layers. The two are equal at \\(T \approx 26{,}600\\) tokens, and causal masking roughly halves the attention cost, so attention matmuls matter for long-context prefill and are a minor share for short prompts. Both products multiply two activations, so neither operand can be calibrated offline as a weight. Both operands are produced by the current input, and the scales must be computed dynamically or calibrated as activations.

For \\(QK^\top\\), each head is a separate GEMM, so scales are naturally per head, and within a head per token for \\(Q\\) (rows of the output) and per token or per channel for \\(K\\). Keys show strong per-channel outliers, a consequence of the same channel structure and of the rotary position embedding (RoPE, which rotates pairs of query and key channels by position-dependent angles; Chapter 22), which is why KV-cache quantization favors per-channel scales for \\(K\\) (Chapter 22). The \\(1/\sqrt d\\) factor folds into the scale of \\(Q\\) at no cost. For \\(PV\\), the left operand is the softmax output, treated in the next subsection, and the right operand is the cached values, usually quantized per token.

Fused attention kernels compute \\(A\\), softmax and \\(PV\\) tile by tile in on-chip memory without writing the full \\(A\\) or \\(P\\) matrices to HBM. FlashAttention-3 describes an FP8 path for both products with block scales on \\(Q\\), \\(K\\) and \\(V\\); Chapter 19 covers the scaling.

### Softmax

The softmax output \\(P\\) is a set of probabilities in \\([0, 1]\\) that sum to one along each row. Because the range is known in advance, an integer runtime uses a fixed grid: UINT8 with zero-point 0 and scale \\(1/256\\), so code \\(q\\) represents \\(q/256\\) and the largest code 255 represents 0.996. No calibration is needed. (A scale of \\(1/255\\), which reaches exactly 1.0, is also common.)

The difficulty is the shape of the distribution. Take one query attending to 8 keys with probabilities \\([0.001, 0.002, 0.005, 0.012, 0.03, 0.15, 0.35, 0.45]\\). On the \\(1/256\\) grid these become codes \\([0, 1, 1, 3, 8, 38, 90, 115]\\). The two largest values are reconstructed to within 0.002, but 0.002 and 0.005 share a code, and 0.001 vanishes. With 8 keys that is a small loss. With long contexts it is decisive: any probability below \\(1/512 \approx 0.00195\\) rounds to zero, and a uniform distribution over 4,096 keys assigns each key only \\(1/4096 = 0.00024\\). Listing 17.2 constructs a reproducible 4,096-key row with one sink holding 77% of the mass and the rest sharing 23% uniformly. UINT8 preserves only the sink's code; the other 23% rounds to zero.

```python
import numpy as np

prob = np.r_[0.77, np.full(4095, 0.23 / 4095)]
code = np.rint(prob * 256).astype(np.uint8)
reconstructed = code / 256
lost = 1.0 - reconstructed.sum()
print(f"nonzero codes: {(code > 0).sum()}")
print(f"retained mass: {reconstructed.sum():.6f}; lost mass: {lost:.6f}")
assert (code > 0).sum() == 1
assert np.isclose(reconstructed.sum(), 197 / 256)
assert np.isclose(lost, 1 - 197 / 256)
```

*Listing 17.2 — UINT8 softmax mass lost on a long row. Full code: `code/ch17/softmax_uint8.py`.*

Uniform grids spend their codes evenly, while softmax outputs are spread over several orders of magnitude, so the mismatch is a Distribution Mismatch in the sense of Chapter 16. Integer-only designs can use log-domain or power-of-two codes for \\(P\\), or retain 16-bit integers. The attention implementations discussed above keep softmax in floating point; an FP8 cast of \\(P\\) retains more relative precision for small probabilities than UINT8.

## Nonlinear Activations: GELU and SiLU

The MLP nonlinearities are elementwise, so they never dominate compute, but their outputs are the inputs of a linear layer and must be quantized. Both are smooth relatives of ReLU with a small negative lobe: SiLU reaches its minimum of −0.278 at \\(z = -1.28\\), and GELU reaches −0.170 at \\(z = -0.75\\). Their outputs are therefore strongly asymmetric, bounded below by a small negative number and unbounded above. A symmetric INT8 grid spends half its codes on the range \\([-\max, 0)\\) where almost nothing lies. An asymmetric grid (Chapter 4) or UINT8 with a zero-point near the bottom fits better.

The function itself is cheap to apply in an integer pipeline. When the input is INT8 and the output is INT8, the whole map from 256 input codes to 256 output codes is a 256-entry lookup table computed once from the input and output scales and zero-points. GPU LLM kernels instead compute SiLU in FP32 inside the epilogue of the gate_proj GEMM, multiply by the up_proj result, and quantize the product once for down_proj.

That product is the hardest activation in the layer. In SwiGLU, \\(\mathrm{SiLU}(XW_{\text{gate}}^\top) \odot XW_{\text{up}}^\top\\) multiplies two independently varying quantities, so its occasional large values are roughly the products of two large values, and the down_proj input routinely shows the highest outlier ratios that Listing 17.1 reports. The 14,336-channel width of this tensor also means it carries the largest activation volume in the layer. Chapter 18 shows why down_proj needs special handling in both smoothing and rotation methods.

## Summary

A Llama-style decoder layer reads a residual stream, normalizes each token with LayerNorm or RMSNorm (per-token statistics, per-channel gain), and passes the result \\(X\\) to seven linear layers: q, k, v and o projections in attention and gate, up and down projections in the SwiGLU MLP. Attention forms the score matrix \\(A=QK^\top/\sqrt d\\), where \\(d\\) is the head dimension, converts it to probabilities \\(P=\mathrm{softmax}(A)\\), and computes \\(PV\\). Long-prompt prefill can become compute-bound; batch-1 decode is memory-bound and reads the KV cache each step. MoE layers route tokens to a small subset of expert MLPs, while MLA compresses the KV cache into a shared latent. The final RMSNorm and LM head produce logits, and the next-token softmax turns them into a probability distribution. Perplexity, the exponential of mean negative log-likelihood, is a first quality check. WxAy notation separates weight-only schemes such as W4A16, which speed up decode, from weight-and-activation schemes such as W8A8, which target prefill.

The activations entering linear layers carry systematic outliers: a few fixed channels can be tens to hundreds of times larger than the rest. Massive activations add extreme values at specific tokens, while attention sinks are a related but distinct behavior. Table 17.2 shows how per-tensor scales collapse ordinary values, per-token scales retain channel outliers, and per-channel scales lose resolution when the same channel varies by token. LLM.int8() preserves outlier channels in FP16 at runtime. Listing 17.2 shows how UINT8 can erase the diffuse probability mass of a long softmax row. GELU and SiLU outputs are asymmetric, and the SwiGLU product feeding down_proj is the hardest activation in the layer.

The obstacle is now well defined: a few input channels of each linear layer hold most of the range, and the INT8 GEMM can only absorb per-token and per-output-channel scales. Chapter 18 removes the obstacle by transforming the layer itself, first by migrating the outlier range from the activations into the weights, then by rotating the channel basis so that no channel stands out.

## Further Reading

- Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.
- Zhang, B., Sennrich, R. (2019). *Root Mean Square Layer Normalization*. arXiv:1910.07467.
- Shazeer, N. (2020). *GLU Variants Improve Transformer*. arXiv:2002.05202.
- Dettmers, T., et al. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS.
- Ahmadian, A., et al. (2023). *Intriguing Properties of Quantization at Scale*. NeurIPS.
- Bondarenko, Y., et al. (2023). *Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing*. NeurIPS.
- Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR.
- Sun, M., et al. (2024). *Massive Activations in Large Language Models*. arXiv:2402.17762.
- DeepSeek-AI. (2024). *DeepSeek-V3 Technical Report*. arXiv:2412.19437.
- Shah, J., et al. (2024). *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. arXiv:2407.08608.
