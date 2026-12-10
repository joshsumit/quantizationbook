# Chapter 22: KV-Cache Quantization

Chapters 20 and 21 compressed the weights: static tensors, quantized once offline, whose error is fixed when the checkpoint is written. LLM inference holds a second large tensor that behaves differently. Every generated token appends its keys and values to a cache, and every later token reads the whole cache back. At long context or high concurrency this cache outgrows the weights, both in memory and in the bytes read per decode step.

This chapter quantizes that cache. It derives the cache size from the attention layout, with the key–value head count that grouped-query attention introduces, and shows where the cache dominates memory and traffic. It then explains why keys and values need different granularity, how rotary position embeddings and attention sinks affect the choice, and how FP8, INT4 and INT2 caches are calibrated, written and read inside paged attention kernels. It closes with a method for evaluating a quantized cache across context lengths. After reading it you will be able to size a cache, pick a KV format and granularity, and test whether the choice holds at the context lengths you serve.

## The KV Cache

Chapter 17 described attention: each token's hidden state is projected to a query, a key and a value per head, and each query scores every earlier key, normalizes the scores with softmax, and averages the earlier values with those weights. During decode, the keys and values of earlier tokens do not change. The serving engine computes them once, stores them in the KV cache, and at each new step computes only the new token's query, key and value. The cache turns a per-step cost that would grow with the square of the context into one that grows linearly, and in exchange it holds per-token state for every layer.

Grouped-query attention (GQA) shrinks that state by letting several query heads share one key head and one value head. The running example has 32 query heads and 8 KV heads, so each KV head serves a group of four query heads. Multi-head attention (MHA) is the special case with one KV head per query head, and multi-query attention (MQA) the case with a single KV head. The cache stores only the KV heads, so its size depends on the KV head count, never on the query head count.

## KV-Cache Size

For a model with \\(n_{\text{layers}}\\) layers, \\(n_{\text{kv}}\\) KV heads of dimension \\(d_{\text{head}}\\), and \\(n_{\text{bytes}}\\) bytes per element, a batch of \\(B\\) sequences of \\(T\\) tokens needs

\\[
\text{KV bytes} = 2 \times n_{\text{layers}} \times n_{\text{kv}} \times d_{\text{head}} \times n_{\text{bytes}} \times T \times B,
\\]

where the factor 2 counts keys and values. For the running example in BF16 (32 layers, 8 KV heads, head dimension 128, 2 bytes), one token costs \\(2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\\) bytes, 128 KiB. A model with full multi-head attention and the same shape (32 KV heads) would need 512 KiB per token.

| Context per sequence | One sequence | Batch of 16 |
|---|---|---|
| 4,096 tokens | 0.5 GiB | 8 GiB |
| 8,192 tokens | 1 GiB | 16 GiB |
| 32,768 tokens | 4 GiB | 64 GiB |
| 131,072 tokens | 16 GiB | 256 GiB |

*Table 22.1 — BF16 cache capacity for the GQA running example at two batch sizes.*

Table 22.1 shows that a long-context batch can make the cache larger than the
weights. At batch 16 and 32,768 tokens, the cache needs 64 GiB in total, 2 GiB
per layer. The BF16 weights of an 8B-parameter model occupy about 16.1 GB
(15 GiB). Weights plus cache come to about 84.8 GB, more than an 80 GB
accelerator holds, before counting activations and workspace. With multi-head
attention the same workload would need 256 GiB of cache. The table assumes full
attention in every layer. Models with sliding-window attention cap the cache of
the windowed layers at the window length, and the formula then uses the window
in place of \\(T\\) for those layers.

Listing 22.1 computes the size for any format, including the metadata bits that group-wise formats add per element.

```python
def kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch=1,
                   bits=16, group=None, meta_bits=0):
    """Bytes for K/V plus per-group scale and offset metadata."""
    elems = 2 * layers * kv_heads * head_dim * tokens * batch
    bits_per_elem = bits + (meta_bits / group if group else 0)
    return elems * bits_per_elem / 8

# kv_cache_bytes(32, 8, 128, 32768, 16) / 2**30 -> 64.0
# kv_cache_bytes(32, 8, 128, 32768, 16, bits=2,
#               group=32, meta_bits=32) / 2**30 -> 12.0
```

*Listing 22.1 — KV-cache size calculator with group metadata. Full code: `code/ch22/kv_size.py`.*

## Multi-Head Latent Attention

Multi-head latent attention (MLA), used in DeepSeek-V2 and later DeepSeek
models, stores a compressed representation shared by the attention heads.
Instead of caching a full key and value vector for every KV head, the model
projects each token's hidden state into a low-rank KV latent
\\(c_t^{KV}\\), then derives the head-specific keys and values from that latent.
RoPE still needs a position-dependent key component, so the cache also stores
\\(k_t^R\\), a small rotary key that remains separate from the compressed latent.
For DeepSeek-V2 the paper gives dimensions \\(d_c=512\\) and \\(d_R=64\\), so
each layer stores \\(d_c+d_R=576\\) values per token, independent of its 128
attention heads.

The running GQA example stores \\(2n_{kv}d_{head}=2\\times8\\times128=2048\\)
values per layer and token. MLA stores 576, or 3.56 times fewer values before
cache quantization. For the 32-layer example, the totals and their ideal FP8
halvings appear in Table 22.2; they exclude scale metadata and padding.

| Cache layout | Values per layer per token | BF16 bytes per token | FP8 bytes per token |
|---|---:|---:|---:|
| GQA: 8 heads, key and value | 2,048 | 128 KiB | 64 KiB |
| MLA: 512 latent + 64 rotary key | 576 | 36 KiB | 18 KiB |

*Table 22.2 — Per-token KV storage for the 32-layer running model, before metadata.*

Table 22.2 compares cache storage; it does not compare the attention compute or
quality of the two architectures. MLA's latent coordinates mix information
from keys and values, so KIVI's separate per-channel-key and per-token-value
axes do not transfer directly. A cache quantizer must preserve the latent
vector and the rotary key, whose errors affect recovered attention logits and
outputs through different projections. FP8 is a practical starting point: DeepSeek's FlashMLA repository documents
FP8/FP4-cache decode paths, while TensorRT-LLM documents NVFP4 MLA on supported
NVIDIA hardware. These are implementation-specific formats and kernels, not
requirements of MLA itself.
Evaluate them with the model's actual latent dimensions, cache scales and
maximum served context.

### KV Traffic During Decode

Chapter 1 showed that decode at small batch is memory-bound and that weight bytes set the time per step. The cache adds to those bytes. At each step the engine reads the weights once for the whole batch, but it reads every sequence's own cache. For the batch of 16 at 32,768 tokens, one step reads about 16.1 GB of weights and 68.7 GB of cache. The weight figure counts the whole embedding table, of which the lookup reads only one row per token, so the bound is slightly conservative. At 3.35 TB/s, the stated traffic gives a bandwidth-only lower bound of 25.3 ms per step, with 81% of the bytes from KV. Quantizing the weights to INT4 barely changes this estimate. Quantizing the cache does: an FP8 cache gives a lower bound of 15.1 ms, and a cache at 3 effective bits per element gives 8.6 ms. These are arithmetic estimates, not measured latencies on a named accelerator. The smaller cache also frees memory for a larger batch, which raises throughput further.

## What Makes the KV Cache Different

Three properties separate KV quantization from weight quantization. First, the cache is written at run time, so its scales are either computed on the fly per token or block (dynamic quantization, Chapter 15) or fixed in advance from calibration data (static quantization, Chapter 12). Second, its error depends on the input: different prompts produce different keys and values, so the error changes from request to request. Third, keys and values enter attention in different places and respond differently to error.

Keys enter through the logits \\(q \cdot k_t / \sqrt{d_{\text{head}}}\\). An error \\(\epsilon\\) in a key shifts its logit by \\(q \cdot \epsilon / \sqrt{d_{\text{head}}}\\), and softmax turns logit shifts into multiplicative changes of the attention weights: a shift of 0.1 changes a token's unnormalized weight by about 10.5%. Keys therefore need fine resolution in the directions that queries probe. Values enter through the weighted average \\(\sum_t p_t v_t\\), so the output error is \\(\sum_t p_t \epsilon_t\\). If the value errors are independent with variance \\(\sigma^2\\), the output error has variance \\(\sigma^2 \sum_t p_t^2\\). Spread attention averages the value error down (for uniform attention over \\(T\\) tokens the variance is \\(\sigma^2/T\\)), and concentrated attention passes it through unchanged. This is the quantitative basis for the common observation that values tolerate fewer bits than keys.

## Key Outliers and Per-Channel Keys

Chapter 17 described how a few hidden-state channels carry systematically large values. Key projections inherit that structure: in each head, a few key channels have large magnitudes with a stable sign for every token. Value channels show no comparable pattern. The structure dictates the quantization axis. A per-token scale for keys, one scale per token and head across the 128 channels, is set by the outlier channel, and the ordinary channels collapse onto a few codes. A per-channel scale for keys isolates the outlier. The term needs care here, because it differs from the per-channel weight scale of Chapter 5, which is one scale per output channel for the whole tensor. A per-channel key scale is one scale (and offset) for each pair of KV head and key channel, computed over a group of consecutive tokens, 32 in KIVI: in Chapter 5's terms, a per-group scale whose groups run along the token axis of each channel. Because this scale varies along the channel axis, which is the reduction axis of \\(QK^\top\\), the attention kernel dequantizes the keys before the product, the same arrangement that Chapter 5 described for group-wise weights. Values, whose structure is per-token, keep per-token scales. KIVI introduced this split: per-channel keys and per-token values.

### Worked Example: Quantizing Keys

This example compares the two axes on an illustrative block of four cached keys for one head, with four channels shown. Channel 2 is an outlier channel. The format is asymmetric INT4 in the float-offset form of Chapter 20, \\(\hat k = m + S\,q\\) with \\(m\\) the minimum and \\(S = (\max - \min)/15\\).

\\[
K = \begin{bmatrix} 0.31 & -0.12 & 6.20 & 0.05 \\\\ -0.24 & 0.40 & 5.80 & -0.18 \\\\ 0.08 & -0.35 & 6.60 & 0.27 \\\\ 0.45 & 0.15 & 5.90 & -0.09 \end{bmatrix}
\\]

**Per-token.** Each row gets its own range. Row 0 spans [−0.12, 6.20], so \\(S = 6.32/15 = 0.4213\\). The outlier takes code 15 and every ordinary channel lands on code 0, 1 or 2: the value 0.05 becomes −0.12 and 0.31 becomes 0.3013. Across the block, the root-mean-square key error is 0.090, and 0.104 on the ordinary channels alone.

**Per-channel.** Each column gets its own range over the four tokens. Channel 2 spans [5.80, 6.60], so \\(S = 0.80/15 = 0.0533\\); channel 0 spans [−0.24, 0.45] with \\(S = 0.046\\). The root-mean-square key error falls to 0.0089, ten times smaller.

To see the effect on attention, take the illustrative query \\(q = [0.9, -0.6, 0.25, 1.1]\\) and scale the logits by \\(1/\sqrt{4} = 0.5\\) for this four-channel toy. The exact logits are \\([0.978,\ 0.398,\ 1.115,\ 0.846]\\). Per-token keys shift them by up to 0.111; per-channel keys by at most 0.0037, thirty times less. The lesson: put the key scale along the axis on which key magnitudes are stable, which is the channel axis.

Per-channel keys have a cost. A channel's scale needs a group of tokens, so a newly written key cannot be quantized until its group is complete. KIVI keeps the most recent tokens, a residual window of up to 128, in FP16, and quantizes the keys of that window per channel in groups of 32 tokens once the window is full. Values pass through the same FP16 window and are quantized per token, in groups of 32 channels, as they leave it. With 2-bit codes and an FP16 scale and offset per group of 32, the cache costs 3 bits per element, plus the FP16 residual window, which is 16 MiB per sequence for the running example. In its tested Llama, Falcon and Mistral workloads, KIVI reported 2.35–3.47× throughput gains when the memory reduction enabled larger batches; those gains depend on the tested hardware, context lengths and batch policy (Liu et al., 2024).

Figure 22.1 traces the different quantization axes and the FP16 residual window.

```text
 keys, one head:   tokens -->
   channel 0   [ q q q ... q | q q q ... q | f f f f ]
   channel 1   [ q q q ... q | q q q ... q | f f f f ]     q = 2/4-bit code
   channel 2   [ q q q ... q | q q q ... q | f f f f ]     f = FP16 token
               <-- 32-token scale group -->  <- FP16 residual window ->
 values: one scale per token per 32 channels; quantize outside the FP16 window
```

*Figure 22.1 — KIVI layout. Keys are quantized per channel over groups of tokens, with recent tokens held in FP16 in a residual window; values share the window and are quantized per token when they leave it.*

## Pre-RoPE and Post-RoPE Keys

Most LLMs encode position with rotary position embeddings (RoPE), which rotate each pair of key channels by an angle that depends on the token position. Serving engines usually cache the rotated, post-RoPE key. The rotation mixes the two channels of each pair. For example, rotating the pair \\([1,0]\\) by angles \\(0,\pi/2,\pi,3\pi/2\\) produces \\([1,0],[0,1],[-1,0],[0,-1]\\). Before rotation, the per-channel absolute maxima are \\([1,0]\\); across these positions, both rotated channels span \\([-1,1]\\). An outlier that sits in one channel before RoPE therefore spreads across its pair, widening the post-RoPE per-channel ranges.

KVQuant therefore quantizes keys before RoPE and applies the rotation after dequantization, inside the attention kernel. The cost is one rotation per cached key per step, a few multiply-adds per element that the kernel overlaps with the memory stream. The trade-off is accuracy at 3 bits and below against kernel complexity and compatibility with engines that expect post-RoPE keys. At 8 bits, post-RoPE caching is accurate enough and is a common choice.

## Attention Sinks

Chapter 17 described attention sinks: the first few tokens of a sequence, often the beginning-of-sequence token, receive a large share of attention from almost every query in many heads, and their keys and values often have unusual magnitudes. An error in a sink token's key or value reaches every later query's output. Keeping a handful of initial tokens, typically the first one to four, in FP16 removes this source of error at negligible memory cost. Several KV methods, including KVQuant and IntactKV, do exactly that.

## FP8 KV Cache

FP8 E4M3 (Chapter 19) is a common KV-cache format. Each layer stores two
scalars, `k_scale` and `v_scale`, written here as \\(s_K\\) and \\(s_V\\). The
engine writes \\(\mathrm{fp8}(k / s_K)\\) and reads back
\\(s_K \cdot \mathrm{fp8}(k / s_K)\\), and likewise for values with \\(s_V\\).
Current vLLM and TensorRT-LLM documentation describes FP8 cache support, with
scale and kernel options that depend on the release and backend. Eight-bit
storage halves the cache data size relative to BF16 before scale metadata.

The scales come from calibration. Run a calibration set through the model, record the absolute maximum of each layer's keys and values, and set \\(s_K = \mathrm{amax}_K / 448\\), where 448 is the largest finite E4M3 value; values are handled the same way. Quantization toolkits such as NVIDIA's Model Optimizer and llm-compressor write these scales into the checkpoint. When a checkpoint carries no scales, engines fall back to a scale of 1.0, which works only when the keys and values already lie within E4M3's range with enough resolution. A scale that is too small saturates large keys, the Tail Clipping pattern of Chapter 16; a calibration set that differs from production prompts produces Calibration Drift. Some engines can also compute the scales from the first batches at run time.

The attention kernel then has two options. It can dequantize K and V tiles to BF16 after loading them and compute attention in BF16, or, on hardware with FP8 tensor cores, it can quantize the query with its own scale and compute \\(QK^\top\\) and the \\(PV\\) product in FP8, as FlashAttention-3 does on Hopper-class GPUs. The second option also speeds up the attention arithmetic, at some additional error in the query and probabilities.

SageAttention quantizes attention computation, a separate choice from the cache
format. SageAttention uses INT8 blocks for \\(QK^\top\\); before quantization,
it subtracts each key channel's mean across tokens to reduce outlier-driven
error. It uses FP16 accumulation for \\(PV\\).
SageAttention2 uses warp-level INT4 for \\(Q,K\\), smooths \\(Q,V\\), and uses
FP8 for probabilities and values; it can retain INT8 attention for sensitive
layers or generation steps. The papers evaluate these kernels across language,
image and video generation on their reported GPU setups; their speedups do not
transfer automatically to every attention shape or accelerator.

## INT4 and INT2 KV Caches

Below 8 bits, caches with group-wise scales reduce storage further. INT4 with per-token value groups and per-channel key groups (the KIVI layout) costs 5 bits per element at group size 32 with an FP16 scale and offset, or 4.25 bits at group size 128. KVQuant adds pre-RoPE keys, per-channel non-uniform codebooks calibrated offline, and a small set of outlier values kept in FP16 as a sparse matrix. For its tested models, a 3-bit KVQuant cache with 1% of values kept sparse raised perplexity by less than 0.1 on WikiText-2 and C4; the result is specific to those data, models and settings. On the paper's 15-task LongBench evaluation of LLaMA-2-7B-32K, with inputs up to 31,500 tokens, KVQuant-3bit-1% averaged 31.21, versus 31.96 for FP16 and 30.04 for KIVI-2 (Hooper et al., 2024). These scores compare those configurations on that benchmark, not methods universally. NVIDIA's NVFP4 cache stores 4-bit values with a per-16-value FP8 scale, or about 4.5 bits per value before global-scale and layout overhead. The documented TensorRT Model Optimizer path targets Blackwell GPUs and converts cached NVFP4 values to FP8 before attention math; other kernels may use different layouts or compute paths.

| Format | Bits per element (with metadata) | Cache for batch 16 × 32,768 tokens | Reduction vs BF16 |
|---|---|---|---|
| BF16 | 16 | 64 GiB | 1× |
| FP8 E4M3, per-tensor scales | 8 | 32 GiB | 2× |
| INT8, per-token-and-head FP16 scale | 8.125 | 32.5 GiB | 1.97× |
| INT4, groups of 32, FP16 scale and offset | 5 | 20 GiB | 3.2× |
| INT4, groups of 128, FP16 scale and offset | 4.25 | 17 GiB | 3.76× |
| NVFP4, 16 values per FP8 scale | 4.5 | 18 GiB | 3.56× |
| INT2 (KIVI), groups of 32 | 3 | 12 GiB | 5.33× |

*Table 22.3 — Cache storage estimates at batch 16 and 32,768 tokens, including stated group metadata.*

Table 22.3 shows that metadata dominates the savings below 4 bits: halving the code width from 4 to 2 bits at group size 32 saves 2 of 5 bits, a 40% reduction. INT2 entries exclude the FP16 residual window, which adds 256 MiB for 16 sequences. The NVFP4 row is an ideal storage estimate from four data bits plus one FP8 scale bit per value-group member; physical alignment and the global scales increase the allocation slightly.

Choose FP8 E4M3 with calibrated scales when the serving runtime supports its
cache kernel and evaluation meets the quality target. If memory still limits
context or batch size, test the INT4 KIVI layout. Move to 2–3-bit caches with
pre-RoPE keys and FP16 sink tokens only when the target runtime supports that
layout and long-context evaluation confirms acceptable retrieval and
perplexity.

## Quantize-on-Write and Dequantize-in-Kernel

KV quantization lives inside two kernels: the one that writes the cache and the attention kernel that reads it. Both work on a paged layout. PagedAttention, introduced by vLLM, stores the cache in fixed-size blocks, 16 tokens per block by default, allocated from a pool. Each sequence keeps a block table that maps its logical block index to a physical block, much as a page table maps virtual to physical memory. Paging removes the fragmentation of contiguous per-sequence buffers and lets sequences share prefix blocks. Prefix sharing requires immutable codes and scales for completed blocks; block-local or static scales preserve that property. Speculative decoding can reject draft tokens, so the runtime must roll back both the sequence length and scale metadata for a partial quantization group, or keep those draft tokens in the FP16 residual window.

On the write path, the kernel that stores a new token's keys and values (after the K and V projections and RoPE) also quantizes them. For a static FP8 cache it divides by the layer scale and casts. For a dynamic integer cache it computes a scale per token and head, stores the codes in the token's slot, and stores the scale next to the block. Listing 22.2 shows an illustrative write for an INT8 cache with per-token,
per-head scales. Runtime support for this exact cache layout varies by
framework and release.

```python
def write_kv_int8(k_cache, v_cache, k_scale, v_scale, block_table,
                  seq_id, pos, k_new, v_new, block_size=16):
    """Quantize one token's K/V [kv_heads, head_dim] and store into its page."""
    page = block_table[seq_id][pos // block_size]
    slot = pos % block_size
    for cache, scales, x in (
        (k_cache, k_scale, k_new), (v_cache, v_scale, v_new)
    ):
        s = np.abs(x).max(axis=-1, keepdims=True) / 127.0
        s = np.maximum(s, 1e-8)
        cache[page, slot] = np.clip(np.round(x / s), -127, 127).astype(np.int8)
        scales[page, slot] = s[..., 0].astype(np.float16)
```

*Listing 22.2 — Quantize-on-write into a paged INT8 KV cache with per-token, per-head scales. Full code: `code/ch22/kv_quant_write.py`.*

On the read path, the attention kernel walks the block table, loads each block's codes and scales into on-chip memory, dequantizes in registers, and computes the logits and the weighted sum, exactly as the fused weight kernel of Chapter 20 does for weights. The cost structure differs in one respect: weights are dequantized once per step for the whole batch, while every sequence's cache is dequantized at every step, so the conversion work grows with total context. For FP8 the conversion is a hardware cast; for INT4 and INT2 it is a few integer and FP16 operations per element. A dequantization step outside the attention kernel would write a BF16 copy of the cache and erase the saving, the Dequantization Overhead pattern again.

```text
 block table (seq 0): [ 7 | 2 | 9 ]          physical pool
                         |   |   |           +--------+--------+--------+
                         |   |   +---------> | blk 9  | codes  | scales |
                         |   +-------------> | blk 2  | codes  | scales |
                         +-----------------> | blk 7  | codes  | scales |
                                             +--------+--------+--------+
 attention: load -> dequantize -> QK^T -> softmax -> PV
```

Figure 22.2 shows the block-table lookup and the on-chip dequantization path.

*Figure 22.2 — Paged KV cache with per-block scale metadata. The attention kernel dequantizes each block on chip after loading it.*

## Evaluating KV-Cache Quantization

KV errors scale with context: a longer context means more quantized entries per query, more opportunity for an outlier to fall outside a static scale, and more distance from the short prompts typically used for calibration. Short-context benchmarks therefore understate the damage. Evaluate a quantized cache with the following procedure, holding the weights fixed so that only the cache format changes.

1. **Establish the baseline.** Run the same model with a BF16 cache on every test below.
2. **Bucket perplexity by position.** On long documents, compute perplexity separately for token positions 0–4K, 4K–16K and 16K–32K (and beyond, up to the served context). A format that holds at short positions and degrades in the late buckets fails at long context.
3. **Diff the next-token distributions.** At sampled positions, compute the KL divergence between the next-token distributions of the quantized and baseline caches. Repeat per layer by quantizing one layer's cache at a time to find the sensitive layers, as in the per-layer diffing of Chapter 16.
4. **Test retrieval.** Hide a random number or sentence at several context
   lengths and insertion depths, then ask the model to retrieve it. Run a
   long-context suite such as RULER or LongBench as well. Retrieval fails
   sharply when key error corrupts the logits of the one token that matters.
5. **Measure the systems gain.** Record decode time per step and the largest batch that fits at the target context, since freeing memory for batch size is often the main benefit.

The table in Section 'Symptoms and Their Patterns' in Chapter 24 maps the symptoms this procedure exposes onto the failure names of Chapter 16, with the first check and the remedy for each. Two of its rows cover the cache: late position buckets that degrade, and large errors traced to the first tokens. A quantized cache that slows decode down is the Dequantization Overhead of Chapter 16, located in the attention kernel.

## Summary

The KV cache holds per-token keys and values for every layer and KV head. Its size is \\(2 \times n_{\text{layers}} \times n_{\text{kv}} \times d_{\text{head}} \times n_{\text{bytes}} \times T \times B\\), which for the running example is 128 KiB per token in BF16 and 64 GiB for 16 sequences of 32,768 tokens, more than the weights. MLA changes this layout: the DeepSeek-V2 dimensions store 576 latent-plus-rotary values per layer and token, versus 2,048 values for the running GQA example. Grouped-query attention reduces cache size through fewer KV heads, and during decode either layout can account for most of the bytes read per step.

Keys and values need different treatment. Keys carry stable outlier channels and enter softmax logits, so they need per-channel scales over groups of tokens, ideally before RoPE, with attention-sink tokens kept in FP16. Values enter a weighted average and take per-token scales and fewer bits. FP8 E4M3 with calibrated per-layer `k_scale` and `v_scale` halves the cache; INT4 and INT2 group-wise formats such as KIVI and KVQuant reach 3–5 bits per element, with metadata setting the floor. NVFP4 is available in documented Blackwell cache paths, with the exact dequantization and attention math depending on the kernel.

Quantization happens on write, inside the kernel that stores new tokens into the paged cache, and dequantization happens inside the attention kernel, block by block. Because errors grow with context, evaluation buckets perplexity by position, diffs output distributions, and tests retrieval at the served context length. With weights, activations and the cache all covered, the remaining question is how to combine these techniques for a given model, workload and accuracy budget. Chapter 24 turns the methods of Parts III and IV into a decision procedure.

## Further Reading

- Kwon, W., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP.
- Ainslie, J., et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP.
- DeepSeek-AI. (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434.
- Liu, Z., et al. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML.
- Hooper, C., et al. (2024). *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*. NeurIPS.
- Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR.
- Liu, R., et al. (2024). *IntactKV: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact*. arXiv:2403.01241.
- Shah, J., et al. (2024). *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. NeurIPS.
- Hsieh, C.-P., et al. (2024). *RULER: What's the Real Context Size of Your Long-Context Language Models?*. arXiv:2404.06654.
- Zhang, J., Wei, J., Zhang, P., Zhu, J., Chen, J. (2025). *SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration*. ICLR.
- Zhang, J., et al. (2024). *SageAttention2 Technical Report: Accurate 4 Bit Attention for Plug-and-play Inference Acceleration*. arXiv:2411.10958.
- DeepSeek-AI. (2026). *FlashMLA: Efficient Multi-head Latent Attention Kernels*. Documentation.
- NVIDIA. (2025). *Optimizing Inference for Long Context and Large Batch Sizes with NVFP4 KV Cache*. NVIDIA Technical Blog.
- NVIDIA. (2026). *NVFP4 MLA: Unified 4-bit KV Cache Storage and Attention Compute in TensorRT-LLM*. Documentation.
- vLLM Project. (2026). *Quantized KV Cache*. Documentation.
- NVIDIA. (2026). *KV Cache*. TensorRT-LLM Documentation.
