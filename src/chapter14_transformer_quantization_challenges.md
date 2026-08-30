# Chapter 14: Transformer Quantization Challenges

> **Chapter Horizon**
> Convolutional architectures produce compact activation distributions that map well to uniform integer grids. Transformer architectures produce systematic activation outliers and highly skewed attention profiles that force large representation error under standard linear quantization.

This chapter analyzes transformer activation behavior under quantization and identifies the mechanisms that drive failure in standard linear compression flows. The methods from Chapters 1-13 work well for convolutional neural networks (CNNs) and classical feedforward models. For example, standard Post-Training Quantization (PTQ) compresses models such as ResNet-50 to `INT8` while accuracy loss stays well below 1%. Those models keep compact weight distributions and bounded activation ranges, so uniform grids represent them with high fidelity.

Large language models (LLMs) and vision transformers (ViTs) generate activation distributions that violate the core assumptions behind uniform quantization. These architectures develop extreme, repeatable outlier channels that dominate shared scaling factors.

┌────────────────────────────────────────────────────────────────────────┐
│ Quantization Data Paths                                                 │
│                                                                        │
│  Weight Quantization (Static Parameters):                              │
│  Compresses immutable parameters stored in memory                       │
│  before inference execution.                                            │
│  [■■■■■■■■] ───(Quantize)───► [■■■■]                                    │
│                                                                        │
│  KV-Cache Quantization (Runtime Stream):                               │
│  Compresses an expanding runtime tensor created                         │
│  at each decode step.                                                   │
│  [■■■] ───► [■■■■■■] ───► [■■■■■■■■■■] ───► (Iterative)                │
└────────────────────────────────────────────────────────────────────────┘

---

## Systematic Activation Outliers

> **Systems Note:** Throughout this section, the term **channels** refers directly to the feature dimensions (hidden units or neurons) of the transformer. While this term originates from CNNs, hardware profiling tools, execution kernels, and quantization literature use it because these dimensions map directly to the contiguous memory columns of the activation tensor during matrix multiplication.

In transformer models, a small, predictable subset of activation channels consistently produces values far larger than typical features. Structural properties of attention, feedforward blocks, LayerNorm placement, and residual pathways drive this pattern.

Consider a typical LLM layer slice with 512 output channels. A set of 510 channels produces activations with maximum absolute values below 2.0. The remaining 2 channels regularly reach 60.0 or 80.0, which yields a 30-40x amplitude ratio.

These outlier channels retain consistent channel positions across diverse prompts. They appear reliably as model size reaches multi-billion parameter regimes, and amplitude typically grows with depth and width. Training dynamics reinforce this behavior across runs and datasets.

### Architectural Outlier Mechanisms

Layer normalization (LayerNorm) and subsequent linear projections produce systematic activation outliers.

#### LayerNorm Axis Effects
An activation tensor enters LayerNorm with a 2D shape of `[Sequence Length (Tokens), Hidden Dimension (Channels)]`. LayerNorm calculates variance and normalizes data horizontally across tokens (rows), rather than vertically across channels (columns).

The matrix below illustrates this execution paradigm. Tokens normalize within their respective rows, leaving the channel columns unconstrained vertically:

| Token Index | Channel 1 | Channel 2 | Channel 3 (Unconstrained) | ... | Channel 512 | LayerNorm Row Action |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Token 1** | 0.2 | -0.1 | **2.4** | ... | 0.4 | Normalized across channels to $\mu=0, \sigma=1$ |
| **Token 2** | -0.3 | 0.3 | **2.5** | ... | -0.2 | Normalized across channels to $\mu=0, \sigma=1$ |
| **Token 3** | 0.1 | -0.2 | **2.6** | ... | 0.5 | Normalized across channels to $\mu=0, \sigma=1$ |

LayerNorm normalizes each row and keeps cross-token channel trends intact. If one channel repeatedly produces a relative value near $\sim 2.5$ across tokens, row-wise normalization keeps that channel dominance.

#### Linear Projection Amplification
After normalization, matrix multiplication with the next linear layer weight matrix ($W$) amplifies selected channels.

During training, the model allocates specific channels to persistent structural signals such as syntax markers, punctuation, and delimiters. Gradient updates then increase the associated weight vectors to preserve these signals through deep residual paths.

Multiplying row-normalized activations by amplified weight columns scales target channels by large factors:

$$\text{Activation}_{\text{out}} = \text{LayerNorm}(\text{Activation}_{\text{in}}) \times W$$

LayerNorm tracks row statistics, and the following projection applies large learned gains to selected channel directions. The output tensor then carries isolated channels that spike to $60.0$ or $80.0$ across the sequence, which destabilizes shared per-tensor grids.

---

## Outlier-Induced Grid Resolution Collapse

Per-tensor quantization applies one scale factor $S$ to an entire activation tensor. Outliers force this global grid to span the peak value, which sharply reduces resolution in normal-range channels.

Consider an activation tensor with 512 channels split into two behavioral zones:
* **Normal Range (510 channels):** Values reside within $[-2.0, 2.0]$.
* **Outlier Range (2 channels):** Values peak at an absolute maximum of $60.0$.

Symmetric uniform quantization requires a balanced grid centered around zero. The runtime must scale the entire tensor using the global absolute peak ($x_{\text{max}} = 60.0$). This forces the grid boundaries to span from $-x_{\text{max}}$ to $+x_{\text{max}}$ (from $-60.0$ to $+60.0$), establishing a total dynamic window width of:

$$\text{Total Window Width} = x_{\text{max}} - (-x_{\text{max}}) = 2 \times x_{\text{max}} = 2 \times 60.0 = 120.0$$

A signed `INT8` format maps this dynamic range across 255 available symmetric steps. The uniform scale factor $S$ represents the real-world step size between discrete integer codes:

$$S = \frac{2 \times x_{\text{max}}}{255} = \frac{120.0}{255} \approx 0.4706$$

Because this scale factor applies globally, it limits resolution in the 510 normal-range channels. We compute the available discrete levels for their $4.0$-unit baseline range ($2.0 - (-2.0) = 4.0$) by dividing by the step size $S$:

$$\text{Usable Levels with Outliers} = \frac{\text{Normal Baseline Width}}{S} = \frac{4.0}{0.4706} \approx 8.5$$

This $8.5$ level count indicates strong information compression in normal channels. The mappings below show how distinct floating-point activations collapse on this coarse grid.

### Zero-Bucket Collapse
Consider three small, distinct activations: $x_1 = 0.11$, $x_2 = 0.22$, and $x_3 = 0.23$. When passing through the quantization kernel ($\text{round}(x / S)$), the massive step size of $0.4706$ flattens them completely:

$$\text{Quantized } x_1 = \text{round}\left(\frac{0.11}{0.4706}\right) = \text{round}(0.233) = \mathbf{0}$$

$$\text{Quantized } x_2 = \text{round}\left(\frac{0.22}{0.4706}\right) = \text{round}(0.467) = \mathbf{0}$$

$$\text{Quantized } x_3 = \text{round}\left(\frac{0.23}{0.4706}\right) = \text{round}(0.488) = \mathbf{0}$$

### Nonzero-Bucket Information Loss
The same effect appears in higher-value buckets. Distinct activations still map to the same integer code. Consider $y_1 = 1.0$, $y_2 = 1.15$, and $y_3 = 1.3$:

$$\text{Quantized } y_1 = \text{round}\left(\frac{1.0}{0.4706}\right) = \text{round}(2.125) = \mathbf{2}$$

$$\text{Quantized } y_2 = \text{round}\left(\frac{1.15}{0.4706}\right) = \text{round}(2.444) = \mathbf{2}$$

$$\text{Quantized } y_3 = \text{round}\left(\frac{1.3}{0.4706}\right) = \text{round}(2.762) = \mathbf{3}$$

Here, both $1.0$ and $1.15$ map to integer bucket $\mathbf{2}$. During dequantization through ($q \times S$), both reconstruct to $2 \times 0.4706 = 0.9412$. The original $15\%$ variance between these features disappears, which raises quantization noise.

### Outlier-Free Reference Grid
To isolate outlier impact, consider a case where the tensor maximum equals $x_{\text{normal\_max}} = 2.0$. This yields an optimized step size:

$$S_{\text{ideal}} = \frac{2 \times 2.0}{255} = \frac{4.0}{255} \approx 0.0157$$

Without outliers, the standard channels utilize the full dynamic budget of the data type:

$$\text{Usable Levels without Outliers} = \frac{\text{Normal Baseline Width}}{S_{\text{ideal}}} = \frac{4.0}{0.0157} \approx 255$$

Re-running the same inputs on this optimized grid shows high-resolution representation:

#### Low-Magnitude Values on the Reference Grid
$$\text{Quantized } x_1 = \text{round}\left(\frac{0.11}{0.0157}\right) = \text{round}(7.006) = \mathbf{7}$$

$$\text{Quantized } x_2 = \text{round}\left(\frac{0.22}{0.0157}\right) = \text{round}(14.012) = \mathbf{14}$$

$$\text{Quantized } x_3 = \text{round}\left(\frac{0.23}{0.0157}\right) = \text{round}(14.650) = \mathbf{15}$$

#### High-Magnitude Values on the Reference Grid
$$\text{Quantized } y_1 = \text{round}\left(\frac{1.0}{0.0157}\right) = \text{round}(63.694) = \mathbf{64}$$

$$\text{Quantized } y_2 = \text{round}\left(\frac{1.15}{0.0157}\right) = \text{round}(73.248) = \mathbf{73}$$

$$\text{Quantized } y_3 = \text{round}\left(\frac{1.3}{0.0157}\right) = \text{round}(82.802) = \mathbf{83}$$

Each float value now maps to a distinct integer bucket, so feature variance remains recoverable after dequantization.

### Resolution Reduction Ratio
We quantify this compression by calculating the resolution reduction ratio:

$$\text{Resolution Reduction Ratio} = \frac{\text{Usable Levels without Outliers}}{\text{Usable Levels with Outliers}} = \frac{255}{8.5} = 30$$

The two outlier channels constitute a tiny fraction of the layer width:

$$\text{Outlier Ratio} = \frac{2}{512} \approx 0.39\%$$

Per-tensor quantization shares one scale across all dimensions, so this $0.39\%$ subset drives a 30x resolution drop across the remaining $99.6\%$ of features. This mismatch defines a central failure mode for naive uniform quantization in large transformers.

---

## Per-Channel Activation Quantization Limits

Per-channel quantization assigns one scale factor to each channel column. This decoupled grid design prevents cross-channel contamination because each channel scales with its own dynamic range.

Outliers remain spatially concentrated in specific channels, and their magnitudes vary strongly across the token dimension. A channel can carry repeat outliers while amplitude shifts widely from token to token.

For example, inside one outlier channel, **Token A** (such as punctuation or another high-signal token) can produce an activation near 60.0, while **Token B** (a common filler token) reaches 2.0. A single static per-channel scale from offline calibration must cover this full span, which creates a direct trade-off:

* **Fitting to the peak (60.0):** The scale expands to cover the largest activation. Consequently, quantization maps smaller activations around 2.0 with reduced precision, effectively collapsing their resolution.
* **Fitting to the typical range (2.0):** The scale contracts to preserve precision for common activations. As a result, large outliers clip or saturate, which removes high-magnitude structural information.

### Channel-Token Execution Dimensions
Activation outliers create a two-dimensional challenge: they remain **channel-local** (structurally concentrated in specific channels) and **token-dynamic** (magnitude varies across sequence positions).

* **Per-channel quantization** isolates variance across channels, while token-level variability still drives mismatch.
* **Per-token quantization** adapts to token-level variation, while channel-specific outlier structure still dominates selected dimensions.

### Streaming Scale-Estimation Overhead
A key practical constraint appears during streaming inference. Dynamic per-channel activation scaling requires column statistics aggregated *across tokens*. Real-time generation loops receive tokens sequentially, so accurate vertical step-size tracking introduces look-ahead coupling and hardware overhead. Production systems therefore favor per-token (row-wise) activation quantization or hybrid topologies.

---

## Softmax Quantization Error

Transformers compute attention scores with a softmax function. This operation concentrates most values near 0 and keeps a small set of dominant values near 1, creating a highly peaked distribution.

A uniform quantization grid distributes points evenly across the target range. For softmax outputs, this spacing creates immediate resolution imbalance:
* **The near-zero region ($0.00$ to $0.05$):** Contains the massive majority of values representing "non-attention" scores. These require high resolution to distinguish between complete non-attention and subtle, minor attention signals.
* **The near-one region ($0.95$ to $1.00$):** Contains a few dominant attention scores that similarly demand high precision.
* **The intermediate region ($0.1$ to $0.9$):** Contains very few values, yet receives the vast majority of the uniform grid points.

### Softmax Output Quantization Example
Consider a single attention head where one query token attends to 8 key tokens. A typical post-softmax distribution yields:

$$[0.001, 0.002, 0.005, 0.012, 0.03, 0.15, 0.35, 0.45]$$

These values sum to 1.0. Under `INT8` quantization over the $[0, 1]$ range with a scale factor of $S = \frac{1.0}{255} \approx 0.00392$, the grid budget allocates as follows:

| Region | Value Count | Int8 Codes Allocated | Budget Utilization |
| :--- | :--- | :--- | :--- |
| **$[0, 0.05)$** | 5 values | ~13 codes | 5.1% |
| **$[0.05, 0.5)$** | 3 values | ~115 codes | 45.1% |
| **$[0.5, 1.0]$** | 0 values | ~127 codes | 49.8% |

The grid allocates 115 codes to $[0.05, 0.5)$ where only 3 values appear, and 127 codes to $[0.5, 1.0]$ where value density stays near zero. The 5 key near-zero values then share only 13 codes.

Consequently, $0.001$ and $0.002$ both map to code 0:

$$\text{Quantized } x_1 = \text{round}\left(\frac{0.001}{0.00392}\right) = \text{round}(0.255) = \mathbf{0}$$

$$\text{Quantized } x_2 = \text{round}\left(\frac{0.002}{0.00392}\right) = \text{round}(0.510) = \mathbf{0}$$

This mapping removes separation between complete non-attention and minor attention signals. The uniform grid therefore introduces representation error through mismatch with peaked softmax distributions.

---

## Model-Scale Quantization Effects

These phenomena follow directly from transformer architecture and training dynamics. After model size reaches multi-billion parameter regimes, several characteristics appear consistently:
* **Ubiquitous Emergence:** Activation outliers consistently appear in linear layers immediately following LayerNorm.
* **Magnitude Growth:** Outlier amplitudes tend to increase significantly with model scale (depth and width).
* **Channel-wise Skew:** A small subset of channels can exhibit activation magnitudes tens to over a hundred times larger than typical channels, creating a highly imbalanced dynamic range.
* **Token-wise Variability:** Within a given channel, activation magnitudes can still vary by orders of magnitude across tokens.
* **Persistent Softmax Spikiness:** Attention distributions remain highly peaked (low entropy) across heads, reinforcing extreme value concentrations.
* **Residual Reinforcement:** Residual additions preserve and propagate high-gain channel structure across many blocks.

### 100:1 Channel-Range Example
Consider a projection layer where the majority of channels peak between $-2.1$ and $+2.1$, while a small fraction of outlier channels spike to $\pm 210.0$. A symmetric per-tensor quantization grid must expand to capture this absolute maximum, yielding a global scale factor:

$$S = \frac{2 \times x_{\text{max}}}{255} = \frac{2 \times 210.0}{255} = \frac{420.0}{255} \approx 1.6471$$

For the remaining ~99% of channels operating within the baseline range ($\text{width} = 2.1 - (-2.1) = 4.2$), effective resolution collapses:

$$\text{Usable Levels} = \frac{\text{Normal Width}}{S} = \frac{4.2}{1.6471} \approx 2.55$$

This leaves only 2-3 discrete quantization levels for most channels. To illustrate the impact, consider two distinct activations within a normal channel:

$$x_1 = 0.2, \quad x_2 = 0.7$$

$$\text{Quantized } x_1 = \text{round}\left(\frac{0.2}{1.6471}\right) = \text{round}(0.121) = \mathbf{0}$$

$$\text{Quantized } x_2 = \text{round}\left(\frac{0.7}{1.6471}\right) = \text{round}(0.425) = \mathbf{0}$$

Both distinct signals map to the same integer bucket ($\mathbf{0}$), so feature variance collapses. Because most channels receive only a few coarse levels, quantization error dominates normal-magnitude features and reduces representational fidelity.

Applying standard `INT8` PTQ to these models produces severe quality collapse across evaluation metrics, far beyond the small degradations observed in CNNs. Output quality then drops to incoherent text in extreme settings. Quantization-Aware Training (QAT) mitigates part of this behavior, and full-model fine-tuning at tens of billions of parameters carries high operational cost. Production deployments therefore use distribution-shaping and mixed-precision strategies.

---

## Transformer Quantization Failure Modes and Mitigations

Transformers break standard quantization because they generate activation distributions with structural outliers (concentrated in specific channels at 10 to 100 times typical magnitudes) and peaked attention scores (clustered near 0 and 1). These properties violate the bounded, uniform assumptions used by per-tensor and per-channel quantization.

Standard uniform quantization assumes one scale factor spans an entire tensor while preserving useful resolution for most values. In transformers, typical features and extreme outliers remain separated across channel and token dimensions, so shared scales over-allocate range to a small subset.

Effective remediation starts with distribution shaping before uniform grid application. Teams also adjust quantization granularity across channel and token dimensions to align scales with activation structure.

**Critical Failure Signals in Production Pipelines:**
* Attention quality drop maps sharply to the insertion of quantization blocks.
* Output coherency degrades exponentially as text generation context lengths extend.
* Small shifts in outlier channel magnitudes trigger large performance swings.