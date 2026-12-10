# Appendix C: Notation and Conventions

This appendix collects the symbols and conventions used throughout the book. Each symbol is introduced in context in the chapter listed. This page is a reference for when a symbol reappears many chapters later.
Table C.1 lists the core quantization symbols.

## Core Quantization Symbols

| Symbol | Meaning | Introduced |
|---|---|---|
| \\(r\\) | Real (floating-point) value | Chapter 3 |
| \\(q\\) | Integer code stored in the quantized tensor | Chapter 3 |
| \\(b\\) | Bit width of the integer format | Chapter 2 |
| \\(L = 2^b\\) | Number of codes in a \\(b\\)-bit format | Chapter 2 |
| \\(q_{\min}, q_{\max}\\) | Smallest and largest allowed code (for example −128 and 127 for INT8) | Chapter 3 |
| \\([r_{\min}, r_{\max}]\\) | Real interval the grid covers | Chapter 3 |
| \\(e, E\\) | True and biased exponents in a floating-point value; \\(E\\) also denotes the expert count in the Chapter 1 MoE example | Chapters 1–2 |
| \\(m, p\\) | Stored mantissa integer and number of stored mantissa bits | Chapter 2 |
| \\(u\\) | Floating-point unit roundoff, \\(2^{-(p+1)}\\) | Chapter 2 |
| \\(S\\) | Scale: real-valued width of one quantization step | Chapter 4 |
| \\(Z\\) | Zero-point: the integer code that represents real 0.0 | Chapter 4 |
| \\(\hat r\\) | Reconstructed (dequantized) value, \\(\hat r = S(q - Z)\\) | Chapter 4 |
| \\(\varepsilon = \hat r - r\\) | Quantization error | Chapter 6 |
| \\(S_x, S_w, S_y\\) | Scales of input activation, weight and output | Chapter 7 |
| \\(Z_x, Z_w, Z_y\\) | Zero-points of input activation, weight and output | Chapter 7 |
| \\(S_{\text{acc}} = S_x S_w\\) | Scale of the INT32 accumulator | Chapter 7 |
| \\(M, n\\) | Fixed-point multiplier and right-shift that approximate a real rescale factor | Chapter 9 |
| \\(g\\) | Group size in group-wise quantization | Chapter 5 |
| \\(T, K, N\\) | Number of tokens (rows of \\(X\\)), reduction length (input features) and output features of a GEMM | Chapters 5, 7 |
| \\(k, B\\) | MoE top-k routes and request batch; in the roofline formula, \\(B\\) is memory bandwidth | Chapter 1 |
| \\(P, I\\) | Peak compute throughput and arithmetic intensity in the roofline model | Chapter 1 |
| \\(D(R)\\) | Gaussian mean-squared-error rate-distortion lower bound at \\(R\\) bits per value: \\(D(R)=\\sigma^2 2^{-2R}\\) | Chapter 3 |
| \\(\\sigma^2, d\\) | Gaussian source variance and vector dimension in the rate-distortion bound | Chapter 3 |
| \\(\\Delta\\) | Uniform-grid step size | Chapter 3 |
| \\(s\\) | Per-input-channel scaling factor (SmoothQuant smoothing factor; AWQ channel scale) | Chapters 18, 21 |
| \\(\alpha\\) | Overloaded; see the next section | — |
*Table C.1 — Core quantization symbols and their home chapters.*

The GEMM symbols follow Chapter 7: \\(X\\) is [T, K], \\(W\\) is [N, K] and \\(Y\\) is [T, N]. Inside attention, \\(Q\\), \\(K\\) and \\(V\\) denote the query, key and value matrices (Chapters 17 and 22), and the context fixes which meaning of \\(K\\) applies.

## The Symbol α

The symbol \\(\alpha\\) carries several meanings, following the methods that use it. It denotes range or scale magnitudes in quantization, method exponents in Chapters 18 and 21, and statistical probabilities in Chapter 16. The text states which meaning applies wherever the symbol appears. Table C.2 separates the main uses.

| Meaning | Definition | Chapters |
|---|---|---|
| Range magnitude (absmax or clipping threshold) | The grid covers \\([-\alpha, \alpha]\\); \\(\alpha = \max\lvert r \rvert\\) under absmax, or a smaller chosen threshold that clips the tails; symmetric INT8 uses \\(S = \alpha/127\\) | 4, 6, 12, 20 |
| PACT clipping level | A learned upper bound: the activation is clamped to \\([0, \alpha]\\) and \\(\alpha\\) is trained | 14 |
| SmoothQuant migration strength | Exponent in \\(s_j = \max\lvert X_{:,j}\rvert^{\alpha} / \max\lvert W_{:,j}\rvert^{1-\alpha}\\), \\(\alpha \in [0, 1]\\) | 18 |
| AWQ scaling exponent | Exponent in \\(s_k = \bar x_k^{\alpha}\\), chosen by grid search; it plays a different role from SmoothQuant's migration strength and is called the scaling exponent | 21 |
| BitNet absmean weight scale | Mean absolute value of the weights | 14 |
| Type-I error probability | Probability of rejecting the null hypothesis when it is true in paired sample-size planning | 16 |
| Speculative-token acceptance probability | Probability that the target model accepts a draft token | 23 |
*Table C.2 — Meanings of the overloaded symbol \\(\alpha\\).*

A reader who meets \\(\alpha\\) without a nearby definition should use the local context: range or scale in quantization passages, an exponent in Chapters 18 and 21, a statistical error probability in Chapter 16, and an acceptance probability in Chapter 23.

## Additional and Overloaded Symbols

The chapters use some symbols for more than one quantity. The table gives
their context so the local definition remains authoritative. Table C.3 lists
additional chapter-specific and overloaded symbol meanings.

| Symbol | Meaning | Introduced |
|---|---|---|
| \\(A\\) | Integer accumulator before requantization; in attention, the logit matrix \\(QK^\\top/\\sqrt{d_h}\\) | Chapters 9, 17 |
| \\(b,c\\) | Counts of paired evaluation items changing from correct to wrong and wrong to correct | Chapter 16 |
| \\(b_q\\) | Integer bias code in the accumulator domain | Chapter 7 |
| \\(c\\) | Draft-model cost per token relative to one target-model step | Chapter 23 |
| \\(C_{\\mathrm{in}}, C_{\\mathrm{out}}\\) | Convolution input and output channel counts | Chapter 7 |
| \\(c_t^{KV}\\) | Compressed KV latent for token \\(t\\) in MLA | Chapter 22 |
| \\(d_c, d_R\\) | Dimensions of the MLA compressed KV latent and separate rotary-key component | Chapter 22 |
| \\(D\\) | Diagonal matrix of cross-layer-equalization channel-rescaling factors | Chapter 13 |
| \\(\\delta\\) | Target accuracy difference in evaluation planning; router-score error bound in MoE analysis | Chapters 16, 23 |
| \\(e\\) | True floating-point exponent; remaining power-of-two exponent in a Q31 rescale factor | Chapters 2, 9 |
| \\(e_u, e_c\\) | Unconditional and conditional denoiser quantization errors | Chapter 23 |
| \\(E\\) | Biased floating-point exponent field; number of experts in MoE routing | Chapters 1, 2, 23 |
| \\(f\\) | Correctness-discordance proportion in paired evaluation | Chapter 16 |
| \\(f_a\\) | Layer activation in the AdaRound reconstruction objective | Chapter 13 |
| \\(f_e(x)\\) | Output of expert \\(e\\) for input \\(x\\) | Chapter 23 |
| \\(f_{\\mathrm{reg}}\\) | AdaRound penalty that drives relaxed rounding decisions toward zero or one | Chapter 13 |
| \\(f''\\) | Second derivative used to bound interpolated-LUT error | Chapter 9 |
| \\(G\\) | Convolution group count | Chapter 7 |
| \\(g_e(x)\\) | Normalized router weight for expert \\(e\\) on input \\(x\\) | Chapter 23 |
| \\(h_{\\mathrm{LUT}}\\) | Input-code spacing between adjacent INT16 lookup-table knots | Chapter 9 |
| \\(h(V)\\) | Stretched-sigmoid, clipped fractional rounding decision in AdaRound | Chapter 13 |
| \\(H\\) | Hessian of task loss with respect to weights; \\(X^\\top X\\), the uncentered expert-input second-moment matrix | Chapters 6, 14, 23 |
| \\(H_{\\mathrm{out}}, W_{\\mathrm{out}}\\) | Convolution output height and width | Chapter 7 |
| \\(k\\) | MoE top-k routes, attention-key index, or speculative draft-window length, as specified by context | Chapters 1, 17, 23 |
| \\(k_H, k_W\\) | Convolution kernel height and width | Chapter 7 |
| \\(K_t, M_t, N_t\\) | Reduction, row and column extents of an illustrative GEMM tile | Chapter 20 |
| \\(m\\) | Stored floating-point mantissa integer; real-valued rescale factor; MoE router score gap between the kth and next expert | Chapters 2, 9, 23 |
| \\(M\\) | Normalized Q31 multiplier; flattened convolution output-position count \\(B H_{\\mathrm{out}}W_{\\mathrm{out}}\\) | Chapters 7, 9 |
| \\(n\\) | Requantization right-shift; number of paired evaluation items; number of weights in a layer when indexed as \\(n_i\\) | Chapters 9, 14, 16 |
| \\(n_i\\) | Number of weights in layer \\(i\\), used to normalize its Hessian trace | Chapter 14 |
| \\(p\\) | Stored floating-point mantissa-bit count; residual in softmax base-2 range reduction | Chapters 2, 9 |
| \\(P\\) | Peak compute throughput in the roofline model; normalized clipped reference histogram in KL calibration; attention-probability matrix | Chapters 1, 12, 17 |
| \\(P_{\\mathrm{acc}}\\) | Accumulator width in bits for the A2Q bound | Chapter 7 |
| \\(P_{\\max}\\) | Largest absolute integer product in an accumulator bound | Chapter 7 |
| \\(\\hat p\\) | Measured accuracy proportion | Chapter 16 |
| \\(Q\\) | Query/key/value matrix by attention context; normalized coarse reconstruction histogram in KL calibration | Chapters 12, 17 |
| \\(Q_N, Q_P\\) | Negative and positive integer endpoints of a quantizer's code range | Chapter 14 |
| \\(q_w^{(0)}, q_w^{(4)}\\) | Per-channel INT8 and per-group UINT4 weight codes in QoQ's two quantization levels | Chapter 20 |
| \\(R_w, R_x, R_{\\mathrm{out}}, R_q\\) | Linear signal-to-error power ratios for weights, activations, dot-product output and output requantization | Chapter 6 |
| \\(s_g, z_g\\) | Integer group step and zero-point for reconstructing the INT8-domain code in QoQ | Chapter 20 |
| \\(s_i\\) | Positive channel-rescaling factor in cross-layer equalization | Chapter 13 |
| \\(s_n\\) | Batch-normalization fold factor for output channel \\(n\\), \\(\\gamma_n/\\sqrt{\\sigma_n^2+\\epsilon}\\) | Chapter 10 |
| \\(S_0\\) | Empirical LSQ step-size initialization, \\(2\\mathbb{E}|r|/\\sqrt{Q_P}\\) | Chapter 14 |
| \\(S_1, S_2, Z_1, Z_2\\) | Scales and zero-points of the two integer-add inputs | Chapter 9 |
| \\(S_{\\mathrm{in}}, S_{\\mathrm{out}}, Z_{\\mathrm{in}}, Z_{\\mathrm{out}}\\) | Input and output domains of integer nonlinear operators | Chapter 9 |
| \\(\\mathrm{SE}(\\hat p)\\) | Estimated standard error of measured accuracy | Chapter 16 |
| \\(S(x)\\) | Set of experts selected by the MoE router for input \\(x\\) | Chapter 23 |
| \\(t\\) | Nominal clipped-tail fraction for an observer | Chapter 12 |
| \\(T\\) | GEMM token-row count; calibration-token count in MoE analysis | Chapters 5, 7, 23 |
| \\(u\\) | Floating-point unit roundoff; offset-8 unsigned INT4 code in the FP16 magic-number conversion | Chapters 2, 20 |
| \\(v\\) | Rademacher probe vector used in the Hutchinson trace estimator | Chapter 14 |
| \\(V\\) | Value matrix in attention; trainable AdaRound rounding-variable tensor | Chapters 13, 17 |
| \\(w\\) | Classifier-free guidance scale | Chapter 23 |
| \\(X_{\\max}\\) | Maximum absolute centered activation code in the A2Q bound | Chapter 7 |
| \\(\\widehat{x}\\) | Input produced by already-quantized preceding layers in AdaRound reconstruction | Chapter 13 |
| \\(X_{\\mathrm{E8M0}}\\) | Shared microscaling block scale encoded as E8M0 | Chapter 19 |
| \\(z\\) | Nonnegative integer exponent used for the softmax power-of-two shift | Chapter 9 |
| \\(z_q\\) | Standard-normal quantile at cumulative probability \\(q\\) | Chapter 16 |
| \\(\\zeta, \\eta\\) | Upper and lower stretch constants in the AdaRound relaxed-rounding function | Chapter 13 |
| \\(\\beta\\) | Annealed exponent in the AdaRound rounding regularizer | Chapter 13 |
| \\(\\beta\\) | Type-II error probability in paired sample-size planning; \\(1-\\beta\\) is statistical power | Chapter 16 |
| \\(\\Delta\\) | Uniform-grid step; target accuracy difference in evaluation planning | Chapters 3, 16 |
| \\(\\epsilon_{\\mathrm{guided}}\\) | Classifier-free-guided denoiser prediction | Chapter 23 |
| \\(\\lambda\\) | Regularizer weight in the AdaRound objective | Chapter 13 |
| \\(\\rho\\) | Outlier ratio over values sharing a scale | Chapter 13 |
| \\(\\sigma\\) | Floating-point sign; in the rotation terminology, random sign flips before a Hadamard transform | Chapters 2, 18 |
| \\(\\widetilde W\\) | AdaRound's relaxed quantized weight tensor | Chapter 13 |
| \\(\\widehat{\\Delta}\\) | Sample mean of the paired per-item accuracy differences \\(D_i\\) | Chapter 16 |
| \\(D_i\\) | Per-item reference correctness minus quantized-model correctness | Chapter 16 |
| \\(\\mathrm{SQNR}_{\\mathrm{pred}}\\) | SQNR predicted from signal mean-square power divided by \\(S^2/12\\) | Chapter 16 |
*Table C.3 — Chapter-specific and overloaded symbols.*

## Functions

The quantize and dequantize operations are:

\\[
q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{r}{S}\right) + Z,\; q_{\min},\; q_{\max}\right), \qquad \hat r = S\,(q - Z).
\\]

- \\(\mathrm{clamp}(x, a, b) = \min(\max(x, a), b)\\). The argument order is always (value, lower, upper).
- \\(\mathrm{round}(\cdot)\\) means round-half-to-even (banker's rounding, the IEEE 754 default) unless a passage states another mode. Chapter 2 compares rounding modes, and Chapter 9 shows where runtimes differ.
- \\(\lfloor\cdot\rfloor\\) and \\(\lceil\cdot\rceil\\) are floor and ceiling.

## Matrix Conventions

A linear layer computes

\\[
Y = X W^\top + b,
\\]

where \\(X\\) has shape [tokens, in_features] (or [batch, in_features]), \\(W\\) has shape [out_features, in_features], and \\(Y\\) has shape [tokens, out_features]. This matches the PyTorch `nn.Linear` storage layout.

- A **row** of \\(W\\) holds the weights of one output channel. Per-channel weight quantization assigns one scale per row (per output channel).
- A **column** of \\(W\\) multiplies one input channel of \\(X\\). Methods that rescale input channels, such as SmoothQuant (Chapter 18) and AWQ (Chapter 21), scale columns of \\(W\\).
- A convolution weight has shape [out_channels, in_channels, kH, kW]. Per-channel quantization uses axis 0.

## Datatype Names

Prose uses uppercase names: INT8, UINT8, INT4, INT32, FP32, FP16, BF16, TF32, FP8, E4M3, E5M2, NF4, MXFP4, NVFP4. Code listings use the spelling of the library shown (`torch.int8`, `np.uint8`). WxAy notation (Chapter 17) gives the weight and activation precision of a layer: W8A8 means 8-bit weights and 8-bit activations, and W4A16 means 4-bit weights with 16-bit floating-point activations. On Qualcomm NPU stacks, A16 denotes 16-bit integer activations, UINT16 with an offset by default (Chapters 17, 25).

## Units and Counting

- GB = \\(10^9\\) bytes and GiB = \\(2^{30}\\) bytes. Memory sizes that come from powers of two use GiB.
- Bandwidth uses GB/s (decimal), the convention of hardware datasheets.
- One multiply-accumulate (MAC) counts as two operations (one multiply, one add). Quoted TOPS and TFLOP/s figures follow this convention.
- Model sizes such as "7B" count parameters. A 7B model in FP16 occupies about 14 GB of weights.

## Code Listings

Listings in the text are short excerpts. Each caption names the full file under the repository's `code/` directory, organized by chapter (for example `code/ch04/affine_quant.py`). The listings target Python 3.10+, NumPy and PyTorch 2.x. Kernel-level listings are written in C-like pseudocode that compiles with a standard C compiler.

## Figures and Worked Examples

Figures are numbered per chapter (Figure 9.2 is the second figure in Chapter 9). Worked examples show every intermediate value. Results marked "illustrative" are synthetic numbers chosen to demonstrate a mechanism. All other numbers are computed exactly from the stated inputs.
