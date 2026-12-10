# Appendix C: Notation and Conventions

This appendix collects the symbols and conventions used throughout the book. Each symbol is introduced in context in the chapter listed. This page is a reference for when a symbol reappears many chapters later.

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

The GEMM symbols follow Chapter 7: \\(X\\) is [T, K], \\(W\\) is [N, K] and \\(Y\\) is [T, N]. Inside attention, \\(Q\\), \\(K\\) and \\(V\\) denote the query, key and value matrices (Chapters 17 and 22), and the context fixes which meaning of \\(K\\) applies.

## The Symbol α

The symbol \\(\alpha\\) carries four meanings, following the papers each method comes from. The first two describe the same kind of quantity, a magnitude that bounds the quantization range, and the last two are exponents with no relation to the range. The text states which meaning applies wherever the symbol appears.

| Meaning | Definition | Chapters |
|---|---|---|
| Range magnitude (absmax or clipping threshold) | The grid covers \\([-\alpha, \alpha]\\); \\(\alpha = \max\lvert r \rvert\\) under absmax, or a smaller chosen threshold that clips the tails; symmetric INT8 uses \\(S = \alpha/127\\) | 4, 6, 12, 20 |
| PACT clipping level | A learned upper bound: the activation is clamped to \\([0, \alpha]\\) and \\(\alpha\\) is trained | 14 |
| SmoothQuant migration strength | Exponent in \\(s_j = \max\lvert X_{:,j}\rvert^{\alpha} / \max\lvert W_{:,j}\rvert^{1-\alpha}\\), \\(\alpha \in [0, 1]\\) | 18 |
| AWQ scaling exponent | Exponent in \\(s_k = \bar x_k^{\alpha}\\), chosen by grid search; it plays a different role from SmoothQuant's migration strength and is called the scaling exponent | 21 |

A reader who meets \\(\alpha\\) without a nearby definition can assume the first meaning in Parts I to III and Chapter 20, and the exponent meanings only inside Chapters 18 and 21.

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

Listings in the text are short excerpts. Each caption names the full file under the repository's `code/` directory, organised by chapter (for example `code/ch04/affine_quant.py`). The listings target Python 3.10+, NumPy and PyTorch 2.x. Kernel-level listings are written in C-like pseudocode that compiles with a standard C compiler.

## Figures and Worked Examples

Figures are numbered per chapter (Figure 9.2 is the second figure in Chapter 9). Worked examples show every intermediate value. Results marked "illustrative" are synthetic numbers chosen to demonstrate a mechanism. All other numbers are computed exactly from the stated inputs.
