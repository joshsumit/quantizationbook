# Chapter 10: Operator Fusion and Graph Rewrites

Chapter 9 showed that every requantization boundary rounds once and that the errors compound with depth. Each boundary also has a performance cost: the producer writes the tensor to memory and the consumer reads it back. Many boundaries in a framework graph exist only because the framework expresses a computation as several operators, such as a convolution followed by batch normalization followed by ReLU, that a compiler can execute as one.

This chapter covers the graph rewrites that remove those boundaries. It starts with batch-norm folding, an offline rewrite that changes the weights and bias and removes an operator entirely. It then shows how the requantization of Chapter 9 moves into the final stage of the GEMM kernel, how compilers find fusible patterns, which patterns backends support, and how much memory traffic fusion saves. It ends with the rule that connects this Part to Part III: calibrate the graph after fusing it. Afterwards you can predict which boundaries a compiler will remove, verify that it did, and explain the numerical difference between a fused and an unfused model.

## What Fusion Does

**Operator fusion** replaces a chain of operators with a single operator that computes the whole chain, keeping intermediate values in registers or on-chip memory. Fusion takes two forms. Some fusions are rewrites of the model's parameters: batch-norm folding changes the weights and bias so that the batch-norm operator disappears. Others are kernel fusions: the kernel for the first operator performs the following operators' work on its output before storing it. Both remove intermediate tensors, and with them the boundaries those tensors carried.

A fused and an unfused graph compute the same function in exact arithmetic and different functions in finite precision. The unfused graph rounds at each intermediate boundary; the fused graph rounds once at the end. The fused result is usually closer to the float reference, as a later section shows with numbers. That difference matters for testing: a fused model cannot be validated against outputs from the unfused model with an exact comparison.

## Batch-Norm Folding

Batch normalization (BN) normalises each channel with statistics collected during training. At inference time the statistics are constants, and BN applied to a linear or convolution output \\(z_n\\) in channel \\(n\\) is a per-channel affine map:

\\[
\mathrm{BN}(z_n) = \gamma_n \frac{z_n - \mu_n}{\sqrt{\sigma_n^2 + \epsilon}} + \beta_n ,
\\]

with learned scale \\(\gamma_n\\) and shift \\(\beta_n\\), running mean \\(\mu_n\\) and running variance \\(\sigma_n^2\\). An affine map after a linear map is another linear map, so the two collapse into one. With the per-channel factor \\(s_n = \gamma_n / \sqrt{\sigma_n^2 + \epsilon}\\), the folded parameters are

\\[
W^{\prime}\_{n,:} = s_n W_{n,:}, \qquad b^{\prime}\_n = (b_n - \mu_n) s_n + \beta_n .
\\]

Row \\(n\\) of the weight, which belongs to output channel \\(n\\), is scaled by \\(s_n\\), and the bias absorbs the mean and shift. **Batch-norm folding** applies this rewrite once, offline, before quantization. The BN operator leaves the graph, along with the intermediate tensor between the layer and the BN.

A worked example makes every number explicit. One output channel has weight row \\(w = [0.40, -0.23, 0.11]\\) and bias \\(b = 0.05\\). Its BN parameters are \\(\gamma = 1.2\\), \\(\beta = 0.1\\), \\(\mu = 0.5\\), \\(\sigma^2 = 0.25\\) and \\(\epsilon = 10^{-5}\\).

1. Factor: \\(s = 1.2 / \sqrt{0.25001} = 2.39995\\).
2. Weights: \\(w^{\prime} = 2.39995 \times [0.40, -0.23, 0.11] = [0.95998, -0.55199, 0.26399]\\).
3. Bias: \\(b^{\prime} = (0.05 - 0.5) \times 2.39995 + 0.1 = -0.97998\\).

For the input \\(x = [1.0, 2.0, -0.5]\\), the original layer gives \\(w \cdot x + b = -0.065\\), and BN maps that to \\(2.39995 \times (-0.065 - 0.5) + 0.1 = -1.25597\\). The folded layer gives \\(w^{\prime} \cdot x + b^{\prime} = -1.25597\\), the same value.

```python
import numpy as np

def fold_bn(W, b, gamma, beta, mean, var, eps=1e-5):
    """Fold y = gamma * (W x + b - mean) / sqrt(var + eps) + beta into W', b'.
    W: [out, in] (or [out, in, kH, kW]); all BN vectors: [out]."""
    s = gamma / np.sqrt(var + eps)                      # per-output-channel factor
    W_fold = W * s.reshape(-1, *([1] * (W.ndim - 1)))   # scale row n by s[n]
    b_fold = (b - mean) * s + beta
    return W_fold, b_fold

W = np.array([[0.40, -0.23, 0.11]]); b = np.array([0.05])
Wf, bf = fold_bn(W, b, gamma=np.array([1.2]), beta=np.array([0.1]),
                 mean=np.array([0.5]), var=np.array([0.25]))
print(Wf, bf)        # [[ 0.95998 -0.55199  0.26399]] [-0.97998]

x = np.array([1.0, 2.0, -0.5])
y_ref = 1.2 * (W @ x + b - 0.5) / np.sqrt(0.25 + 1e-5) + 0.1
assert np.allclose(Wf @ x + bf, y_ref)
```

*Listing 10.1 — Folding batch normalization into the preceding layer's weights and bias. Full code: `code/ch10/fold_bn.py`.*

### Folding and Weight Quantization

Folding must happen before the weights are quantized, because it changes the weight values. Its interaction with granularity (Chapter 5) explains why per-channel weight quantization is the norm for convolutional networks. With symmetric per-channel absmax scales, multiplying a row by a positive \\(s_n\\) multiplies its absmax, and therefore its scale, by the same factor. The integer codes do not change. In the example, the codes are [127, -73, 35] before and after folding; only the scale changes, from 0.0031496 to 0.0075589, a factor of 2.39995. A negative \\(\gamma_n\\) flips the signs of the codes and nothing else.

Per-tensor weight quantization has no such protection. The factors \\(s_n\\) vary across channels, often by an order of magnitude, so folding stretches some rows and shrinks others. One shared scale must then cover the largest folded row, and channels with small \\(s_n\\) lose resolution. Quantization-aware training handles BN differently, because the statistics still change during training; Chapter 14 covers that case.

## The Numerical Effect of Folding

The benefit of folding is easiest to see in a model where it does not happen, for example because the runtime executes BN as a separate quantized operator. Consider a variant of the running block with a BN between Linear1 and ReLU. For one channel, the BN is the affine map \\(0.8 z - 1.5\\). In the unfused path, boundary B1 requantizes Linear1's accumulator to INT8 at \\(S = 0.0891\\), and the BN operator reads those codes and requantizes its result to INT8 at \\(S = 0.0625\\). In the folded path, Linear1 already includes the BN, and a single boundary requantizes to \\(S = 0.0625\\). Folding multiplies this channel's weights by 0.8, so, as the previous section showed, the weight codes stay the same while \\(S_w\\) and the accumulator scale \\(S_x S_w\\) shrink by the same factor of 0.8; the comparison works with real values, so the two paths need not share an accumulator scale.

- **Accumulator 47,382.** The real value 11.2295 maps through BN to 7.4836. Folded: \\(7.4836/0.0625 = 119.74 \to 120\\). Unfused: B1 gives code 126, which represents 11.2266; BN maps that to 7.4813, and \\(7.4813/0.0625 = 119.70 \to 120\\). Both paths give 120.
- **Accumulator 47,303.** The real value 11.2108 maps to 7.4686. Folded: \\(119.50 \to 119\\). Unfused: B1 again gives code 126, because 47,303 and 47,382 collide at that boundary, and the BN output rounds to 120. The paths disagree by one code.

Sweeping every accumulator value from 0 to 47,745, the range in which the unfused path's intermediate INT8 tensor does not clip, quantifies the difference. The two paths disagree on 28.7% of values, always by exactly one code. The root-mean-square error against the float result is 0.0181 for the folded path and 0.0274 for the unfused path. The folded figure equals \\(0.0625/\sqrt{12} = 0.0180\\), the single-rounding noise of Chapter 6. The unfused figure matches two independent rounding sources: \\(\sqrt{(0.0625^2 + (0.8 \times 0.0891)^2)/12} = 0.0274\\), where the second term is the intermediate step carried through the BN gain of 0.8. Folding removed one entire noise source.

## Epilogue Fusion

A GEMM kernel has two phases. The **main loop** iterates over the reduction dimension and accumulates a tile of outputs in INT32 registers. The **epilogue** runs once per output element after the loop finishes, and it is where the result is converted and stored. An unfused kernel stores the INT32 accumulators, four bytes per element, and a separate requantization kernel reads them back. **Epilogue fusion** performs the per-element work of Chapters 7 and 9 while the accumulator is still in registers: add the folded bias, apply the per-channel multiplier and shift, add the output zero-point, clamp with the activation bounds, and store one 8-bit code.

```c
#include <stdint.h>
/* Epilogue of an INT8 GEMM tile: runs once per output element while the INT32
   accumulator is still in registers. Uses multiply_by_quantized_multiplier
   from Listing 9.2. bias_fold already contains Z_x * sum(W) (Chapter 7). */
#define MT 4
#define NT 16
void gemm_tile_epilogue(int32_t acc[MT][NT], int n0,
                        const int32_t *bias_fold, const int32_t *M, const int *shift,
                        int32_t z_out, int32_t act_min, int32_t act_max,
                        uint8_t *Y, int ldy, int m0) {
    for (int i = 0; i < MT; ++i) {
        for (int j = 0; j < NT; ++j) {
            int n = n0 + j;                                  /* output channel */
            int32_t v = acc[i][j] + bias_fold[n];            /* 1. bias */
            v = multiply_by_quantized_multiplier(v, M[n], shift[n]); /* 2. rescale */
            v += z_out;                                      /* 3. zero-point */
            v = v < act_min ? act_min : (v > act_max ? act_max : v); /* 4. ReLU + clamp */
            Y[(m0 + i) * ldy + n] = (uint8_t)v;              /* 5. one INT8 store */
        }
    }
}
```

*Listing 10.2 — A fused requantization epilogue for an INT8 GEMM tile. Full code: `code/ch10/gemm_epilogue.c`.*

The epilogue is where most fusion in quantized inference happens. Kernel libraries expose it as a configurable stage: CUTLASS composes epilogue functors and visitors, oneDNN attaches "post-ops" to a primitive, and XNNPACK and TFLite build the bias, requantization and activation clamp into every quantized GEMM and convolution. A residual addition can join the epilogue as well. The kernel reads the skip tensor's codes and adds them with the scheme of Chapter 9 before storing, which removes the separate add operator and its pass over memory. Listing 10.2 places the bias in the epilogue; Listing 7.1 initialised the accumulator with it. Both are correct, and kernels choose whichever fits their register allocation.

Two further rewrites remove conversions between adjacent boundaries. When a requantization feeds directly into another requantization with nothing in between, the two rescales compose: the factor is \\(m_1 m_2\\), and one fixed-point multiplier replaces two roundings. In QDQ graphs, a `DequantizeLinear`, a scale-preserving operator and a `QuantizeLinear` with identical parameters collapse to the operator acting directly on the codes, because dequantize-then-quantize with equal parameters is the identity on codes (the reverse order, quantize-then-dequantize, is the rounding step itself and never cancels), and a `DequantizeLinear` followed by a `QuantizeLinear` with different parameters becomes a single requantization.

## Graph Rewriting and Pattern Matching

Compilers implement fusion as **graph rewriting**: a pass searches the graph for a subgraph that matches a pattern, checks side conditions, and replaces the match with an equivalent operator. For a QDQ graph (Chapter 8), the central pattern is a GEMM or convolution whose inputs come from `DequantizeLinear` nodes and whose output, possibly through a ReLU, feeds a `QuantizeLinear` node. The replacement is one integer operator whose epilogue performs Listing 10.2.

The side conditions carry the correctness. The intermediate tensor must have a single consumer, because a second consumer still needs it materialised. The weight must be a constant with a per-channel axis that matches the output-channel dimension. The activation must be one that the epilogue can express, and the types must be ones the target kernel supports. When any condition fails, the pass leaves the subgraph unchanged, and the operators run in float with the Q and DQ nodes executed as separate conversions. The listing implements the pattern and its single-consumer checks on a minimal node list.

```python
def fuse_qdq_gemm(nodes):
    """Rewrite DQ(x), DQ(w), DQ(b) -> Gemm -> [Relu] -> Q into one QLinearGemm node.
    nodes: topologically ordered dicts {op, inputs, outputs, attrs}."""
    prod = {o: n for n in nodes for o in n["outputs"]}
    users = {}
    for n in nodes:
        for t in n["inputs"]:
            users.setdefault(t, []).append(n)
    sole_user = lambda t: users[t][0] if len(users.get(t, [])) == 1 else None
    dead, replace = set(), {}
    for g in (n for n in nodes if n["op"] == "Gemm"):
        dqs = [prod.get(t) for t in g["inputs"]]
        if any(d is None or d["op"] != "DequantizeLinear" for d in dqs):
            continue
        relu = sole_user(g["outputs"][0])
        relu = relu if relu and relu["op"] == "Relu" else None
        q = sole_user((relu or g)["outputs"][0])
        if q is None or q["op"] != "QuantizeLinear":
            continue                                   # no Q consumer: stays float
        replace[id(q)] = {"op": "QLinearGemm", "outputs": q["outputs"],
                          "inputs": [t for d in dqs for t in d["inputs"]] + q["inputs"][1:],
                          "attrs": {"activation": "Relu" if relu else None}}
        dead |= {id(g)} | ({id(relu)} if relu else set())
        dead |= {id(d) for d in dqs if sole_user(d["outputs"][0]) is g}
    return [replace.get(id(n), n) for n in nodes if id(n) not in dead]
```

*Listing 10.3 — A QDQ fusion pass that rewrites DQ → Gemm → ReLU → Q into one integer operator. `QLinearGemm` is an illustrative operator name. Full code: `code/ch10/fuse_qdq_gemm.py`.*

Production compilers organise many such patterns into ordered passes. A typical order folds BN first, then fuses activations into their producers, then propagates parameters through scale-preserving operators (Listing 8.3), and finally replaces the remaining QDQ patterns with integer operators. PyTorch exposes module-level fusion (`fuse_modules`) and pattern-based fusion in its export flow; ONNX Runtime applies QDQ selectors and actions during graph optimization; MLIR-based compilers express the patterns as declarative rewrite rules. In every toolchain, inspect the optimized graph to confirm the result. ONNX Runtime can save its optimized model, TensorRT reports the layers it built, and TFLite's model analyzer lists the operators in the converted file. Count the remaining Q, DQ and requantize operations; each one is a boundary that fusion did not remove.

## Fusion Recipes

Each backend supports a fixed set of fusible patterns, its **fusion recipes**. The table lists the recipes that quantized backends commonly provide and what each removes.

| Pattern | Mechanism | Removes |
|---|---|---|
| Conv or Linear → BatchNorm | offline fold into weights and bias | the BN operator and its boundary |
| Conv or Linear → ReLU / ReLU6 | clamp bounds in the epilogue | the activation operator |
| Conv → Add (→ ReLU) | residual add in the epilogue | the add operator and one tensor pass |
| Linear → GELU / SiLU (Chapter 17) | lookup table or float math in the epilogue, where supported | the activation operator |
| Requantize → Requantize | multipliers composed offline | one rounding |
| DQ → Q with equal parameters | cancelled (identity on codes) | two conversions |

Patterns outside a backend's list stay unfused, and Chapter 11 treats that as part of the backend's capability envelope. Residual adds deserve a count. ResNet-50 has 16 bottleneck blocks, arranged in stages of 3, 4, 6 and 3, and each block ends with one residual addition. Each of those 16 adds either fuses into the epilogue of the block's last convolution or runs as a separate integer add; with mismatched input domains, each also needs the rescales of Chapter 9. Transformer decoder layers (Chapter 17) have two residual adds each, so a 32-layer model has 64.

## Memory Traffic Saved by Fusion

Fusion also removes memory traffic, and in memory-bound layers (Chapter 1) that is the larger gain. Take a convolution output of shape [1, 256, 56, 56] in INT8, which occupies 802,816 bytes, about 0.80 MB. An unfused Conv → BN → ReLU sequence moves this tensor six times: the convolution writes it, the BN reads and writes it, the ReLU reads and writes it, and the next layer reads it. That is 4.82 MB. The fused operator writes it once and the next layer reads it once, 1.61 MB. Fusion saves 3.21 MB per layer, about 3.6 µs at 900 GB/s. If the unfused convolution also wrote its INT32 accumulator for a separate requantization kernel, that tensor alone would add 3.2 MB in each direction.

The same mechanism applies when activations stay in floating point. In weight-only quantization (Chapter 1 introduced the distinction; Chapter 20 covers it in full), the GEMM dequantizes weights inside the kernel and produces FP16 activations, so there are no activation requantization boundaries to remove. Fusion still matters there, for traffic and kernel launches alone: a fused Linear → activation kernel writes its FP16 output once, while the unfused pair writes, reads and writes it again. Fusion in a full-integer graph reduces both rounding error and traffic; in a weight-only graph it reduces traffic.

## Fuse Before You Calibrate

Fusion determines which tensors exist in the deployed graph, and calibration (Chapter 12) assigns a domain to each tensor by observing its values. The order of the two steps therefore matters. In the unfused graph, an observer sits on the intermediate tensor between Linear1 and BN and gives it a domain of its own, INT8 at \\(S = 0.0891\\) in the example. After folding, that tensor does not exist. The fused layer's output is the post-BN value, whose range is different. A domain calibrated on the unfused graph either belongs to a tensor that is gone or describes the wrong distribution for the tensor that remains.

The rule is to apply every rewrite the deployment compiler will apply, including BN folding, activation fusion and scale-preserving propagation, and then calibrate the resulting graph. Toolchains build this into their flows: PyTorch requires fusion before observers are inserted, and accelerator toolchains fold BN during model import. When a model's accuracy on the target differs from its accuracy in the simulated graph, check first that both were built from the same fused graph. Chapter 16 names this mechanism Graph Mismatch.

## Summary

Fusion replaces chains of operators with one operator and removes the boundaries between them. Batch-norm folding is an offline rewrite that scales each weight row by \\(\gamma_n/\sqrt{\sigma_n^2+\epsilon}\\) and absorbs the mean and shift into the bias; with per-channel symmetric weights it changes only the scales and leaves the integer codes unchanged. Compared with a runtime BN operator, folding removes one rounding source, and in the worked sweep it reduced the RMS error from 0.0274 to 0.0181, the single-rounding level.

Epilogue fusion performs bias addition, per-channel requantization, the zero-point, the activation clamp and optionally a residual add while the accumulator is in registers, so each GEMM stores one 8-bit tensor. Compilers implement fusion as pattern-matching passes with side conditions, and each backend supports a fixed set of recipes. Fusion saves about 3.2 MB of traffic for each fused Conv → BN → ReLU on a [1, 256, 56, 56] INT8 tensor, and in weight-only graphs traffic is its only benefit. Calibration must run on the fused graph, because fusion decides which tensors exist.

Fusion recipes, supported types and kernel layouts all come from the target hardware. Chapter 11 turns to that hardware: the instructions that execute integer dot products, the capability envelope that decides which operators run natively, and the cost of everything outside it.

## Further Reading

- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR. (Batch-norm folding for integer inference.)
- Krishnamoorthi, R. (2018). *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*. arXiv:1806.08342.
- He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR. (ResNet-50 block structure.)
- NVIDIA. *CUTLASS*. CUTLASS documentation. (Epilogue and epilogue visitor tree.)
- oneDNN. *Primitive Attributes: Post-ops* and *Int8 Inference*. oneDNN documentation.
- PyTorch. *Quantization*. PyTorch documentation. (Module fusion and the export-based flow.)
