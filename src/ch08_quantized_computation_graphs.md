# Chapter 8: Quantized Computation Graphs

Chapter 7 followed one linear layer from 8-bit codes to an exact INT32
accumulator with scale \\(S_x S_{w,n}\\). This chapter assigns each tensor a
quantization domain, compares QDQ and QOperator graphs, and follows that
domain through scale-preserving operators and compiler lowering. The domain
checklist locates conversion boundaries and checks that every producer and
consumer agrees on a tensor's meaning.

## Quantization Domains

A **quantization domain** is the full description that turns a stored integer into a real number: the integer type, the scale \\(S\\) and the zero-point \\(Z\\), with \\(\hat r = S(q - Z)\\) as in Chapter 4. For a per-channel tensor (Chapter 5), the domain also includes the axis along which the parameters vary and one \\((S, Z)\\) pair per index on that axis. Two tensors share a domain only when all of these components match.

The same code means different things in different domains. Code 100 in the INT8 domain \\((S = 0.020, Z = 0)\\) represents 2.0, and in the domain \\((S = 0.035, Z = 0)\\) it represents 3.5. A consumer that reads codes from a producer in another domain without converting them computes with wrong values and raises no error. The domain is therefore part of a tensor's type, as much as its shape or element type.

## Quantization Boundaries

A **quantization boundary** is a point in the graph where a value moves from one domain to another. Two kinds occur. The first follows every GEMM or convolution: the INT32 accumulator, in domain \\((S_x S_{w,n}, 0)\\), must become an 8-bit tensor in the consumer's domain. The second occurs between two 8-bit tensors whose domains differ, for example where branches with different scales meet at an addition. At the edges of the quantized region, two further conversions appear: a quantize operation that turns float input into codes, and a dequantize operation that turns codes back into float.

Every boundary between integer domains is implemented by **requantization**: multiply by the ratio of scales, round, add the new zero-point and clamp to the new type's range. Chapter 9 derives that operation and its integer implementation. For this chapter, two facts suffice. Each requantization adds a rounding error of up to half an output step, and each one is work that a kernel performs. The number and placement of boundaries therefore determine both accuracy and speed.

## Two Graph Forms: QOperator and QDQ

Toolchains write quantized graphs in two forms. ONNX names them explicitly, and most other formats follow one or the other.

In the **QOperator** form, every quantized operator is a distinct integer operator whose inputs include the quantization parameters. ONNX `QLinearMatMul` and `QLinearConv` take UINT8 or INT8 tensors together with their scales and zero-points and produce an 8-bit output in a given domain. `MatMulInteger` and `ConvInteger` produce the raw INT32 accumulator and leave the conversion to later nodes. TFLite models are also in QOperator form: its `FULLY_CONNECTED` and `CONV_2D` operators read INT8 tensors, and the parameters live on the tensors. TFLite serializes its model graph in a **FlatBuffer**, a compact binary format; quantization parameters are stored with each tensor. The form states exactly which integer kernel runs. Its cost is an operator vocabulary that grows with every combination of operation and type.

In the **QDQ** form, the graph keeps its original floating-point operators and surrounds them with `QuantizeLinear` (Q) and `DequantizeLinear` (DQ) nodes. A `MatMul` whose inputs come from DQ nodes and whose output feeds a Q node means "this matrix multiply consumes and produces quantized tensors with these parameters". The semantics are defined by the float reference: dequantize the inputs, run the float operator, quantize the result. A backend that recognizes the DQ → op → Q pattern replaces it with an integer kernel (Chapter 10). A backend without that pattern still executes the graph correctly in float. ONNX Runtime recommends the QDQ form, and TensorRT consumes explicit Q/DQ nodes. PyTorch 2 Export (PT2E) is PyTorch's exported-graph quantization flow; it inserts quantization operations before a backend lowers the graph (Appendix A).

Listing 8.1 implements the two ONNX conversion operators. They define the
conversions precisely.
`QuantizeLinear` computes
\\(\mathrm{clamp}(\mathrm{round}(x/S)+Z,q_{\min},q_{\max})\\) with
round-half-to-even and saturation to the output type, and `DequantizeLinear`
computes \\((q-Z) \cdot S\\). Both accept an `axis` attribute for per-axis
parameters. Opset 19 added FP8 support and a `saturate` attribute; opset 21
added INT4/UINT4 and `block_size` for blocked scales; opset 23 added FP4 and
FP6 formats. These operator versions extend the graph's supported
representations, while backend support remains specific to each runtime. The
reference implementation below covers the UINT8 and INT8 case.

```python
import numpy as np

def quantize_linear(x, scale, zero_point, axis=None, dtype=np.uint8):
    """ONNX QuantizeLinear reference with round-half-even."""
    scale, zero_point = np.asarray(scale), np.asarray(zero_point)
    if axis is not None:                       # Broadcast per-axis parameters.
        shape = [1] * x.ndim; shape[axis] = -1
        scale, zero_point = scale.reshape(shape), zero_point.reshape(shape)
    info = np.iinfo(dtype)
    q = np.rint(x / scale) + zero_point        # np.rint rounds half to even
    return np.clip(q, info.min, info.max).astype(dtype)

def dequantize_linear(q, scale, zero_point, axis=None):
    """ONNX DequantizeLinear: (q - zero_point) * scale, computed in FP32."""
    scale, zero_point = np.asarray(scale), np.asarray(zero_point)
    if axis is not None:
        shape = [1] * q.ndim; shape[axis] = -1
        scale, zero_point = scale.reshape(shape), zero_point.reshape(shape)
    return ((q.astype(np.int32) - zero_point) * scale).astype(np.float32)

x = np.array([-2.3, 0.0, 3.7, 5.1], dtype=np.float32)
q = quantize_linear(x, 7.4 / 255, 79)
print(q, dequantize_linear(q, 7.4 / 255, 79))    # [0 79 207 255]
```

*Listing 8.1 — Reference semantics of QuantizeLinear and DequantizeLinear. Full code: `code/ch08/qdq_reference.py`.*

Figure 8.1 shows Linear1 → ReLU of the running block in both forms. The QDQ form keeps `Gemm` and `Relu` as float operators. The weight and the INT32 bias are stored as integers and reach the `Gemm` through DQ nodes, and the bias DQ uses the accumulator scale from Chapter 7.

```text
QDQ form (ONNX)                                QOperator form (TFLite)

x_q (UINT8) --DQ(0.0290196, 79)--+              x_q, w_q, b_q
w_q (INT8)  --DQ(S_w1[n], 0, axis=0)--+              |
b_q (INT32) --DQ(S_x*S_w1[n], 0)--+   |         FULLY_CONNECTED
                                  v   v           inputs carry (S, Z) on tensors
                               Gemm (float)       fused_activation = RELU
                                  |                     |
                               Relu (float)       h_q (S = 0.0891, Z = 0)
                                  |
                               Q(0.0891, 0)
                                  |
                               h_q (UINT8)
```

*Figure 8.1 — Linear1 → ReLU in QDQ form (left) and QOperator form (right). The parameters are identical; the QDQ form expresses the kernel as a pattern, and the QOperator form names it directly. TFLite uses INT8 activations; the UINT8 input is kept here so both sides use the running example's parameters.*

Listing 8.2 builds the QDQ form of Figure 8.1 with the ONNX helper API. The
DQs use `axis=0` because each row of \\(W\\) is an output channel. The full
code builds and checks the graph, then compares ONNX Runtime output codes
with the integer path from Listing 7.3; when ONNX Runtime is absent it uses
the ONNX reference evaluator.

```python
import numpy as np
from onnx import helper, numpy_helper

def qdq_linear_relu(qw, s_w, b_q, s_x, z_x, s_h):
    """QDQ Linear1 -> ReLU; qw is [out, in], s_w has one scale per row."""
    c = lambda a, name: numpy_helper.from_array(a, name)
    inits = [
        c(np.array(s_x, np.float32), "x_scale"),
        c(np.array(z_x, np.uint8), "x_zp"),
        c(qw, "w_q"),
        c(s_w.astype(np.float32), "w_scale"),
        c(np.zeros(len(s_w), np.int8), "w_zp"),
        c(b_q, "b_q"),
        c((s_x * s_w).astype(np.float32), "b_scale"),
        c(np.array(s_h, np.float32), "h_scale"),
        c(np.array(0, np.uint8), "h_zp"),
    ]
    N = helper.make_node
    nodes = [
        N("DequantizeLinear", ["x_q", "x_scale", "x_zp"], ["x_dq"]),
        N("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_dq"], axis=0),
        N("DequantizeLinear", ["b_q", "b_scale"], ["b_dq"], axis=0),
        N("Gemm", ["x_dq", "w_dq", "b_dq"], ["y"], transB=1),   # y = x W^T + b
        N("Relu", ["y"], ["h"]),
        N("QuantizeLinear", ["h", "h_scale", "h_zp"], ["h_q"]),
    ]
    return nodes, inits
```

*Listing 8.2 — Building the QDQ form of Linear1 → ReLU. Full code: `code/ch08/build_qdq_block.py`.*

### Simulated Graphs

A QDQ graph executed entirely in float is a **simulated** quantized graph. Every tensor that would be quantized passes through a quantize-then-dequantize pair, so it carries exactly the rounding and clipping of its integer domain while all arithmetic stays in float. Toolchains use simulated graphs to measure the accuracy of a quantized model before any integer kernel exists, and quantization-aware training trains through them (Chapter 14 covers the fake-quantization operator that implements this). A simulated graph and the integer graph agree on every quantized tensor's grid. They can differ by one code at individual outputs, because the simulated graph converts accumulators with a float multiply and round-half-to-even, while integer kernels use the fixed-point pipeline of Chapter 9.

## Scale-Preserving Operators

Many operators move or select values without computing new ones. For these, the output codes are a subset or rearrangement of the input codes, and the output can live in the input's domain with no conversion at all. A compiler identifies these **scale-preserving operators** and propagates the input's parameters to the output, which removes a boundary that a naive graph would contain.

| Operator | Integer behavior | Output domain |
|---|---|---|
| Reshape, Flatten, Squeeze, Unsqueeze | relabels the shape | same as input |
| Transpose, Slice, Gather | moves or selects codes | same as input |
| MaxPool, single-input Max or Min | selects codes; order is preserved because \\(S > 0\\) | same as input |
| Two-input Max or Min | compares codes from both inputs | same only when input domains match |
| Pad | inserts the code \\(Z\\) for real 0 | same as input |
| ReLU | \\(\mathrm{clamp}(q, Z, q_{\max})\\) | same as input |
| ReLU6 | \\(\mathrm{clamp}(q, Z, Z + \mathrm{round}(6/S))\\) | same as input |
| Concat | copies codes | same as input only when all inputs share one domain |
| AvgPool | sums codes and divides by the window size, with rounding | same as input; adds one rounding |
| Add, Mul, MatMul, Conv | computes new values | new domain, requantization required |
| Sigmoid, Tanh, Softmax | nonlinear | new domain; often a lookup table or float |

*Table 8.1 — Operators that preserve or change a quantization domain.*

Table 8.1 shows that ReLU belongs with the copies. Because
\\(\max(0,r)\\) corresponds to \\(\max(q,Z)\\) whenever \\(S>0\\), ReLU is a
clamp in the input domain. The exact representation of zero from Chapter 4
also makes Pad correct: the padding code is \\(Z\\), which dequantizes to
exactly 0.0. Concat and two-input Max/Min preserve a domain only when every
input shares it; Chapter 9 shows how compilers align domains at merges.

A parameter-propagation pass walks the graph in topological order, copies parameters through scale-preserving operators, and records every place where an operator that needs one input domain receives several. Listing 8.3 is a minimal version of that pass.

```python
PRESERVING = {"Reshape", "Transpose", "Flatten", "Squeeze", "Unsqueeze",
              "Slice", "Gather", "MaxPool", "Relu", "Pad"}
SAME_DOMAIN = {"Concat", "Add", "Max", "Min"}

def propagate_qparams(nodes, qp):
    """Propagate domains; report mismatches at Concat, Add, Max and Min."""
    conflicts = []
    for op, inputs, out in nodes:
        src = [qp.get(t) for t in inputs]
        if op in PRESERVING and src[0] is not None:
            qp.setdefault(out, src[0])          # same codes, same meaning
        elif op in SAME_DOMAIN and None not in src:
            if len(set(src)) == 1:
                qp.setdefault(out, src[0])
            else:                               # mismatched (dtype, S, Z)
                conflicts.append((out, src))
    return qp, conflicts

nodes = [("Reshape", ["h_q"], "h_r"), ("MaxPool", ["h_r"], "h_p"),
         ("Concat", ["h_p", "g_q"], "cat")]
qp = {"h_q": ("u8", 0.0891, 0), "g_q": ("u8", 0.0471, 0)}
print(propagate_qparams(nodes, qp))
```

*Listing 8.3 — Propagating quantization parameters through scale-preserving operators. Full code: `code/ch08/propagate_qparams.py`.*

## Lowering and the Numerical Contract

A compiler rewrites a model through one or more **intermediate
representations (IRs)**: compiler-readable program forms that expose
operations for analysis and transformation. Each lowering step replaces
operators with forms closer to the target instructions. A tensor's domain is
a **numerical contract** between its producer and consumers, and every
lowering must preserve it. If the domain changes, dependent constants such as
Chapter 7's folded bias and Chapter 9's rescale multipliers must change with
it.

MLIR (Multi-Level Intermediate Representation) hosts several IR vocabularies.
A **dialect** is a named set of operations and types within an IR. MLIR's
`quant` dialect attaches scales, zero-points and axes to integer storage;
`linalg` expresses loop-level tensor operations; TOSA (Tensor Operator Set
Architecture) specifies a portable accelerator-oriented operator set and
represents requantization with `tosa.rescale`. StableHLO (Stable High Level
Operations) is a portable tensor-operator specification used in the OpenXLA
ecosystem; its quantization extension represents uniform quantize and
dequantize operations.

These names belong to compiler stacks, not one mandatory linear pipeline.
Table 8.2 locates the representation each stack exposes and how it relates
to quantized computation. Appendix A compares the corresponding tool
profiles and runtime choices.

| Stack | Graph or IR | Quantized role |
|---|---|---|
| PyTorch PT2E | Exported ATen graph with quantized-decomposed operations | Inserts quantization semantics before backend lowering |
| MLIR | `quant`, `linalg`, and TOSA dialects | Carries domains, integer loops, and explicit rescaling |
| StableHLO and XLA (Accelerated Linear Algebra) | StableHLO operations and uniform quantized types | Preserves a portable graph before XLA target compilation |
| IREE | MLIR-based input lowered through tensor and `linalg` forms | Compiles model modules to supported CPU and accelerator backends |
| Apache TVM | Relay QNN operators and Relax IR | Represents quantized operations and optimizes model graphs before target code generation |

*Table 8.2 — Compiler stacks and their quantized graph representations.*

The table gives each system's role, not a feature guarantee for every
operator or target. PT2E (PyTorch 2 Export) produces an exported reference
graph with operations such as
`quantized_decomposed.quantize_per_tensor`; a backend such as Inductor or an
ExecuTorch delegate must match and lower the quantized pattern to a
supported kernel. StableHLO can feed the XLA or IREE compiler paths. IREE
can express an integer dot product in `linalg.generic`: its scalar body
extends signless `i8` storage with `arith.extsi` or `arith.extui`, multiplies
and accumulates in `i32`, and carries zero-point corrections as explicit
arithmetic or a folded bias. TOSA expresses a rescale with `tosa.rescale`.
TVM's Relay QNN operators keep quantized semantics explicit before code
generation; Relax is TVM's higher-level IR for graph optimization and
transformation. Appendix A's MLC-LLM entry gives a deployment example. Each
path may choose different kernel
layouts and rounding details, so the exported graph is not proof that the
target executes an integer kernel.

The `quant` type syntax records the domain compactly. In
`!quant.uniform<u8:f32, 0.029:79>`, `u8` is the storage type, `f32` is the
expressed real type, and `0.029:79` gives scale then zero-point. If the
zero-point is omitted, it is zero. In a per-axis type,
`!quant.uniform<i8:f32:0, {...}>`, the `:0` after the expressed type marks
axis 0, and the scale list has one entry for each output channel. The storage
range may also be restricted, as in `i8<-127:127>`. Figure 8.2 uses these
fields on small tensors; its values illustrate the encoding.

```text
// u8 storage, f32 expressed values, scale 0.029, zero-point 79
tensor<?x512x!quant.uniform<u8:f32, 0.029:79>>

// i8 storage in [-127, 127], per-axis on dimension 0, zero-points = 0
tensor<2x3x!quant.uniform<i8<-127:127>:f32:0, {0.0082, 0.0046}>>

// u8 storage, scale 0.0891, omitted zero-point = 0
tensor<?x256x!quant.uniform<u8:f32, 0.0891>>

// After scast, i8 is a signless eight-bit storage type
tensor<?x256xi8>
```

*Figure 8.2 — Quantized tensor types in the MLIR `quant` dialect. MLIR
integer types such as `i8` are signless: after `scast`, the type names eight
raw bits, while the quantized type supplies their signed interpretation.*

The `qcast`, `dcast`, and `scast` operations respectively quantize,
dequantize, and expose the stored integer codes to lower-level arithmetic.
After a pass replaces a QDQ pattern with integer operations, `scast` removes
the quantized wrapper; the explicit zero-point corrections and output
rescale preserve the numerical contract.

TFLite stores scales, zero-points and a `quantized_dimension` on each tensor
in its FlatBuffer model. Its INT8 convention uses symmetric weights with
zero-point 0 and per-axis weight scales; activations use per-tensor scales
and may have a nonzero zero-point; bias is INT32 at scale
\\(S_x S_{w,n}\\) and zero-point 0.

The quantized axis must match the layout. For a linear weight stored as
[out, in], the axis is 0. ONNX and PyTorch store convolution weights as
[out, in, kH, kW], again with axis 0. TFLite stores ordinary convolution
weights as [out, kH, kW, in] with axis 0, and depthwise convolution (one
filter per input channel) weights as [1, kH, kW, channels] with axis 3. A
converter that transposes a weight without updating its axis attaches each
channel's scale to the wrong channel, and the model runs with wrong outputs.
Check the axis whenever a layout changes.

## Domain-Consistency Checklist

Before accepting a converted graph, compare each quantized tensor's dtype,
scale, zero-point and per-axis dimension against its producer and consumers.
The checks below catch contracts that a graph can violate without a shape or
type error.

1. **Bias:** verify INT32 bias uses scale \\(S_xS_{w,n}\\) and zero-point 0
   for each output channel.
2. **Per-axis weights:** verify the axis still names the output-channel
   dimension after every transpose or layout conversion.
3. **Merges:** verify Add and Concat inputs share dtype, scale and
   zero-point; insert an explicit requantization when they do not.
4. **ReLU fusion:** when the target fuses ReLU as a lower clamp at the
   quantization boundary, choose an output domain with \\(Z_y=q_{\min}\\);
   otherwise confirm the backend clamps at \\(Z_y\\) explicitly.

## Walkthrough: Boundaries in the Running Block

Table 8.3 records each running-block tensor's domain and the operation that
produces it.

| Tensor | Type | Domain | Produced by |
|---|---|---|---|
| \\(x_f\\) | FP32 | — | model input |
| \\(x\\) | UINT8 | \\((0.0290196, 79)\\) | quantize (boundary B0) |
| \\(A_1\\) | INT32 | \\((S_x S_{w_1,n}, 0)\\) per channel | Linear1 integer GEMM, folded bias |
| \\(h\\) | UINT8 | \\((0.0891, 0)\\) | requantize with ReLU clamp (boundary B1) |
| \\(A_2\\) | INT32 | \\((S_h S_{w_2,n}, 0)\\) per channel | Linear2 integer GEMM, bias |
| \\(y\\) | INT8 | \\((0.05, -4)\\) | requantize (boundary B2) |
| \\(y_f\\) | FP32 | — | dequantize (boundary B3) |

*Table 8.3 — Tensor domains and conversion boundaries in the running block.*

Figure 8.3 marks the two requantization boundaries, B1 and B2, one after
each GEMM. B0 and B3 sit at the edges of the quantized region and run once
per block input and output. Inside a larger quantized model, B0 and B3
disappear because neighboring layers already produce and consume codes.

```text
x_f --B0--> x (u8) --Linear1--> A1 (i32) --B1: requant + ReLU--> h (u8)
                                                                           |
y_f <--B3: dequantize-- y (i8) <--B2: requant-- A2 (i32) <--Linear2--------+
```

*Figure 8.3 — Boundaries in the running block. B1 and B2 are requantizations from an INT32 accumulator; B0 and B3 are the edges of the quantized region.*

Three details of this walkthrough recur in later chapters. First, ReLU costs nothing. The hidden activation has \\(Z_h = 0 = q_{\min}\\), so the clamp that B1 performs anyway already implements ReLU, and the ReLU operator disappears into the boundary. The choice of the hidden domain made ReLU scale-preserving. Second, Linear2 has no activation zero-point correction. Because \\(Z_h = 0\\), the weight-sum term of Chapter 7 is zero, and Linear2's bias needs no fold. Linear1 needs the fold because \\(Z_x = 79\\). Third, every boundary sits immediately after a GEMM, where the accumulator is still in registers. Chapter 10 exploits that position to perform the conversion inside the GEMM kernel.

The count generalises. A chain of \\(L\\) quantized GEMM or convolution layers has about \\(L\\) requantization boundaries, one per layer output. Each merge point whose inputs arrive in different domains adds more, and each operator that falls back to float adds a dequantize and a quantize. Scale-preserving operators add none. The boundary count of a compiled model is a direct measure of how many independent rounding errors it adds and how many conversions it executes, and you can read it from the final graph by counting requantize, quantize and dequantize operations.

## Summary

A quantized graph assigns every tensor a domain: integer type, scale, zero-point and, for per-channel tensors, an axis. Where a value moves between domains, the graph has a boundary, implemented by a requantization between integer domains or by quantize and dequantize at the edges of the quantized region. Toolchains write these graphs in QOperator form, with dedicated integer operators, or in QDQ form, with float operators wrapped in quantize and dequantize nodes that a backend recognizes as patterns. A QDQ graph run in float is a simulated graph that reproduces each tensor's grid.

Operators that move, select or compare codes preserve their domain; Add and
Concat require matching input domains. MLIR, StableHLO, TOSA, PT2E, XLA, IREE
and TVM expose quantized operations at different compiler stages, while
lowering must preserve each tensor's domain. The checklist verifies bias
scales, per-axis layouts, merge domains and ReLU fusion conditions. In the
running block, the two GEMM outputs are the only requantization boundaries,
and \\(Z_h=0\\) makes ReLU free and removes Linear2's zero-point correction.

The two requantization boundaries still need a fixed-point multiplier and
shift to map INT32 values to output codes; Chapter 9 derives that conversion.

## Further Reading

- ONNX. (2026). *ONNX Operator Specification*. Documentation.
- ONNX Runtime. (2026). *Quantize ONNX Models*. Documentation.
- MLIR Project. (2026). *'quant' Dialect*. Documentation.
- MLIR Project. (2026). *TOSA Dialect*. Documentation.
- OpenXLA. (2025). *StableHLO Quantization*. Documentation.
- IREE. (2024). *IREE / MLIR / Linalg Tutorial*. Documentation.
- Apache TVM. (2021). *RFC: Quantization in TVM*. Apache TVM Discuss.
- Apache TVM. (2026). *Relax IR*. Documentation.
- PyTorch. (2026). *PT2E Quantization*. torchao documentation.
- TensorFlow Lite. (2026). *8-Bit Quantization Specification*. Documentation.
- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
