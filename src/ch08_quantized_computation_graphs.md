# Chapter 8: Quantized Computation Graphs

Chapter 7 followed one linear layer from 8-bit codes to an exact INT32 accumulator with scale \\(S_x S_{w,n}\\). A model is a graph of many such operators, and each tensor in it carries its own scale and zero-point. The INT32 accumulator of Linear1 and the UINT8 input of Linear2 hold the same quantity in two different representations, and something in the graph has to say where the representation changes and what the change means.

This chapter describes how quantized models are written down and compiled. It defines the quantization domain of a tensor and the boundaries between domains, compares the two graph forms that ONNX and most toolchains use, identifies the operators that leave a domain unchanged, and shows how compiler IRs such as the MLIR `quant` dialect and the TFLite flatbuffer encode the parameters. It ends with the single walkthrough of boundaries in the running block. Afterwards you can read a quantized graph, predict where its conversions happen, and check that each tensor's parameters are consistent with its producers and consumers.

## Quantization Domains

A **quantization domain** is the full description that turns a stored integer into a real number: the integer type, the scale \\(S\\) and the zero-point \\(Z\\), with \\(\hat r = S(q - Z)\\) as in Chapter 4. For a per-channel tensor (Chapter 5), the domain also includes the axis along which the parameters vary and one \\((S, Z)\\) pair per index on that axis. Two tensors share a domain only when all of these components match.

The same code means different things in different domains. Code 100 in the INT8 domain \\((S = 0.020, Z = 0)\\) represents 2.0, and in the domain \\((S = 0.035, Z = 0)\\) it represents 3.5. A consumer that reads codes from a producer in another domain without converting them computes with wrong values and raises no error. The domain is therefore part of a tensor's type, as much as its shape or element type.

## Quantization Boundaries

A **quantization boundary** is a point in the graph where a value moves from one domain to another. Two kinds occur. The first follows every GEMM or convolution: the INT32 accumulator, in domain \\((S_x S_{w,n}, 0)\\), must become an 8-bit tensor in the consumer's domain. The second occurs between two 8-bit tensors whose domains differ, for example where branches with different scales meet at an addition. At the edges of the quantized region, two further conversions appear: a quantize operation that turns float input into codes, and a dequantize operation that turns codes back into float.

Every boundary between integer domains is implemented by **requantization**: multiply by the ratio of scales, round, add the new zero-point and clamp to the new type's range. Chapter 9 derives that operation and its integer implementation. For this chapter, two facts suffice. Each requantization adds a rounding error of up to half an output step, and each one is work that a kernel performs. The number and placement of boundaries therefore determine both accuracy and speed.

## Two Graph Forms: QOperator and QDQ

Toolchains write quantized graphs in two forms. ONNX names them explicitly, and most other formats follow one or the other.

In the **QOperator** form, every quantized operator is a distinct integer operator whose inputs include the quantization parameters. ONNX `QLinearMatMul` and `QLinearConv` take UINT8 or INT8 tensors together with their scales and zero-points and produce an 8-bit output in a given domain. `MatMulInteger` and `ConvInteger` produce the raw INT32 accumulator and leave the conversion to later nodes. TFLite models are also in QOperator form: its `FULLY_CONNECTED` and `CONV_2D` operators read INT8 tensors, and the parameters live on the tensors. The form states exactly which integer kernel runs. Its cost is an operator vocabulary that grows with every combination of operation and type.

In the **QDQ** form, the graph keeps its original floating-point operators and surrounds them with `QuantizeLinear` (Q) and `DequantizeLinear` (DQ) nodes. A `MatMul` whose inputs come from DQ nodes and whose output feeds a Q node means "this matrix multiply consumes and produces quantized tensors with these parameters". The semantics are defined by the float reference: dequantize the inputs, run the float operator, quantize the result. A backend that recognises the DQ → op → Q pattern replaces it with an integer kernel (Chapter 10). A backend without that pattern still executes the graph correctly in float. ONNX Runtime recommends the QDQ form, TensorRT consumes explicit Q/DQ nodes, and PyTorch's export-based quantization flow produces graphs of the same shape.

The two ONNX conversion operators define the conversions precisely. `QuantizeLinear` computes \\(\mathrm{clamp}(\mathrm{round}(x/S) + Z, q_{\min}, q_{\max})\\) with round-half-to-even and saturation to the output type, and `DequantizeLinear` computes \\((q - Z) \cdot S\\). Both accept an `axis` attribute for per-channel parameters. The reference implementation below matches that specification.

```python
import numpy as np

def quantize_linear(x, scale, zero_point, axis=None, dtype=np.uint8):
    """ONNX QuantizeLinear: saturate(round_half_even(x / scale) + zero_point)."""
    scale, zero_point = np.asarray(scale), np.asarray(zero_point)
    if axis is not None:                       # per-axis: broadcast along `axis`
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

The listing builds the QDQ form of Figure 8.1 with the ONNX helper API. The DQ node for the weights uses `axis=0` because each row of \\(W\\) is an output channel.

```python
import numpy as np
from onnx import helper, numpy_helper

def qdq_linear_relu(qw, s_w, b_q, s_x, z_x, s_h):
    """QDQ form of Linear1 -> ReLU. qw: int8 [out, in], s_w: per-channel scales [out]."""
    c = lambda a, name: numpy_helper.from_array(a, name)
    inits = [c(np.array(s_x, np.float32), "x_scale"), c(np.array(z_x, np.uint8), "x_zp"),
             c(qw, "w_q"), c(s_w.astype(np.float32), "w_scale"),
             c(np.zeros(len(s_w), np.int8), "w_zp"),
             c(b_q, "b_q"), c((s_x * s_w).astype(np.float32), "b_scale"),
             c(np.array(s_h, np.float32), "h_scale"), c(np.array(0, np.uint8), "h_zp")]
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

| Operator | Integer behaviour | Output domain |
|---|---|---|
| Reshape, Flatten, Squeeze, Unsqueeze | relabels the shape | same as input |
| Transpose, Slice, Gather | moves or selects codes | same as input |
| MaxPool, Max, Min | compares codes; order is preserved because \\(S > 0\\) | same as input |
| Pad | inserts the code \\(Z\\) for real 0 | same as input |
| ReLU | \\(\mathrm{clamp}(q, Z, q_{\max})\\) | same as input |
| ReLU6 | \\(\mathrm{clamp}(q, Z, Z + \mathrm{round}(6/S))\\) | same as input |
| Concat | copies codes | same as input only when all inputs share one domain |
| AvgPool | sums codes and divides by the window size, with rounding | same as input; adds one rounding |
| Add, Mul, MatMul, Conv | computes new values | new domain, requantization required |
| Sigmoid, Tanh, Softmax | nonlinear | new domain; often a lookup table or float |

The table shows that ReLU belongs with the copies. Because \\(\max(0, r)\\) corresponds to \\(\max(q, Z)\\) whenever \\(S > 0\\), ReLU is a clamp in the input domain. The exact representation of zero from Chapter 4 makes this work, and it also makes Pad correct: the padding code is \\(Z\\), which dequantizes to exactly 0.0. Concat is scale-preserving only conditionally, and Chapter 9 shows how compilers make its inputs agree.

A parameter-propagation pass walks the graph in topological order, copies parameters through scale-preserving operators, and records every place where an operator that needs one input domain receives several. The listing is a minimal version of that pass.

```python
PRESERVING = {"Reshape", "Transpose", "Flatten", "Squeeze", "Unsqueeze",
              "Slice", "Gather", "MaxPool", "Relu", "Pad"}

def propagate_qparams(nodes, qp):
    """nodes: topologically sorted (op, inputs, output); qp: tensor -> (dtype, S, Z).
    Copies parameters through scale-preserving ops and reports where a
    concat or elementwise op receives inputs from different domains."""
    conflicts = []
    for op, inputs, out in nodes:
        src = [qp.get(t) for t in inputs]
        if op in PRESERVING and src[0] is not None:
            qp.setdefault(out, src[0])          # same codes, same meaning
        elif op in ("Concat", "Add") and None not in src:
            if len(set(src)) > 1:               # mismatched (dtype, S, Z)
                conflicts.append((out, src))
    return qp, conflicts

nodes = [("Reshape", ["h_q"], "h_r"), ("MaxPool", ["h_r"], "h_p"),
         ("Concat", ["h_p", "g_q"], "cat")]
qp = {"h_q": ("u8", 0.0891, 0), "g_q": ("u8", 0.0471, 0)}
print(propagate_qparams(nodes, qp))
```

*Listing 8.3 — Propagating quantization parameters through scale-preserving operators. Full code: `code/ch08/propagate_qparams.py`.*

## Lowering and the Numerical Contract

A compiler turns the framework graph into kernels in stages, a process called **lowering**. Each stage replaces operators with lower-level ones that are closer to the target's instructions. Quantization adds a constraint to every stage: each tensor's domain is part of a **numerical contract** between its producer and its consumers, and lowering must preserve it. If a producer's output domain changes, every consumer's precomputed constants, including the folded bias of Chapter 7 and the multipliers of Chapter 9, become wrong. Static quantization fixes all domains at compile time (Chapter 4), and the rest of the compiler treats them as immutable.

Compiler IRs carry the domain in the tensor type. In MLIR, the `quant` dialect defines a uniform quantized type that records the storage type, the expressed float type, the scale and the zero-point. A per-axis type adds the quantized dimension and one parameter pair per channel, and the storage type can carry a restricted range. Figure 8.2 shows the types of the running block's tensors and the three conversion operations the dialect provides.

```text
// x: UINT8, per-tensor                    S = 0.0290196, Z = 79
tensor<?x512x!quant.uniform<u8:f32, 0.0290196:79>>

// W1: INT8 restricted to [-127, 127], per-axis on dimension 0 (output channel)
tensor<256x512x!quant.uniform<i8<-127:127>:f32:0, {0.0081669, 0.0046230, ...}>>

// h: UINT8 after ReLU                     S = 0.0891, Z = 0
tensor<?x256x!quant.uniform<u8:f32, 0.0891>>

// conversions
%q = quant.qcast %f : tensor<?x512xf32> to tensor<?x512x!quant.uniform<u8:f32, 0.0290196:79>>
%f = quant.dcast %q : tensor<?x256x!quant.uniform<u8:f32, 0.0891>> to tensor<?x256xf32>
%i = quant.scast %q : tensor<?x256x!quant.uniform<u8:f32, 0.0891>> to tensor<?x256xi8>
```

*Figure 8.2 — The running block's tensor types in the MLIR `quant` dialect. `qcast` quantizes, `dcast` dequantizes, and `scast` reinterprets the storage as plain integers for lowering to integer arithmetic. The second per-channel scale is illustrative.*

Once the types are explicit, lowering is a sequence of local rewrites. A `qcast`/`dcast` pair around a float operator plays the role of a QDQ pattern. After a pass replaces the pattern with integer arithmetic, `scast` strips the quantized type and leaves plain `i8` and `i32` values. TOSA, a lower dialect aimed at accelerators, represents every requantization with one `tosa.rescale` operation whose attributes are the integer multiplier and shift of Chapter 9.

TFLite stores the same information on each tensor in its flatbuffer: an array of scales, an array of zero-points and a `quantized_dimension`. Its INT8 specification fixes the conventions that a TFLite compiler can rely on. Weights are symmetric with zero-point 0 and may be per-axis; activations are per-tensor with any zero-point in [-128, 127]; bias is INT32 with scale \\(S_x S_{w,n}\\) and zero-point 0.

The quantized axis must match the layout. For a linear weight stored as [out, in], the axis is 0. ONNX and PyTorch store convolution weights as [out, in, kH, kW], again with axis 0. TFLite stores ordinary convolution weights as [out, kH, kW, in] with axis 0, and depthwise convolution weights as [1, kH, kW, channels] with axis 3. A converter that transposes a weight without updating its axis attaches each channel's scale to the wrong channel, and the model runs with no error and wrong outputs. Check the axis whenever a layout changes.

## Walkthrough: Boundaries in the Running Block

The running block from Chapter 7 now has every element it needs: domains, two graph forms, and the rule that ReLU is a clamp. This section traces the block end to end and counts its boundaries. It is the one place in the book that walks through this block's domains; later chapters refer back to it.

| Tensor | Type | Domain | Produced by |
|---|---|---|---|
| \\(x_f\\) | FP32 | — | model input |
| \\(x\\) | UINT8 | \\((0.0290196, 79)\\) | quantize (boundary B0) |
| \\(A_1\\) | INT32 | \\((S_x S_{w_1,n}, 0)\\) per channel | Linear1 integer GEMM, folded bias |
| \\(h\\) | UINT8 | \\((0.0891, 0)\\) | requantize with ReLU clamp (boundary B1) |
| \\(A_2\\) | INT32 | \\((S_h S_{w_2,n}, 0)\\) per channel | Linear2 integer GEMM, bias |
| \\(y\\) | INT8 | \\((0.05, -4)\\) | requantize (boundary B2) |
| \\(y_f\\) | FP32 | — | dequantize (boundary B3) |

The block has two requantization boundaries, B1 and B2, one after each GEMM. B0 and B3 sit at the edges of the quantized region and run once per block input and output. Inside a larger quantized model, B0 and B3 disappear because the neighbouring layers already produce and consume codes.

```text
x_f --B0: quantize--> x (u8) --Linear1--> A1 (i32) --B1: requant + ReLU--> h (u8)
                                                                           |
y_f <--B3: dequantize-- y (i8) <--B2: requant-- A2 (i32) <--Linear2--------+
```

*Figure 8.3 — Boundaries in the running block. B1 and B2 are requantizations from an INT32 accumulator; B0 and B3 are the edges of the quantized region.*

Three details of this walkthrough recur in later chapters. First, ReLU costs nothing. The hidden activation has \\(Z_h = 0 = q_{\min}\\), so the clamp that B1 performs anyway already implements ReLU, and the ReLU operator disappears into the boundary. The choice of the hidden domain made ReLU scale-preserving. Second, Linear2 has no activation zero-point correction. Because \\(Z_h = 0\\), the weight-sum term of Chapter 7 is zero, and Linear2's bias needs no fold. Linear1 needs the fold because \\(Z_x = 79\\). Third, every boundary sits immediately after a GEMM, where the accumulator is still in registers. Chapter 10 exploits that position to perform the conversion inside the GEMM kernel.

The count generalises. A chain of \\(L\\) quantized GEMM or convolution layers has about \\(L\\) requantization boundaries, one per layer output. Each merge point whose inputs arrive in different domains adds more, and each operator that falls back to float adds a dequantize and a quantize. Scale-preserving operators add none. The boundary count of a compiled model is a direct measure of how many independent rounding errors it adds and how many conversions it executes, and you can read it from the final graph by counting requantize, quantize and dequantize operations.

## Summary

A quantized graph assigns every tensor a domain: integer type, scale, zero-point and, for per-channel tensors, an axis. Where a value moves between domains, the graph has a boundary, implemented by a requantization between integer domains or by quantize and dequantize at the edges of the quantized region. Toolchains write these graphs in QOperator form, with dedicated integer operators, or in QDQ form, with float operators wrapped in quantize and dequantize nodes that a backend recognises as patterns. A QDQ graph run in float is a simulated graph that reproduces each tensor's grid.

Operators that move, select or compare codes, including reshape, transpose, max pooling, padding and ReLU, preserve the domain and add no boundary. Compiler IRs such as the MLIR `quant` dialect and the TFLite flatbuffer carry the domain in the tensor type, including the per-channel axis, and lowering must preserve these parameters as a contract between producers and consumers. In the running block, the two GEMM outputs are the only requantization boundaries, and the choice \\(Z_h = 0\\) makes ReLU free and removes Linear2's zero-point correction.

The walkthrough located each boundary and left one question open: how an integer kernel converts an INT32 accumulator at scale 0.000237 into a UINT8 code at scale 0.0891 without any floating-point arithmetic. Chapter 9 answers it.

## Further Reading

- ONNX. *ONNX Operator Specification*. `QuantizeLinear`, `DequantizeLinear`, `QLinearMatMul`, `QLinearConv`, `MatMulInteger`.
- ONNX Runtime. *Quantize ONNX Models*. ONNX Runtime documentation. (QDQ and QOperator formats.)
- MLIR. *'quant' Dialect*. MLIR documentation.
- TOSA. *TOSA Specification*. `RESCALE` operator.
- TensorFlow Lite. *TensorFlow Lite 8-bit Quantization Specification*. TensorFlow Lite documentation.
- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
