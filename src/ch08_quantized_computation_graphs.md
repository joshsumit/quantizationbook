
# Chapter 8: Quantized Computation Graphs

Chapter 7 followed a single linear layer through the integer computation process. It showed how floating-point inputs and weights are represented by 8-bit integers, how integer multiplication produces an INT32 accumulator, and why the accumulator has the scale \\(S_x S_{w,n}\\).

However, a real neural network does not consist of one isolated linear layer. It contains sequences of operations connected through tensors. The output of one layer becomes the input to another, and operators such as ReLU, Reshape, Concat and Add may appear between consecutive matrix multiplications or convolutions.

This introduces an important problem: **how does a compiler ensure that every tensor has the correct numerical meaning as it moves through the graph?**

An integer tensor cannot be interpreted correctly from its stored values alone. Its scale and zero-point determine how those values correspond to real numbers. Consequently, two tensors containing identical integer codes may represent completely different real-valued quantities.

A quantized computation graph must therefore track more than tensor shapes and integer data types. It must also track the quantization parameters associated with every tensor and ensure that each operator interprets its inputs correctly.

This chapter develops that idea through four connected topics:

1. **Quantization domains:** how a tensor's integer representation is associated with its real-valued meaning.
2. **Quantization boundaries:** where values move between different quantization domains and require conversion.
3. **Graph representations:** how quantized computation is represented using QOperator and QDQ graphs.
4. **Compiler lowering:** how quantization information is preserved as a graph is transformed into lower-level integer operations and hardware kernels.

The chapter also examines operators that preserve quantization scales, explains how different compiler frameworks represent quantized operations, and develops a practical checklist for detecting incorrect quantization parameters.

The final walkthrough returns to the running block from Chapter 7 and identifies every conversion boundary in its two-layer computation graph.

## Quantization Domains

A quantized tensor contains integer codes, but those codes represent approximate real-valued numbers. To recover their meaning, we need the quantization parameters associated with the tensor.

A **quantization domain** is the complete description of this numerical representation. For a per-tensor quantized tensor, the domain consists of three components:

- The integer storage type, such as INT8 or UINT8.
- The quantization scale \\(S\\).
- The zero-point \\(Z\\).

The relationship between an integer code \\(q\\) and its corresponding real-valued approximation \\(\\hat r\\) is

\\[
\\hat r = S(q-Z).
\\]

This is the same representation introduced in Chapter 4. The scale determines the spacing between consecutive representable real values, while the zero-point identifies the integer code corresponding to real zero.

For example, consider a UINT8 tensor with

\\[
S=0.02, \\qquad Z=0.
\\]

The integer code \\(q=100\\) represents

\\[
\\hat r=0.02(100-0)=2.0.
\\]

Now consider another tensor whose quantization parameters are

\\[
S=0.035, \\qquad Z=0.
\\]

The same integer code represents

\\[
\\hat r=0.035(100-0)=3.5.
\\]

Therefore, the integer value 100 does not have an independent numerical meaning. Its interpretation depends on the quantization domain in which it is stored.

This distinction becomes particularly important when two operators exchange tensors. Suppose one operator produces an integer tensor using a scale of 0.02, but the next operator interprets those codes using a scale of 0.035. If the compiler does not convert the values, the consumer silently interprets the tensor incorrectly.

The tensor may have the expected shape and integer data type, and the graph may execute without reporting an error. Nevertheless, the numerical result is wrong.

**A quantization domain is therefore part of a tensor's numerical type.** Knowing that a tensor is UINT8 is not sufficient; its scale and zero-point must also be known.

### Per-channel quantization domains

The definition becomes slightly more involved when a tensor uses per-channel quantization, as introduced in Chapter 5.

Instead of assigning one scale to the entire tensor, per-channel quantization assigns a separate scale to each channel along a specified axis. The zero-point may also vary along that axis, depending on the quantization scheme.

For a weight tensor with \\(N\\) output channels, the quantization parameters can be represented as

\\[
\\mathbf S_w = [S_{w,0},S_{w,1},\\ldots,S_{w,N-1}]
\\]

and

\\[
\\mathbf Z_w = [Z_{w,0},Z_{w,1},\\ldots,Z_{w,N-1}].
\\]

The real-valued interpretation of a weight belonging to channel \\(n\\) is then

\\[
\\hat w_{n,i} = S_{w,n}(q_{n,i}-Z_{w,n}).
\\]

Consequently, a per-channel quantization domain must specify not only the integer type and quantization parameters, but also the axis along which those parameters are applied.

For example, consider a linear-layer weight matrix stored in the shape

\\[
W\\in\\mathbb R^{N\\times K},
\\]

where \\(N\\) is the number of output channels and \\(K\\) is the number of input features.

If each row represents one output channel, the quantization axis is axis 0. The first row uses \\(S_{w,0}\\), the second row uses \\(S_{w,1}\\), and so on.

If the weight matrix is transposed, the output-channel dimension moves to another axis. The quantization axis must move with it. Otherwise, the compiler may associate a channel's integer weights with another channel's scale.

This is why the axis is an essential part of the quantization domain rather than merely a storage detail.

In general, two tensors share a quantization domain only when their complete quantization descriptions match:

- Their integer storage types are identical.
- Their scales are identical.
- Their zero-points are identical.
- Their per-axis dimensions match, when per-axis quantization is used.

This definition provides the foundation for understanding how quantized operators communicate through a computation graph.

## Quantization Boundaries

Once every tensor has an associated quantization domain, the next question is what happens when an operator produces a value that must be represented in a different domain.

A **quantization boundary** is a location in a computation graph where a tensor changes from one quantization domain to another.

To understand why these boundaries are necessary, consider a simple sequence:

\\[
\\text{Linear}_1
\\longrightarrow
\\text{ReLU}
\\longrightarrow
\\text{Linear}_2.
\\]

The first linear layer performs its multiplication and accumulation using integer arithmetic. Its result is an INT32 accumulator. However, the next layer generally expects an 8-bit activation tensor.

The INT32 result must therefore be converted into the quantization domain expected by the next layer.

This conversion is not simply a change of integer data type. It must preserve the approximate real-valued meaning of the accumulator.

There are two common situations in which this conversion occurs.

### 1. INT32 accumulator to an 8-bit output

A matrix multiplication or convolution produces an INT32 accumulator. For output channel \\(n\\), its scale is

\\[
S_{A,n}=S_xS_{w,n}.
\\]

The accumulator has zero-point zero because it represents the integer accumulation of the quantized products, with any required bias correction already incorporated.

The next operator, however, may expect a UINT8 or INT8 tensor with a different scale and zero-point.

The conversion must therefore map

\\[
A_n \\sim (S_xS_{w,n},0)
\\]

to

\\[
q_{y,n} \\sim (S_y,Z_y).
\\]

This operation is called **requantization**.

It converts the accumulator into the output domain while maintaining an approximation of the original real-valued result.

Chapter 9 derives the fixed-point multiplier and shift used to implement this operation efficiently with integer arithmetic.

### 2. Conversion between two 8-bit domains

A boundary can also occur when both the input and output are already quantized.

Consider two branches of a neural network that produce activation tensors with different quantization parameters:

\\[
q_a\\sim(S_a,Z_a)
\\]

and

\\[
q_b\\sim(S_b,Z_b).
\\]

Suppose these tensors must be combined by an addition operator.

The integer codes cannot simply be added unless the two tensors use compatible quantization domains. Otherwise, the same integer code represents different real values in the two branches.

The compiler must first align their domains, or convert one or both tensors into a common output domain.

This situation frequently occurs at graph merge points, including residual connections and concatenation operations.

### Quantization at the edges of a graph

The two conversions above occur inside the quantized computation region. There are also conversions at the boundaries between floating-point and integer computation.

At the input of a quantized region, a floating-point tensor is converted into an integer representation using quantization:

\\[
x_f
\\xrightarrow{\\text{Quantize}}
q_x.
\\]

At the output, an integer tensor may be converted back into floating-point values using dequantization:

\\[
q_y
\\xrightarrow{\\text{Dequantize}}
y_f.
\\]

These operations establish the interface between the floating-point model and the integer implementation.

The distinction between these conversions is important:

- **Quantization** converts a floating-point value into an integer code.
- **Dequantization** interprets an integer code as an approximate floating-point value.
- **Requantization** converts an integer representation from one quantization domain into another.

Inside a fully quantized region, requantization is the most important conversion because it allows consecutive operators to communicate without returning to floating-point arithmetic.

The placement of these boundaries determines where rounding and saturation occur, how many conversions the graph executes, and which operations can be fused into an integer kernel.

The running-block walkthrough later in this chapter identifies these locations explicitly. Chapter 9 then develops the numerical implementation of the requantization operation.

## Two Graph Forms: QOperator and QDQ

Once quantization domains and conversion boundaries are understood, the next question is how these concepts are represented in an actual computation graph.

A quantized neural network does not necessarily appear as a graph containing only integer operators. Different frameworks and deployment toolchains represent quantization in different ways. Some explicitly identify the integer operations that must execute, while others preserve the original floating-point operators and describe quantization through additional conversion nodes.

These approaches are commonly known as **QOperator** and **QDQ** representations.

Both forms describe quantized computation, but they differ in how explicitly they represent the integer implementation.

The distinction matters because a model's exported graph does not always reveal which arithmetic operations will execute on the target hardware. A graph may describe quantized values while still containing floating-point operators. A compiler must recognise the quantization semantics and lower the graph into suitable integer kernels if integer execution is required.

ONNX provides explicit operator definitions for both approaches. Other frameworks and deployment toolchains generally follow similar representation strategies, although their operator names and internal formats differ.

### QOperator: Explicit Integer Operators

In the **QOperator** representation, quantized computation is expressed using dedicated operators that directly represent integer operations.

Instead of retaining a floating-point operator such as `MatMul` or `Conv`, the graph uses an operator specifically designed for quantized computation.

For example, ONNX provides the following quantized operators:

- `QLinearMatMul` performs quantized matrix multiplication and produces an 8-bit output in a specified quantization domain.
- `QLinearConv` performs quantized convolution and produces an 8-bit output.
- `MatMulInteger` performs integer matrix multiplication and produces the raw INT32 accumulator.
- `ConvInteger` performs integer convolution and produces the raw INT32 accumulator.

The distinction between these operators is important.

`QLinearMatMul` and `QLinearConv` represent the complete quantized operation, including the conversion of the accumulator into the specified output domain. Their inputs include the relevant scales and zero-points, allowing the operator to interpret the integer tensors correctly.

By contrast, `MatMulInteger` and `ConvInteger` expose the integer accumulation result without completing the conversion into the final 8-bit output domain. A subsequent operation must perform the required scaling, zero-point adjustment and output conversion.

Consider a quantized linear layer:

\\[
Y=XW^T+b.
\\]

A QOperator graph can represent this computation using an integer operator that receives the quantized input and weight tensors together with their quantization parameters.

Conceptually, the operation performs the following steps:

1. Read the input activation codes and weight codes.
2. Interpret the codes using their associated quantization parameters.
3. Perform the integer multiplication and accumulation.
4. Incorporate the bias using its appropriate accumulator representation.
5. Convert the accumulator into the specified output quantization domain.

The graph explicitly identifies the operation as quantized computation. A backend does not need to infer quantization semantics merely by examining a sequence of floating-point operators and conversion nodes.

This makes QOperator graphs useful when the target runtime already provides dedicated integer kernels for the required operators.

Its limitation is that the operator vocabulary becomes more specialised. Frameworks must define and maintain quantized versions of operations and their supported data types, parameter combinations and execution behaviours.

As new quantization formats and hardware capabilities appear, this operator vocabulary can become increasingly complex.

#### TFLite as an example of the QOperator approach

TensorFlow Lite (TFLite) also follows the explicit quantized-operator approach.

Its model graph contains operators such as `FULLY_CONNECTED` and `CONV_2D`, which can operate on quantized INT8 tensors.

Unlike ONNX, TFLite does not necessarily express the quantization parameters as separate inputs to each operator. Instead, the parameters are associated with the tensors in the model representation.

A TFLite model is serialized using a **FlatBuffer**, which is a compact binary format designed for efficient model storage and loading.

The tensor metadata records information such as:

- The tensor's integer data type.
- Its quantization scales.
- Its zero-points.
- Its quantized dimension when per-axis quantization is used.

The operator reads these parameters when interpreting its input and producing its output.

For example, a quantized `FULLY_CONNECTED` operator can consume an INT8 activation tensor and an INT8 weight tensor, accumulate the products in INT32, incorporate the INT32 bias, and produce an INT8 activation tensor.

The advantage of this representation is that the graph explicitly identifies the quantized operator that the runtime is expected to execute.

Its limitation is that the operator vocabulary becomes more specialised. Frameworks must define and maintain quantized versions of operations and their supported data types, parameter combinations and execution behaviours.

### QDQ: Quantize and Dequantize Nodes

The **QDQ representation** takes a different approach.

Instead of replacing the original floating-point operators with dedicated integer operators, the graph retains its original operators and inserts quantization and dequantization nodes around them.

QDQ stands for:

- **Q:** `QuantizeLinear`
- **DQ:** `DequantizeLinear`

These nodes explicitly describe how tensors move between floating-point and quantized representations.

The important difference is that the operator between Q and DQ nodes remains a floating-point operator in the graph.

Consider a matrix multiplication represented as

\\[
Y=XW^T+b.
\\]

A QDQ graph may contain the following sequence:

\\[
X_q \\xrightarrow{DQ} X_f
\\]

\\[
W_q \\xrightarrow{DQ} W_f
\\]

\\[
b_q \\xrightarrow{DQ} b_f
\\]

followed by

\\[
Y_f=X_fW_f^T+b_f
\\]

and finally

\\[
Y_f \\xrightarrow{Q} Y_q.
\\]

Here, the inputs are stored as integer tensors, but the `DequantizeLinear` nodes convert them into floating-point representations before the `Gemm` operator executes.

The output is then quantized again using `QuantizeLinear`.

Therefore, if this graph executes exactly as written without any compiler optimisation, the matrix multiplication takes place in floating-point arithmetic.

This is an important distinction: **a QDQ graph describes quantization semantics, but the presence of QDQ nodes alone does not guarantee integer execution.**

#### How a backend interprets a QDQ pattern

Although the graph contains floating-point operators, a quantization-aware backend can recognise the surrounding QDQ pattern.

For example, consider the following graph:

\\[
DQ \\rightarrow Gemm \\rightarrow Q.
\\]

The backend can examine:

- The input quantization scales and zero-points.
- The weight quantization parameters.
- The output quantization parameters.
- The operator connecting the conversion nodes.
- Whether the operator and parameter configuration match a supported integer kernel.

If the pattern is supported, the backend can replace the floating-point computation with an integer implementation.

Conceptually, the transformation becomes

\\[
\\boxed{DQ \\rightarrow Gemm \\rightarrow Q}
\\]

\\[
\\Downarrow
\\]

\\[
\\boxed{
\\text{Integer GEMM}
\\rightarrow
\\text{Accumulator rescaling}
\\rightarrow
\\text{Quantized output}
}
\\]

The original QDQ graph describes the intended numerical behaviour, while the backend determines whether that behaviour can be implemented using an optimised integer kernel.

If the backend cannot recognise the pattern or does not support the required quantization configuration, it may retain the floating-point operator and execute the conversions explicitly.

This explains why two runtimes can load the same QDQ model but execute it differently.

One runtime may replace the entire pattern with an optimised integer kernel, while another may execute the floating-point operator between explicit dequantization and quantization nodes.

#### Frameworks that use QDQ representations

Several important deployment toolchains use or support this representation.

**ONNX Runtime** supports QDQ graphs and recommends this representation for many quantization workflows. The explicit Q and DQ nodes make the quantization parameters visible to graph transformations and allow execution providers to identify patterns that can be replaced with quantized kernels.

**TensorRT** also consumes explicit Q/DQ operations. Its compiler analyses these operations when determining the precision and implementation of supported layers. The presence of Q/DQ nodes communicates the intended quantization behaviour, although the final implementation depends on the supported operations and target hardware.

**PyTorch 2 Export (PT2E)** provides an exported-graph quantization workflow. It captures the model in an exported representation and inserts quantization-related operations before the graph is processed by a backend.

For example, quantization semantics can be represented using operations such as

`quantized_decomposed.quantize_per_tensor`

and corresponding dequantization operations.

The backend subsequently analyses and lowers these operations into its supported execution representation.

The important point is that PT2E's exported graph is an intermediate representation of quantized computation. It is not, by itself, proof that the final deployment executes every operation using integer arithmetic.

Appendix A discusses these framework-specific deployment paths in more detail.

### Comparing QOperator and QDQ

The two representations describe related numerical behaviour, but expose different information to the compiler.

| Property | QOperator | QDQ |
|---|---|---|
| Main representation | Dedicated quantized operators | Quantize and dequantize nodes around operators |
| Operator type | Explicit integer or quantized operator | Original floating-point operator |
| Quantization parameters | Operator inputs or tensor metadata | Explicitly associated with Q and DQ nodes |
| Integer execution | Directly represented by the operator semantics | Depends on backend pattern recognition and lowering |
| Compiler responsibility | Select and optimise a supported quantized operator | Recognise QDQ patterns and replace them when supported |
| Flexibility | Requires suitable quantized operator definitions | Can express quantization around a broad range of existing operators |
| Typical examples | ONNX QLinear operators and TFLite quantized operators | ONNX QDQ, TensorRT Q/DQ and PT2E exported quantization graphs |

The main difference is therefore not the underlying quantization mathematics. Both representations must preserve the same relationship between integer codes and real-valued quantities.

The difference is how that relationship is exposed to the compiler.

QOperator makes the quantized operation explicit. QDQ describes the conversion boundaries and leaves the backend to determine whether the enclosed floating-point operation can be replaced with an integer implementation.

This distinction becomes particularly important during compiler optimisation. A backend working with QDQ must identify which operators can be lowered to integer kernels and which require floating-point execution.

### ONNX QuantizeLinear and DequantizeLinear

The Q and DQ nodes are not merely descriptive annotations. They have defined numerical behaviour.

ONNX specifies the conversions using two operators:

- `QuantizeLinear` converts a floating-point tensor into an integer tensor using the specified scale and zero-point.
- `DequantizeLinear` converts an integer tensor into a floating-point tensor using the same quantization parameters.

For a quantized output type with minimum and maximum representable codes \\(q_{\\min}\\) and \\(q_{\\max}\\), quantization is defined as

\\[
q=
\\operatorname{clamp}
\\left(
\\operatorname{round}\\left(\\frac{x}{S}\\right)+Z,
q_{\\min},
q_{\\max}
\\right).
\\]

The scale determines the spacing between representable values, and the zero-point shifts the integer representation so that real zero maps to the appropriate integer code.

The rounding operation converts the scaled floating-point value into an integer. ONNX uses round-half-to-even for the relevant integer quantization behaviour.

The final clamp ensures that the output remains within the representable range of the selected integer type.

For example, consider UINT8 quantization with

\\[
S=\\frac{7.4}{255},
\\qquad Z=79.
\\]

For an input value \\(x=0\\),

\\[
q=\\operatorname{round}(0)+79=79.
\\]

For a positive input value \\(x=3.7\\),

\\[
q=
\\operatorname{round}
\\left(
\\frac{3.7}{7.4/255}
\\right)+79.
\\]

Therefore,

\\[
q=\\operatorname{round}(127.5)+79.
\\]

Since round-half-to-even maps 127.5 to 128,

\\[
q=207.
\\]

The corresponding dequantization operation is

\\[
\\hat x=(q-Z)S.
\\]

For \\(q=207\\),

\\[
\\hat x=(207-79)\\frac{7.4}{255}
\\approx 3.7161.
\\]

The reconstructed value is not exactly 3.7 because quantization introduces rounding error. However, it is the closest representable value under the specified quantization rule.

Dequantization performs the inverse interpretation of the integer code, but it does not recover information lost during quantization.

#### Per-axis quantization

Both operators also support per-axis quantization.

In this case, different channels use different scales and zero-points. The `axis` attribute identifies the tensor dimension along which the parameters vary.

For example, consider a weight tensor with shape

\\[
W_q\\in\\mathbb Z^{N\\times K}.
\\]

If the first dimension represents output channels, the quantization parameters are broadcast along axis 0.

The scale for channel \\(n\\) is applied to every element in row \\(n\\).

This is particularly important for linear and convolution weights because per-channel quantization allows different output channels to use different scales.

Listing 8.1 implements the reference semantics of the two ONNX operators for UINT8 and INT8 tensors.

```python
import numpy as np

def quantize_linear(x, scale, zero_point, axis=None, dtype=np.uint8):
    """ONNX QuantizeLinear reference with round-half-even."""
    scale, zero_point = np.asarray(scale), np.asarray(zero_point)

    if axis is not None:
        shape = [1] * x.ndim
        shape[axis] = -1
        scale, zero_point = scale.reshape(shape), zero_point.reshape(shape)

    info = np.iinfo(dtype)
    q = np.rint(x / scale) + zero_point

    return np.clip(q, info.min, info.max).astype(dtype)


def dequantize_linear(q, scale, zero_point, axis=None):
    """ONNX DequantizeLinear: (q - zero_point) * scale."""
    scale, zero_point = np.asarray(scale), np.asarray(zero_point)

    if axis is not None:
        shape = [1] * q.ndim
        shape[axis] = -1
        scale, zero_point = scale.reshape(shape), zero_point.reshape(shape)

    return ((q.astype(np.int32) - zero_point) * scale).astype(np.float32)


x = np.array([-2.3, 0.0, 3.7, 5.1], dtype=np.float32)

q = quantize_linear(x, 7.4 / 255, 79)

print(q, dequantize_linear(q, 7.4 / 255, 79))
# [  0  79 207 255]

```

Listing 8.1 — Reference semantics of QuantizeLinear and DequantizeLinear. Full code: code/ch08/qdq_reference.py.

The example illustrates three important properties of quantization.
First, the zero-point ensures that real zero maps to code 79 rather than code zero.

Second, the input value 3.7 maps to code 207 because the scaled value is rounded using round-half-to-even.

Third, the input value 5.1 exceeds the representable range for the selected scale and zero-point. The resulting integer code is therefore saturated at 255.

These behaviours are essential for maintaining consistent quantization semantics across different graph representations and execution backends.

#### Operator-set versions and extended data types

The ONNX quantization operators have evolved to support additional numerical formats.

The operator-set version determines which attributes and quantized representations are available in the graph.

The relevant extensions include:

- **Opset 19:** Introduced FP8 support and the `saturate` attribute.
- **Opset 21:** Introduced INT4 and UINT4 support, together with `block_size` for blocked quantization scales.
- **Opset 23:** Introduced FP4 and FP6 formats.

These additions extend the numerical representations that can be described in ONNX graphs. However, an operator-set definition does not guarantee that every runtime or hardware backend supports every format.

Actual support depends on the runtime version, execution provider and target hardware.

The reference implementation in Listing 8.1 intentionally focuses on the UINT8 and INT8 cases used throughout this chapter.

### Building a QDQ Graph for the Running Block

The difference between QOperator and QDQ becomes clearer when both representations are applied to the same computation.

Figure 8.1 shows the first linear layer followed by ReLU in the running block.

The left side represents the computation using QDQ nodes. The right side represents it using explicit quantized operators.

In the QDQ representation, the graph contains:

1. A dequantization node for the input activation.
2. A dequantization node for the weight tensor.
3. A dequantization node for the INT32 bias.
4. A floating-point `Gemm` operator.
5. A floating-point `Relu` operator.
6. A quantization node that converts the result into the hidden activation domain.

The weight and bias are stored as integer tensors, but their corresponding DQ nodes convert them into floating-point values before the `Gemm` operation.

The bias requires particular attention.

As established in Chapter 7, the bias is stored in INT32 using the accumulator scale

\\[
S_{b,n}=S_xS_{w,n}.
\\]

Its zero-point is zero.

Consequently, the bias DQ node must use the per-channel accumulator scale rather than the activation scale or weight scale independently.

The QOperator representation expresses the same quantized computation using an explicit integer operator and its quantization parameters.

The numerical parameters are identical in both graphs. What changes is how the computation is represented and how much work the backend must perform to identify the intended integer implementation.

<img src="diagrams/ch08_fig_1.svg" alt="Side-by-side QDQ and QOperator graphs for a Linear1 and ReLU block." style="width:100%; height:auto; display:block;" />

*Figure 8.1 — Linear1 → ReLU in QDQ form (left) and QOperator form (right). The parameters are identical; the QDQ form expresses the kernel as a pattern, and the QOperator form names it directly. TFLite uses INT8 activations; the UINT8 input is kept here so both sides use the running example's parameters.*

Listing 8.2 constructs the QDQ representation of this block using the ONNX helper API.

The code creates the required quantization parameters as initializers and then connects the corresponding conversion and computation nodes.

The weight tensor is stored as \\([\\text{out},\\text{in}]\\), so its per-channel parameters are associated with axis 0.

The bias also has one accumulator scale per output channel:

\\[
\\mathbf S_b=S_x\\mathbf S_w.
\\]

This is why its DQ operation also uses `axis=0`.

The `Gemm` operator receives the dequantized input, weight and bias tensors. Its `transB=1` attribute indicates that the weight matrix is transposed for the multiplication:

\\[
Y=XW^T+b.
\\]

The result then passes through ReLU and is quantized into the hidden activation domain.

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
        N("Gemm", ["x_dq", "w_dq", "b_dq"], ["y"], transB=1),
        N("Relu", ["y"], ["h"]),
        N("QuantizeLinear", ["h", "h_scale", "h_zp"], ["h_q"]),
    ]

    return nodes, inits
```
Listing 8.2 — Building the QDQ form of Linear1 → ReLU. Full code: code/ch08/build_qdq_block.py.

The listing illustrates how quantization information is represented in the graph even though the main computation is written using floating-point operators.

A backend that recognises this pattern can replace the dequantization, multiplication, accumulation, activation and quantization sequence with an optimised integer implementation.

The resulting implementation must preserve the numerical contract defined by the original quantization parameters.

### Simulated Graphs
A QDQ graph does not always execute using integer kernels. Sometimes it is deliberately executed entirely in floating-point arithmetic to simulate the behaviour of quantization.

Such a graph is called a simulated quantized graph.

The purpose of simulation is to reproduce the numerical effects of quantization without requiring an actual integer implementation of every operator.

Consider an intermediate tensor that is intended to use an INT8 or UINT8 representation.

Instead of storing and processing the tensor using integer arithmetic, a simulated graph performs the following operations:

\[
x_f
\xrightarrow
q
\xrightarrow
\hat x_f.
\]

Here, \(q\) is the conceptual integer code, while \(\hat x_f\) is its reconstructed floating-point value.

The subsequent operator receives \(\hat x_f\), not the original floating-point value \(x_f\).

This is important because the quantize-dequantize pair introduces the same rounding and clipping effects that would occur when the tensor is represented using its intended integer domain.

For example, suppose the original value is

\[
x_f=1.237
\]

and the quantization parameters are

\[
S=0.1, \qquad Z=0.
\]

Quantization produces

\[
q=\operatorname(1.237/0.1)=12.
\]

Dequantization then produces

\[
\hat x_f=12(0.1)=1.2.
\]

The simulated graph therefore passes 1.2 to the next floating-point operator instead of the original value 1.237.

The intermediate value has been restricted to the quantization grid even though the graph continues to execute floating-point arithmetic.

This approach is useful for two major purposes.

**Accuracy evaluation:** Toolchains can estimate how much accuracy is lost when a model is converted to a particular quantization configuration. This can be done before the required integer kernels are available.

**Quantization-aware training:** During training, simulated quantization exposes the model to the rounding and clipping effects of low-precision representations. The model can then learn parameters that are more suitable for quantized inference. Chapter 14 discusses the fake-quantization operators used for this purpose.

A simulated graph and an integer graph are intended to represent the same quantized computation, but their numerical outputs are not guaranteed to be identical in every case.

In particular, their accumulation and requantization implementations may differ.

A simulated graph may convert an accumulator using floating-point multiplication followed by round-half-to-even. An integer kernel may instead use a fixed-point multiplier and shift, as derived in Chapter 9.

The two implementations can therefore differ by one integer code at individual outputs, even when they use the same quantization scales and zero-points.

This distinction is important when validating a deployment implementation. A simulated QDQ graph is useful as a reference for quantization behaviour, but it should not automatically be treated as a bit-exact reference for every integer kernel.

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

<img src="diagrams/ch08_fig_2.svg" alt="Four MLIR quantized tensor type examples showing storage, expressed, scale, zero-point, and axis information." style="width:100%; height:auto; display:block;" />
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

<img src="diagrams/ch08_fig_3.svg" alt="The four quantization boundaries around two GEMMs in the running block." style="width:100%; height:auto; display:block;" />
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
