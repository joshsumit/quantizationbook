"""Chapter 4, Listing 4.2 -- inspect quantization parameters in an ONNX model.

Reads scales, zero-points, dtypes and axes from ONNX Q/DQ nodes. With no
argument, it builds and serializes a small example in memory, then reads it
back. Pass a model path to inspect a deployed ONNX file. Requires onnx.
"""
import os
import sys

import numpy as np


QDQ_OPS = {"QuantizeLinear", "DequantizeLinear"}


def read_qparams(model_or_path):
    import onnx
    from onnx import numpy_helper

    if isinstance(model_or_path, (str, bytes, os.PathLike)):
        model = onnx.load(model_or_path)
    else:
        model = model_or_path
    initializers = {
        item.name: numpy_helper.to_array(item)
        for item in model.graph.initializer
    }
    rows = []
    for node in model.graph.node:
        if node.op_type not in QDQ_OPS or len(node.input) < 2:
            continue
        tensor, scale_name = node.input[:2]
        scale = initializers[scale_name]
        zero_name = node.input[2] if len(node.input) > 2 else ""
        if zero_name:
            zero = initializers[zero_name]
        else:
            dtype_id = next(
                (a.i for a in node.attribute if a.name == "output_dtype"),
                onnx.TensorProto.UINT8)
            dtype = onnx.helper.tensor_dtype_to_np_dtype(dtype_id)
            zero = np.zeros_like(scale, dtype=dtype)
        axis = next((a.i for a in node.attribute if a.name == "axis"), 1)
        rows.append((node.op_type, tensor, scale, zero, zero.dtype,
                     axis if scale.size > 1 else None))
    return rows


def build_example():
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    weights = rng.normal(0, 0.02, (4, 8)).astype(np.float32)
    scales = np.abs(weights).max(axis=1) / 127
    q_weights = np.clip(
        np.rint(weights / scales[:, None]), -127, 127).astype(np.int8)
    initializers = [
        numpy_helper.from_array(np.array(7.4 / 255, np.float32), "x_scale"),
        numpy_helper.from_array(np.array(79, np.uint8), "x_zero_point"),
        numpy_helper.from_array(q_weights, "W_quantized"),
        numpy_helper.from_array(scales.astype(np.float32), "W_scale"),
        numpy_helper.from_array(np.zeros(4, np.int8), "W_zero_point"),
    ]
    nodes = [
        helper.make_node(
            "QuantizeLinear", ["x", "x_scale", "x_zero_point"], ["x_q"]),
        helper.make_node(
            "DequantizeLinear", ["x_q", "x_scale", "x_zero_point"], ["x_dq"]),
        helper.make_node(
            "DequantizeLinear", ["W_quantized", "W_scale", "W_zero_point"],
            ["W_dq"], axis=0),
        helper.make_node("Gemm", ["x_dq", "W_dq"], ["y"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "qdq_linear",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializers)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return onnx.load_model_from_string(model.SerializeToString())


def main():
    try:
        import onnx
    except ImportError:
        print("skipped: onnx not installed")
        return 0

    demo = len(sys.argv) == 1
    model = build_example() if demo else sys.argv[1]
    rows = read_qparams(model)
    for op, tensor, scale, zero, dtype, axis in rows:
        print(f"{op}: {tensor} S={np.array2string(scale, precision=7)} "
              f"Z={np.array2string(zero)}")
        axis_name = axis if axis is not None else "per-tensor"
        print(f"  dtype={dtype} axis={axis_name}")

    if not demo:
        if not rows:
            raise ValueError("model contains no ONNX QuantizeLinear nodes")
        print(f"Found {len(rows)} quantize/dequantize parameter sets.")
        return 0

    assert len(rows) == 3
    _, _, scale, zero, dtype, axis = rows[0]
    qmin, qmax = np.iinfo(dtype).min, np.iinfo(dtype).max
    low, high = scale * (qmin - int(zero)), scale * (qmax - int(zero))
    print(f"activation grid: [{low:.4f}, {high:.4f}]")
    assert dtype == np.uint8 and int(zero) == 79 and axis is None
    assert abs(float(scale) - 0.0290196) < 5e-8
    assert abs(low + 2.2925) < 5e-5 and abs(high - 5.1075) < 5e-5

    _, _, scales, zeros, dtype, axis = rows[2]
    assert dtype == np.int8 and axis == 0 and scales.shape == (4,)
    assert np.all(zeros == 0)
    print("weights: symmetric per-channel INT8, axis 0")
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
