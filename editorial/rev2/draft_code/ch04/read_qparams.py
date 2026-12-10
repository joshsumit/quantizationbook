"""Chapter 4, Listing 4.2 -- read the quantization parameters of an ONNX model.

Builds a small QDQ-format ONNX model (one linear layer: a UINT8 activation
with the running example's S = 0.0290196, Z = 79, and INT8 per-channel
symmetric weights), saves it to a file as a deployment would, loads it back
and prints every scale, zero-point, dtype and axis found on its
QuantizeLinear / DequantizeLinear nodes. It then reads the contract: the real
range each activation grid covers, and whether each grid is symmetric.
Requires the `onnx` package; without it the script prints a message and
exits 0.
"""
import os
import sys
import tempfile

import numpy as np

QDQ_OPS = ("QuantizeLinear", "DequantizeLinear")


def read_qparams(path):
    import onnx
    from onnx import numpy_helper
    model = onnx.load(path)
    inits = {t.name: numpy_helper.to_array(t)
             for t in model.graph.initializer}
    rows = []
    for node in model.graph.node:
        if node.op_type not in QDQ_OPS:
            continue
        tensor, scale, zp = node.input[:3]     # (x, x_scale, x_zero_point)
        axis = next((a.i for a in node.attribute if a.name == "axis"), 1)
        S, Z = inits[scale], inits[zp]
        rows.append((node.op_type, tensor, S, Z, Z.dtype,
                     axis if S.size > 1 else None))
    return rows


def implied_range(S, Z):
    """Real interval [S(q_min - Z), S(q_max - Z)] covered by the grid."""
    info = np.iinfo(Z.dtype)
    return S * (info.min - int(Z)), S * (info.max - int(Z))


def build_model(path):
    """One QDQ linear layer: y = dequant(quant(x)) @ dequant(W_q).T."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.02, (4, 8)).astype(np.float32)      # [out, in]
    w_scale = (np.abs(W).max(axis=1) / 127).astype(np.float32)
    W_q = np.clip(np.rint(W / w_scale[:, None]), -127, 127).astype(np.int8)
    inits = [
        numpy_helper.from_array(np.array(7.4 / 255, np.float32), "x_scale"),
        numpy_helper.from_array(np.array(79, np.uint8), "x_zero_point"),
        numpy_helper.from_array(W_q, "W_quantized"),
        numpy_helper.from_array(w_scale, "W_scale"),
        numpy_helper.from_array(np.zeros(4, np.int8), "W_zero_point"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "x_scale", "x_zero_point"],
                         ["x_q"]),
        helper.make_node("DequantizeLinear",
                         ["x_q", "x_scale", "x_zero_point"], ["x_dq"]),
        helper.make_node("DequantizeLinear",
                         ["W_quantized", "W_scale", "W_zero_point"],
                         ["W_dq"], axis=0),
        helper.make_node("Gemm", ["x_dq", "W_dq"], ["y"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "qdq_linear",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        inits)
    model = helper.make_model(graph,
                              opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return w_scale


def main():
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("skipped: onnx not installed")
        return
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.onnx")
        w_scale = build_model(path)
        rows = read_qparams(path)

    # Listing 4.2's printout.
    for op, tensor, S, Z, dtype, axis in rows:
        scales = " ".join(f"{v:.7f}" for v in np.atleast_1d(S))
        head = f"{op:16s} {tensor:11s} S={scales}"
        tail = f"Z={Z.tolist()} {dtype} axis={axis}"
        if len(head) + len(tail) < 80:
            print(head, tail)
        else:                                  # wrap to fit the book's page
            print(head + "\n" + " " * 29 + tail)
    assert len(rows) == 3

    # The activation: UINT8, S = 0.0290196, Z = 79 -> range [-2.2925, 5.1075].
    _, _, S, Z, dtype, axis = rows[0]
    lo, hi = implied_range(S, Z)
    print(f"x grid covers [{lo:.4f}, {hi:.4f}]")
    assert dtype == np.uint8 and int(Z) == 79 and axis is None
    assert abs(float(S) - 0.0290196) < 5e-8
    assert abs(lo + 2.2925) < 5e-5 and abs(hi - 5.1075) < 5e-5

    # The weights: INT8, zero-point 0 everywhere (symmetric), one scale per
    # output channel along axis 0, and the restricted range [-127, 127].
    _, _, S, Z, dtype, axis = rows[2]
    assert dtype == np.int8 and axis == 0 and S.shape == (4,)
    assert np.all(Z == 0) and np.allclose(S, w_scale)
    print("weights: symmetric per-channel INT8, scales", np.round(S, 6))
    print("All checks passed.")


if __name__ == "__main__":
    sys.exit(main())
