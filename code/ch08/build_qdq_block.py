"""Chapter 8, Listing 8.2 -- build the QDQ ONNX graph of Linear1 -> ReLU.

`qdq_linear_relu` is the listing: it emits the DequantizeLinear nodes for the
UINT8 input, the per-channel INT8 weights (axis=0, one scale per output
channel) and the INT32 bias at the accumulator scale S_x * S_w[n], a float
Gemm and Relu, and a QuantizeLinear to the hidden domain (0.0891, 0).
The full file wraps the nodes in a model, runs `onnx.checker`, executes the
graph with ONNX Runtime (or the onnx reference evaluator) and compares the
result with the integer path of Listing 7.3 followed by requantization.

`onnx` is optional: without it the script still checks the simulated QDQ
semantics in NumPy, prints "skipped: onnx not installed" for the ONNX part
and exits 0.
"""
import numpy as np

S_X, Z_X = 7.4 / 255, 79          # input domain (Chapter 4 running example)
S_H = 0.0891                      # hidden domain after ReLU, Z_h = 0
T, N, K = 4, 256, 512             # Linear1: 512 -> 256


def qdq_linear_relu(qw, s_w, b_q, s_x, z_x, s_h):
    """QDQ form of Linear1 -> ReLU. qw: int8 [out, in], s_w: per-channel scales [out]."""
    from onnx import helper, numpy_helper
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


# --- Integer reference path (Listing 7.3, then requantize with the ReLU clamp) ---

def quantize_bias(b, s_x, s_w):
    return np.round(b / (s_x * s_w)).astype(np.int64)


def fold_zero_point(b_q, qw, zx):
    return b_q - zx * qw.astype(np.int64).sum(axis=1)


def integer_linear_relu(qx, qw, s_w, b_q):
    """INT32 accumulator from the folded bias, then convert to the hidden UINT8 domain.

    The conversion uses a float multiply and round-half-to-even, as a simulated
    graph does; Chapter 9 replaces it with a fixed-point multiplier. Clamping
    at Z_h = 0 is the ReLU (Chapter 8 walkthrough).
    """
    acc = qx.astype(np.int64) @ qw.astype(np.int64).T + fold_zero_point(b_q, qw, Z_X)
    assert np.abs(acc).max() < 2**31
    return np.clip(np.rint(acc * (S_X * s_w) / S_H), 0, 255).astype(np.uint8)


def simulated_qdq(qx, qw, s_w, b_q):
    """The QDQ graph's semantics in FP32 NumPy: DQ inputs, float Gemm + Relu, Q."""
    x = ((qx.astype(np.int32) - Z_X) * np.float32(S_X)).astype(np.float32)
    w = (qw.astype(np.int32) * s_w.astype(np.float32)[:, None]).astype(np.float32)
    b = (b_q.astype(np.int32) * (S_X * s_w).astype(np.float32)).astype(np.float32)
    h = np.maximum(x @ w.T + b, 0)
    return np.clip(np.rint(h / np.float32(S_H)), 0, 255).astype(np.uint8)


def make_layer():
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.05, (N, K))
    b = rng.normal(0, 0.5, N)
    x = rng.uniform(-2.3, 5.1, (T, K))
    s_w = np.abs(W).max(axis=1) / 127
    qw = np.clip(np.rint(W / s_w[:, None]), -127, 127).astype(np.int8)
    qx = np.clip(np.rint(x / S_X) + Z_X, 0, 255).astype(np.uint8)
    # DequantizeLinear accepts INT32 bias, not the INT64 that quantize_bias returns.
    b_q = quantize_bias(b, S_X, s_w).astype(np.int32)
    return qx, qw, s_w, b_q


def compare(h_a, h_b, label):
    diff = np.abs(h_a.astype(np.int32) - h_b.astype(np.int32))
    print(f"{label}: {np.mean(diff == 0) * 100:.2f}% identical codes, max diff {diff.max()}")
    # Simulated and integer graphs share every grid; they may differ by one
    # code where FP32 rounding flips a near-tie.
    assert diff.max() <= 1 and np.mean(diff == 0) > 0.99


def build_model(qw, s_w, b_q):
    import onnx
    from onnx import TensorProto, helper
    nodes, inits = qdq_linear_relu(qw, s_w, b_q, S_X, Z_X, S_H)
    graph = helper.make_graph(
        nodes, "linear1_relu_qdq",
        inputs=[helper.make_tensor_value_info("x_q", TensorProto.UINT8, ["T", K])],
        outputs=[helper.make_tensor_value_info("h_q", TensorProto.UINT8, ["T", N])],
        initializer=inits)
    # Opset 13 introduced per-axis DequantizeLinear; 19 is the oldest opset the
    # onnx reference evaluator implements for it. IR 9 matches opset 19 and
    # keeps the model loadable by ONNX Runtime 1.15 and later.
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    model.ir_version = 9
    onnx.checker.check_model(model, full_check=True)
    return model


def run_model(model, qx):
    """ONNX Runtime if present, otherwise the onnx reference evaluator."""
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(model.SerializeToString(),
                                    providers=["CPUExecutionProvider"])
        return sess.run(["h_q"], {"x_q": qx})[0], "onnxruntime"
    except ImportError:
        from onnx.reference import ReferenceEvaluator
        return ReferenceEvaluator(model).run(["h_q"], {"x_q": qx})[0], "onnx.reference"


def main():
    qx, qw, s_w, b_q = make_layer()
    h_int = integer_linear_relu(qx, qw, s_w, b_q)
    compare(simulated_qdq(qx, qw, s_w, b_q), h_int, "NumPy simulated QDQ vs integer path")
    assert np.count_nonzero(h_int == 0) > 0        # the ReLU clamp is active

    try:
        import onnx  # noqa: F401  (only probing availability)
    except ImportError:
        print("skipped: onnx not installed (ONNX graph build, checker and run)")
        return
    model = build_model(qw, s_w, b_q)
    ops = [n.op_type for n in model.graph.node]
    print("graph:", " -> ".join(ops))
    assert ops.count("DequantizeLinear") == 3 and ops[-1] == "QuantizeLinear"
    h_onnx, engine = run_model(model, qx)
    assert h_onnx.dtype == np.uint8 and h_onnx.shape == (T, N)
    compare(h_onnx, h_int, f"{engine} QDQ graph vs integer path (Listing 7.3)")
    print("All checks passed.")


if __name__ == "__main__":
    main()
