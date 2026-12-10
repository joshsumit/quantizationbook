"""Chapter 10, Listing 10.4: save and count an ONNX Runtime optimized graph."""
from collections import Counter
import sys
from pathlib import Path


def inspect(model_path, optimized_path):
    if not Path(model_path).is_file():
        print(f"skipped: input ONNX model not found: {model_path}")
        return
    try:
        import onnx
        import onnxruntime as ort
    except ModuleNotFoundError:
        print("skipped: onnx and onnxruntime are not installed")
        return

    options = ort.SessionOptions()
    options.optimized_model_filepath = optimized_path
    ort.InferenceSession(model_path, options)
    for path in (model_path, optimized_path):
        counts = Counter(node.op_type for node in onnx.load(path).graph.node)
        quant_ops = ("QuantizeLinear", "DequantizeLinear", "QLinearMatMul")
        print(path, {op: counts[op] for op in quant_ops})


if __name__ == "__main__":
    if len(sys.argv) == 3:
        inspect(sys.argv[1], sys.argv[2])
    else:
        print("skipped: pass input and optimized ONNX model paths")
