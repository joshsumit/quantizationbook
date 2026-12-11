"""Chapter 15, Listing 15.2: dynamic quantization in PyTorch and ONNX Runtime.

PyTorch part (always runs, CPU quantized engine): `quantize_dynamic` replaces
nn.Linear and nn.LSTM with dynamic modules that hold prepacked INT8 weights
(per-tensor symmetric, zero-point 0) and quantize each input at call time.

ONNX Runtime part (optional): exports a Linear model to ONNX, runs
`onnxruntime.quantization.quantize_dynamic` with QuantType.QInt8, and checks
that the result contains DynamicQuantizeLinear + MatMulInteger and matches the
float model. If onnx/onnxruntime are not installed it prints
"skipped: onnx not installed" and the script still exits 0.

Run: python3 code/ch15/quantize_dynamic.py
"""

import os
import tempfile
import warnings

import torch
from torch.ao.quantization import quantize_dynamic


class LstmEncoder(torch.nn.Module):
    """A small LSTM encoder with a Linear projection, hidden size 768."""

    def __init__(self, hidden=768, state=256):
        super().__init__()
        self.lstm = torch.nn.LSTM(hidden, state, batch_first=True)
        self.proj = torch.nn.Linear(state, hidden)

    def forward(self, x):
        return self.proj(self.lstm(x)[0])


def build_model():
    torch.manual_seed(0)
    return LstmEncoder()


def sqnr_db(ref, test):
    ratio = ref.pow(2).sum() / (ref - test).pow(2).sum()
    return (10 * torch.log10(ratio)).item()


def pytorch_dynamic():
    model = build_model().eval()
    model_int8 = quantize_dynamic(
        model,
        {torch.nn.Linear, torch.nn.LSTM},   # module types to replace
        dtype=torch.qint8,
    )
    with torch.no_grad():
        x = torch.randn(8, 128, 768)
        y = model_int8(x)
        y_ref = model(x)

    print(f"quantized engine: {torch.backends.quantized.engine}")
    print(model_int8)
    w = model_int8.proj.weight()
    print(
        f"proj weight: {w.dtype}, scale {w.q_scale():.3e}, "
        f"zero-point {w.q_zero_point()}"
    )
    s = sqnr_db(y_ref, y)
    print(f"output SQNR, dynamic INT8 vs float: {s:.1f} dB")

    dyn = torch.ao.nn.quantized.dynamic
    assert isinstance(model_int8.proj, dyn.Linear)
    assert isinstance(model_int8.lstm, dyn.LSTM)
    assert w.dtype == torch.qint8 and w.q_zero_point() == 0
    assert s > 25


def onnxruntime_dynamic():
    try:
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import (
            quantize_dynamic as ort_quantize_dynamic,
        )
        from onnxruntime.quantization import QuantType
    except ImportError:
        print("skipped: onnx not installed (ONNX Runtime part of Listing 15.2)")
        return

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(768, 768), torch.nn.GELU(),
                                torch.nn.Linear(768, 768)).eval()
    x = torch.randn(8, 768)
    with tempfile.TemporaryDirectory() as tmp:
        fp32_path = os.path.join(tmp, "model.onnx")
        int8_path = os.path.join(tmp, "model.int8.onnx")
        # The TorchScript exporter needs onnx, not onnxscript.
        torch.onnx.export(
            model,
            (x,),
            fp32_path,
            input_names=["x"],
            output_names=["y"],
            dynamo=False,
        )

        # ONNX Runtime: inserts DynamicQuantizeLinear + MatMulInteger per MatMul
        ort_quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)

        op_types = {node.op_type for node in onnx.load(int8_path).graph.node}
        session = ort.InferenceSession(
            int8_path, providers=["CPUExecutionProvider"]
        )
        y = torch.from_numpy(session.run(None, {"x": x.numpy()})[0])

    with torch.no_grad():
        s = sqnr_db(model(x), y)
    print(f"ONNX Runtime ops: {sorted(op_types)}")
    print(f"ONNX Runtime dynamic INT8 vs float: {s:.1f} dB")
    assert {"DynamicQuantizeLinear", "MatMulInteger"} <= op_types
    assert s > 25


if __name__ == "__main__":
    warnings.filterwarnings("ignore")         # torch.ao deprecation notices
    pytorch_dynamic()
    onnxruntime_dynamic()
    print("Chapter 15 dynamic-quantization checks passed.")
