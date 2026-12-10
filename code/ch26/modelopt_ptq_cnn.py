"""Chapter 26, Listing 26.2: PyTorch PTQ of ResNet-50 with ModelOpt and export
to Q/DQ ONNX.

`quantize_and_export` is the listing: `mtq.quantize` with a predefined
configuration
(`INT8_DEFAULT_CFG` by default), a 512-image forward loop, the simulated
(fake-quant) top-1
before any compilation, and ONNX export with a dynamic batch through the
TorchScript exporter
(`dynamo=False`; PyTorch 2.9 made the Dynamo exporter the default). The full
file adds:
- data loaders built on `PREPROCESS` (Listing 26.1) and a top-1 evaluation loop;
- a CLI to choose INT8 or FP8 (`FP8_DEFAULT_CFG`); FP8 exports through
ModelOpt's
  `get_onnx_bytes_and_metadata`, which handles FP8 convolutions;
- `qdq_summary`, the check that the exported graph contains
QuantizeLinear/DequantizeLinear
  nodes and a dynamic batch dimension. It runs without ModelOpt on a small model
  with
  PyTorch's own fake-quant op, exported the same way.

ModelOpt (`pip install nvidia-modelopt`) and a CUDA GPU are needed for the PTQ
part.
"""

import argparse
import io
import itertools
import os
import sys
import warnings

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def qdq_summary(onnx_model, input_name="input"):
    """Count Q/DQ nodes and report whether the input's batch dimension is
    symbolic."""
    ops = [n.op_type for n in onnx_model.graph.node]
    inp = next(i for i in onnx_model.graph.input if i.name == input_name)
    batch_dim = inp.type.tensor_type.shape.dim[0]
    return {
        "QuantizeLinear": ops.count("QuantizeLinear"),
        "DequantizeLinear": ops.count("DequantizeLinear"),
        "dynamic_batch": batch_dim.HasField("dim_param"),
    }


class _FakeQuantNet(torch.nn.Module):
    """Two linear layers with INT8 fake quantization on their inputs (Chapter
    14)."""

    def __init__(self, quantize=True):
        super().__init__()
        self.quantize = quantize
        self.fc1, self.fc2 = torch.nn.Linear(16, 32), torch.nn.Linear(32, 10)

    def forward(self, x):
        if self.quantize:
            x = torch.fake_quantize_per_tensor_affine(x, 0.05, 0, -128, 127)
        h = torch.relu(self.fc1(x))
        if self.quantize:
            h = torch.fake_quantize_per_tensor_affine(h, 0.02, 0, -128, 127)
        return self.fc2(h)


def export_check_demo():
    try:
        import onnx
    except ImportError:
        print("skipped Q/DQ export check: onnx not installed")
        return
    torch.manual_seed(0)
    found = {}
    for quantize in (True, False):
        buf = io.BytesIO()
        with warnings.catch_warnings():  # the TorchScript exporter is
            # deliberate
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                _FakeQuantNet(quantize).eval(),
                torch.randn(1, 16),
                buf,
                opset_version=17,
                dynamo=False,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            )
        found[quantize] = qdq_summary(onnx.load_from_string(buf.getvalue()))
    assert (
        found[True]["QuantizeLinear"] == 2
        and found[True]["DequantizeLinear"] == 2
    )
    assert found[False]["QuantizeLinear"] == 0 and found[True]["dynamic_batch"]
    print(
        f"Q/DQ export check: fake-quant model {found[True]}, "
        f"float model {found[False]}"
    )


# ---------------------------------------------------------------- ModelOpt path


def quantize_and_export(calib_loader, eval_fn, out_path, cfg=None):
    """Listing 26.2 (cfg defaults to mtq.INT8_DEFAULT_CFG; out_path=None
    skips the export)."""
    import torchvision
    import modelopt.torch.quantization as mtq

    cfg = mtq.INT8_DEFAULT_CFG if cfg is None else cfg
    model = torchvision.models.resnet50(weights="IMAGENET1K_V2").cuda().eval()

    def forward_loop(m):  # ModelOpt calls this to calibrate
        with torch.no_grad():
            for i, (x, _) in enumerate(calib_loader):
                if i == 16:  # 16 batches of 32 = 512 images
                    break
                m(x.cuda())

    model = mtq.quantize(
        model, cfg, forward_loop
    )  # inserts and calibrates quantizers
    mtq.print_quant_summary(model)  # one line per quantizer
    print("simulated top-1:", eval_fn(model))  # fake-quant accuracy, pre-export

    if out_path is None:  # FP8: export through export_fp8
        return model
    dummy = torch.randn(1, 3, 224, 224, device="cuda")
    torch.onnx.export(
        model,
        dummy,
        out_path,
        opset_version=17,
        dynamo=False,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    return model


def export_fp8(model, out_path):
    """FP8 (and NVFP4/MXFP8) export through ModelOpt's helper, as in ModelOpt
    0.49's
    examples/onnx_ptq/download_example_onnx.py. Arguments and return value:
    check that
    example for the installed release."""
    from modelopt.torch._deploy.utils import get_onnx_bytes_and_metadata

    dummy = torch.randn(1, 3, 224, 224, device="cuda")
    onnx_bytes, _ = get_onnx_bytes_and_metadata(model, dummy)
    with open(out_path, "wb") as f:
        f.write(onnx_bytes)


def make_loaders(data_dir, batch_size=32):
    from torchvision.datasets import ImageFolder
    from make_calib_data import PREPROCESS

    g = torch.Generator().manual_seed(0)
    calib = torch.utils.data.DataLoader(
        ImageFolder(os.path.join(data_dir, "train"), PREPROCESS),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )
    val = torch.utils.data.DataLoader(
        ImageFolder(os.path.join(data_dir, "val"), PREPROCESS),
        batch_size=batch_size,
    )
    return calib, val


def top1(model, loader, max_batches=None):
    correct = total = 0
    with torch.no_grad():
        for x, y in itertools.islice(loader, max_batches):
            correct += (model(x.cuda()).argmax(-1).cpu() == y).sum().item()
            total += y.numel()
    return correct / max(total, 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", help="directory with train/ and val/ ImageFolders")
    p.add_argument("--cfg", choices=["int8", "fp8"], default="int8")
    p.add_argument("--out", default="resnet50.int8.onnx")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    export_check_demo()
    try:
        import modelopt.torch.quantization as mtq
    except ImportError:
        print(
            "skipped: modelopt not installed "
            "(needs `pip install nvidia-modelopt` and a CUDA GPU)"
        )
        return 0
    if not torch.cuda.is_available():
        print(
            "skipped: no CUDA GPU (ModelOpt PTQ of ResNet-50 runs on the GPU)"
        )
        return 0
    if args.dry_run:
        print("dry run: ModelOpt import, GPU and arguments OK")
        return 0
    if not args.data:
        sys.exit("--data is required")
    calib, val = make_loaders(args.data)
    eval_fn = lambda m: top1(m, val)  # noqa: E731
    if args.cfg == "int8":
        quantize_and_export(calib, eval_fn, args.out, mtq.INT8_DEFAULT_CFG)
    else:  # FP8: skip the TorchScript export and use ModelOpt's helper
        model = quantize_and_export(calib, eval_fn, None, mtq.FP8_DEFAULT_CFG)
        export_fp8(model, args.out)
    import onnx

    summary = qdq_summary(onnx.load(args.out))
    print("exported graph:", summary)
    assert (
        summary["QuantizeLinear"] > 0 and summary["DequantizeLinear"] > 0
    ), "no Q/DQ nodes"
    return 0


if __name__ == "__main__":
    sys.exit(main())
