"""Chapter 26, Listing 26.4: run a TensorRT engine through the name-based tensor
API.

`run_engine` is the listing: enumerate I/O tensors (`num_io_tensors`,
`get_tensor_name`),
set input shapes and device addresses by name, allocate outputs once their
shapes are known,
and `execute_async_v3` on the current PyTorch CUDA stream, with PyTorch CUDA
tensors as the
buffers. The full file adds:
- the full TensorRT -> PyTorch dtype map (INT8, BF16, FP8 and the integer
types), where the
  listing maps only FP32 and FP16;
- deserialized engines cached per plan file, since deserialization is the slow
step;
- a self-test against ONNX Runtime on a random input (`--onnx`).

TensorRT is imported inside the functions, so Listing 26.5 can import this
module without it.
Needs TensorRT and a CUDA GPU to run an engine.
"""

import argparse
import functools
import sys

import numpy as np
import torch

# TensorRT DataType member name -> torch dtype. INT4 and FP4 are packed types
# that no
# PyTorch dtype represents; engines take and return them only inside the graph.
TRT_TO_TORCH = {
    "FLOAT": torch.float32,
    "HALF": torch.float16,
    "BF16": torch.bfloat16,
    "INT8": torch.int8,
    "UINT8": torch.uint8,
    "INT32": torch.int32,
    "INT64": torch.int64,
    "BOOL": torch.bool,
    "FP8": torch.float8_e4m3fn,
}


def torch_dtype(trt_dtype):
    name = getattr(trt_dtype, "name", str(trt_dtype)).split(".")[-1]
    if name not in TRT_TO_TORCH:
        raise TypeError(f"no PyTorch buffer type for TensorRT {name}")
    return TRT_TO_TORCH[name]


@functools.lru_cache(maxsize=8)
def load_engine(plan_path):
    """(runtime, engine); the runtime is cached with the engine so it
    outlives it."""
    import tensorrt as trt

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    with open(plan_path, "rb") as f:
        return runtime, runtime.deserialize_cuda_engine(f.read())


def run_engine(plan_path, inputs):
    """inputs: dict name -> CUDA tensor with the dtype the engine expects."""
    import tensorrt as trt

    _, engine = load_engine(plan_path)
    context = engine.create_execution_context()
    outputs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            context.set_input_shape(name, tuple(inputs[name].shape))
            context.set_tensor_address(name, inputs[name].data_ptr())
    for i in range(engine.num_io_tensors):  # shapes known after inputs are set
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            dtype = torch_dtype(engine.get_tensor_dtype(name))
            outputs[name] = torch.empty(
                tuple(context.get_tensor_shape(name)),
                dtype=dtype,
                device="cuda",
            )
            context.set_tensor_address(name, outputs[name].data_ptr())
    stream = torch.cuda.current_stream()
    context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return outputs


def self_test_against_onnxruntime(
    plan_path, onnx_path, input_name="input", shape=(4, 3, 224, 224), atol=5e-2
):
    """Same random input through ONNX Runtime (Q/DQ executed literally) and
    the engine."""
    import onnxruntime as ort

    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ref = dict(
        zip(
            [o.name for o in sess.get_outputs()],
            sess.run(None, {input_name: x}),
        )
    )
    got = run_engine(plan_path, {input_name: torch.from_numpy(x).cuda()})
    for name, r in ref.items():
        diff = float(np.abs(got[name].float().cpu().numpy() - r).max())
        agree = float(
            (got[name].float().cpu().numpy().argmax(-1) == r.argmax(-1)).mean()
        )
        print(f"{name}: max |diff| {diff:.3g}, top-1 agreement {agree:.3f}")
        assert diff <= atol or agree == 1.0, f"{name} differs from ONNX Runtime"


def self_test():
    class _D:  # stands in for trt.DataType members
        def __init__(self, name):
            self.name = name

    assert (
        torch_dtype(_D("FP8")) is torch.float8_e4m3fn
        and torch_dtype(_D("HALF")) is torch.float16
    )
    try:
        torch_dtype(_D("FP4"))
        raise RuntimeError("FP4 was mapped")
    except TypeError:
        pass
    print(f"local checks: dtype map covers {sorted(TRT_TO_TORCH)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--plan")
    p.add_argument(
        "--onnx", help="ONNX model the engine was built from, for the self-test"
    )
    p.add_argument("--input-name", default="input")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    self_test()
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        print(
            "skipped: tensorrt not installed "
            "(needs TensorRT 10.x/11.x and an NVIDIA GPU)"
        )
        return 0
    if not torch.cuda.is_available():
        print("skipped: no CUDA GPU")
        return 0
    if args.dry_run or not args.plan:
        print("dry run: TensorRT import and GPU OK")
        return 0
    if args.onnx:
        self_test_against_onnxruntime(args.plan, args.onnx, args.input_name)
    else:
        x = torch.randn(1, 3, 224, 224, device="cuda")
        out = run_engine(args.plan, {args.input_name: x})
        print({k: (tuple(v.shape), v.dtype) for k, v in out.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
