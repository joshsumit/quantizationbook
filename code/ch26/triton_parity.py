"""Chapter 26, Listing 26.5: parity between a local TensorRT engine and the same
engine on Triton.

`triton_parity` is the listing: run preprocessed inputs through the engine
locally (Listing
26.4) and through Triton over HTTP, then compare the maximum absolute difference
and the top-1
agreement. The two should agree to rounding, because the same engine runs both.
The full file adds:
- a gRPC variant, a model-readiness check and a batch-size sweep;
- `config_pbtxt`, which writes the chapter's `config.pbtxt` from the engine's
I/O names,
  types and profile, and `check_config`, the four rules that tie the file to the
  engine;
- checks that run without Triton or a GPU: the generated configuration equals
the chapter's
  text, the rules reject a bad configuration, and `parity_stats` flags a
  perturbed output.

Needs `tritonclient[http,grpc]`, a running Triton server, TensorRT and a CUDA
GPU.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_engine import run_engine  # Listing 26.4  # noqa: E402

CHAPTER_CONFIG = """\
name: "resnet50_int8"
platform: "tensorrt_plan"
max_batch_size: 64
input  [ { name: "input"  data_type: TYPE_FP32 dims: [ 3, 224, 224 ] } ]
output [ { name: "output" data_type: TYPE_FP32 dims: [ 1000 ] } ]
dynamic_batching {
  preferred_batch_size: [ 16, 32 ]
  max_queue_delay_microseconds: 2000
}
instance_group [
  { count: 2 kind: KIND_GPU gpus: [ 0 ] }
]
optimization { cuda { graphs: true } }
"""


def config_pbtxt(
    name,
    inputs,
    outputs,
    max_batch_size,
    preferred=(16, 32),
    queue_delay_us=2000,
    instances=2,
    gpus=(0,),
):
    """inputs/outputs: list of (tensor name, Triton type, dims without the
    batch dimension)."""

    def tensors(kind, specs):
        body = " ".join(
            f"{{ name: {chr(34) + n + chr(34):<8} data_type: {t} "
            f'dims: [ {", ".join(map(str, d))} ] }}'
            for n, t, d in specs
        )
        return f"{kind:<6} [ {body} ]"

    return (
        "\n".join(
            [
                f'name: "{name}"',
                'platform: "tensorrt_plan"',
                f"max_batch_size: {max_batch_size}",
                tensors("input", inputs),
                tensors("output", outputs),
                "dynamic_batching {",
                f"  preferred_batch_size: [ {', '.join(map(str, preferred))} ]",
                f"  max_queue_delay_microseconds: {queue_delay_us}",
                "}",
                "instance_group [",
                f"  {{ count: {instances} kind: KIND_GPU gpus: "
                f"[ {', '.join(map(str, gpus))} ] }}",
                "]",
                "optimization { cuda { graphs: true } }",
            ]
        )
        + "\n"
    )


def check_config(
    max_batch_size, preferred, config_inputs, engine_inputs, profile_max_batch
):
    """Rules of Section 'Serving Engines with Triton'. engine_inputs: {name:
    (type, full shape
    with batch)} as the engine reports them; config_inputs: (name, type, dims)
    without batch.
    """
    problems = []
    for name, dtype, dims in config_inputs:
        if name not in engine_inputs:
            problems.append(
                f"unknown tensor {name!r}; engine has {sorted(engine_inputs)}"
            )
            continue
        etype, eshape = engine_inputs[name]
        if dtype != etype:
            problems.append(f"{name}: config type {dtype}, engine type {etype}")
        if max_batch_size > 0 and tuple(dims) != tuple(eshape[1:]):
            problems.append(
                f"{name}: dims {dims} must omit the batch "
                f"of engine shape {eshape}"
            )
    if max_batch_size > profile_max_batch:
        problems.append(
            f"max_batch_size {max_batch_size} exceeds "
            f"the profile maximum {profile_max_batch}"
        )
    if any(b > max_batch_size for b in preferred):
        problems.append("a preferred batch size exceeds max_batch_size")
    return problems


def parity_stats(local, served):
    return float(np.abs(local - served).max()), float(
        (local.argmax(-1) == served.argmax(-1)).mean()
    )


def triton_parity(plan_path, model_name, x, url="localhost:8000", tol=1e-5):
    """x: float32 array [N, 3, 224, 224] preprocessed with PREPROCESS
    (Listing 26.1)."""
    import tritonclient.http as httpclient

    local = (
        run_engine(plan_path, {"input": torch.from_numpy(x).cuda()})["output"]
        .cpu()
        .numpy()
    )
    client = httpclient.InferenceServerClient(url)
    inp = httpclient.InferInput("input", list(x.shape), "FP32")
    inp.set_data_from_numpy(x.astype(np.float32))
    served = client.infer(model_name, [inp]).as_numpy("output")
    diff = np.abs(local - served).max()
    top1 = (local.argmax(-1) == served.argmax(-1)).mean()
    assert diff <= tol, (
        f"served output differs: max |diff| = {diff:.3g}, "
        f"top-1 agreement {top1:.3f}"
    )
    return diff, top1


def served_grpc(model_name, x, url="localhost:8001"):
    """The same request over gRPC; the client API mirrors the HTTP one."""
    import tritonclient.grpc as grpcclient

    client = grpcclient.InferenceServerClient(url)
    # is_model_ready: check the tritonclient API reference for the installed
    # release.
    assert client.is_model_ready(model_name), f"model {model_name} is not READY"
    inp = grpcclient.InferInput("input", list(x.shape), "FP32")
    inp.set_data_from_numpy(x.astype(np.float32))
    return client.infer(model_name, [inp]).as_numpy("output")


def self_test():
    spec_in = [("input", "TYPE_FP32", (3, 224, 224))]
    spec_out = [("output", "TYPE_FP32", (1000,))]
    text = config_pbtxt("resnet50_int8", spec_in, spec_out, max_batch_size=64)
    assert text == CHAPTER_CONFIG, "\n" + text
    engine = {"input": ("TYPE_FP32", (-1, 3, 224, 224))}
    assert (
        check_config(64, (16, 32), spec_in, engine, profile_max_batch=64) == []
    )
    bad = check_config(
        128,
        (16, 256),
        [
            ("images", "TYPE_FP32", (3, 224, 224)),
            ("input", "TYPE_FP32", (1, 3, 224, 224)),
        ],
        engine,
        profile_max_batch=64,
    )
    assert len(bad) == 4, bad
    rng = np.random.default_rng(0)
    local = rng.standard_normal((8, 1000)).astype(np.float32)
    assert parity_stats(local, local.copy()) == (0.0, 1.0)
    diff, top1 = parity_stats(
        local, local + 0.5 * rng.standard_normal(local.shape).astype(np.float32)
    )
    assert diff > 1e-5 and top1 < 1.0
    print(
        "local checks: generated config.pbtxt equals the chapter's; "
        "rules caught:"
    )
    for msg in bad:
        print("  ", msg)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--plan")
    p.add_argument("--model", default="resnet50_int8")
    p.add_argument(
        "--npz", help="calibration-style .npz from make_calib_data.py"
    )
    p.add_argument("--batches", default="1,8,16,64", help="batch-size sweep")
    p.add_argument("--grpc", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    self_test()
    try:
        import tritonclient.http  # noqa: F401
        import tensorrt  # noqa: F401
    except ImportError as e:
        print(
            f"skipped: {e.name} not installed "
            "(needs tritonclient, TensorRT, a CUDA GPU "
            "and a running Triton server)"
        )
        return 0
    if args.dry_run or not (args.plan and args.npz):
        print(
            "dry run: imports OK (pass --plan and --npz "
            "to run the parity check)"
        )
        return 0
    x_all = np.load(args.npz)["input"]
    for bs in (int(b) for b in args.batches.split(",")):
        x = np.ascontiguousarray(x_all[:bs])
        if args.grpc:
            local = (
                run_engine(args.plan, {"input": torch.from_numpy(x).cuda()})[
                    "output"
                ]
                .cpu()
                .numpy()
            )
            diff, top1 = parity_stats(local, served_grpc(args.model, x))
        else:
            diff, top1 = triton_parity(args.plan, args.model, x)
        print(f"batch {bs}: max |diff| {diff:.3g}, top-1 agreement {top1:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
