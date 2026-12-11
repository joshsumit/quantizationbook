"""Chapter 25, Listing 25.3: the Qualcomm AI Hub loop.

`hub_loop` is the listing: `torch.export` -> compile job to ONNX -> quantize job
(INT8
weights, INT8 activations) -> compile job to a QNN DLC with quantized I/O ->
profiled
inference job, then the outputs and the profile are downloaded. The full file
adds:
- `compile_with_client`, the same compile call in the `hub.Client()` method form
that the
  current documentation shows;
- calibration-sample checks (a list of float32 arrays of the input shape);
- `ops_not_on_npu`, which lists the operators the profile places off the NPU
(Silent
  Fallback), tested on an embedded sample profile;
- downloading the compiled DLC with `download_target_model`.

Needs `pip install qai-hub`, an API token (`qai-hub configure`) and network
access.
Without the client the file runs its local checks and prints a `skipped:` line.
"""

import argparse
import sys

import numpy as np

INPUT_SHAPE = (1, 3, 224, 224)

# Shape of the dictionary `download_profile()` returns, reduced to the keys used
# here.
# Key names: check the AI Hub Workbench documentation, "Profiling" / inference
# job results.
SAMPLE_PROFILE = {
    "execution_summary": {"estimated_inference_time": 1840},  # microseconds
    "execution_detail": [
        {
            "name": "conv1",
            "type": "Conv2d",
            "compute_unit": "NPU",
            "execution_time": 120,
        },
        {
            "name": "layer1.0.add",
            "type": "ElementWiseAdd",
            "compute_unit": "NPU",
            "execution_time": 15,
        },
        {
            "name": "roi_custom",
            "type": "CustomRoPE",
            "compute_unit": "CPU",
            "execution_time": 610,
        },
        {
            "name": "fc",
            "type": "FullyConnected",
            "compute_unit": "NPU",
            "execution_time": 40,
        },
    ],
}


def check_calibration_samples(samples, shape=INPUT_SHAPE):
    """AI Hub takes calibration data as {input_name: [float32 array, ...]}, one
    array per
    inference, in the deployed preprocessing."""
    assert (
        isinstance(samples, list) and samples
    ), "calibration data must be a non-empty list"
    for a in samples:
        assert (
            isinstance(a, np.ndarray) and a.dtype == np.float32
        ), "float32 arrays expected"
        assert a.shape == tuple(
            shape
        ), f"sample shape {a.shape} != input spec {shape}"
    return len(samples)


def ops_not_on_npu(profile):
    """(name, type, compute unit, time) of every operator the profile places
    off the NPU."""
    return [
        (op["name"], op["type"], op["compute_unit"], op.get("execution_time"))
        for op in profile.get("execution_detail", [])
        if op.get("compute_unit") != "NPU"
    ]


def self_test():
    rng = np.random.default_rng(0)
    samples = [
        rng.standard_normal(INPUT_SHAPE).astype(np.float32) for _ in range(4)
    ]
    assert check_calibration_samples(samples) == 4
    try:
        check_calibration_samples([s.astype(np.float64) for s in samples])
        raise RuntimeError("float64 samples were accepted")
    except AssertionError:
        pass
    off = ops_not_on_npu(SAMPLE_PROFILE)
    assert [o[0] for o in off] == ["roi_custom"]
    total = sum(
        op["execution_time"] for op in SAMPLE_PROFILE["execution_detail"]
    )
    print(
        f"local checks: {len(off)} operator off the NPU in the sample profile "
        f"({off[0][3] / total:.0%} of operator time): {off[0][:3]}"
    )


def hub_loop(model, calib_samples, device_name="Samsung Galaxy S25 (Family)"):
    """Listing 25.3. `model` is an nn.Module; calib_samples a list of float32
    arrays."""
    import torch
    import qai_hub as hub

    device = hub.Device(device_name)  # Snapdragon 8 Elite
    example = torch.randn(*INPUT_SHAPE)
    exported = torch.export.export(model.eval(), (example,))

    onnx_job = hub.submit_compile_job(
        model=exported,
        device=device,
        input_specs={"image": INPUT_SHAPE},
        options="--target_runtime onnx",
    )
    quant_job = hub.submit_quantize_job(
        model=onnx_job.get_target_model(),
        calibration_data={"image": calib_samples},  # list of float32 arrays
        weights_dtype=hub.QuantizeDtype.INT8,
        activations_dtype=hub.QuantizeDtype.INT8,
    )
    dlc_job = hub.submit_compile_job(
        model=quant_job.get_target_model(),
        device=device,
        options="--target_runtime qnn_dlc --quantize_io",
    )

    run = hub.submit_inference_job(
        model=dlc_job.get_target_model(),
        device=device,
        inputs={"image": [example.numpy()]},
        profile=True,
    )
    outputs = run.download_output_data()
    profile = run.download_profile()  # per-op time, unit
    return dlc_job, outputs, profile


def compile_with_client(exported, device_name):
    """The method form: the same submit_* calls on a `hub.Client()` object."""
    import qai_hub as hub

    client = hub.Client()
    return client.submit_compile_job(
        model=exported,
        device=hub.Device(device_name),
        input_specs={"image": INPUT_SHAPE},
        options="--target_runtime onnx",
    )


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--model", default="mobilenet_v2", help="torchvision model name"
    )
    p.add_argument("--device", default="Samsung Galaxy S25 (Family)")
    p.add_argument(
        "--calib-npz",
        help=(
            ".npz whose 'image' array holds preprocessed samples "
            "[N, 3, 224, 224]"
        ),
    )
    p.add_argument("--dlc-out", default="build/net_quant.dlc")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    self_test()
    try:
        import qai_hub  # noqa: F401
    except ImportError:
        print(
            "skipped: qai_hub not installed (needs `pip install qai-hub`, "
            "an AI Hub API token "
            "and network access)"
        )
        return 0
    if args.dry_run:
        print("dry run: qai_hub import and arguments OK")
        return 0
    if not args.calib_npz:
        sys.exit(
            "--calib-npz is required: calibrate on real, preprocessed samples"
        )
    import torchvision

    data = np.load(args.calib_npz)["image"].astype(np.float32)
    calib = [x[None] for x in data]
    check_calibration_samples(calib)
    model = getattr(torchvision.models, args.model)(weights="DEFAULT")
    dlc_job, outputs, profile = hub_loop(model, calib, args.device)
    dlc_job.download_target_model(args.dlc_out)
    print("outputs:", {k: np.asarray(v[0]).shape for k, v in outputs.items()})
    for name, op_type, unit, t in ops_not_on_npu(profile):
        print(f"not on NPU: {name} ({op_type}) on {unit}, {t} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
