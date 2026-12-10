"""Chapter 25, Listing 25.1: AIMET PTQ for a Hexagon HTP V75 target (Snapdragon
8 Gen 3).

`run_ptq` is the listing: BN fold + CLE (`equalize_model`), a QuantSim built
with the
`htp_v75` target configuration and the `post_training_tf_enhanced` observer,
Sequential MSE
weight encodings, activation calibration, QuantSim evaluation and ONNX export
with 1.0.0
encodings. The full file adds:
- ImageNet-style data loaders, a model loader and a top-1 evaluation loop;
- `run_adaround`, the AdaRound variant (`default_param_bw=8`, since AdaRound
defaults to 4);
- `run_qat`, a short QAT loop on `sim.model` (Chapter 14);
- an encodings-file reader and triage (Table 25.3) that runs without AIMET on
the exported
  file or on the chapter's sample, and recomputes the chapter's encodings
  numbers.

AIMET (`pip install aimet-torch`, 2.x) and a CUDA workstation are needed for the
PTQ part.
Without AIMET the file runs the encodings self-test and prints a `skipped:`
line.
"""

import argparse
import itertools
import json
import pathlib
import sys

import numpy as np

# The chapter's encodings sample (Section 'The Encodings File'), with the elided
# channels
# filled in, plus three entries that the triage must flag.
SAMPLE_ENCODINGS_1_0_0 = {
    "version": "1.0.0",
    "activation_encodings": [
        {
            "name": "linear1.output",
            "dtype": "INT",
            "enc_type": "PER_TENSOR",
            "bw": 8,
            "is_sym": False,
            "scale": [0.0290196],
            "offset": [-79],
        },
        {
            "name": "relu1.output",
            "dtype": "INT",
            "enc_type": "PER_TENSOR",  # wastes half the codes
            "bw": 8,
            "is_sym": True,
            "scale": [0.0201],
            "offset": [-128],
        },
        {
            "name": "linear2.output",
            "dtype": "INT",
            "enc_type": "PER_TENSOR",  # 10x jump: outlier
            "bw": 8,
            "is_sym": False,
            "scale": [0.2549],
            "offset": [-12],
        },
    ],
    "param_encodings": [
        {
            "name": "linear1.weight",
            "dtype": "INT",
            "enc_type": "PER_CHANNEL",
            "bw": 8,
            "is_sym": True,
            "scale": [0.0061, 0.0048, 0.0052, 0.0057],
            "offset": [-128, -128, -128, -128],
        },
        {
            "name": "linear2.weight",
            "dtype": "INT",
            "enc_type": "PER_TENSOR",
            "bw": 8,
            "is_sym": False,
            "scale": [0.0040],
            "offset": [-131],
        },
    ],
}

SAMPLE_ENCODINGS_0_6_1 = {
    "activation_encodings": {
        "linear1.output": [
            {
                "bitwidth": 8,
                "is_symmetric": "False",
                "min": -2.3,
                "max": 5.1,
                "scale": 0.0290196,
                "offset": -79,
            }
        ]
    },
    "param_encodings": {
        "linear1.weight": [
            {
                "bitwidth": 8,
                "is_symmetric": "True",
                "min": -0.78,
                "max": 0.78,
                "scale": 0.0061,
                "offset": -128,
            }
        ]
    },
}


# ---------------------------------------------------------------- encodings (no
# AIMET needed)


def affine_params(rmin, rmax, bits=8):
    """Unsigned asymmetric grid over [rmin, rmax]: scale S, zero-point Z and
    QNN offset -Z."""
    rmin, rmax = min(rmin, 0.0), max(rmax, 0.0)  # the grid must contain real 0
    scale = (rmax - rmin) / (2**bits - 1)
    zero_point = int(np.rint(-rmin / scale))
    return scale, zero_point, -zero_point


def dequantize_qnn(q, scale, offset):
    """QNN convention: r_hat = S * (q + offset), with offset = -Z."""
    return scale * (np.asarray(q, np.float64) + offset)


def read_encodings(obj):
    """Normalize a 1.0.0 (lists) or 0.6.1 (dicts keyed by name) encodings file
    to one list.

    Each returned entry has: name, kind ('activation' or 'param'), bw, is_sym,
    scale and
    offset (numpy arrays), enc_type, plus the raw entry."""
    out = []
    for kind in ("activation", "param"):
        section = obj.get(f"{kind}_encodings", [])
        if isinstance(section, list):  # 1.0.0 and later
            for e in section:
                out.append(
                    dict(
                        name=e["name"],
                        kind=kind,
                        bw=int(e["bw"]),
                        is_sym=bool(e["is_sym"]),
                        enc_type=e.get("enc_type", "PER_TENSOR"),
                        scale=np.asarray(e["scale"], np.float64),
                        offset=np.asarray(e["offset"], np.int64),
                        raw=e,
                    )
                )
        else:  # 0.6.1: one dict per channel
            for name, chans in section.items():
                out.append(
                    dict(
                        name=name,
                        kind=kind,
                        bw=int(chans[0]["bitwidth"]),
                        is_sym=str(chans[0]["is_symmetric"]).lower() == "true",
                        enc_type=(
                            "PER_CHANNEL" if len(chans) > 1 else "PER_TENSOR"
                        ),
                        scale=np.array([c["scale"] for c in chans], np.float64),
                        offset=np.array([c["offset"] for c in chans], np.int64),
                        raw=chans,
                    )
                )
    return out


def triage(entries, one_sided=(), graph_tensors=None, jump=10.0):
    """Table 25.3 checks. Returns a list of (tensor name, message)."""
    issues = []
    prev = None
    for e in entries:
        name, bw = e["name"], e["bw"]
        if e["kind"] == "param":
            if not e["is_sym"]:
                issues.append(
                    (
                        name,
                        "weight is asymmetric; "
                        "HTP kernels expect symmetric weights",
                    )
                )
            elif not np.all(np.isin(e["offset"], (0, -(2 ** (bw - 1))))):
                issues.append(
                    (name, "symmetric weight offset is neither 0 nor -2^(bw-1)")
                )
            if e["enc_type"] not in ("PER_CHANNEL", "LPBQ"):
                issues.append(
                    (
                        name,
                        f"{e['enc_type']} weight; "
                        "kernel expects per-channel or LPBQ",
                    )
                )
            continue
        # activations
        if name in one_sided:
            if e["is_sym"]:
                issues.append(
                    (
                        name,
                        "symmetric encoding on a one-sided tensor "
                        "wastes half the codes",
                    )
                )
            elif np.any(e["offset"] != 0):
                issues.append((name, "one-sided tensor with nonzero offset"))
        s = float(e["scale"].max())
        if prev is not None and s > jump * prev:
            issues.append(
                (
                    name,
                    f"scale {s:.4g} is {s / prev:.0f}x the previous "
                    "activation: "
                    "outlier range (Resolution Collapse)",
                )
            )
        prev = s
    if graph_tensors is not None:  # Graph Mismatch: names left to calibration
        named = {e["name"] for e in entries}
        for t in graph_tensors:
            if t not in named:
                issues.append(
                    (
                        t,
                        "in the graph but not in the encodings: "
                        "the quantizer will "
                        "calibrate it from --input_list",
                    )
                )
    return issues


def codes_in_range(scale, lo, hi):
    """Number of grid steps that fall inside [lo, hi]."""
    return (hi - lo) / scale


def self_test():
    # Part I running activation [-2.3, 5.1] in UINT8 -> scale 0.0290196, offset
    # -79.
    s, z, off = affine_params(-2.3, 5.1, 8)
    assert abs(s - 0.0290196) < 5e-8 and z == 79 and off == -79, (s, z, off)
    assert abs(dequantize_qnn(79 + 0, s, off)) < 1e-12  # code Z represents 0.0
    # Converter-only example: range [-3, 62] in UINT8, typical values in [-3,
    # 3].
    s_wide, _, _ = affine_params(-3.0, 62.0, 8)
    assert abs(s_wide - 0.255) < 5e-4
    assert round(codes_in_range(s_wide, -3, 3)) == 24
    # Triage of the chapter sample: exactly the three planted problems plus the
    # asymmetric
    # per-tensor weight and the missing tensor.
    entries = read_encodings(SAMPLE_ENCODINGS_1_0_0)
    issues = triage(
        entries,
        one_sided={"relu1.output"},
        graph_tensors=[
            "linear1.output",
            "relu1.output",
            "linear2.output",
            "add1.output",
            "linear1.weight",
            "linear2.weight",
        ],
    )
    flagged = sorted({n for n, _ in issues})
    assert flagged == [
        "add1.output",
        "linear2.output",
        "linear2.weight",
        "relu1.output",
    ], issues
    assert not any(n in ("linear1.output", "linear1.weight") for n, _ in issues)
    # 0.6.1 and 1.0.0 forms of the same tensors read identically.
    old = {e["name"]: e for e in read_encodings(SAMPLE_ENCODINGS_0_6_1)}
    assert (
        old["linear1.output"]["offset"][0] == -79
        and old["linear1.weight"]["is_sym"]
    )
    print(
        f"encodings self-test: S = {s:.7f}, offset = {off}; "
        f"[-3, 62] gives S = {s_wide:.3f} "
        f"and {codes_in_range(s_wide, -3, 3):.1f} codes for [-3, 3]"
    )
    for name, msg in issues:
        print(f"  triage: {name}: {msg}")


# ---------------------------------------------------------------- AIMET path


def make_loaders(data_dir, batch_size=32):
    """ImageNet-style calibration and validation loaders (train/ and val/
    ImageFolders)."""
    import torch
    import torchvision.transforms as T
    from torchvision.datasets import ImageFolder

    tf = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    root = pathlib.Path(data_dir)
    calib = torch.utils.data.DataLoader(
        ImageFolder(root / "train", tf),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )
    val = torch.utils.data.DataLoader(
        ImageFolder(root / "val", tf), batch_size=batch_size
    )
    return calib, val


def evaluate(model, val_loader, max_batches=None):
    import torch

    device = next(model.parameters()).device
    correct = total = 0
    with torch.no_grad():
        for x, y in itertools.islice(val_loader, max_batches):
            correct += (model(x.to(device)).argmax(-1).cpu() == y).sum().item()
            total += y.numel()
    return correct / max(total, 1)


def run_ptq(
    model, calib_loader, val_loader, out_dir="export", config="htp_v75"
):
    """Listing 25.1. `model` is the FP32 model in eval mode."""
    import torch
    from aimet_torch import QuantizationSimModel
    from aimet_torch.common.defs import QuantScheme
    from aimet_torch.cross_layer_equalization import equalize_model
    from aimet_torch.seq_mse import apply_seq_mse

    dummy = torch.randn(1, 3, 224, 224)
    equalize_model(model, dummy_input=dummy)  # BN fold + CLE, in place

    sim = QuantizationSimModel(
        model,
        dummy_input=dummy,
        quant_scheme=QuantScheme.post_training_tf_enhanced,
        default_param_bw=8,
        default_output_bw=8,
        config_file=config,
    )  # htp_v75: Snapdragon 8 Gen 3 rules
    apply_seq_mse(sim=sim, data_loader=calib_loader, num_candidates=20)

    def calibrate(m):  # activation observers
        with torch.no_grad():
            for x, _ in itertools.islice(calib_loader, 64):
                m(x)

    sim.compute_encodings(calibrate)
    print("QuantSim top-1:", evaluate(sim.model, val_loader))
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    sim.onnx.export(
        args=(dummy,),
        f=f"{out_dir}/net.onnx",
        input_names=["image"],
        output_names=["logits"],
        encoding_version="1.0.0",
    )
    return sim


def run_adaround(
    model, calib_loader, val_loader, out_dir="export", config="htp_v75"
):
    """AdaRound instead of Sequential MSE. AdaRound writes parameter encodings
    to disk, and the
    QuantSim built on the returned model freezes them before activation
    calibration.
    """
    import torch
    from aimet_torch import QuantizationSimModel
    from aimet_torch.common.defs import QuantScheme
    from aimet_torch.cross_layer_equalization import equalize_model

    # Import path and keyword names: check the AIMET 2.45 API reference,
    # "AdaRound".
    from aimet_torch.adaround.adaround_weight import (
        Adaround,
        AdaroundParameters,
    )

    dummy = torch.randn(1, 3, 224, 224)
    equalize_model(model, dummy_input=dummy)
    params = AdaroundParameters(
        data_loader=calib_loader, num_batches=16, default_num_iterations=10000
    )
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    model = Adaround.apply_adaround(
        model,
        dummy,
        params,
        path=out_dir,
        filename_prefix="adaround",
        default_param_bw=8,  # the default of 4 is wrong for INT8
        default_quant_scheme=QuantScheme.post_training_tf_enhanced,
        default_config_file=config,
    )
    sim = QuantizationSimModel(
        model,
        dummy_input=dummy,
        quant_scheme=QuantScheme.post_training_tf_enhanced,
        default_param_bw=8,
        default_output_bw=8,
        config_file=config,
    )
    # Freezes the AdaRound weight encodings so compute_encodings sets
    # activations only.
    # Method name: check the AIMET 2.45 AdaRound page.
    sim.set_and_freeze_param_encodings(
        encoding_path=f"{out_dir}/adaround.encodings"
    )

    def calibrate(m):
        with torch.no_grad():
            for x, _ in itertools.islice(calib_loader, 64):
                m(x)

    sim.compute_encodings(calibrate)
    print("QuantSim (AdaRound) top-1:", evaluate(sim.model, val_loader))
    return sim


def run_qat(sim, train_loader, val_loader, epochs=2, lr=1e-5):
    """Fine-tune sim.model through its fake-quant nodes (straight-through
    estimator,
    Chapter 14). Learning rate about 1% of the original schedule's final value.
    """
    import torch

    device = next(sim.model.parameters()).device
    opt = torch.optim.SGD(sim.model.parameters(), lr=lr, momentum=0.9)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(epochs):
        sim.model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss_fn(sim.model(x.to(device)), y.to(device)).backward()
            opt.step()
        sim.model.eval()
        print(f"QAT epoch {epoch}: top-1 {evaluate(sim.model, val_loader):.4f}")
    return sim


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", help="directory with train/ and val/ ImageFolders")
    p.add_argument("--model", default="resnet18", help="torchvision model name")
    p.add_argument(
        "--config", default="htp_v75", help="AIMET target config alias"
    )
    p.add_argument(
        "--technique", choices=["seqmse", "adaround"], default="seqmse"
    )
    p.add_argument("--qat-epochs", type=int, default=0)
    p.add_argument("--out", default="export")
    p.add_argument(
        "--triage", help="encodings file to triage instead of running PTQ"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="check imports and arguments only",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    self_test()
    if args.triage:
        for name, msg in triage(
            read_encodings(json.loads(pathlib.Path(args.triage).read_text()))
        ):
            print(f"{name}: {msg}")
        return 0
    try:
        import aimet_torch  # noqa: F401
    except ImportError:
        print(
            "skipped: aimet_torch not installed (needs AIMET 2.x, "
            "`pip install aimet-torch`, "
            "and a CUDA workstation)"
        )
        return 0
    if args.dry_run:
        print("dry run: AIMET imports and arguments OK")
        return 0
    if not args.data:
        sys.exit("--data is required for the PTQ run")
    import torchvision

    calib_loader, val_loader = make_loaders(args.data)
    model = getattr(torchvision.models, args.model)(weights="DEFAULT").eval()
    print("FP32 top-1:", evaluate(model, val_loader))
    run = run_adaround if args.technique == "adaround" else run_ptq
    sim = run(model, calib_loader, val_loader, args.out, args.config)
    if args.qat_epochs:  # re-export the fine-tuned encodings
        run_qat(sim, calib_loader, val_loader, epochs=args.qat_epochs)
        import torch

        sim.onnx.export(
            args=(torch.randn(1, 3, 224, 224),),
            f=f"{args.out}/net.onnx",
            input_names=["image"],
            output_names=["logits"],
            encoding_version="1.0.0",
        )
    enc = pathlib.Path(args.out) / "net.encodings"
    if enc.exists():
        for name, msg in triage(read_encodings(json.loads(enc.read_text()))):
            print(f"triage {name}: {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
