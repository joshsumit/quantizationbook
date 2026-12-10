"""Chapter 26, Listing 26.1: build a calibration .npz for ModelOpt ONNX PTQ.

`PREPROCESS` is the single source of truth for preprocessing: calibration (this
file),
evaluation and the serving client (Listing 26.5) and Polygraphy's data loader
(`calib_loader.py`, through `load_data`) all import it. `make_calibration_npz`
is the listing.
The full file adds:
- `check_calibration_npz`: float32, C-contiguous, NCHW [N, 3, 224, 224], and the
array key
  equal to the ONNX model's input name (checked with `onnx` when a model is
  given);
- `load_data`, the generator Polygraphy's `--data-loader-script` calls;
- a demo on a small synthetic ImageFolder written to a temporary directory.

Runs on CPU with torch and torchvision; the ONNX name check needs the `onnx`
package.
"""

import argparse
import os
import sys
import tempfile

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.datasets import ImageFolder

PREPROCESS = T.Compose(
    [  # identical to training and serving
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def make_calibration_npz(
    image_dir, out_path, n_samples=512, input_name="input"
):
    """Write n_samples preprocessed NCHW float32 images to an .npz file."""
    ds = ImageFolder(image_dir, transform=PREPROCESS)
    idx = torch.randperm(len(ds))[
        :n_samples
    ]  # random, class-balanced on average
    batch = torch.stack([ds[int(i)][0] for i in idx])  # [N, 3, 224, 224]
    assert batch.dtype == torch.float32 and batch.is_contiguous()
    np.savez(out_path, **{input_name: batch.numpy()})
    return batch.shape


def onnx_input_names(onnx_path):
    import onnx

    graph = onnx.load(onnx_path).graph
    weights = {t.name for t in graph.initializer}
    return [i.name for i in graph.input if i.name not in weights]


def check_calibration_npz(npz_path, onnx_path=None, input_name="input"):
    data = np.load(npz_path)
    assert list(data.keys()) == [
        input_name
    ], f"keys {list(data.keys())}, expected [{input_name!r}]"
    x = data[input_name]
    assert x.dtype == np.float32, f"dtype {x.dtype}; ModelOpt expects float32"
    assert x.flags["C_CONTIGUOUS"], "array is not contiguous"
    assert x.ndim == 4 and x.shape[1:] == (
        3,
        224,
        224,
    ), f"shape {x.shape} is not NCHW 3x224x224"
    if onnx_path is not None:
        names = onnx_input_names(onnx_path)
        assert (
            input_name in names
        ), f"ONNX inputs are {names}, calibration key is {input_name!r}"
    return x.shape


def load_data(image_dir=None, batch_size=16, n_batches=4, input_name="input"):
    """Polygraphy data loader: yields {input name: float32 NCHW batch}.
    Polygraphy calls it
    with no arguments, so the image folder comes from CALIB_IMAGE_DIR."""
    ds = ImageFolder(
        image_dir or os.environ["CALIB_IMAGE_DIR"], transform=PREPROCESS
    )
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(ds), generator=g)
    for b in range(n_batches):
        chunk = idx[b * batch_size : (b + 1) * batch_size]
        if len(chunk) == 0:
            return
        yield {input_name: torch.stack([ds[int(i)][0] for i in chunk]).numpy()}


def make_synthetic_image_folder(root, classes=2, per_class=6, seed=0):
    """A tiny ImageFolder of random RGB images, for demos only."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    for c in range(classes):
        d = os.path.join(root, f"class{c}")
        os.makedirs(d, exist_ok=True)
        for i in range(per_class):
            pixels = rng.integers(0, 256, (280, 300, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(os.path.join(d, f"{i}.png"))
    return root


def write_tiny_onnx(path, input_name):
    """A one-node ONNX model (Identity) whose input carries `input_name`."""
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info(
        input_name, TensorProto.FLOAT, ["N", 3, 224, 224]
    )
    y = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, ["N", 3, 224, 224]
    )
    graph = helper.make_graph(
        [helper.make_node("Identity", [input_name], ["output"])], "g", [x], [y]
    )
    onnx.save(helper.make_model(graph), path)


def demo():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        images = make_synthetic_image_folder(os.path.join(tmp, "images"))
        npz = os.path.join(tmp, "calib.npz")
        shape = make_calibration_npz(images, npz, n_samples=8)
        assert tuple(shape) == (8, 3, 224, 224)
        x = np.load(npz)["input"]
        lo, hi = x.min(), x.max()
        assert -2.12 < lo < 0 and 0 < hi < 2.65, (
            lo,
            hi,
        )  # the normalized ImageNet range
        try:
            import onnx  # noqa: F401

            have_onnx = True
        except ImportError:
            have_onnx = False
            print("skipped ONNX name check: onnx not installed")
        if have_onnx:
            good, bad = os.path.join(tmp, "good.onnx"), os.path.join(
                tmp, "bad.onnx"
            )
            write_tiny_onnx(good, "input")
            write_tiny_onnx(bad, "images")
            check_calibration_npz(npz, good)
            try:
                check_calibration_npz(npz, bad)
                raise RuntimeError("name mismatch was not detected")
            except AssertionError as e:
                print(f"name check caught: {e}")
        else:
            check_calibration_npz(npz)
        batches = list(load_data(images, batch_size=5, n_batches=3))
        assert [b["input"].shape[0] for b in batches] == [5, 5, 2]
        print(
            f"calibration file: {tuple(shape)} float32, "
            f"values in [{lo:.3f}, {hi:.3f}]; "
            f"load_data yields batches of "
            f"{[b['input'].shape[0] for b in batches]}"
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--images",
        help="ImageFolder root drawn from the production distribution",
    )
    p.add_argument("--out", default="calib.npz")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--onnx", help="FP32 ONNX model whose input name must match")
    p.add_argument("--input-name", default="input")
    args = p.parse_args(argv)
    if not args.images:
        demo()
        return 0
    torch.manual_seed(0)
    make_calibration_npz(args.images, args.out, args.n, args.input_name)
    print(
        "wrote",
        args.out,
        check_calibration_npz(args.out, args.onnx, args.input_name),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
