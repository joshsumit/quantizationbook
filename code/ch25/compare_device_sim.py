"""Chapter 25, Listing 25.4: per-output SQNR between QuantSim and on-device
outputs.

`compare` is the listing: for every `Result_<i>` directory that `qnn-net-run`
wrote, it reads
each named output tensor (float32 `.raw`) from the device run and from the same
layout written
for the QuantSim run, and flags outputs below an SQNR floor. The full file adds:
- `write_results`, which writes QuantSim (or any) outputs in the qnn-net-run
layout;
- cosine similarity next to SQNR, and a returned list of results;
- a command-line interface;
- the worked input-preprocessing mismatch of Section 'Symptoms and Patterns'
(Table 25.4).

Runs anywhere with NumPy; the demo builds both directories in a temporary
folder.
"""

import argparse
import pathlib
import sys
import tempfile

import numpy as np


def sqnr_db(ref, test):
    err = ref - test
    return 10 * np.log10((ref**2).mean() / max((err**2).mean(), 1e-30))


def cosine(ref, test):
    a, b = ref.ravel().astype(np.float64), test.ravel().astype(np.float64)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def compare(sim_dir, dev_dir, shapes, floor_db=30.0):
    """Both dirs hold Result_<i>/<tensor>.raw float32 files."""
    results = []
    for run in sorted(pathlib.Path(dev_dir).glob("Result_*")):
        for name, shape in shapes.items():
            dev = np.fromfile(run / f"{name}.raw", np.float32).reshape(shape)
            sim = np.fromfile(
                pathlib.Path(sim_dir) / run.name / f"{name}.raw", np.float32
            ).reshape(shape)
            s = sqnr_db(sim, dev)
            flag = "" if s >= floor_db else "  <-- implementation gap"
            print(
                f"{run.name} {name}: SQNR {s:5.1f} dB, "
                f"cosine {cosine(sim, dev):.5f}{flag}"
            )
            results.append((run.name, name, s, s >= floor_db))
    return results


def write_results(out_dir, runs):
    """runs: list (one per inference) of {tensor name: array}. Writes
    Result_<i>/<name>.raw."""
    for i, outputs in enumerate(runs):
        d = pathlib.Path(out_dir) / f"Result_{i}"
        d.mkdir(parents=True, exist_ok=True)
        for name, arr in outputs.items():
            np.asarray(arr, np.float32).tofile(d / f"{name}.raw")


def input_mismatch_example():
    """ImageNet-normalized input encoding versus raw pixels fed through the
    float input."""
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    lo, hi = float(((0 - mean) / std).min()), float(((1 - mean) / std).max())
    scale = (round(hi, 3) - round(lo, 3)) / 255  # the chapter's 4.758 / 255
    zero_point = int(np.rint(-lo / scale))

    def code(pixel):
        return (
            int(np.rint(pixel / scale)) + zero_point
        )  # before the clamp to [0, 255]

    first_saturating = next(p for p in range(256) if code(p) > 255)
    return lo, hi, scale, zero_point, code(128), first_saturating


def self_test():
    lo, hi, scale, z, c128, first = input_mismatch_example()
    assert abs(lo + 2.118) < 5e-4 and abs(hi - 2.640) < 5e-4
    assert round(scale, 6) == 0.018659 and z == 114
    assert c128 == 6974 and first == 3
    print(
        f"input mismatch: range [{lo:.3f}, {hi:.3f}], S = {scale:.6f}, "
        f"offset = {-z}; pixel 128 -> code {c128} (clamps to 255); "
        f"every pixel >= {first} saturates"
    )

    rng = np.random.default_rng(0)
    shapes = {"logits": (1, 1000), "features": (1, 256)}
    sim_runs, dev_runs = [], []
    for _ in range(3):
        sim = {
            k: rng.standard_normal(v).astype(np.float32)
            for k, v in shapes.items()
        }
        dev = {
            "logits": sim["logits"]
            + 0.005 * rng.standard_normal(shapes["logits"]),
            # a branch whose encodings were not applied on device
            "features": sim["features"]
            + 0.4 * rng.standard_normal(shapes["features"]),
        }
        sim_runs.append(sim)
        dev_runs.append(dev)
    with tempfile.TemporaryDirectory() as tmp:
        write_results(f"{tmp}/sim", sim_runs)
        write_results(f"{tmp}/dev", dev_runs)
        results = compare(f"{tmp}/sim", f"{tmp}/dev", shapes)
    assert len(results) == 6
    assert all(ok for _, name, _, ok in results if name == "logits")
    assert not any(ok for _, name, _, ok in results if name == "features")


def parse_shape(text):
    name, dims = text.split("=")
    return name, tuple(int(d) for d in dims.split(","))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sim-dir")
    p.add_argument("--dev-dir")
    p.add_argument(
        "--shape",
        action="append",
        type=parse_shape,
        default=[],
        help="tensor=d0,d1,... (repeat per output)",
    )
    p.add_argument("--floor-db", type=float, default=30.0)
    args = p.parse_args(argv)
    if not (args.sim_dir and args.dev_dir):
        self_test()
        return 0
    results = compare(
        args.sim_dir, args.dev_dir, dict(args.shape), args.floor_db
    )
    return 0 if all(ok for *_, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
