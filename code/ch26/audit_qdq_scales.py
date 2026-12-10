"""Chapter 26, Listing 26.7: audit the scales of a Q/DQ ONNX graph before
building an engine.

`audit_qdq_scales` follows the listing: it collects the scale of every
QuantizeLinear node and
reports scales that are non-finite (overflow in calibration), zero (the
calibrator saw no
data), tiny (near-constant tensor), far above the median (outlier range, the
precondition for
Resolution Collapse) or all identical (the calibration loop did not run on
varied inputs).
The full file differs from the listing in three places, each recorded in
code/NOTES_e.md:
- the median and the identical-scales test use activation scales only (Q nodes
whose input
  is not a constant). Per-channel weight scales outnumber activation scales by
  hundreds to
  one and are typically 10-100x smaller, so a median over all scales flags
  healthy
  activations, and weight scales differ even when calibration never ran;
- scales stored as Constant nodes (as the TorchScript exporter writes them) are
read too, so
  a graph without scale initializers no longer ends in an empty np.concatenate;
- the identical-scales test needs at least two activation scales.
It also adds per-channel weight-scale statistics and a JSON report (`--json`).

Needs the `onnx` package; the demo builds small graphs in memory.
"""

import argparse
import json
import sys

import numpy as np


def collect_scales(graph):
    """{node name: (scale array, is_activation)} for every QuantizeLinear
    with a constant scale."""
    from onnx import numpy_helper

    const = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for n in graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    const[n.output[0]] = numpy_helper.to_array(a.t)
    scales = {}
    for n in graph.node:
        if n.op_type == "QuantizeLinear" and n.input[1] in const:
            key = n.name or n.output[0]
            scales[key] = (
                const[n.input[1]].astype(np.float64).ravel(),
                n.input[0] not in const,
            )
    return scales


def audit_qdq_scales(model, tiny=1e-8, ratio=100.0):
    """Report Q/DQ scales that are zero, non-finite, tiny, or far above the
    activation median.
    `model` is a path or an onnx.ModelProto. Returns (findings, weight
    statistics).
    """
    import onnx

    graph = (onnx.load(model) if isinstance(model, str) else model).graph
    scales = collect_scales(graph)
    findings = []
    if not scales:
        findings.append(
            ("<graph>", "no QuantizeLinear scales found: not a Q/DQ graph?")
        )
        return findings, {}
    acts = [
        s[0]
        for s, is_act in scales.values()
        if is_act and s.size == 1 and np.isfinite(s[0])
    ]
    med = np.median(acts) if acts else None
    for name, (s, is_act) in scales.items():
        if not np.all(np.isfinite(s)):
            findings.append(
                (name, "non-finite scale (overflow in calibration)")
            )
        elif np.any(s == 0):
            findings.append((name, "zero scale (calibrator saw no data)"))
        elif s.max() < tiny:
            findings.append(
                (name, f"tiny scale {s.max():.2e} (near-constant tensor)")
            )
        elif is_act and med and s.size == 1 and s[0] > ratio * med:
            findings.append(
                (
                    name,
                    f"scale {s[0]:.3g} is {s[0] / med:.0f}x "
                    "the activation median "
                    "(outlier range)",
                )
            )
    if len(acts) > 1 and len(set(acts)) == 1:
        findings.append(
            (
                "<graph>",
                "all activation scales identical: calibration loop did not "
                "run on varied inputs",
            )
        )
    weights = {
        name: {
            "channels": int(s.size),
            "min": float(s.min()),
            "median": float(np.median(s)),
            "max": float(s.max()),
            "max_over_median": float(s.max() / np.median(s)),
        }
        for name, (s, is_act) in scales.items()
        if not is_act
        and s.size > 1
        and np.all(np.isfinite(s))
        and np.median(s) > 0
    }
    return findings, weights


# ---------------------------------------------------------------- demo graphs


def build_graph(act_scales, n_weights=3, channels=64, const_act=None, seed=0):
    """A chain of `len(act_scales)` activation Q/DQ pairs and `n_weights`
    per-channel weight
    Q/DQ pairs (scales ~0.001-0.004), optionally one activation scale stored as
    a Constant.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    nodes, inits = [], []
    x = "input"
    for i, s in enumerate(act_scales):
        inits.append(
            numpy_helper.from_array(np.array(s, np.float32), f"a{i}_scale")
        )
        inits.append(numpy_helper.from_array(np.array(0, np.int8), f"a{i}_zp"))
        nodes.append(
            helper.make_node(
                "QuantizeLinear",
                [x, f"a{i}_scale", f"a{i}_zp"],
                [f"a{i}_q"],
                name=f"act{i}/Q",
            )
        )
        nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [f"a{i}_q", f"a{i}_scale", f"a{i}_zp"],
                [f"a{i}_dq"],
            )
        )
        x = f"a{i}_dq"
    for j in range(n_weights):
        w = rng.standard_normal((channels, channels)).astype(np.float32) * 0.1
        ws = rng.uniform(0.001, 0.004, channels).astype(np.float32)
        inits += [
            numpy_helper.from_array(w, f"w{j}"),
            numpy_helper.from_array(ws, f"w{j}_scale"),
            numpy_helper.from_array(np.zeros(channels, np.int8), f"w{j}_zp"),
        ]
        nodes.append(
            helper.make_node(
                "QuantizeLinear",
                [f"w{j}", f"w{j}_scale", f"w{j}_zp"],
                [f"w{j}_q"],
                name=f"fc{j}/weight/Q",
                axis=0,
            )
        )
    if const_act is not None:  # TorchScript-style: scale in a Constant node
        nodes.append(
            helper.make_node(
                "Constant",
                [],
                ["c_scale"],
                value=numpy_helper.from_array(np.array(const_act, np.float32)),
            )
        )
        nodes.append(
            helper.make_node(
                "QuantizeLinear", [x, "c_scale"], ["c_q"], name="const_act/Q"
            )
        )
        x = "c_q"
    graph = helper.make_graph(
        nodes,
        "audit_demo",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 64])],
        [helper.make_tensor_value_info(x, TensorProto.FLOAT, ["N", 64])],
        inits,
    )
    return helper.make_model(graph)


def demo():
    # Healthy transformer-like block: activation scales 0.05-0.4, one stored as
    # a Constant.
    healthy = build_graph([0.05, 0.12, 0.4, 0.08, 0.3, 0.06], const_act=0.1)
    findings, weights = audit_qdq_scales(healthy)
    assert findings == [], findings
    assert len(weights) == 3 and all(
        w["channels"] == 64 for w in weights.values()
    )
    print(
        f"healthy graph: no findings; {len(weights)} per-channel weights, e.g. "
        f"{next(iter(weights))}: "
        f"{next(iter(weights.values()))['max_over_median']:.1f}x max/median"
    )

    broken = build_graph([0.05, 12.0, 0.0, float("nan"), 0.07, 0.06])
    findings, _ = audit_qdq_scales(broken)
    kinds = {name: msg.split(" ")[0] for name, msg in findings}
    assert kinds == {
        "act1/Q": "scale",
        "act2/Q": "zero",
        "act3/Q": "non-finite",
    }, findings
    uncalibrated = build_graph([1.0, 1.0, 1.0])
    findings_u, _ = audit_qdq_scales(uncalibrated)
    assert [n for n, _ in findings_u] == ["<graph>"]
    single, _ = audit_qdq_scales(build_graph([0.05]))
    empty, _ = audit_qdq_scales(build_graph([], n_weights=0))
    assert single == [] and empty[0][0] == "<graph>"
    for name, msg in findings + findings_u:
        print(f"  {name}: {msg}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("onnx_path", nargs="?")
    p.add_argument("--ratio", type=float, default=100.0)
    p.add_argument(
        "--json", help="write findings and weight statistics to this file"
    )
    args = p.parse_args(argv)
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("skipped: onnx not installed (needs `pip install onnx`)")
        return 0
    if not args.onnx_path:
        demo()
        return 0
    findings, weights = audit_qdq_scales(args.onnx_path, ratio=args.ratio)
    for name, msg in findings:
        print(f"{name}: {msg}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"findings": findings, "weights": weights}, f, indent=1)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
