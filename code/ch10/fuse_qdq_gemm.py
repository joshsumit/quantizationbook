"""Chapter 10, Listing 10.3: a QDQ fusion pass.

`fuse_qdq_gemm` finds DQ(x), DQ(w), DQ(b) -> Gemm -> [Relu] -> Q and rewrites each match into
one integer operator whose epilogue does the requantization (Listing 10.2). `QLinearGemm` is an
illustrative operator name. Nodes are plain dicts, so the pass runs without onnx installed.
The demo applies it to the QDQ graph of Figure 8.1 (Listing 8.2) and to variants that must
stay unfused because a side condition fails.
"""


def fuse_qdq_gemm(nodes):
    """Rewrite DQ(x), DQ(w), DQ(b) -> Gemm -> [Relu] -> Q into one QLinearGemm node.
    nodes: topologically ordered dicts {op, inputs, outputs, attrs}."""
    prod = {o: n for n in nodes for o in n["outputs"]}
    users = {}
    for n in nodes:
        for t in n["inputs"]:
            users.setdefault(t, []).append(n)
    sole_user = lambda t: users[t][0] if len(users.get(t, [])) == 1 else None
    dead, replace = set(), {}
    for g in (n for n in nodes if n["op"] == "Gemm"):
        dqs = [prod.get(t) for t in g["inputs"]]
        if any(d is None or d["op"] != "DequantizeLinear" for d in dqs):
            continue
        relu = sole_user(g["outputs"][0])
        relu = relu if relu and relu["op"] == "Relu" else None
        q = sole_user((relu or g)["outputs"][0])
        if q is None or q["op"] != "QuantizeLinear":
            continue                                   # no Q consumer: stays float
        replace[id(q)] = {"op": "QLinearGemm", "outputs": q["outputs"],
                          "inputs": [t for d in dqs for t in d["inputs"]] + q["inputs"][1:],
                          "attrs": {"activation": "Relu" if relu else None}}
        dead |= {id(g)} | ({id(relu)} if relu else set())
        dead |= {id(d) for d in dqs if sole_user(d["outputs"][0]) is g}
    return [replace.get(id(n), n) for n in nodes if id(n) not in dead]


def node(op, inputs, outputs, **attrs):
    return {"op": op, "inputs": inputs, "outputs": outputs, "attrs": attrs}


def figure_8_1(with_relu=True):
    """Linear1 -> ReLU of the running block in QDQ form, as built by Listing 8.2."""
    gemm_out = "y" if with_relu else "h"
    nodes = [
        node("DequantizeLinear", ["x_q", "x_scale", "x_zp"], ["x_dq"]),
        node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_dq"], axis=0),
        node("DequantizeLinear", ["b_q", "b_scale"], ["b_dq"], axis=0),
        node("Gemm", ["x_dq", "w_dq", "b_dq"], [gemm_out], transB=1),
    ]
    if with_relu:
        nodes.append(node("Relu", ["y"], ["h"]))
    nodes.append(node("QuantizeLinear", ["h", "h_scale", "h_zp"], ["h_q"]))
    return nodes


def ops(nodes):
    return [n["op"] for n in nodes]


if __name__ == "__main__":
    # Figure 8.1: six nodes become one QLinearGemm with a fused ReLU.
    fused = fuse_qdq_gemm(figure_8_1())
    print(ops(fused), fused[0]["attrs"])
    print("inputs:", fused[0]["inputs"])
    assert ops(fused) == ["QLinearGemm"]
    assert fused[0]["attrs"]["activation"] == "Relu"
    assert fused[0]["inputs"] == ["x_q", "x_scale", "x_zp", "w_q", "w_scale", "w_zp",
                                  "b_q", "b_scale", "h_scale", "h_zp"]
    assert fused[0]["outputs"] == ["h_q"]

    # Without the ReLU the pattern still matches, with no activation in the epilogue.
    fused = fuse_qdq_gemm(figure_8_1(with_relu=False))
    assert ops(fused) == ["QLinearGemm"] and fused[0]["attrs"]["activation"] is None

    # Side condition: the pre-ReLU tensor has a second consumer, so it must stay materialised.
    graph = figure_8_1() + [node("Identity", ["y"], ["y_copy"])]
    assert ops(fuse_qdq_gemm(graph)) == ops(graph)

    # No QuantizeLinear consumer: the Gemm output stays float and nothing is rewritten.
    graph = figure_8_1()[:-1]
    assert ops(fuse_qdq_gemm(graph)) == ops(graph)

    # A float (non-DQ) weight input: not a quantized GEMM, so nothing is rewritten.
    graph = figure_8_1()
    graph[3] = node("Gemm", ["x_dq", "w_float", "b_dq"], ["y"], transB=1)
    assert ops(fuse_qdq_gemm(graph)) == ops(graph)
    print("side-condition cases left unfused: ok")
    print("all checks passed")
