"""Chapter 8, Listing 8.3 -- propagate (dtype, S, Z) through scale-preserving ops.

A minimal parameter-propagation pass: walk a topologically sorted graph, copy
quantization parameters through operators that only move, select or compare
codes, and report every Concat, Add, Max or Min whose inputs arrive in different
domains. The demo reproduces the chapter's example (the h_q / g_q concat
conflict), shows a conflict-free concat, and checks numerically that the
preserving operators really leave codes in the input domain.
"""
import numpy as np

PRESERVING = {"Reshape", "Transpose", "Flatten", "Squeeze", "Unsqueeze",
              "Slice", "Gather", "MaxPool", "Relu", "Pad"}
SAME_DOMAIN = {"Concat", "Add", "Max", "Min"}


def propagate_qparams(nodes, qp):
    """Propagate domains; report mismatches at Concat, Add, Max and Min."""
    conflicts = []
    for op, inputs, out in nodes:
        src = [qp.get(t) for t in inputs]
        if op in PRESERVING and src[0] is not None:
            qp.setdefault(out, src[0])          # same codes, same meaning
        elif op in SAME_DOMAIN and None not in src:
            if len(set(src)) == 1:
                qp.setdefault(out, src[0])
            else:                               # mismatched (dtype, S, Z)
                conflicts.append((out, src))
    return qp, conflicts


def chapter_example():
    nodes = [("Reshape", ["h_q"], "h_r"), ("MaxPool", ["h_r"], "h_p"),
             ("Concat", ["h_p", "g_q"], "cat")]
    qp = {"h_q": ("u8", 0.0891, 0), "g_q": ("u8", 0.0471, 0)}
    qp, conflicts = propagate_qparams(nodes, qp)
    print(qp, conflicts)
    assert qp["h_r"] == qp["h_p"] == ("u8", 0.0891, 0)
    assert "cat" not in qp                      # a conflicting concat gets no domain
    assert conflicts == [("cat", [("u8", 0.0891, 0), ("u8", 0.0471, 0)])]


def agreeing_concat():
    """A concat whose inputs share one domain is not a conflict."""
    nodes = [("Relu", ["a_q"], "a_r"), ("Transpose", ["b_q"], "b_t"),
             ("Concat", ["a_r", "b_t"], "cat"), ("Add", ["cat", "c_q"], "sum")]
    dom = ("i8", 0.05, -4)
    qp, conflicts = propagate_qparams(nodes, {"a_q": dom, "b_q": dom, "c_q": dom})
    assert qp["a_r"] == qp["b_t"] == dom and conflicts == []


def binary_max_requires_matching_domains():
    """Two-input Max preserves codes only when both inputs share a domain."""
    nodes = [("Max", ["left", "right"], "maximum")]
    left = ("u8", 0.0891, 0)
    right = ("u8", 0.0471, 0)
    qp, conflicts = propagate_qparams(
        nodes, {"left": left, "right": right})
    assert "maximum" not in qp
    assert conflicts == [("maximum", [left, right])]

    qp, conflicts = propagate_qparams(
        nodes, {"left": left, "right": left})
    assert qp["maximum"] == left and conflicts == []


def preserving_ops_are_exact():
    """Applying each preserving op to codes equals applying it to real values."""
    S, Z = 7.4 / 255, 79
    rng = np.random.default_rng(0)
    q = rng.integers(0, 256, size=(2, 4, 6)).astype(np.int32)
    deq = lambda c: S * (c - Z)
    ops = {
        "Reshape": lambda t: t.reshape(4, 12),
        "Transpose": lambda t: t.transpose(0, 2, 1),
        "Slice": lambda t: t[:, 1:3, ::2],
        "MaxPool": lambda t: t.reshape(2, 4, 3, 2).max(axis=-1),   # window 2
    }
    for name, f in ops.items():
        assert np.array_equal(deq(f(q)), f(deq(q))), name
    # ReLU is a clamp at the zero-point; Pad inserts the zero-point code.
    assert np.array_equal(deq(np.maximum(q, Z)), np.maximum(deq(q), 0.0))
    padded = np.pad(q, ((0, 0), (0, 0), (1, 1)), constant_values=Z)
    assert np.all(deq(padded[..., 0]) == 0.0)


def main():
    chapter_example()
    agreeing_concat()
    binary_max_requires_matching_domains()
    preserving_ops_are_exact()
    print("All checks passed.")


if __name__ == "__main__":
    main()
