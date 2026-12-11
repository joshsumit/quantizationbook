"""Chapter 13, Listing 13.3: cross-layer equalization (CLE) of one layer pair.

`equalize_pair` rescales Linear1 -> ReLU -> Linear2 with
s_i = sqrt(r1_i / r2_i), so row i of W1 and column i of W2 end with the
same range. The demo reproduces the chapter's two-channel example and checks
that the rewrite leaves the pair's function unchanged.

Run: python3 code/ch13/cross_layer_equalization.py
"""

import torch


@torch.no_grad()
def equalize_pair(lin1, lin2, eps=1e-8):
    """Cross-layer equalization for Linear1 -> ReLU -> Linear2, in place."""
    W1, b1, W2 = lin1.weight, lin1.bias, lin2.weight   # W: [out, in]
    r1 = W1.abs().amax(dim=1)                          # rows of W1
    r2 = W2.abs().amax(dim=0)                          # columns of W2
    s = torch.sqrt(r1 / (r2 + eps)).clamp(min=eps)
    W1.div_(s[:, None])
    b1.div_(s)
    W2.mul_(s[None, :])
    return s


def codes_per_side(ranges):
    """Codes each channel spans under one per-tensor symmetric INT8 scale."""
    S = ranges.max() / 127
    return ranges / S


@torch.no_grad()
def make_example_pair():
    """Two-channel pair with the ranges from the chapter example."""
    f64 = torch.float64                 # exact ranges, so 0.2 stays 0.2
    lin1 = torch.nn.Linear(3, 2, dtype=f64)
    lin2 = torch.nn.Linear(2, 2, dtype=f64)
    lin1.weight.copy_(torch.tensor([[8.0, -3.0, 1.0],
                                    [0.2, -0.5, 0.4]], dtype=f64))
    lin1.bias.copy_(torch.tensor([0.3, -0.1], dtype=f64))
    lin2.weight.copy_(torch.tensor([[0.2, -1.0],
                                    [-0.1, 0.6]], dtype=f64))
    lin2.bias.copy_(torch.tensor([0.05, 0.0], dtype=f64))
    return lin1, lin2


@torch.no_grad()
def main():
    lin1, lin2 = make_example_pair()
    pair = torch.nn.Sequential(lin1, torch.nn.ReLU(), lin2)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1000, 3, generator=gen, dtype=torch.float64)
    y_before = pair(x)

    r1, r2 = lin1.weight.abs().amax(1), lin2.weight.abs().amax(0)
    c1, c2 = codes_per_side(r1), codes_per_side(r2)
    print(f"before: r1 = {r1.tolist()}, r2 = {r2.tolist()}")
    print(
        f"  codes per side W1 = {c1.numpy().round(1)}, "
        f"W2 = {c2.numpy().round(1)}"
    )

    s = equalize_pair(lin1, lin2)
    r1n, r2n = lin1.weight.abs().amax(1), lin2.weight.abs().amax(0)
    c1n, c2n = codes_per_side(r1n), codes_per_side(r2n)
    print(f"s = {s.numpy().round(3)}")
    print(f"after:  r1 = {r1n.numpy().round(3)}, r2 = {r2n.numpy().round(3)}")
    print(
        f"  codes per side W1 = {c1n.numpy().round(1)}, "
        f"W2 = {c2n.numpy().round(1)}"
    )

    y_after = pair(x)
    max_diff = (y_after - y_before).abs().max().item()
    print(f"max |y_after - y_before| = {max_diff:.2e} (function preserved)")

    expected_s = torch.tensor([40 ** 0.5, 0.5 ** 0.5], dtype=s.dtype)
    expected_range = torch.tensor([1.265, 0.707], dtype=r1n.dtype)
    assert torch.allclose(s, expected_s, atol=1e-6)
    assert torch.allclose(r1n, expected_range, atol=1e-3)
    assert torch.allclose(r1n, r2n, atol=1e-6)
    assert abs(c1[1].item() - 7.9) < 0.05 and round(c2[0].item()) == 25
    assert round(c1n[1].item()) == 71 and round(c2n[1].item()) == 71
    gain = min(c1n.min(), c2n.min()) / min(c1.min(), c2.min())
    print(f"narrowest channel gains a factor of {gain:.2f} in resolution")
    assert abs(gain - 9) < 0.1
    assert max_diff < 1e-12
    print("Chapter 13 CLE checks passed.")


if __name__ == "__main__":
    main()
