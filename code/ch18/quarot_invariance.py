"""Chapter 18, Listing 18.3: verify QuaRot's residual-basis invariance.

The demo folds RMSNorm gains into readers, rotates embedding and reader weights,
folds inverse rotations into writers, and checks that logits are unchanged.
It also measures the residual max/RMS ratio before and after the transform.
"""
import math

import torch
from scipy.linalg import hadamard


def random_hadamard(n, signs):
    matrix = torch.tensor(hadamard(n), dtype=signs.dtype) / math.sqrt(n)
    return matrix @ torch.diag(signs)


def rmsnorm_no_gain(x, eps=1e-12):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def fold_reader(weight, gamma, rotation):
    return (weight * gamma.unsqueeze(0)) @ rotation


def fold_writer(weight, rotation):
    return rotation.T @ weight


def forward_original(h, weights, gains):
    q = (rmsnorm_no_gain(h) * gains["attn"]) @ weights["q"].T
    k = (rmsnorm_no_gain(h) * gains["attn"]) @ weights["k"].T
    v = (rmsnorm_no_gain(h) * gains["attn"]) @ weights["v"].T
    scores = q @ k.T / math.sqrt(q.shape[-1])
    probabilities = torch.softmax(scores, dim=-1)
    attn = probabilities @ v
    h1 = h + attn @ weights["o"].T

    n2 = rmsnorm_no_gain(h1) * gains["mlp"]
    gate = torch.nn.functional.silu(n2 @ weights["gate"].T)
    up = n2 @ weights["up"].T
    h2 = h1 + (gate * up) @ weights["down"].T
    final = rmsnorm_no_gain(h2) * gains["final"]
    return final @ weights["head"].T


def forward_rotated(h, weights):
    q = rmsnorm_no_gain(h) @ weights["q"].T
    k = rmsnorm_no_gain(h) @ weights["k"].T
    v = rmsnorm_no_gain(h) @ weights["v"].T
    scores = q @ k.T / math.sqrt(q.shape[-1])
    probabilities = torch.softmax(scores, dim=-1)
    attn = probabilities @ v
    h1 = h + attn @ weights["o"].T

    gate = torch.nn.functional.silu(
        rmsnorm_no_gain(h1) @ weights["gate"].T
    )
    up = rmsnorm_no_gain(h1) @ weights["up"].T
    h2 = h1 + (gate * up) @ weights["down"].T
    return rmsnorm_no_gain(h2) @ weights["head"].T


def main():
    torch.manual_seed(0)
    dtype, d, width, vocab = torch.float64, 32, 64, 48
    weights = {
        "q": torch.randn(d, d, dtype=dtype) / math.sqrt(d),
        "k": torch.randn(d, d, dtype=dtype) / math.sqrt(d),
        "v": torch.randn(d, d, dtype=dtype) / math.sqrt(d),
        "o": torch.randn(d, d, dtype=dtype) / math.sqrt(d),
        "gate": torch.randn(width, d, dtype=dtype) / math.sqrt(d),
        "up": torch.randn(width, d, dtype=dtype) / math.sqrt(d),
        "down": torch.randn(d, width, dtype=dtype) / math.sqrt(width),
        "head": torch.randn(vocab, d, dtype=dtype) / math.sqrt(d),
    }
    gains = {
        "attn": torch.rand(d, dtype=dtype) + 0.5,
        "mlp": torch.rand(d, dtype=dtype) + 0.5,
        "final": torch.rand(d, dtype=dtype) + 0.5,
    }
    embedding = torch.randn(vocab, d, dtype=dtype) / math.sqrt(d)
    embedding[0, 7] += 24.0
    token_ids = torch.tensor([0, 3, 5, 0, 8, 2])
    h = embedding[token_ids]
    signs = torch.randint(0, 2, (d,)).to(dtype) * 2 - 1
    R = random_hadamard(d, signs)
    h_rot = (embedding @ R)[token_ids]

    rotated_weights = {
        "q": fold_reader(weights["q"], gains["attn"], R),
        "k": fold_reader(weights["k"], gains["attn"], R),
        "v": fold_reader(weights["v"], gains["attn"], R),
        "o": fold_writer(weights["o"], R),
        "gate": fold_reader(weights["gate"], gains["mlp"], R),
        "up": fold_reader(weights["up"], gains["mlp"], R),
        "down": fold_writer(weights["down"], R),
        "head": fold_reader(weights["head"], gains["final"], R),
    }
    logits = forward_original(h, weights, gains)
    logits_rot = forward_rotated(h_rot, rotated_weights)
    before = h.abs().amax(-1) / h.square().mean(-1).sqrt()
    after = h_rot.abs().amax(-1) / h_rot.square().mean(-1).sqrt()
    error = (logits_rot - logits).abs().max()
    print(f"max logit difference: {error:.3e}")
    print(f"mean residual max/RMS: {before.mean():.2f} -> {after.mean():.2f}")
    assert torch.allclose(logits_rot, logits, atol=1e-10, rtol=1e-10)
    assert after.mean() < before.mean()
    print("all checks passed")


if __name__ == "__main__":
    main()
