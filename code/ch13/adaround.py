"""Chapter 13, Listing 13.5: AdaRound and the two-weight example.

The demo exhaustively solves the two-weight binary example and optimizes
stretched-sigmoid rounding variables on a seeded INT4 linear layer.

Run: python3 code/ch13/adaround.py
"""

import torch


def rectified_sigmoid(v):
    return torch.clamp(torch.sigmoid(v) * 1.2 - 0.1, 0.0, 1.0)


def adaround(weight, inputs, scale, qmin=-7, qmax=7, steps=10000):
    scale = torch.as_tensor(scale, dtype=weight.dtype)[:, None]
    base = torch.floor(weight / scale)
    frac = (weight / scale - base).clamp(0.0, 1.0)
    p = ((frac + 0.1) / 1.2).clamp(1e-4, 1.0 - 1e-4)
    v = torch.logit(p).detach().requires_grad_()
    optimizer = torch.optim.Adam([v], lr=0.01)
    warmup = steps // 5

    for step in range(steps):
        h = rectified_sigmoid(v)
        quantized = scale * (base + h).clamp(qmin, qmax)
        error = inputs @ (weight - quantized).T
        loss = error.square().mean()
        if step >= warmup:
            progress = (step - warmup) / max(1, steps - warmup)
            beta = 20.0 - 18.0 * progress
            loss += 1e-7 * (1.0 - (2.0 * h - 1.0).abs().pow(beta)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    hard_h = (rectified_sigmoid(v).detach() >= 0.5).to(weight.dtype)
    result = scale * (base + hard_h).clamp(qmin, qmax)
    return result


def demo_two_weight():
    weights = torch.tensor([0.26, 0.33])
    inputs = torch.tensor([
        [1.0, 0.9],
        [0.5, 0.45],
        [0.8, 0.75],
        [1.2, 1.0],
    ])
    scale = 0.1
    target = inputs @ weights
    candidates = []
    for q1 in (2, 3):
        for q2 in (3, 4):
            codes = torch.tensor([q1, q2], dtype=weights.dtype)
            error = target - inputs @ (codes * scale)
            candidates.append((error.square().mean().item(), codes))
    best_mse, best_codes = min(candidates, key=lambda row: row[0])
    rtn_codes = torch.round(weights / scale)
    rtn_error = target - inputs @ (rtn_codes * scale)
    rtn_mse = rtn_error.square().mean().item()
    print(f"two-weight AdaRound codes: {best_codes.to(torch.int64).tolist()}")
    print(f"RTN MSE: {rtn_mse:.8f}")
    print(f"best binary MSE: {best_mse:.8f}")
    assert best_codes.to(torch.int64).tolist() == [2, 4]
    assert abs(best_mse - 8.875e-6) < 1e-7
    assert best_mse < rtn_mse / 10


def demo_int4_layer():
    torch.manual_seed(7)
    layer = torch.nn.Linear(8, 4, bias=False)
    latent = torch.randn(
        256, 1, generator=torch.Generator().manual_seed(8))
    noise = torch.randn(
        256, 8, generator=torch.Generator().manual_seed(9))
    pattern = torch.tensor([[1.0, 0.9, 0.8, 0.7,
                             -1.0, -0.9, -0.8, -0.7]])
    inputs = latent @ pattern + 0.01 * noise
    weights = layer.weight.detach()
    scales = weights.abs().amax(dim=1) / 7
    rtn = (torch.round(weights / scales[:, None])
           .clamp(-7, 7) * scales[:, None])
    rounded = adaround(weights, inputs, scales, steps=10000)
    target = inputs @ weights.T
    rtn_mse = (target - inputs @ rtn.T).square().mean()
    ada_mse = (target - inputs @ rounded.T).square().mean()
    codes = torch.round(rounded / scales[:, None])
    print(f"INT4 linear MSE: RTN {rtn_mse.item():.6f}, "
          f"AdaRound {ada_mse.item():.6f}")
    assert torch.all(codes.abs() <= 7)
    assert ada_mse < rtn_mse / 10


if __name__ == "__main__":
    demo_two_weight()
    demo_int4_layer()
    print("Chapter 13 AdaRound checks passed.")
