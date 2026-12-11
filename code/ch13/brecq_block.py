"""Chapter 13, Listing 13.6: two-layer block reconstruction.

The demo jointly optimizes relaxed INT4 rounding for a Linear-ReLU-Linear
block and compares its output reconstruction error with round-to-nearest.

Run: python3 code/ch13/brecq_block.py
"""

import torch
import torch.nn.functional as F


def rectified_sigmoid(v):
    return torch.clamp(torch.sigmoid(v) * 1.2 - 0.1, 0.0, 1.0)


def initial_rounding(weight, scale):
    base = torch.floor(weight / scale)
    frac = (weight / scale - base).clamp(0.0, 1.0)
    p = ((frac + 0.1) / 1.2).clamp(1e-4, 1.0 - 1e-4)
    return torch.logit(p).detach().requires_grad_()


def soft_weight(weight, scale, v):
    base = torch.floor(weight / scale)
    return scale * (base + rectified_sigmoid(v)).clamp(-7, 7)


def rounding_regularizer(v, beta):
    h = rectified_sigmoid(v)
    return (1.0 - (2.0 * h - 1.0).abs().pow(beta)).sum()


def activation_qdq(x, scale, qmax):
    return torch.round(x / scale).clamp(0, qmax) * scale


def demo():
    torch.manual_seed(11)
    weight1 = torch.randn(6, 4) * 0.35
    weight2 = torch.randn(3, 6) * 0.30
    inputs = torch.randn(256, 4)
    hidden_float = F.linear(inputs, weight1)
    target = F.linear(F.relu(hidden_float), weight2)

    input_scale = inputs.abs().max() / 127
    hidden_scale = F.relu(hidden_float).max() / 255
    inputs_q = torch.round(inputs / input_scale).clamp(-127, 127) * input_scale
    scale1 = weight1.abs().amax(dim=1, keepdim=True) / 7
    scale2 = weight2.abs().amax(dim=1, keepdim=True) / 7
    rtn1 = torch.round(weight1 / scale1).clamp(-7, 7) * scale1
    rtn2 = torch.round(weight2 / scale2).clamp(-7, 7) * scale2
    hidden_rtn = activation_qdq(F.relu(F.linear(inputs_q, rtn1)),
                               hidden_scale, 255)
    rtn_mse = (target - F.linear(hidden_rtn, rtn2)).square().mean()

    v1 = initial_rounding(weight1, scale1)
    v2 = initial_rounding(weight2, scale2)
    optimizer = torch.optim.Adam([v1, v2], lr=0.02)
    warmup, steps = 200, 1000
    for step in range(steps):
        quantized1 = soft_weight(weight1, scale1, v1)
        quantized2 = soft_weight(weight2, scale2, v2)
        hidden = activation_qdq(
            F.relu(F.linear(inputs_q, quantized1)), hidden_scale, 255)
        output = F.linear(hidden, quantized2)
        loss = (target - output).square().mean()
        if step >= warmup:
            progress = (step - warmup) / (steps - warmup)
            beta = 20.0 - 18.0 * progress
            reg = sum(rounding_regularizer(v, beta) for v in (v1, v2))
            loss = loss + 1e-7 * reg
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    hard1 = (rectified_sigmoid(v1).detach() >= 0.5).to(weight1.dtype)
    hard2 = (rectified_sigmoid(v2).detach() >= 0.5).to(weight2.dtype)
    quantized1 = scale1 * (torch.floor(weight1 / scale1) + hard1).clamp(-7, 7)
    quantized2 = scale2 * (torch.floor(weight2 / scale2) + hard2).clamp(-7, 7)
    hidden = activation_qdq(
        F.relu(F.linear(inputs_q, quantized1)), hidden_scale, 255)
    block_mse = (target - F.linear(hidden, quantized2)).square().mean()
    print(f"RTN block MSE: {rtn_mse.item():.6f}")
    print(f"joint block MSE: {block_mse.item():.6f}")
    assert block_mse < rtn_mse


if __name__ == "__main__":
    demo()
