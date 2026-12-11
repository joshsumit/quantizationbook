"""Chapter 14, Listing 14.1: fake quantization with a clipped straight-through
estimator (STE).

The demo reproduces the chapter's numbers: the fake-quantized weight 0.3021
(S = 0.00784 -> code 39 -> 0.30576), and the worked STE update of w = 0.34
(S = 0.1, x = 1.5, dL/dy = -0.5, learning rate 0.01), where the latent weight
accumulates two steps before its code changes from 3 to 4. It also checks the
clipped STE: values outside the grid receive no gradient.

Run: python3 code/ch14/fake_quant_ste.py
"""

import torch


class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, scale, zero_point, qmin, qmax):
        u = torch.round(r / scale) + zero_point       # round-half-to-even
        ctx.save_for_backward((u >= qmin) & (u <= qmax))
        q = torch.clamp(u, qmin, qmax)
        return (q - zero_point) * scale

    @staticmethod
    def backward(ctx, grad_out):
        (inside,) = ctx.saved_tensors
        # clipped STE: identity inside the grid, zero where the clamp was active
        return grad_out * inside, None, None, None, None


def fake_quant(r, scale, zero_point=0, qmin=-127, qmax=127):
    return FakeQuantSTE.apply(r, scale, zero_point, qmin, qmax)


def single_weight_example():
    r = torch.tensor(0.3021, dtype=torch.float64)
    r_hat = fake_quant(r, 0.00784).item()
    print(
        f"fake_quant(0.3021, S=0.00784) = {r_hat:.5f}, "
        f"error {r_hat - 0.3021:.5f}"
    )
    assert abs(r_hat - 0.30576) < 1e-9
    assert abs((r_hat - 0.3021) - 0.00366) < 1e-6


def ste_update_example():
    """Two SGD steps where the loss wants y to increase."""
    w = torch.tensor(0.34, dtype=torch.float64, requires_grad=True)
    x, dL_dy, lr, S = 1.5, -0.5, 0.01, 0.1
    history = []
    for _ in range(2):
        w_hat = fake_quant(w, S)
        y = w_hat * x
        loss = dL_dy * y                    # makes dL/dy = -0.5 exactly
        loss.backward()
        history.append((w.item(), w_hat.item(), w.grad.item()))
        with torch.no_grad():
            w -= lr * w.grad
        w.grad = None
    w_hat_final = fake_quant(w.detach(), S).item()
    for step, (w_val, wh, g) in enumerate(history):
        print(
            f"step {step}: w = {w_val:.4f}, "
            f"w_hat = {wh:.1f}, dL/dw = {g:.2f}"
        )
    print(f"after 2 steps: w = {w.item():.4f}, w_hat = {w_hat_final:.1f}")

    assert all(abs(g + 0.75) < 1e-12 for _, _, g in history)
    assert abs(history[1][0] - 0.3475) < 1e-12
    assert abs(history[1][1] - 0.3) < 1e-12
    assert abs(w.item() - 0.355) < 1e-12 and abs(w_hat_final - 0.4) < 1e-12
    assert torch.round(torch.tensor(3.5)).item() == 4.0          # half to even


def clipped_ste_example():
    r = torch.tensor([-2.0, -0.5, 0.0, 0.75, 2.0], requires_grad=True)
    fake_quant(r, 0.01).sum().backward()    # grid covers [-1.27, 1.27]
    print(f"clipped STE gradients for {r.detach().tolist()}: {r.grad.tolist()}")
    assert r.grad.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]


if __name__ == "__main__":
    single_weight_example()
    ste_update_example()
    clipped_ste_example()
    print("Chapter 14 fake-quant / STE checks passed.")
