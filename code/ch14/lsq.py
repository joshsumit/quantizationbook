"""Chapter 14, Listing 14.2: LSQ (Learned Step Size Quantization).

`grad_scale` and `round_ste` are the two one-line gradient tricks; LSQQuantizer
learns its step size S with gradient scale g = 1/sqrt(N * Q_P) and the
data-driven initialisation S0 = 2 E|r| / sqrt(Q_P).

The demo checks the chapter's numbers with autograd:
- d r_hat / dS = round(r/S) - r/S = -0.4 for r = 0.34, S = 0.1 (in range);
- d r_hat / dS = Q_P = 7 for a clamped r = 2.0 at 4 bits (and -Q_N = -8 below);
- g = 9.2e-5 for a 4096 x 4096 tensor at 4 bits;
then fits S to a Gaussian tensor to show the step size training.

Run: python3 code/ch14/lsq.py
"""

import math

import torch


def grad_scale(x, g):          # forward: x;  backward: gradient times g
    return (x - x * g).detach() + x * g


def round_ste(x):              # forward: round(x);  backward: identity
    return (torch.round(x) - x).detach() + x


class LSQQuantizer(torch.nn.Module):
    def __init__(self, bits=4, signed=True):
        super().__init__()
        self.qn = 2 ** (bits - 1) if signed else 0
        self.qp = 2 ** (bits - 1) - 1 if signed else 2 ** bits - 1
        self.step = torch.nn.Parameter(torch.tensor(1.0))
        self.initialized = False

    def forward(self, r):
        if not self.initialized:  # S0 = 2 E|r| / sqrt(Qp)
            self.step.data = 2 * r.detach().abs().mean() / math.sqrt(self.qp)
            self.initialized = True
        s = grad_scale(self.step, 1.0 / math.sqrt(r.numel() * self.qp))
        return round_ste(torch.clamp(r / s, -self.qn, self.qp)) * s


def step_derivative(r_value, step=0.1, bits=4):
    """d r_hat / dS for one element, before LSQ gradient scaling."""
    quant = LSQQuantizer(bits).double()
    quant.step.data = torch.tensor(step, dtype=torch.float64)
    quant.initialized = True                 # keep the chosen step
    r = torch.tensor([r_value], dtype=torch.float64)
    quant(r).sum().backward()
    g = 1.0 / math.sqrt(r.numel() * quant.qp)
    return quant.step.grad.item() / g


def check_gradients():
    d_in = step_derivative(0.34)
    d_hi, d_lo = step_derivative(2.0), step_derivative(-2.0)
    print(
        f"dr_hat/dS: r = 0.34 -> {d_in:.4f}, "
        f"r = 2.0 -> {d_hi:.1f}, r = -2.0 -> {d_lo:.1f}"
    )
    assert abs(d_in + 0.4) < 1e-9
    assert abs(d_hi - 7) < 1e-9
    assert abs(d_lo + 8) < 1e-9

    # The gradient with respect to r itself is the clipped STE.
    quant = LSQQuantizer(4)
    quant.step.data, quant.initialized = torch.tensor(0.1), True
    r = torch.tensor([0.34, 2.0, -2.0], requires_grad=True)
    quant(r).sum().backward()
    assert r.grad.tolist() == [1.0, 0.0, 0.0]

    g = 1 / math.sqrt(4096 * 4096 * 7)
    print(f"gradient scale for 4096 x 4096 at 4 bits: g = {g:.2e}")
    assert abs(g - 9.2e-5) < 0.05e-5


def fit_step_to_gaussian():
    """Minimise the quantization MSE of a fixed tensor by training S alone."""
    torch.manual_seed(0)
    r = torch.randn(4096)
    quant = LSQQuantizer(bits=4)

    def mse():
        return (quant(r) - r).pow(2).mean()

    initial = mse()                                  # also initialises S
    s0 = quant.step.item()
    assert abs(s0 - 2 * r.abs().mean().item() / math.sqrt(7)) < 1e-6
    opt = torch.optim.Adam(quant.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = mse()
        loss.backward()
        opt.step()
    final = mse().item()
    print(f"4-bit LSQ on N(0, 1): S {s0:.4f} -> {quant.step.item():.4f}, "
          f"MSE {initial.item():.5f} -> {final:.5f}")
    assert final < initial.item()


if __name__ == "__main__":
    check_gradients()
    fit_step_to_gaussian()
    print("Chapter 14 LSQ checks passed.")
