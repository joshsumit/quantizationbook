"""Chapter 18, Listing 18.2: randomized Hadamard rotation, offline for weights, online for activations.

`fwht` is the normalized fast Walsh-Hadamard transform over the last dimension (n a power of
two, n log2 n additions). With R = diag(signs) H, `rotate_input_offline` replaces W by W R and
`rotate_activation_online` computes X R, so (X R)(W R)^T = X W^T.

The demo checks fwht against the dense Sylvester Hadamard matrix, checks the invariance on an
nn.Linear, and reproduces the chapter's numbers: the 8-channel token with an outlier of 12.0,
and the 4096-channel batch with four outlier channels at about 30x, where the rotation lowers
the mean max/RMS ratio per token from 30.6 to 3.6, per-token INT8 error from 7.9% to 0.8% and
per-token INT4 error from 67% to 14%.
"""
import math, torch
import numpy as np
from scipy.linalg import hadamard

def fwht(x):
    """Normalized fast Walsh-Hadamard transform over the last dim
    (power of 2)."""
    n, h, y = x.shape[-1], 1, x.clone()
    while h < n:
        y = y.view(*x.shape[:-1], n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return y.reshape(x.shape) / math.sqrt(n)

@torch.no_grad()
def rotate_input_offline(linear, signs):
    """R = diag(signs) H. Offline: W <- W R, so (X R)(W R)^T = X W^T."""
    W = linear.weight.float()                         # [out, in]
    linear.weight.copy_(fwht(W * signs).to(linear.weight.dtype))

def rotate_activation_online(x, signs):
    return fwht(x * signs)                            # X R, inside the kernel


def quant_rel_error(X, bits):
    """Per-token symmetric absmax quantization error, ||X^ - X|| / ||X||."""
    qmax = 2 ** (bits - 1) - 1
    S = X.abs().amax(-1, keepdim=True) / qmax
    Xq = torch.clamp(torch.round(X / S), -qmax, qmax) * S
    return ((Xq - X).norm() / X.norm()).item()


def max_over_rms(X):
    """Mean over tokens of max |x| / RMS(x)."""
    return (X.abs().amax(-1) / X.pow(2).mean(-1).sqrt()).mean().item()


def demo_small_token():
    x = torch.tensor([0.5, -0.3, 0.8, -0.6, 0.2, 0.4, -0.7, 12.0], dtype=torch.float64)
    y = fwht(x)
    print("H8 x =", [round(v, 2) for v in y.tolist()])
    assert torch.allclose(y, torch.tensor([4.35, -3.78, -3.78, 4.21, -4.07, 5.34, 3.78, -4.63],
                                          dtype=torch.float64), atol=0.005)
    assert round(x.norm().item(), 2) == round(y.norm().item(), 2) == 12.08
    assert round(y.abs().max().item(), 2) == 5.34
    step_before, step_after = 12.0 / 127, y.abs().max().item() / 127
    print(f"INT8 absmax step {step_before:.3f} -> {step_after:.3f}")
    assert round(step_before, 3) == 0.094 and round(step_after, 3) == 0.042


def demo_invariance():
    torch.manual_seed(0)
    n = 64
    H = torch.tensor(hadamard(n), dtype=torch.float64) / math.sqrt(n)
    x = torch.randn(3, n, dtype=torch.float64)
    assert torch.allclose(fwht(x), x @ H.T)                       # fwht == dense Hadamard
    assert torch.allclose(fwht(fwht(x)), x)                       # H is symmetric orthogonal

    lin = torch.nn.Linear(n, 16, bias=False)
    X = torch.randn(5, n)
    X[:, 7] *= 40.0                                               # an outlier channel
    Y = lin(X)
    signs = torch.randint(0, 2, (n,)).float() * 2 - 1
    rotate_input_offline(lin, signs)
    Y_rot = lin(rotate_activation_online(X, signs))
    print(f"invariance: max |(XR)(WR)^T - XW^T| = {(Y_rot - Y).abs().max():.1e}")
    assert torch.allclose(Y_rot, Y, atol=1e-4)


def demo_running_width():
    """Illustrative batch of 64 tokens x 4096 channels, four outlier channels at about 30x."""
    rng = np.random.default_rng(0)
    d = 4096
    X = rng.normal(0, 0.6, (64, d))
    X[:, [11, 700, 2533, 3001]] *= 30 * (0.5 + rng.random((64, 1)))
    signs = torch.tensor(rng.choice([-1.0, 1.0], d))
    X = torch.tensor(X)
    XR = rotate_activation_online(X, signs)
    r0, r1 = max_over_rms(X), max_over_rms(XR)
    e8 = quant_rel_error(X, 8), quant_rel_error(XR, 8)
    e4 = quant_rel_error(X, 4), quant_rel_error(XR, 4)
    print(f"max/RMS per token {r0:.1f} -> {r1:.1f}; INT8 error {100*e8[0]:.1f}% -> {100*e8[1]:.1f}%; "
          f"INT4 error {100*e4[0]:.0f}% -> {100*e4[1]:.0f}%")
    assert round(r0, 1) == 30.6 and round(r1, 1) == 3.6
    assert round(100 * e8[0], 1) == 7.9 and round(100 * e8[1], 1) == 0.8
    assert round(100 * e4[0]) == 67 and round(100 * e4[1]) == 14


if __name__ == "__main__":
    demo_small_token()
    demo_invariance()
    demo_running_width()
    print("all checks passed")
