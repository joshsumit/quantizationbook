"""Chapter 13, Listing 13.4: empirical bias correction, b' = b - dW E[x].

The demo reproduces the chapter's one-channel example (weights
(0.42, -0.17, 0.88, 0.06), step S = 0.1, input means (1.2, 0.8, 0.5, 2.0),
mean output shift 0.042), then shows the effect on a wider layer fed with
post-ReLU (non-negative mean) inputs.

Run: python3 code/ch13/bias_correction.py
"""

import torch


@torch.no_grad()
def empirical_bias_correction(lin, w_quant, calib_inputs):
    """Shift lin.bias so the quantized layer's mean output matches float."""
    x = torch.cat([t.reshape(-1, t.shape[-1]) for t in calib_inputs])
    x_mean = x.mean(dim=0)                 # E[x], one value per input channel
    delta_w = w_quant - lin.weight         # [out, in]
    lin.bias -= delta_w @ x_mean           # b' = b - dW E[x]


def rtn(w, S):
    """Round-to-nearest (half to even) onto a grid with step S."""
    return torch.round(w / S) * S


def mean_output_error(lin, w_quant, inputs):
    """Mean quantized-output error per channel, before correction."""
    x = torch.cat(inputs)
    return (x @ (w_quant - lin.weight).T).mean(dim=0)


@torch.no_grad()
def book_example():
    f64 = torch.float64
    lin = torch.nn.Linear(4, 1, dtype=f64)
    lin.weight.copy_(torch.tensor([[0.42, -0.17, 0.88, 0.06]], dtype=f64))
    lin.bias.fill_(0.5)
    w_q = rtn(lin.weight, 0.1)
    delta_w = w_q - lin.weight
    print(
        f"w_q = {w_q.flatten().tolist()}, "
        f"dw = {delta_w.flatten().numpy().round(2)}"
    )

    # Calibration batches whose mean is exactly (1.2, 0.8, 0.5, 2.0):
    # symmetric noise (+n and -n) around the mean.
    mean = torch.tensor([1.2, 0.8, 0.5, 2.0], dtype=f64)
    gen = torch.Generator().manual_seed(0)
    noise = torch.randn(64, 4, generator=gen, dtype=f64)
    calib = [mean + noise, mean - noise]

    shift = mean_output_error(lin, w_q, calib).item()
    b_before = lin.bias.item()
    empirical_bias_correction(lin, w_q, calib)
    print(f"E[dy] = {shift:.4f}; bias {b_before:.4f} -> {lin.bias.item():.4f}")
    assert abs(shift - 0.042) < 1e-12
    assert abs((b_before - lin.bias.item()) - 0.042) < 1e-12


@torch.no_grad()
def wider_layer():
    """64 -> 32 layer with coarse steps and nonnegative inputs."""
    gen = torch.Generator().manual_seed(1)
    lin = torch.nn.Linear(64, 32)
    lin.weight.copy_(torch.randn(32, 64, generator=gen) * 0.1)
    S = lin.weight.abs().amax(dim=1, keepdim=True) / 7  # per-channel INT4
    w_q = rtn(lin.weight, S)
    calib = [
        torch.relu(torch.randn(128, 64, generator=gen) + 0.5)
        for _ in range(4)
    ]
    test = torch.relu(torch.randn(4096, 64, generator=gen) + 0.5)

    y_float = lin(test)
    quantized = torch.nn.Linear(64, 32)
    quantized.weight.copy_(w_q)
    quantized.bias.copy_(lin.bias)
    err_before = (quantized(test) - y_float).mean(dim=0).abs().mean().item()

    empirical_bias_correction(lin, w_q, calib)  # corrects lin.bias in place
    quantized.bias.copy_(lin.bias)
    err_after = (quantized(test) - y_float).mean(dim=0).abs().mean().item()
    print(f"wider layer, held-out data: mean |E[dy]| per channel "
          f"{err_before:.4f} -> {err_after:.4f}")
    assert err_after < 0.2 * err_before


if __name__ == "__main__":
    book_example()
    wider_layer()
    print("Chapter 13 bias-correction checks passed.")
