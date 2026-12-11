"""Chapter 15, Listing 15.4: Hutchinson Hessian-trace estimate and HAWQ-V2
layer sensitivity.

`hessian_trace` estimates Tr(H) of the loss with respect to one layer's
parameters as the mean of v^T H v over Rademacher (+-1) vectors v, using
Hessian-vector products from double backpropagation. `hawq_v2_sensitivity`
multiplies the average trace Tr(H)/n by the quantization perturbation
||Q(W) - W||^2.

The demo trains a small classifier on synthetic data, checks the Hutchinson
estimate against the exact trace (sum of e_i^T H e_i over all unit vectors),
and ranks the layers by HAWQ-V2 sensitivity at per-tensor INT4.

Run: python3 code/ch15/hawq_trace.py
"""

import torch


def hessian_trace(model, loss_fn, batch, params, num_samples=32):
    """Hutchinson estimate of Tr(H) for the loss w.r.t. one layer's params."""
    x, target = batch
    loss = loss_fn(model(x), target)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    total = 0.0
    for _ in range(num_samples):
        vs = [
            torch.randint_like(p, 2) * 2.0 - 1.0 for p in params
        ]  # Rademacher
        hvs = torch.autograd.grad(
            grads, params, grad_outputs=vs, retain_graph=True
        )
        total += sum((hv * v).sum() for hv, v in zip(hvs, vs)).item()
    return total / num_samples


def hawq_v2_sensitivity(trace, w, w_quant):
    return trace / w.numel() * (w_quant - w).pow(2).sum().item()


# --- Helpers for the demo ----------------------------------------------------

def exact_trace(model, loss_fn, batch, param):
    """Compute Tr(H) from Hessian-vector products for small layers."""
    x, target = batch
    (grad,) = torch.autograd.grad(
        loss_fn(model(x), target), [param], create_graph=True
    )
    flat = grad.reshape(-1)
    total = 0.0
    for i in range(flat.numel()):
        (row,) = torch.autograd.grad(flat[i], [param], retain_graph=True)
        total += row.reshape(-1)[i].item()             # H_ii
    return total


def quantize_int4_per_tensor(w):
    S = w.abs().max() / 7
    return torch.clamp(torch.round(w / S), -8, 7) * S


def make_trained_model():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 16), torch.nn.Tanh(),
        torch.nn.Linear(16, 4),
    ).double()
    x = torch.randn(512, 16, dtype=torch.float64)
    teacher = torch.randn(16, 4, dtype=torch.float64)
    target = (x @ teacher).argmax(dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(300):
        loss = torch.nn.functional.cross_entropy(model(x), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, (x, target)


if __name__ == "__main__":
    model, batch = make_trained_model()
    loss_fn = torch.nn.functional.cross_entropy
    layers = {name: m for name, m in model.named_children()
              if isinstance(m, torch.nn.Linear)}

    torch.manual_seed(1)                                 # Rademacher draws
    print(f"{'layer':>5s} {'n':>5s} {'Tr(H) exact':>12s} {'Hutchinson':>11s} "
          f"{'HAWQ-V2 (INT4)':>15s}")
    scores = {}
    for name, layer in layers.items():
        w = layer.weight
        est = hessian_trace(model, loss_fn, batch, [w], num_samples=256)
        ref = exact_trace(model, loss_fn, batch, w)
        w_quant = quantize_int4_per_tensor(w.detach())
        scores[name] = hawq_v2_sensitivity(est, w.detach(), w_quant)
        print(
            f"{name:>5s} {w.numel():5d} {ref:12.5f} "
            f"{est:11.5f} {scores[name]:15.3e}"
        )
        assert ref > 0 and abs(est - ref) / ref < 0.15, (name, est, ref)

    ranking = sorted(scores, key=scores.get, reverse=True)
    print(f"HAWQ-V2 ranking (most sensitive first): {ranking}")
    assert all(s > 0 for s in scores.values())
    print("Chapter 15 Hessian-trace checks passed.")
