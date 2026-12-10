"""Chapter 18, Listing 18.1: SmoothQuant factors and their folding into a Llama layer.

`smooth_qkv` computes s_j = max|X_j|^alpha / max|W_:,j|^(1-alpha) for the projections that
share one RMSNorm and folds 1/s into the norm gain and s into the weight columns (Listing 18.1,
also used for gate/up). The full file adds the two other folds of the chapter:
v_proj -> o_proj (one free factor per value channel under GQA) and up_proj -> down_proj, and a
per-layer alpha grid sweep that picks the alpha with the smallest W8A8 output error.

The demo reproduces the chapter's numbers: the two-class cost table, the single-channel example
(x = 50, w = 0.1, alpha = 0.7), the layer A / layer B sweep table, and it checks on a small
Llama-style layer that every fold leaves the layer output unchanged.
"""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def smooth_qkv(norm, linears, act_absmax, alpha=0.5, eps=1e-5):
    """norm.weight: gamma [in]; each linear.weight: [out, in];
    act_absmax: calibrated max |X[:, j]| of the norm output, shape [in]."""
    w_absmax = torch.stack(
        [l.weight.abs().amax(dim=0) for l in linears]).amax(dim=0)   # per column
    s = act_absmax.clamp(min=eps).pow(alpha) / w_absmax.clamp(min=eps).pow(1 - alpha)
    s = s.clamp(min=eps)
    norm.weight.div_(s)              # X~ = X diag(s)^-1, folded into gamma
    for l in linears:
        l.weight.mul_(s)             # W~ = W diag(s): column j scaled by s_j
    return s


@torch.no_grad()
def smooth_up_down(up, down, act_absmax, alpha=0.5, eps=1e-5):
    """down_proj reads silu(gate) * up, which is linear in up's output: divide row c of
    W_up by s_c and multiply column c of W_down by s_c. act_absmax: max |input of down|."""
    w_absmax = down.weight.abs().amax(dim=0)
    s = (act_absmax.clamp(min=eps).pow(alpha) / w_absmax.clamp(min=eps).pow(1 - alpha)).clamp(min=eps)
    up.weight.div_(s[:, None])
    down.weight.mul_(s)
    return s


@torch.no_grad()
def smooth_v_o(v_proj, o_proj, act_absmax, n_heads, n_kv, alpha=0.5, eps=1e-5):
    """o_proj reads P V per head. Dividing value channel (g, i) by s divides channel i of every
    query head in group g, so the factors are constrained to one per value channel: the
    statistics of the rep = n_heads / n_kv copies are pooled with a max."""
    rep, d_head = n_heads // n_kv, v_proj.weight.shape[0] // n_kv
    pool = lambda t: t.view(n_kv, rep, d_head).amax(dim=1).reshape(-1)   # [n_kv * d_head]
    x_max = pool(act_absmax)
    w_max = pool(o_proj.weight.abs().amax(dim=0))
    s = (x_max.clamp(min=eps).pow(alpha) / w_max.clamp(min=eps).pow(1 - alpha)).clamp(min=eps)
    v_proj.weight.div_(s[:, None])                                         # rows of W_v
    s_o = s.view(n_kv, 1, d_head).expand(n_kv, rep, d_head).reshape(-1)    # repeat per group
    o_proj.weight.mul_(s_o)                                                # columns of W_o
    return s


# ---------------------------------------------------------------------------
# Per-layer alpha sweep (Section "Tuning alpha per Layer"), NumPy for speed.
# ---------------------------------------------------------------------------
def quant_int8_rows(A):
    """Symmetric INT8 absmax per row: per token for X, per output channel for W."""
    S = np.abs(A).max(axis=1, keepdims=True) / 127
    S[S == 0] = 1
    return np.clip(np.round(A / S), -127, 127) * S


def w8a8_rel_error(X, W, s):
    """||Y^ - Y|| / ||Y|| for the smoothed layer with per-token X and per-row W scales."""
    Y = X @ W.T
    Yq = quant_int8_rows(X / s) @ quant_int8_rows(W * s).T
    return np.linalg.norm(Yq - Y) / np.linalg.norm(Y)


def sweep_alpha(X, W, alphas):
    """Return {alpha: error} (alpha None = no smoothing) and the alpha with the smallest error."""
    xs, ws = np.abs(X).max(axis=0), np.abs(W).max(axis=0)
    errs = {None: w8a8_rel_error(X, W, np.ones(X.shape[1]))}
    for a in alphas:
        errs[a] = w8a8_rel_error(X, W, xs ** a / ws ** (1 - a))
    best = min(alphas, key=errs.get)
    return errs, best


def demo_sweep():
    """Layers A and B of the chapter: d = 4096, 256 tokens, Gaussian weights, four outlier
    channels at about 30x (A) or 3x (B) the ordinary scale, varying by token."""
    rng = np.random.default_rng(1)
    d, T = 4096, 256
    W = rng.normal(0, 0.02, (d, d))
    idx = [11, 700, 2533, 3001]
    alphas = [0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
    book = {"A": [8.34, 3.45, 2.25, 2.09, 2.47, 4.00, 6.94],
            "B": [1.48, 1.30, 1.24, 1.23, 1.24, 1.29, 1.40]}
    for name, amp in (("A", 30.0), ("B", 3.0)):
        X = rng.normal(0, 0.6, (T, d))
        X[:, idx] *= amp * (0.5 + rng.random((T, 1)))      # token-varying outlier magnitude
        errs, best = sweep_alpha(X, W, alphas)
        got = [100 * errs[a] for a in [None] + alphas]
        print(f"layer {name}: " + "  ".join(f"{e:.2f}%" for e in got) + f"   best alpha {best}")
        assert np.allclose(np.round(got, 2), book[name], atol=0.006), name
        assert best == 0.5


# ---------------------------------------------------------------------------
# Analytic examples of the chapter.
# ---------------------------------------------------------------------------
def demo_cost_table():
    """Two channel classes: ordinary x = 2.0, w = 0.12; outlier x = 62, w = 0.30. A typical row
    holds 0.06 in the outlier column, the worst row holds 0.30."""
    xn, xo, wn, wo, w_typ_o = 2.0, 62.0, 0.12, 0.30, 0.06
    book = {None: (1, 1, 4.1, 127, 50.8), 0.25: (5.83, 6.92, 4.9, 127, 42.8),
            0.50: (4.08, 14.38, 14.4, 72.1, 14.4), 0.75: (2.86, 29.85, 42.8, 24.3, 4.9),
            1.00: (2.00, 62.0, 127, 8.2, 1.6)}
    for a, ref in book.items():
        sn, so = (1.0, 1.0) if a is None else (xn**a / wn**(1 - a), xo**a / wo**(1 - a))
        act_n, act_o = xn / sn, xo / so
        act_code = 127 * act_n / max(act_n, act_o)
        typ_code = 127 * wn * sn / max(wn * sn, w_typ_o * so)
        worst_code = 127 * wn * sn / max(wn * sn, wo * so)
        row = (sn, so, act_code, typ_code, worst_code)
        print(f"alpha {a}: s {sn:.2f}/{so:.2f}  act max {act_n:.2f}/{act_o:.2f}  codes "
              f"{act_code:.1f} {typ_code:.1f} {worst_code:.1f}")
        assert np.allclose(row, ref, atol=0.0051 + 0.051 * (np.array(ref) > 1)), a
    # Figure 18.1 (alpha = 0.5): ordinary 0.49, outlier 4.31 on both sides; code 14 of 127.
    s5n, s5o = np.sqrt(xn / wn), np.sqrt(xo / wo)
    assert round(xn / s5n, 2) == 0.49 and round(xo / s5o, 2) == 4.31
    assert round(wn * s5n, 2) == 0.49 and round(wo * s5o, 2) == 4.31

    # Single channel: x = 50, w = 0.1, alpha = 0.7.
    s = 50**0.7 / 0.1**0.3
    print(f"single channel: s = {s:.1f}, x/s = {50 / s:.2f}, w*s = {0.1 * s:.2f}")
    assert round(50**0.7, 2) == 15.46 and round(0.1**0.3, 3) == 0.501
    assert round(s, 1) == 30.9 and round(50 / s, 2) == 1.62 and round(0.1 * s, 2) == 3.09


# ---------------------------------------------------------------------------
# Fold check on a small Llama-style layer (RMSNorm, GQA attention, SwiGLU MLP).
# ---------------------------------------------------------------------------
class RMSNorm(torch.nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d, dtype=torch.float64))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class TinyLayer(torch.nn.Module):
    def __init__(self, d=64, n_heads=8, n_kv=2, d_mlp=224):
        super().__init__()
        self.h, self.kv, self.dh = n_heads, n_kv, d // n_heads
        lin = lambda i, o: torch.nn.Linear(i, o, bias=False, dtype=torch.float64)
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.q, self.k, self.v, self.o = lin(d, d), lin(d, n_kv * self.dh), lin(d, n_kv * self.dh), lin(d, d)
        self.gate, self.up, self.down = lin(d, d_mlp), lin(d, d_mlp), lin(d_mlp, d)
        self.taps = {}

    def forward(self, h):
        B, T, _ = h.shape
        x = self.norm1(h)
        self.taps["qkv"] = x
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        rep = self.h // self.kv
        k = self.k(x).view(B, T, self.kv, self.dh).transpose(1, 2).repeat_interleave(rep, 1)
        v = self.v(x).view(B, T, self.kv, self.dh).transpose(1, 2).repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1)
        self.taps["o"] = o
        h = h + self.o(o)
        x = self.norm2(h)
        self.taps["gate_up"] = x
        m = F.silu(self.gate(x)) * self.up(x)
        self.taps["down"] = m
        return h + self.down(m)


@torch.no_grad()
def demo_folds():
    torch.manual_seed(0)
    layer = TinyLayer()
    h = torch.randn(2, 16, 64, dtype=torch.float64)
    h[..., [5, 40]] *= 25.0                                 # outlier channels in the stream
    y_ref = layer(h)
    amax = {k: v.abs().flatten(0, -2).amax(0) for k, v in layer.taps.items()}
    absmax_before = amax["qkv"].max() / amax["qkv"].median()

    smooth_qkv(layer.norm1, [layer.q, layer.k, layer.v], amax["qkv"], alpha=0.5)
    smooth_v_o(layer.v, layer.o, amax["o"], layer.h, layer.kv, alpha=0.5)
    smooth_qkv(layer.norm2, [layer.gate, layer.up], amax["gate_up"], alpha=0.5)
    smooth_up_down(layer.up, layer.down, amax["down"], alpha=0.5)
    y_new = layer(h)
    x_s = layer.taps["qkv"].abs().flatten(0, -2).amax(0)
    print(f"fold check: max |y_smoothed - y| = {(y_new - y_ref).abs().max():.2e}; "
          f"q/k/v input channel ratio {absmax_before:.1f} -> {x_s.max() / x_s.median():.1f}")
    assert torch.allclose(y_new, y_ref, atol=1e-10)
    assert x_s.max() / x_s.median() < absmax_before / 3


if __name__ == "__main__":
    demo_cost_table()
    demo_folds()
    demo_sweep()
    print("all checks passed")
