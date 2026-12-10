"""Chapter 17, Listing 17.1: per-channel and per-token absmax probe for the inputs of all linear layers.

`probe_linear_inputs` hooks every `nn.Linear`, records the per-input-channel absmax over all
calibration tokens and the per-token absmax, and derives the channel outlier ratio
(max / median channel absmax, key `ch_ratio`) and the top-8 outlier channel ids of each layer.

The demo builds one Llama-style decoder layer at a scaled-down width (d = 256, 8 query heads
and 2 KV heads of 32 dims, MLP width 896 = 3.5 d, the running example's ratios) and feeds it a
synthetic residual stream with a few systematic outlier channels and a massive activation on
the first token. It checks the pattern the chapter describes: q/k/v/gate/up share the outlier
channels, their channel outlier ratios are in the tens, down_proj's ratio is much higher, and
the per-token record points at the first token.
"""
import torch
import torch.nn.functional as F


def probe_linear_inputs(model, batches):
    stats = {}
    def hook(name):
        def fn(mod, inp, out):
            x = inp[0].detach().flatten(0, -2).float().abs()   # [tokens, in]
            ch, tok = x.amax(0), x.amax(1)
            s = stats.setdefault(name, {"ch": torch.zeros_like(ch), "tok": []})
            s["ch"] = torch.maximum(s["ch"], ch)
            s["tok"].append(tok.cpu())
        return fn
    hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
          if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for b in batches:
            model(b)
    for h in hs:
        h.remove()
    for s in stats.values():
        ch = s["ch"]
        s["ch_ratio"] = (ch.max() / ch.median()).item()      # channel outlier ratio
        s["top"] = ch.topk(8).indices.tolist()                 # outlier channel ids
    return stats


# ---------------------------------------------------------------------------
# A small Llama-style decoder layer (Figure 17.1) for the demo.
# ---------------------------------------------------------------------------
class RMSNorm(torch.nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class DecoderLayer(torch.nn.Module):
    """RMSNorm -> q/k/v -> causal GQA attention -> o_proj, then RMSNorm -> SwiGLU MLP."""

    def __init__(self, d=256, n_heads=8, n_kv=2, d_mlp=896):
        super().__init__()
        self.h, self.kv, self.dh = n_heads, n_kv, d // n_heads
        lin = lambda i, o: torch.nn.Linear(i, o, bias=False)
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(d), RMSNorm(d)
        self.q_proj, self.k_proj = lin(d, d), lin(d, n_kv * self.dh)
        self.v_proj, self.o_proj = lin(d, n_kv * self.dh), lin(d, d)
        self.gate_proj, self.up_proj, self.down_proj = lin(d, d_mlp), lin(d, d_mlp), lin(d_mlp, d)

    def forward(self, h):                                   # h: residual stream [B, T, d]
        B, T, _ = h.shape
        x = self.input_layernorm(h)
        q = self.q_proj(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv, self.dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv, self.dh).transpose(1, 2)
        rep = self.h // self.kv                             # GQA: 4 query heads per KV head
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.o_proj(o.transpose(1, 2).reshape(B, T, -1))
        x = self.post_attention_layernorm(h)
        return h + self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


OUTLIER_CHANNELS = [17, 90, 201]          # systematic outlier channels of the residual stream
MASSIVE_CHANNEL = 90                      # channel that also carries the first-token spike
HOT_NEURONS = [74, 600]                   # MLP neurons aligned with the outlier channels


def make_layer(d=256, seed=0):
    torch.manual_seed(seed)
    layer = DecoderLayer(d)
    with torch.no_grad():
        for m in layer.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.normal_(0.0, m.in_features ** -0.5)   # near-Gaussian weights
        # A large norm gain on the outlier channels amplifies them further (Chapter 17).
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            norm.weight.uniform_(0.8, 1.2)
            norm.weight[OUTLIER_CHANNELS] = 4.0
        # A few MLP neurons read the outlier channels strongly in both gate and up, so the
        # SwiGLU product multiplies two large values there (the down_proj input outliers).
        aligned = 0.3 * torch.tensor([1.0, -1.0, 1.0])       # matches the outlier signs
        for neuron in HOT_NEURONS:
            layer.gate_proj.weight[neuron, OUTLIER_CHANNELS] = aligned
            layer.up_proj.weight[neuron, OUTLIER_CHANNELS] = aligned
    return layer


def make_batches(n_batches=4, batch=2, seq=64, d=256, seed=1):
    """Synthetic residual streams: unit noise, stable-sign outlier channels, first-token spike."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_batches):
        h = torch.randn(batch, seq, d, generator=g)
        h[..., OUTLIER_CHANNELS] += torch.tensor([6.0, -8.0, 5.0])    # same sign every token
        h[:, 0, MASSIVE_CHANNEL] = -400.0                                 # massive activation
        out.append(h)
    return out


if __name__ == "__main__":
    layer = make_layer()
    stats = probe_linear_inputs(layer, make_batches())

    print(f"{'layer':10s} {'ch_ratio':>9s}  top-3 channels  argmax token (sequence 0)")
    for name, s in stats.items():
        tok = torch.cat(s["tok"])                     # [all tokens], batch-major
        print(f"{name:10s} {s['ch_ratio']:9.1f}  {s['top'][:3]}  {int(tok[:64].argmax())}")

    shared = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]
    for name in shared:
        # The layers that read a normalized X report the same outlier channels...
        assert set(stats[name]["top"][:3]) == set(OUTLIER_CHANNELS), name
        # ...with channel outlier ratios in the tens.
        assert 10 <= stats[name]["ch_ratio"] < 100, name
        # The per-token record points at the first token (massive activation).
        assert int(torch.cat(stats[name]["tok"])[:64].argmax()) == 0
    # down_proj reads the SwiGLU product, whose outliers are products of two large values.
    assert stats["down_proj"]["ch_ratio"] > 3 * max(stats[n]["ch_ratio"] for n in shared)
    assert set(stats["down_proj"]["top"][:2]) == set(HOT_NEURONS)
    # Each hook saw every calibration token once: 4 batches x 2 sequences x 64 tokens.
    assert sum(t.numel() for t in stats["q_proj"]["tok"]) == 4 * 2 * 64
    print("all checks passed")
