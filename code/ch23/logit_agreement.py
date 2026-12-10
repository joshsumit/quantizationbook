"""Chapter 23, Listing 23.1: next-token KL divergence and top-1 agreement, bucketed by position.

`logit_agreement` runs a reference and a quantized causal LM (Hugging Face style: the output has
`.logits` of shape [batch, seq, vocab]) on the same token batches and reports, per position
bucket, the mean KL(ref || quant) of the next-token distributions and the top-1 agreement.

The full file adds:
- `logit_agreement_chunked`, which converts and log-softmaxes the logits a block of positions at
  a time; at 32K positions x 128,256 vocabulary a single FP32 tensor is about 16 GiB;
- `per_domain_agreement`, the same measurement on separate prompt sets (prose, code, ...);
- `first_divergence`, a greedy free-running generation diff that reports the first token where
  the two models disagree.
The demo uses a tiny synthetic causal LM (no downloads) and an INT4/INT8 fake-quantized copy.
"""
import copy

import torch
import torch.nn.functional as F

@torch.no_grad()
def logit_agreement(ref_model, q_model, batches, bucket=4096):
    """Next-token KL(ref || quant) and top-1 agreement, bucketed by position."""
    stats = {}
    for ids in batches:                                    # [batch, seq] token ids
        lp_r = F.log_softmax(ref_model(ids).logits.float(), dim=-1)
        lp_q = F.log_softmax(q_model(ids).logits.float(), dim=-1)
        kl = (lp_r.exp() * (lp_r - lp_q)).sum(-1)          # [batch, seq]
        top1 = (lp_r.argmax(-1) == lp_q.argmax(-1)).float()
        for start in range(0, ids.shape[1], bucket):
            s = stats.setdefault(start, [0.0, 0.0, 0])
            s[0] += kl[:, start:start + bucket].sum().item()
            s[1] += top1[:, start:start + bucket].sum().item()
            s[2] += kl[:, start:start + bucket].numel()
    return {b: (k / n, a / n) for b, (k, a, n) in sorted(stats.items())}


@torch.no_grad()
def logit_agreement_chunked(ref_model, q_model, batches, bucket=4096, chunk=1024):
    """Same result as `logit_agreement`, but only `chunk` positions of logits are converted to
    FP32 and log-softmaxed at a time, so long contexts never hold a [seq, vocab] FP32 tensor."""
    stats = {}
    for ids in batches:
        logits_r, logits_q = ref_model(ids).logits, q_model(ids).logits   # model dtype (e.g. BF16)
        for c0 in range(0, ids.shape[1], chunk):
            lp_r = F.log_softmax(logits_r[:, c0:c0 + chunk].float(), dim=-1)
            lp_q = F.log_softmax(logits_q[:, c0:c0 + chunk].float(), dim=-1)
            kl = (lp_r.exp() * (lp_r - lp_q)).sum(-1)
            top1 = (lp_r.argmax(-1) == lp_q.argmax(-1)).float()
            pos = torch.arange(c0, c0 + kl.shape[1])
            for b in torch.unique(pos // bucket).tolist():
                m = (pos // bucket) == b
                s = stats.setdefault(b * bucket, [0.0, 0.0, 0])
                s[0] += kl[:, m].sum().item()
                s[1] += top1[:, m].sum().item()
                s[2] += kl[:, m].numel()
    return {b: (k / n, a / n) for b, (k, a, n) in sorted(stats.items())}


def per_domain_agreement(ref_model, q_model, domains):
    """domains: {name: list of [batch, seq] id tensors}. Returns {name: overall (KL, top-1)}."""
    out = {}
    for name, batches in domains.items():
        res = logit_agreement_chunked(ref_model, q_model, batches, bucket=10**9)
        out[name] = res[0]
    return out


@torch.no_grad()
def greedy_generate(model, prompt, n_new):
    ids = prompt.clone()
    for _ in range(n_new):
        nxt = model(ids).logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return ids[0, prompt.shape[1]:]


def first_divergence(ref_model, q_model, prompt, n_new=64):
    """Greedy free-running generation from both models; return (index, ref token, quant token)
    of the first generated token that differs, or None if all n_new tokens agree."""
    a, b = greedy_generate(ref_model, prompt, n_new), greedy_generate(q_model, prompt, n_new)
    diff = torch.nonzero(a != b)
    if diff.numel() == 0:
        return None
    i = int(diff[0])
    return i, int(a[i]), int(b[i])


# ---------------------------------------------------------------------------
# A tiny synthetic causal LM with a Hugging Face-style output, and a fake-quantized copy.
# ---------------------------------------------------------------------------
class CausalLMOutput:
    def __init__(self, logits):
        self.logits = logits


class TinyCausalLM(torch.nn.Module):
    def __init__(self, vocab=512, d=64, heads=4, layers=2):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.pos = torch.nn.Parameter(0.1 * torch.randn(1024, d))
        self.blocks = torch.nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(torch.nn.ModuleDict({
                "ln1": torch.nn.LayerNorm(d), "qkv": torch.nn.Linear(d, 3 * d), "o": torch.nn.Linear(d, d),
                "ln2": torch.nn.LayerNorm(d), "up": torch.nn.Linear(d, 4 * d), "down": torch.nn.Linear(4 * d, d)}))
        self.ln_f, self.head, self.heads = torch.nn.LayerNorm(d), torch.nn.Linear(d, vocab, bias=False), heads

    def forward(self, ids):
        B, T = ids.shape
        h = self.emb(ids) + self.pos[:T]
        for blk in self.blocks:
            q, k, v = blk["qkv"](blk["ln1"](h)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + blk["o"](a.transpose(1, 2).reshape(B, T, -1))
            h = h + blk["down"](F.gelu(blk["up"](blk["ln2"](h))))
        return CausalLMOutput(3.0 * self.head(self.ln_f(h)))


@torch.no_grad()
def fake_quantize(model, bits, group=32):
    """Copy of the model with every Linear weight rounded to symmetric INT`bits`, per group."""
    q = copy.deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    for m in q.modules():
        if isinstance(m, torch.nn.Linear):
            W = m.weight.view(m.out_features, -1, group)
            S = W.abs().amax(-1, keepdim=True) / qmax
            m.weight.copy_((torch.clamp(torch.round(W / S), -qmax, qmax) * S).view_as(m.weight))
    return q


if __name__ == "__main__":
    torch.manual_seed(0)
    ref = TinyCausalLM().eval()
    q4, q8 = fake_quantize(ref, 4), fake_quantize(ref, 8)
    g = torch.Generator().manual_seed(1)
    prose = [torch.randint(0, 256, (2, 256), generator=g) for _ in range(2)]     # synthetic domains
    code = [torch.randint(256, 512, (2, 256), generator=g) for _ in range(2)]

    res = logit_agreement(ref, q4, prose, bucket=64)
    for b, (kl, top1) in res.items():
        print(f"positions {b:3d}-{b + 63:3d}: KL {kl:.4f} nats, top-1 agreement {top1:.3f}")
    assert list(res) == [0, 64, 128, 192]

    res_c = logit_agreement_chunked(ref, q4, prose, bucket=64, chunk=48)       # chunks cross buckets
    for b in res:
        assert abs(res[b][0] - res_c[b][0]) < 1e-5 and res[b][1] == res_c[b][1]

    same = logit_agreement(ref, ref, prose, bucket=128)
    assert all(abs(kl) < 1e-6 and top1 == 1.0 for kl, top1 in same.values())
    kl4 = logit_agreement(ref, q4, prose, bucket=256)[0][0]
    kl8 = logit_agreement(ref, q8, prose, bucket=256)[0][0]
    print(f"overall KL: INT8 weights {kl8:.2e}, INT4 weights {kl4:.2e}")
    assert 0 < kl8 < kl4

    for name, (kl, top1) in per_domain_agreement(ref, q4, {"prose": prose, "code": code}).items():
        print(f"domain {name:5s}: KL {kl:.4f}, top-1 agreement {top1:.3f}")

    prompt = prose[0][:1, :16]
    div = first_divergence(ref, q4, prompt, n_new=64)
    assert first_divergence(ref, ref, prompt, n_new=16) is None
    if div is None:
        print("free-running generation: no divergence in 64 tokens")
    else:
        i, a, b = div
        print(f"free-running generation diverges at generated token {i}: ref {a}, INT4 {b}")
        ga, gb = greedy_generate(ref, prompt, i + 1), greedy_generate(q4, prompt, i + 1)
        assert torch.equal(ga[:i], gb[:i]) and ga[i] != gb[i]

    gib = 32 * 1024 * 128_256 * 4 / 2**30
    print(f"one FP32 [32K, 128,256] logit tensor: {gib:.1f} GiB")
    assert round(gib) == 16
    print("all checks passed")
