"""Chapter 15, Listing 15.3: one-at-a-time sensitivity sweep and greedy
cumulative precision assignment.

`sensitivity_sweep` quantizes one layer at a time and ranks layers by metric
drop; `greedy_assign` quantizes layers from least to most sensitive and sends
back to high precision any layer that pushes the combined drop over budget.

The demo uses a six-layer MLP with synthetic data. Two layers carry one
planted outlier weight, so per-tensor INT8 collapses their resolution
(Resolution Collapse, Chapter 16). The metric is top-1 agreement with the
float model, in points. The sweep must rank the two planted layers first and
the greedy pass must keep exactly those two in high precision. The demo also
checks the arithmetic of the chapter's illustrative 12-layer table.

Run: python3 code/ch15/sensitivity.py
"""

import torch


@torch.no_grad()
def sensitivity_sweep(model, layers, quantize_layer, restore_layer, evaluate):
    """Quantize one layer at a time; return layers sorted by metric drop."""
    baseline = evaluate(model)
    drops = {}
    for name in layers:
        saved = quantize_layer(model, name)
        drops[name] = baseline - evaluate(model)
        restore_layer(model, name, saved)
    return baseline, sorted(drops, key=drops.get, reverse=True)


@torch.no_grad()
def greedy_assign(model, ranked, quantize_layer, restore_layer, evaluate,
                  baseline, budget):
    """Quantize from least to most sensitive while the combined drop fits."""
    kept_high_precision = []
    for name in reversed(ranked):                  # least sensitive first
        saved = quantize_layer(model, name)
        if baseline - evaluate(model) > budget:
            restore_layer(model, name, saved)
            kept_high_precision.append(name)
    return kept_high_precision


# --- Callbacks: per-tensor symmetric INT8 fake quantization of one weight ---

@torch.no_grad()
def quantize_layer(model, name):
    """Replace the layer's weight by its fake-quantized copy; return the original."""
    weight = model.get_submodule(name).weight
    saved = weight.detach().clone()
    S = weight.abs().max() / 127
    weight.copy_(torch.clamp(torch.round(weight / S), -127, 127) * S)
    return saved


@torch.no_grad()
def restore_layer(model, name, saved):
    model.get_submodule(name).weight.copy_(saved)


# --- Demo -------------------------------------------------------------------

LAYERS = [f"fc{i}" for i in range(6)]
PLANTED = {"fc1", "fc4"}            # layers with one outlier weight


def make_model():
    torch.manual_seed(0)
    model = torch.nn.Sequential()
    widths = [32, 64, 64, 64, 64, 64, 10]
    for i in range(6):
        model.add_module(f"fc{i}", torch.nn.Linear(widths[i], widths[i + 1]))
        if i < 5:
            model.add_module(f"relu{i}", torch.nn.ReLU())
    with torch.no_grad():
        for name in PLANTED:
            w = model.get_submodule(name).weight
            w[0, 0] = 200 * w.abs().max()   # outlier ratio far above 10
    return model.eval()


def make_evaluate(model, num_samples=4000):
    """Top-1 agreement (in points) with the float model's own predictions."""
    x = torch.randn(num_samples, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        labels = model(x).argmax(dim=1)

    @torch.no_grad()
    def evaluate(m):
        return 100.0 * (m(x).argmax(dim=1) == labels).float().mean().item()

    return evaluate


def illustrative_table():
    """Arithmetic of the chapter's 12-layer sensitivity example."""
    drops = [2.30, 0.05, 0.08, 0.04, 0.07, 1.80, 0.03, 0.06, 0.09, 0.04, 0.07, 2.10]
    keep = [i + 1 for i, d in enumerate(drops) if d > 0.1]
    robust = sum(d for d in drops if d <= 0.1)
    size_mixed = 3 * 2 + 9 * 1                    # FP16 = 2 units, INT8 = 1 unit
    print(f"12-layer table: sum {sum(drops):.2f}, keep {keep}, robust sum {robust:.2f}, "
          f"size {size_mixed} units ({size_mixed / 12:.2f}x INT8, "
          f"{24 / size_mixed:.1f}x and {48 / size_mixed:.1f}x smaller than FP16/FP32)")
    assert abs(sum(drops) - 6.73) < 1e-9 and keep == [1, 6, 12]
    assert abs(robust - 0.53) < 1e-9 and size_mixed == 15
    assert size_mixed / 12 == 1.25 and 24 / size_mixed == 1.6 and 48 / size_mixed == 3.2


if __name__ == "__main__":
    model = make_model()
    evaluate = make_evaluate(model)

    baseline, ranked = sensitivity_sweep(model, LAYERS, quantize_layer, restore_layer,
                                         evaluate)
    single = {}
    for name in LAYERS:                       # recompute drops for display
        saved = quantize_layer(model, name)
        single[name] = baseline - evaluate(model)
        restore_layer(model, name, saved)
    print(f"baseline {baseline:.1f}; drops when quantized alone: "
          + ", ".join(f"{n} {single[n]:.2f}" for n in LAYERS))
    print(f"ranking (most sensitive first): {ranked}")

    kept = greedy_assign(model, ranked, quantize_layer, restore_layer, evaluate,
                         baseline, budget=0.5)
    final_drop = baseline - evaluate(model)
    print(f"greedy (budget 0.5 points): keep {sorted(kept)} in high precision, "
          f"combined drop {final_drop:.2f}")

    assert set(ranked[:2]) == PLANTED
    assert set(kept) == PLANTED and final_drop <= 0.5
    illustrative_table()
    print("Chapter 15 sensitivity checks passed.")
