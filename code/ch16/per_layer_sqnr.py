"""Chapter 16, Listing 16.1: per-layer SQNR and cosine diffing between a float
model and its simulated (fake-quantized) counterpart.

- capture, sqnr_db, per_layer_diff (Listing 16.1): the accumulated profile,
  where both models run end to end and each simulated layer sees the
  simulated model's own input.
- capture_inputs, isolated_diff: the isolated profile, where each simulated
  layer is fed the float model's captured input to that layer, so its SQNR
  measures only the error the layer itself adds.

The demo builds a ten-layer MLP and a simulated copy (per-tensor INT8 input
activations, per-channel INT8 weights). One layer's input carries a single
channel 100x larger than the rest (the float function is unchanged, the
upstream row is scaled up and the downstream column down), which causes
Resolution Collapse at that layer. The isolated profile must single out that
layer by 10 dB or more, and the accumulated profile must carry the damage to
every later layer.

Run: python3 code/ch16/per_layer_sqnr.py
"""

import copy

import torch


# --- Listing 16.1 -----------------------------------------------------------

def capture(model, names, x):
    acts, mods = {}, dict(model.named_modules())
    hooks = [mods[n].register_forward_hook(
                 lambda m, i, o, n=n: acts.__setitem__(n, o.detach().float()))
             for n in names]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return acts


def sqnr_db(ref, test):
    noise = (ref - test).pow(2).sum().clamp_min(1e-30)
    return (10 * torch.log10(ref.pow(2).sum() / noise)).item()


def per_layer_diff(float_model, sim_model, names, x):
    """Accumulated-error profile: both models run end to end on the same x."""
    ref, test = capture(float_model, names, x), capture(sim_model, names, x)
    cos = torch.nn.functional.cosine_similarity
    return {n: (sqnr_db(ref[n], test[n]),
                cos(ref[n].flatten(), test[n].flatten(), dim=0).item())
            for n in names}


# --- Isolated profile -------------------------------------------------------

def capture_inputs(model, names, x):
    """The first positional input of each named module during one forward pass."""
    inputs, mods = {}, dict(model.named_modules())
    hooks = [mods[n].register_forward_pre_hook(
                 lambda m, args, n=n: inputs.__setitem__(n, args[0].detach()))
             for n in names]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return inputs


@torch.no_grad()
def isolated_diff(float_model, sim_model, names, x):
    """Isolated-error profile: each simulated layer gets the float layer's input."""
    float_in = capture_inputs(float_model, names, x)
    f_mods, s_mods = dict(float_model.named_modules()), dict(sim_model.named_modules())
    cos = torch.nn.functional.cosine_similarity
    profile = {}
    for n in names:
        ref = f_mods[n](float_in[n]).float()
        test = s_mods[n](float_in[n]).float()
        profile[n] = (sqnr_db(ref, test),
                      cos(ref.flatten(), test.flatten(), dim=0).item())
    return profile


# --- A simulated model for the demo -----------------------------------------

def fake_quant(x, scale, qmax=127):
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


class SimLinear(torch.nn.Linear):
    """Linear with per-tensor INT8 input and per-channel INT8 weights, simulated."""

    act_scale: torch.Tensor

    def forward(self, x):
        w_scale = self.weight.abs().amax(dim=1, keepdim=True) / 127
        return torch.nn.functional.linear(fake_quant(x, self.act_scale),
                                          fake_quant(self.weight, w_scale), self.bias)


@torch.no_grad()
def simulate(float_model, names, calib_x):
    """Copy the model, swap each named Linear for SimLinear, calibrate absmax scales."""
    calib_in = capture_inputs(float_model, names, calib_x)
    sim = copy.deepcopy(float_model)
    for n in names:
        layer = sim.get_submodule(n)
        layer.__class__ = SimLinear                       # same parameters, new forward
        layer.act_scale = calib_in[n].abs().max() / 127   # MinMax observer
    return sim


NUM_LAYERS, WIDTH, OUTLIER_LAYER = 10, 64, "fc6"


@torch.no_grad()
def make_float_model():
    torch.manual_seed(0)
    model = torch.nn.Sequential()
    for i in range(NUM_LAYERS):
        lin = torch.nn.Linear(WIDTH, WIDTH)
        lin.weight.normal_(0, (2 / WIDTH) ** 0.5)         # keeps activations O(1)
        model.add_module(f"fc{i}", lin)
        if i < NUM_LAYERS - 1:
            model.add_module(f"relu{i}", torch.nn.ReLU())
    # Plant an outlier channel at the input of OUTLIER_LAYER without changing the
    # float function: ReLU(100 a) / 100 = ReLU(a).
    k = int(OUTLIER_LAYER[2:])
    up, down = model.get_submodule(f"fc{k - 1}"), model.get_submodule(OUTLIER_LAYER)
    up.weight[0] *= 100
    up.bias[0] *= 100
    down.weight[:, 0] /= 100
    return model.eval()


if __name__ == "__main__":
    names = [f"fc{i}" for i in range(NUM_LAYERS)]
    gen = torch.Generator().manual_seed(1)
    calib_x, test_x = torch.randn(256, WIDTH, generator=gen), torch.randn(512, WIDTH, generator=gen)

    float_model = make_float_model()
    sim_model = simulate(float_model, names, calib_x)

    accumulated = per_layer_diff(float_model, sim_model, names, test_x)
    isolated = isolated_diff(float_model, sim_model, names, test_x)
    print(f"{'layer':>6s} {'isolated dB':>12s} {'accumulated dB':>15s} {'acc. cosine':>12s}")
    for n in names:
        print(f"{n:>6s} {isolated[n][0]:12.1f} {accumulated[n][0]:15.1f} "
              f"{accumulated[n][1]:12.5f}")

    others = [isolated[n][0] for n in names if n != OUTLIER_LAYER]
    worst = min(isolated, key=lambda n: isolated[n][0])
    gap = min(others) - isolated[OUTLIER_LAYER][0]
    print(f"isolated profile flags {worst}, {gap:.1f} dB below the next-worst layer")
    assert worst == OUTLIER_LAYER and gap >= 10

    k = names.index(OUTLIER_LAYER)
    before, after = accumulated[names[k - 1]][0], accumulated[OUTLIER_LAYER][0]
    print(f"accumulated SQNR drops {before - after:.1f} dB at {OUTLIER_LAYER} "
          f"and stays down: last layer {accumulated[names[-1]][0]:.1f} dB")
    assert before - after >= 10
    assert all(accumulated[n][0] < before - 5 for n in names[k:])
    # Accumulated error includes every earlier layer's, so it never beats isolated.
    assert all(accumulated[n][0] <= isolated[n][0] + 0.5 for n in names)
    print("Chapter 16 per-layer SQNR checks passed.")
