"""Chapter 16, Listing 16.1: per-layer SQNR and a worked diagnosis.

- capture, sqnr_db, per_layer_diff (Listing 16.1): the accumulated profile,
  where both models run end to end and each simulated layer sees the
  simulated model's own input.
- capture_inputs, isolated_diff: the isolated profile, where each simulated
  layer is fed the float model's captured input to that layer, so its SQNR
  measures only the error the layer itself adds.

The demo builds a ten-layer MLP and a simulated copy (per-tensor INT8 input
activations, per-channel INT8 weights). One layer's input carries a single
channel 100x larger than the rest. The float function is unchanged: the
upstream row is scaled up and the downstream column down. The script measures
the resulting Resolution Collapse, applies the inverse equalization, and
checks the recovered SQNR. It also checks that real zeros at q_min = Z = 0
are not counted as clipping.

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


def saturation_fraction(values, r_min, r_max):
    """Count inputs outside the real range, not at its endpoints."""
    return ((values < r_min) | (values > r_max)).float().mean().item()


def per_layer_diff(float_model, sim_model, names, x):
    """Accumulated-error profile: both models run end to end on the same x."""
    ref, test = capture(float_model, names, x), capture(sim_model, names, x)
    cos = torch.nn.functional.cosine_similarity
    return {n: (sqnr_db(ref[n], test[n]),
                cos(ref[n].flatten(), test[n].flatten(), dim=0).item())
            for n in names}


# --- Isolated profile -------------------------------------------------------

def capture_inputs(model, names, x):
    """Capture each named module's first positional input during one pass."""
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
    """Isolated-error profile: each simulated layer gets the float input."""
    float_in = capture_inputs(float_model, names, x)
    f_mods = dict(float_model.named_modules())
    s_mods = dict(sim_model.named_modules())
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
    """Simulated Linear with per-tensor INT8 input and per-channel weights."""

    act_scale: torch.Tensor

    def forward(self, x):
        w_scale = self.weight.abs().amax(dim=1, keepdim=True) / 127
        q_x = fake_quant(x, self.act_scale)
        q_w = fake_quant(self.weight, w_scale)
        return torch.nn.functional.linear(q_x, q_w, self.bias)


@torch.no_grad()
def simulate(float_model, names, calib_x):
    """Copy the model, replace Linear modules, and calibrate absmax scales."""
    calib_in = capture_inputs(float_model, names, calib_x)
    sim = copy.deepcopy(float_model)
    for n in names:
        layer = sim.get_submodule(n)
        layer.__class__ = SimLinear
        layer.act_scale = calib_in[n].abs().max() / 127
    return sim


@torch.no_grad()
def equalize_relu_channel(model, channel, factor):
    """Move a positive factor across ReLU without changing its function."""
    upstream = model.fc5
    downstream = model.fc6
    upstream.weight[channel].div_(factor)
    upstream.bias[channel].div_(factor)
    downstream.weight[:, channel].mul_(factor)


NUM_LAYERS, WIDTH, OUTLIER_LAYER = 10, 64, "fc6"


@torch.no_grad()
def make_float_model():
    torch.manual_seed(0)
    model = torch.nn.Sequential()
    for i in range(NUM_LAYERS):
        lin = torch.nn.Linear(WIDTH, WIDTH)
        lin.weight.normal_(0, (2 / WIDTH) ** 0.5)
        model.add_module(f"fc{i}", lin)
        if i < NUM_LAYERS - 1:
            model.add_module(f"relu{i}", torch.nn.ReLU())
    # Plant an outlier without changing the float function.
    k = int(OUTLIER_LAYER[2:])
    up = model.get_submodule(f"fc{k - 1}")
    down = model.get_submodule(OUTLIER_LAYER)
    up.weight[0] *= 100
    up.bias[0] *= 100
    down.weight[:, 0] /= 100
    return model.eval()


if __name__ == "__main__":
    names = [f"fc{i}" for i in range(NUM_LAYERS)]
    gen = torch.Generator().manual_seed(1)
    calib_x = torch.randn(256, WIDTH, generator=gen)
    test_x = torch.randn(512, WIDTH, generator=gen)

    float_model = make_float_model()
    sim_model = simulate(float_model, names, calib_x)

    accumulated = per_layer_diff(float_model, sim_model, names, test_x)
    isolated = isolated_diff(float_model, sim_model, names, test_x)
    print(f"{'layer':>6s} {'isolated dB':>12s} "
          f"{'accumulated dB':>15s} {'acc. cosine':>12s}")
    for n in names:
        print(f"{n:>6s} {isolated[n][0]:12.1f} {accumulated[n][0]:15.1f} "
              f"{accumulated[n][1]:12.5f}")

    others = [isolated[n][0] for n in names if n != OUTLIER_LAYER]
    worst = min(isolated, key=lambda n: isolated[n][0])
    gap = min(others) - isolated[OUTLIER_LAYER][0]
    print(f"isolated profile flags {worst}, "
          f"{gap:.1f} dB below the next-worst layer")
    assert worst == OUTLIER_LAYER and gap >= 10

    k = names.index(OUTLIER_LAYER)
    before, after = accumulated[names[k - 1]][0], accumulated[OUTLIER_LAYER][0]
    print(f"accumulated SQNR drops {before - after:.1f} dB at {OUTLIER_LAYER} "
          f"and stays down: last layer {accumulated[names[-1]][0]:.1f} dB")
    assert before - after >= 10
    assert all(accumulated[n][0] < before - 5 for n in names[k:])
    # Accumulated error includes every earlier layer's error.
    assert all(accumulated[n][0] <= isolated[n][0] + 0.5 for n in names)

    calib_in = capture_inputs(float_model, names, calib_x)[OUTLIER_LAYER]
    test_in = capture_inputs(float_model, names, test_x)[OUTLIER_LAYER]
    channel_p999 = torch.quantile(calib_in.abs(), 0.999, dim=0)
    global_rho = calib_in.abs().max() / torch.quantile(calib_in.abs(), 0.999)
    channel_ratio = channel_p999[0] / channel_p999[1:].median()
    scale = calib_in.abs().max() / 127
    r_min, r_max = -calib_in.abs().max(), calib_in.abs().max()
    sat = saturation_fraction(test_in, r_min, r_max)
    print(f"{OUTLIER_LAYER} global max/p99.9: {global_rho:.2f}; "
          f"channel-0/median-channel p99.9: {channel_ratio:.1f}")
    print(f"{OUTLIER_LAYER} per-tensor scale {scale:.3f}; "
          f"test values outside calibrated range: {100 * sat:.4f}%")
    assert 1.4 < global_rho < 1.6 and channel_ratio > 100
    assert 0.00002 < sat < 0.00004

    # Undo the planted scale imbalance; positive scaling commutes with ReLU.
    float_before = float_model(test_x).clone()
    equalize_relu_channel(float_model, channel=0, factor=100)
    float_after = float_model(test_x)
    function_change = (float_before - float_after).abs().max().item()
    print(f"equalization float max-absolute change: {function_change:.2e}")
    assert function_change < 2e-6

    repaired = simulate(float_model, names, calib_x)
    repaired_in = capture_inputs(float_model, names, calib_x)[OUTLIER_LAYER]
    repaired_isolated = isolated_diff(float_model, repaired, names, test_x)
    repaired_accumulated = per_layer_diff(float_model, repaired, names, test_x)
    repaired_scale = repaired_in.abs().max() / 127
    repaired_channels = torch.quantile(
        repaired_in.abs(), 0.999, dim=0)
    repaired_ratio = repaired_channels[0] / repaired_channels[1:].median()
    repaired_layer = repaired_isolated[OUTLIER_LAYER][0]
    repaired_last = repaired_accumulated[names[-1]][0]
    print(f"after equalization: scale {repaired_scale:.4f}, "
          f"channel ratio {repaired_ratio:.2f}")
    print(f"after equalization: {OUTLIER_LAYER} isolated "
          f"{repaired_layer:.1f} dB; last-layer accumulated "
          f"{repaired_last:.1f} dB")
    assert 0.057 < repaired_scale < 0.058 and repaired_ratio < 2
    assert repaired_layer > 30 and repaired_last > 24

    zeros_at_unsigned_min = torch.tensor([0.0, 0.0, 1.0])
    assert saturation_fraction(zeros_at_unsigned_min, 0.0, 1.0) == 0.0
    print("Chapter 16 per-layer SQNR checks passed.")
