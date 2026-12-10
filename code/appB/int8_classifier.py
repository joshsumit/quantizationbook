"""Appendix B, Listings B.1 and B.2: an INT8 classifier through the full
post-training pipeline.

Walkthrough 1 of Appendix B. A synthetic 4 -> 8 -> 8 -> 2 classifier head with
batch
normalization (Linear1 -> BN1 -> ReLU -> Linear2 -> BN2 -> ReLU -> Linear3),
NumPy
default_rng(7). The file runs every step of the walkthrough:
  1. fold BN into the linear layers (Chapter 10);
  2. MinMax calibration on 64 inputs: UINT8 input (S = 0.0290196, Z = 79), UINT8
  hidden
     tensors (Z = 0), INT8 logits (Z = 110) (Chapter 12);
  3-5. `prepare_layer` (Listing B.1): per-channel INT8 weights, INT32 bias with
  the input
     zero-point folded in, and a Q31 multiplier and shift per channel (Listing
     9.1);
  `int8_classifier` (Listing B.2): the integer forward pass, using `mbqm`, a
  NumPy port of
     `multiply_by_quantized_multiplier` (Listing 9.2: SRDHM, then a rounding
     right shift);
  6. per-boundary SQNR, the noise budget with the weight-rounding terms
  propagated through the
     downstream gains, the range-exceedance check, and the 64 + 1024-input
     recalibration of the
     logit boundary.
Every number of the walkthrough is asserted, among them: channel 1's folded bias
16,027,
accumulator 10,899, M = 1,525,716,761 with shift -8, code 30; logit SQNR 36.8 dB
-> 38.6 dB;
predicted logit variance 1.51e-4.
"""

import math

import numpy as np

rng = np.random.default_rng(7)
EPS_BN = 1e-5


# ---------------------------------------------------------------------------
# Synthetic data and float model. The draw order fixes every number in the
# appendix.
# ---------------------------------------------------------------------------
def make_inputs(n):
    """Correlated sensor readings, clipped by preprocessing to [-2.3, 5.1]."""
    base = rng.normal(1.2, 1.9, size=(n, 4))
    mix = np.array(
        [
            [1.0, 0.3, 0.0, 0.0],
            [0.0, 1.0, 0.2, 0.0],
            [0.0, 0.0, 1.0, -0.3],
            [0.1, 0.0, 0.0, 1.0],
        ]
    )
    return np.clip(base @ mix, -2.3, 5.1)


x_train = make_inputs(4096)  # sets the BN running statistics
x_cal = make_inputs(64)  # calibration
x_eval = make_inputs(2000)  # held-out evaluation

W1 = rng.normal(0, 0.6, size=(8, 4))
b1 = rng.normal(0, 0.1, size=8)
W2 = rng.normal(0, 0.45, size=(8, 8))
b2 = rng.normal(0, 0.1, size=8)
W3 = rng.normal(0, 0.5, size=(2, 8))
b3 = rng.normal(0, 0.1, size=2)


def bn(z, g, be, mu, var):
    return g * (z - mu) / np.sqrt(var + EPS_BN) + be


z1 = x_train @ W1.T + b1
mu1, var1 = z1.mean(0), z1.var(0)
g1 = rng.uniform(0.6, 1.4, 8)
be1 = rng.uniform(0.0, 0.4, 8)
z2 = np.maximum(bn(z1, g1, be1, mu1, var1), 0) @ W2.T + b2
mu2, var2 = z2.mean(0), z2.var(0)
g2 = rng.uniform(0.6, 1.4, 8)
be2 = rng.uniform(0.0, 0.4, 8)


def float_model(x):
    h1 = np.maximum(bn(x @ W1.T + b1, g1, be1, mu1, var1), 0)
    h2 = np.maximum(bn(h1 @ W2.T + b2, g2, be2, mu2, var2), 0)
    return h1, h2, h2 @ W3.T + b3


# ---------------------------------------------------------------------------
# Step 1: fold BN (Chapter 10).
# ---------------------------------------------------------------------------
def fold_bn(W, b, g, be, mu, var):
    s = g / np.sqrt(var + EPS_BN)
    return W * s[:, None], (b - mu) * s + be, s


W1_fold, b1_fold, s1 = fold_bn(W1, b1, g1, be1, mu1, var1)
W2_fold, b2_fold, s2 = fold_bn(W2, b2, g2, be2, mu2, var2)


def folded_model(x):
    h1 = np.maximum(x @ W1_fold.T + b1_fold, 0)
    h2 = np.maximum(h1 @ W2_fold.T + b2_fold, 0)
    return h1, h2, h2 @ W3.T + b3


# Centre the decision boundary of the synthetic model so that both classes
# occur.
b3[0] -= np.median(np.subtract(*folded_model(x_train)[2].T))


# ---------------------------------------------------------------------------
# Step 2: MinMax calibration (Chapters 4 and 12).
# ---------------------------------------------------------------------------
def qparams(r_min, r_max, q_min, q_max):
    """Affine scale and zero-point covering [min(r_min, 0), max(r_max, 0)]."""
    r_min, r_max = min(r_min, 0.0), max(r_max, 0.0)
    S = (r_max - r_min) / (q_max - q_min)
    return S, int(np.clip(np.round(q_min - r_min / S), q_min, q_max))


h1_cal, h2_cal, y_cal = folded_model(x_cal)
S_x, Z_x = qparams(x_cal.min(), x_cal.max(), 0, 255)
S_h1, _ = qparams(0.0, h1_cal.max(), 0, 255)  # after ReLU: Z = 0
S_h2, _ = qparams(0.0, h2_cal.max(), 0, 255)
S_y, Z_y = qparams(y_cal.min(), y_cal.max(), -128, 127)


# ---------------------------------------------------------------------------
# Steps 3-5: Listing 9.1, a NumPy port of Listing 9.2, and Listing B.1.
# ---------------------------------------------------------------------------
def quantize_multiplier(real):
    """Listing 9.1: real = M * 2**(shift - 31) with M a Q31 integer in
    [2**30, 2**31)."""
    m0, shift = math.frexp(real)
    M = round(m0 * (1 << 31))
    if M == (1 << 31):
        M //= 2
        shift += 1
    return M, shift


def mbqm(acc, M, shift):
    """Listing 9.2 elementwise: SRDHM (round(acc * M / 2**31), ties up) followed
    by a rounding
    right shift (ties away from zero). acc: int64 array of INT32 accumulators.
    """
    x = acc.astype(np.int64) * (1 << max(shift, 0))
    ab = x * M
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    num = ab + nudge
    hi = np.where(
        num >= 0, num >> 31, -((-num) >> 31)
    )  # division truncating toward zero
    e = max(-shift, 0)
    mask = (1 << e) - 1
    threshold = (mask >> 1) + (hi < 0)
    return (hi >> e) + ((hi & mask) > threshold)


def prepare_layer(W, b, s_in, z_in, s_out):
    """INT8 per-channel weights, INT32 folded bias and per-channel (M,
    shift)."""
    s_w = np.abs(W).max(axis=1) / 127.0  # one scale per row
    qW = np.clip(np.round(W / s_w[:, None]), -127, 127).astype(np.int8)
    s_acc = s_in * s_w  # accumulator scale
    b_q = np.round(b / s_acc).astype(np.int64)  # INT32 bias
    b_fold = b_q - z_in * qW.astype(np.int64).sum(
        axis=1
    )  # input zero-point term
    assert np.all(np.abs(b_fold) < 2**31)
    table = [quantize_multiplier(m) for m in s_acc / s_out]  # Listing 9.1
    return qW, b_fold, table


qW1, bf1, T1 = prepare_layer(W1_fold, b1_fold, S_x, Z_x, S_h1)
qW2, bf2, T2 = prepare_layer(W2_fold, b2_fold, S_h1, 0, S_h2)
qW3, bf3, T3 = prepare_layer(W3, b3, S_h2, 0, S_y)


# ---------------------------------------------------------------------------
# Listing B.2: the integer forward pass.
# ---------------------------------------------------------------------------
def requant(acc, table, z_out, lo, hi):
    """Per-channel fixed-point rescale (NumPy port of Listing 9.2),
    zero-point, clamp."""
    cols = [mbqm(acc[:, n], M, shift) for n, (M, shift) in enumerate(table)]
    return np.clip(np.stack(cols, axis=1) + z_out, lo, hi)


def int8_classifier(x):
    qx = np.clip(np.round(x / S_x) + Z_x, 0, 255).astype(
        np.int64
    )  # UINT8 input
    qh1 = requant(qx @ qW1.T.astype(np.int64) + bf1, T1, 0, 0, 255)  # B1, ReLU
    qh2 = requant(qh1 @ qW2.T.astype(np.int64) + bf2, T2, 0, 0, 255)  # B2, ReLU
    qy = requant(
        qh2 @ qW3.T.astype(np.int64) + bf3, T3, Z_y, -128, 127
    )  # B3, INT8
    return S_y * (qy - Z_y)  # logits


def int8_trace(x):
    """The same pass, returning every integer tensor for tracing and
    per-boundary SQNR."""
    qx = np.clip(np.round(x / S_x) + Z_x, 0, 255).astype(np.int64)
    acc1 = qx @ qW1.T.astype(np.int64) + bf1
    qh1 = requant(acc1, T1, 0, 0, 255)
    qh2 = requant(qh1 @ qW2.T.astype(np.int64) + bf2, T2, 0, 0, 255)
    acc3 = qh2 @ qW3.T.astype(np.int64) + bf3
    return qx, acc1, qh1, qh2, acc3, requant(acc3, T3, Z_y, -128, 127)


# ---------------------------------------------------------------------------
# Step 6 helpers: SQNR and the noise budget (Chapters 6 and 9).
# ---------------------------------------------------------------------------
def sqnr(r, rh):
    return 10 * np.log10(np.sum(r**2) / np.sum((rh - r) ** 2))


def noise_budget(X, S_out):
    """Predicted logit variance per source: each rounding adds variance v at
    some unit, which
    reaches the logits through the downstream float weights and the input's ReLU
    masks.
    """
    P1 = X @ W1_fold.T + b1_fold
    A1 = (P1 > 0).astype(float)
    h1 = np.maximum(P1, 0)
    P2 = h1 @ W2_fold.T + b2_fold
    A2 = (P2 > 0).astype(float)
    h2 = np.maximum(P2, 0)
    Sw1, Sw2, Sw3 = (
        np.abs(W).max(axis=1) / 127 for W in (W1_fold, W2_fold, W3)
    )
    J_h2 = np.broadcast_to(W3, (len(X),) + W3.shape)  # h2 -> y
    J_p2 = J_h2 * A2[:, None, :]  # pre-activation 2 -> y
    J_h1 = np.einsum("iom,mk->iok", J_p2, W2_fold)  # h1 -> y
    J_p1 = J_h1 * A1[:, None, :]  # pre-activation 1 -> y
    J_x = np.einsum("iok,kj->ioj", J_p1, W1_fold)  # x -> y
    J_y = np.broadcast_to(np.eye(2), (len(X), 2, 2))
    weight_var = (
        lambda inp, Sw: (inp**2).sum(1)[:, None] * (Sw**2 / 12)[None, :]
    )
    terms = {  # (Jacobian to the logits, variance added per unit and input)
        "input rounding": (J_x, np.full(X.shape, S_x**2 / 12)),
        "Linear1 weight rounding": (J_p1, weight_var(X, Sw1)),
        "B1 rounding": (J_h1, A1 * S_h1**2 / 12),  # ReLU-zeroed units are exact
        "Linear2 weight rounding": (J_p2, weight_var(h1, Sw2)),
        "B2 rounding": (J_h2, A2 * S_h2**2 / 12),
        "Linear3 weight rounding": (J_y, weight_var(h2, Sw3)),
        "B3 rounding": (J_y, np.full((len(X), 2), S_out**2 / 12)),
    }
    # Mean over inputs and over the two logits of sum_j J[o, j]^2 v[j].
    return {
        k: float(np.mean(np.sum(J**2 * v[:, None, :], axis=2)))
        for k, (J, v) in terms.items()
    }


def close(value, expected, tol):
    assert abs(value - expected) <= tol, (value, expected)


# ---------------------------------------------------------------------------
# The walkthrough, step by step.
# ---------------------------------------------------------------------------
def demo_steps_1_to_3():
    fold_err = max(
        np.abs(a - b).max()
        for a, b in zip(float_model(x_eval), folded_model(x_eval))
    )
    c = 1
    print(
        f"Step 1: folded model matches to {fold_err:.1e}; "
        f"channel 1 s = {s1[c]:.6f}, "
        f"w' = {np.round(W1_fold[c], 6)}, b' = {b1_fold[c]:.6f}"
    )
    assert fold_err < 5e-15
    assert np.allclose(
        W1[c], [-0.502449, -0.124134, 0.589644, -0.521613], atol=5e-7
    )
    close(b1[c], -0.030718, 5e-7)
    assert np.allclose(
        [g1[c], be1[c], mu1[c], var1[c]],
        [0.608455, 0.133703, -0.488024, 3.737327],
        atol=5e-7,
    )
    close(s1[c], 0.314737, 5e-7)
    close(b1_fold[c], 0.277634, 5e-7)
    assert np.allclose(
        W1_fold[c], [-0.158139, -0.039070, 0.185583, -0.164171], atol=5e-7
    )
    assert np.allclose(
        [s1.min(), s1.max(), s2.min(), s2.max()],
        [0.315, 1.351, 0.470, 2.831],
        atol=5e-4,
    )
    n_params = sum(a.size for a in (W1, b1, W2, b2, W3, b3))
    assert n_params == 130 and 4 * 16 == 64

    print(
        f"Step 2: x S = {S_x:.7f} Z = {Z_x}; "
        f"h1 S = {S_h1:.7f}; h2 S = {S_h2:.7f}; "
        f"y S = {S_y:.7f} Z = {Z_y}"
    )
    assert (x_cal.min(), x_cal.max()) == (-2.3, 5.1)
    close(h1_cal.max(), 3.8964, 5e-5)
    close(h2_cal.max(), 4.0191, 5e-5)
    close(y_cal.min(), -4.9052, 5e-5)
    close(y_cal.max(), 0.3470, 5e-5)
    assert (
        round(S_x, 7),
        Z_x,
        round(S_h1, 7),
        round(S_h2, 7),
        round(S_y, 7),
        Z_y,
    ) == (0.0290196, 79, 0.0152799, 0.0157612, 0.0205968, 110)
    close(-128 + 4.905168 / S_y, 110.15, 0.005)
    assert np.allclose(
        [-Z_x * S_x, (255 - Z_x) * S_x], [-2.2925, 5.1075], atol=5e-5
    )
    assert np.allclose(
        [(-128 - Z_y) * S_y, (127 - Z_y) * S_y], [-4.9020, 0.3501], atol=5e-5
    )

    Sw1 = np.abs(W1_fold).max(axis=1) / 127
    print(
        f"Step 3: channel 1 S_w = {Sw1[c]:.8f}, "
        f"codes {qW1[c].tolist()}; Linear1 scales "
        f"{Sw1.min():.6f}..{Sw1.max():.6f} (ratio {Sw1.max() / Sw1.min():.1f})"
    )
    close(Sw1[c], 0.00146128, 5e-9)
    assert qW1[c].tolist() == [-108, -27, 127, -112]
    close(Sw1.min(), 0.001461, 5e-7)
    close(Sw1.max(), 0.005278, 5e-7)
    close(Sw1.max() / Sw1.min(), 3.6, 0.05)
    for W, ref in ((W1_fold, (50.1, 45.9)), (W2_fold, (47.7, 43.0))):
        Sc = np.abs(W).max(axis=1, keepdims=True) / 127
        St = np.abs(W).max() / 127
        per_ch = sqnr(W, np.clip(np.round(W / Sc), -127, 127) * Sc)
        per_t = sqnr(W, np.clip(np.round(W / St), -127, 127) * St)
        print(
            f"        weight SQNR per channel {per_ch:.1f} dB, "
            f"per tensor {per_t:.1f} dB"
        )
        assert (round(per_ch, 1), round(per_t, 1)) == ref


def demo_steps_4_and_5():
    c = 1
    Sw1 = np.abs(W1_fold).max(axis=1) / 127
    S_acc = S_x * Sw1
    b_q = int(np.round(b1_fold[c] / S_acc[c]))
    print(f"Step 4: S_acc = {S_acc[c]:.5e}, b_q = {b_q}, folded bias {bf1[c]}")
    close(S_acc[c], 4.24058e-5, 5e-11)
    assert (
        b_q == 6547
        and int(qW1[c].astype(int).sum()) == -120
        and bf1[c] == 16_027
    )
    assert np.all(
        bf2 == np.round(b2_fold / (S_h1 * np.abs(W2_fold).max(axis=1) / 127))
    )
    assert (S_acc**2 / 12).max() < 2e-9  # bias rounding variance, Linear1

    m = S_acc / S_h1
    M, shift = T1[c]
    rel = abs(M * 2.0 ** (shift - 31) - m[c]) / m[c]
    print(
        f"Step 5: m_1 = {m[c]:.8f} = {math.frexp(m[c])[0]:.6f} "
        f"x 2^{shift}, M = {M}, "
        f"right shift {31 - shift}, relative error {rel:.1e}"
    )
    close(m.min(), 0.00278, 5e-6)
    close(m.max(), 0.01002, 5e-6)
    close(m[c], 0.00277526, 5e-9)
    close(math.frexp(m[c])[0], 0.710467, 5e-7)  # book: 0.710468
    assert (M, shift, 31 - shift) == (1_525_716_761, -8, 39) and round(
        rel, 11
    ) == 1.9e-10

    x = x_eval[:1]
    assert np.allclose(x[0], [1.3161, 0.766383, 2.483227, 0.25439], atol=5e-7)
    qx, acc1, qh1, _, acc3, qy = int8_trace(x)
    dot = int(qx[0] @ qW1[c].astype(np.int64))
    A = int(acc1[0, c])
    srdhm = round(A * M / 2**31)
    h1f, _, yf = folded_model(x)
    print(
        f"        trace: q_x = {qx[0].tolist()}, dot {dot}, "
        f"A = {A}, SRDHM {srdhm}, "
        f"code {qh1[0, c]} ({S_h1 * qh1[0, c]:.5f} vs float {h1f[0, c]:.5f})"
    )
    assert (
        qx[0].tolist() == [124, 105, 165, 88] and dot == -5128 and A == 10_899
    )
    close(A * S_acc[c], 0.46218, 5e-6)
    close((x @ W1_fold.T + b1_fold)[0, c], 0.45865, 5e-6)
    assert (
        srdhm == 7743
        and round(A * M / 2**31, 2) == 7743.38
        and srdhm / 256 == 30.24609375
    )
    close(A * m[c], 30.2476, 5e-5)
    assert (
        qh1[0, c] == 30
        and round(S_h1 * 30, 5) == 0.45840
        and round(h1f[0, c] - S_h1 * 30, 5) == 0.00025
    )
    assert (
        acc1[0, 0] == -2219
        and round(acc1[0, 0] * m[0], 2) == -9.13
        and qh1[0, 0] == 0
    )
    assert acc3[0].tolist() == [-7604, -12_068] and qy[0].tolist() == [70, 62]
    assert np.allclose(S_y * (qy[0] - Z_y), [-0.82387, -0.98865], atol=5e-6)
    assert (
        np.allclose(yf[0], [-0.81406, -0.97639], atol=5e-6)
        and np.argmax(yf[0]) == np.argmax(qy[0]) == 0
    )


def demo_step_6():
    budget = noise_budget(x_eval, S_y)
    total = sum(budget.values())
    print("Step 6: predicted logit variance per source")
    book = [2.78e-5, 2.24e-5, 2.03e-5, 1.51e-5, 1.75e-5, 1.26e-5, 3.54e-5]
    for (name, v), ref in zip(budget.items(), book):
        print(f"        {name:24s} {v:.2e}")
        close(v, ref, 0.005e-5)
    weight_share = sum(v for k, v in budget.items() if "weight" in k) / total
    print(
        f"        total {total:.2e} (sigma {math.sqrt(total):.4f}); "
        f"weight rounding {weight_share:.0%}"
    )
    close(total, 1.51e-4, 0.005e-4)
    close(math.sqrt(total), 0.0123, 5e-5)
    assert round(weight_share, 2) == 0.33

    H1, H2, Y = folded_model(x_eval)
    _, _, q1, q2, _, _ = int8_trace(x_eval)
    qH1, qH2, qY = S_h1 * q1, S_h2 * q2, int8_classifier(x_eval)
    for name, r, rh, ref in (
        ("h1", H1, qH1, (41.5, 0.0071, 0.264)),
        ("h2", H2, qH2, (38.4, 0.0086, 0.149)),
        ("y", Y, qY, (36.8, 0.0167, 0.284)),
    ):  # book: RMS 0.0168
        e = rh - r
        row = (sqnr(r, rh), np.sqrt(np.mean(e**2)), np.abs(e).max())
        print(
            f"        {name}: SQNR {row[0]:.1f} dB, "
            f"RMS error {row[1]:.4f}, largest {row[2]:.3f}"
        )
        assert (round(row[0], 1), round(row[1], 4), round(row[2], 3)) == ref
    meas = np.mean((qY - Y) ** 2)
    close(meas, 2.80e-4, 0.005e-4)  # book: 2.81e-4
    assert np.abs(qY - Y).max() > 20 * math.sqrt(total)

    # Range exceedance (Chapter 12) and the inputs that clip.
    y_lo, y_hi = S_y * (-128.5 - Z_y), S_y * (127.5 - Z_y)
    exceed_y = np.mean(
        (Y > S_y * (127 - Z_y) + S_y / 2) | (Y < S_y * (-128 - Z_y) - S_y / 2)
    )
    exceed_h1 = np.mean(H1 > S_h1 * 255.5)
    clipped = (
        (H1 > S_h1 * 255.5).any(1)
        | (H2 > S_h2 * 255.5).any(1)
        | (Y > y_hi).any(1)
        | (Y < y_lo).any(1)
    )
    v_clip, v_rest = np.mean((qY - Y)[clipped] ** 2), np.mean(
        (qY - Y)[~clipped] ** 2
    )
    print(
        f"        exceedance: logits {exceed_y:.2%}, h1 {exceed_h1:.2%}; "
        f"{clipped.sum()} inputs clip "
        f"(var {v_clip:.1e}), the rest {v_rest:.2e} "
        f"= budget x {v_rest / total:.2f}"
    )
    assert round(exceed_y, 4) == 0.0060 and round(exceed_h1, 4) == 0.0003
    assert clipped.sum() == 29 and round(clipped.mean(), 4) == 0.0145
    close(v_clip, 7.7e-3, 0.05e-3)
    close(v_rest, 1.71e-4, 0.005e-4)
    assert round(v_rest / total - 1, 2) == 0.13

    cos = np.sum(Y * qY) / np.linalg.norm(Y) / np.linalg.norm(qY)
    agree = np.mean(np.argmax(Y, 1) == np.argmax(qY, 1))
    flips = np.argmax(Y, 1) != np.argmax(qY, 1)
    margin = np.abs(Y[:, 0] - Y[:, 1])
    assert (
        round(cos, 4) == 0.9999
        and agree == 0.991
        and margin[flips].max() < 0.062
    )
    assert round(np.mean(margin < 0.07), 3) == 0.088
    return total - budget["B3 rounding"], Y


def demo_recalibration(budget_without_b3, Y):
    """Keep the B3 MinMax observer running over 1024 further calibration
    inputs."""
    global S_y, Z_y, T3, qW3, bf3
    y_more = folded_model(make_inputs(1024))[2]
    S_y, Z_y = qparams(
        min(y_cal.min(), y_more.min()),
        max(y_cal.max(), y_more.max()),
        -128,
        127,
    )
    qW3, bf3, T3 = prepare_layer(W3, b3, S_h2, 0, S_y)
    qY = int8_classifier(x_eval)
    budget = budget_without_b3 + S_y**2 / 12
    var = np.mean((qY - Y) ** 2)
    exceed = np.mean((Y > S_y * (127.5 - Z_y)) | (Y < S_y * (-128.5 - Z_y)))
    agree = np.mean(np.argmax(Y, 1) == np.argmax(qY, 1))
    flips = np.argmax(Y, 1) != np.argmax(qY, 1)
    print(
        f"Remedy: logit range "
        f"[{min(y_cal.min(), y_more.min()):.4f}, "
        f"{max(y_cal.max(), y_more.max()):.4f}], "
        f"S = {S_y:.7f}, Z = {Z_y}; "
        f"exceedance {exceed:.3%}, SQNR {sqnr(Y, qY):.1f} dB, "
        f"variance {var:.2e} (budget {budget:.2e}), agreement {agree:.2%}"
    )
    close(max(y_cal.max(), y_more.max()), 0.6017, 5e-5)
    assert (round(S_y, 7), Z_y) == (0.0215955, 99) and round(
        exceed, 5
    ) == 0.00025
    assert (
        round(sqnr(Y, qY), 1) == 38.6
        and round(var, 6) == 1.85e-4
        and var < 1.2 * budget
    )
    assert agree == 0.9905 and np.abs(Y[flips, 0] - Y[flips, 1]).max() < 0.062


def demo_sizes():
    n_w = qW1.size + qW2.size + qW3.size
    n_b = bf1.size + bf2.size + bf3.size
    print(
        f"Sizes: {n_w} INT8 weights + {n_b} INT32 biases "
        f"= {n_w + 4 * n_b} bytes "
        f"(FP32: {4 * (n_w + n_b)} bytes)"
    )
    assert (n_w, n_b, n_w + 4 * n_b, 4 * (n_w + n_b)) == (112, 18, 184, 520)


if __name__ == "__main__":
    demo_steps_1_to_3()
    demo_steps_4_and_5()
    rest_of_budget, Y_eval = demo_step_6()
    demo_sizes()
    demo_recalibration(rest_of_budget, Y_eval)
    print("all checks passed")
