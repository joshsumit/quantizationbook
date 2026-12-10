"""Chapter 10, Listing 10.1: folding batch normalization into the preceding layer.

`fold_bn` rewrites W, b so that W' x + b' equals BN(W x + b) with frozen statistics. The demo
reproduces the worked example of Chapter 10 (w = [0.40, -0.23, 0.11], gamma = 1.2, beta = 0.1,
mean = 0.5, var = 0.25), shows that symmetric per-channel absmax codes are unchanged by the
fold, and checks the Conv case against PyTorch's own Conv+BN fusion.
"""
import numpy as np
import torch


def fold_bn(W, b, gamma, beta, mean, var, eps=1e-5):
    """Fold y = gamma * (W x + b - mean) / sqrt(var + eps) + beta into W', b'.
    W: [out, in] (or [out, in, kH, kW]); all BN vectors: [out]."""
    s = gamma / np.sqrt(var + eps)                      # per-output-channel factor
    W_fold = W * s.reshape(-1, *([1] * (W.ndim - 1)))   # scale row n by s[n]
    b_fold = (b - mean) * s + beta
    return W_fold, b_fold


def per_channel_absmax_int8(W):
    """Symmetric per-channel INT8: one scale per output channel (row), S = absmax / 127."""
    axes = tuple(range(1, W.ndim))
    scale = np.abs(W).max(axis=axes) / 127
    codes = np.rint(W / scale.reshape(-1, *([1] * (W.ndim - 1)))).astype(np.int8)
    return codes, scale


def demo_worked_example():
    W = np.array([[0.40, -0.23, 0.11]]); b = np.array([0.05])
    gamma, beta, mean, var = np.array([1.2]), np.array([0.1]), np.array([0.5]), np.array([0.25])
    Wf, bf = fold_bn(W, b, gamma=gamma, beta=beta, mean=mean, var=var)
    print(Wf, bf)        # [[ 0.95998 -0.55199  0.26399]] [-0.97998]

    s = 1.2 / np.sqrt(0.25 + 1e-5)
    assert abs(s - 2.39995) < 1e-5
    assert np.allclose(Wf, [[0.95998, -0.55199, 0.26399]], atol=1e-5)
    assert np.allclose(bf, [-0.97998], atol=1e-5)

    x = np.array([1.0, 2.0, -0.5])
    y_ref = 1.2 * (W @ x + b - 0.5) / np.sqrt(0.25 + 1e-5) + 0.1
    assert np.allclose(Wf @ x + bf, y_ref)
    assert np.allclose(W @ x + b, [-0.065])
    assert np.allclose(y_ref, [-1.25597], atol=1e-5)
    print(f"original layer {float((W @ x + b)[0]):.3f}, BN {float(y_ref[0]):.5f}, "
          f"folded {float((Wf @ x + bf)[0]):.5f}")

    # Per-channel absmax: folding by s > 0 scales the absmax and the scale, not the codes.
    q, S = per_channel_absmax_int8(W)
    qf, Sf = per_channel_absmax_int8(Wf)
    print("codes", q, qf, "scales", S, Sf, "ratio", Sf / S)
    assert q.tolist() == qf.tolist() == [[127, -73, 35]]
    assert np.allclose(S, 0.0031496, atol=1e-7) and np.allclose(Sf, 0.0075589, atol=1e-7)
    assert np.allclose(Sf / S, s)

    # A negative gamma flips the signs of the codes and nothing else.
    qn, _ = per_channel_absmax_int8(fold_bn(W, b, -gamma, beta, mean, var)[0])
    assert qn.tolist() == (-q).tolist()


def demo_conv_against_pytorch():
    """The same function folds a Conv weight [out, in, kH, kW]; compare with torch's fusion."""
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(8, 16, 3, padding=1).eval()
    bn = torch.nn.BatchNorm2d(16).eval()
    with torch.no_grad():                               # non-trivial frozen statistics
        bn.weight.uniform_(0.5, 1.5); bn.bias.uniform_(-0.5, 0.5)
        bn.running_mean.uniform_(-1, 1); bn.running_var.uniform_(0.1, 2.0)

    t = lambda p: p.detach().double().numpy()
    Wf, bf = fold_bn(t(conv.weight), t(conv.bias), t(bn.weight), t(bn.bias),
                     t(bn.running_mean), t(bn.running_var), eps=bn.eps)
    fused = torch.nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
    assert np.allclose(Wf, t(fused.weight), atol=1e-6)
    assert np.allclose(bf, t(fused.bias), atol=1e-6)

    x = torch.randn(2, 8, 10, 10)
    with torch.no_grad():
        y_ref = bn(conv(x))
        y_fold = torch.nn.functional.conv2d(x, torch.from_numpy(Wf).float(),
                                            torch.from_numpy(bf).float(), padding=1)
    err = (y_ref - y_fold).abs().max().item()
    print(f"Conv2d+BN fold: max |difference| vs unfused = {err:.2e}")
    assert err < 1e-4


if __name__ == "__main__":
    demo_worked_example()
    demo_conv_against_pytorch()
    print("all checks passed")
