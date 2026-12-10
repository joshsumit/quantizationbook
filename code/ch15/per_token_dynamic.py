"""Chapter 15, Listing 15.1: per-token dynamic activation quantization with
per-channel weights (W8A8) in NumPy.

quantize_per_token and quantize_per_channel produce symmetric INT8 codes;
w8a8_dynamic_linear runs the INT32 GEMM and applies the outer product of the
token scales and the channel scales in the epilogue.

The demo reproduces the chapter's two-token example: per-tensor versus
per-token SQNR (28.1 dB versus 51.8 dB for token 0, 49.0 dB for token 1), the
weight codes (67, -16, 127, -105), and the accumulators 722 and 16,629 with
outputs 0.02149 and 4.9488. It then checks the layer on random data.

Run: python3 code/ch15/per_token_dynamic.py
"""

import numpy as np


def quantize_per_token(x):
    """Symmetric INT8, one scale per row (token). x: [tokens, in]."""
    s = np.abs(x).max(axis=1, keepdims=True) / 127.0
    s = np.where(s == 0, 1.0, s)                      # all-zero rows
    q = np.clip(np.round(x / s), -127, 127).astype(np.int8)
    return q, s                                       # s: [tokens, 1]


def quantize_per_channel(w):
    """Symmetric INT8 weights, one scale per output channel. w: [out, in]."""
    s = np.abs(w).max(axis=1, keepdims=True) / 127.0
    return np.clip(np.round(w / s), -127, 127).astype(np.int8), s


def w8a8_dynamic_linear(x, w_q, s_w):
    x_q, s_x = quantize_per_token(x)                  # steps 1-3
    acc = x_q.astype(np.int32) @ w_q.astype(np.int32).T   # step 4: INT32
    return acc * s_x * s_w.T                          # step 5: outer-product epilogue


def sqnr_db(x, x_hat):
    return 10 * np.log10(np.sum(x ** 2) / np.sum((x - x_hat) ** 2))


def book_example():
    x = np.array([[0.5, -1.2, 0.3, 0.8],
                  [12.0, -3.0, 6.5, 1.0]])
    w = np.array([[0.21, -0.05, 0.40, -0.33]])

    # One scale for the whole tensor.
    s_t = np.abs(x).max() / 127
    q_t = np.clip(np.round(x / s_t), -127, 127)
    sq_tensor = [sqnr_db(x[t], q_t[t] * s_t) for t in range(2)]
    print(f"per-tensor S = {s_t:.5f}, token 0 codes {q_t[0].astype(int).tolist()}, "
          f"SQNR {sq_tensor[0]:.1f} dB")

    # One scale per token.
    q_x, s_x = quantize_per_token(x)
    sq_token = [sqnr_db(x[t], q_x[t] * s_x[t]) for t in range(2)]
    print(f"per-token S = {s_x.ravel().round(6).tolist()}, token 0 codes "
          f"{q_x[0].tolist()}, SQNR {sq_token[0]:.1f} / {sq_token[1]:.1f} dB")

    w_q, s_w = quantize_per_channel(w)
    acc = q_x.astype(np.int32) @ w_q.astype(np.int32).T
    y = w8a8_dynamic_linear(x, w_q, s_w).ravel()
    y_ref = (x @ w.T).ravel()
    print(f"S_w = {s_w.item():.7f}, codes {w_q[0].tolist()}")
    print(f"accumulators {acc.ravel().tolist()}, y = {y.round(5).tolist()}, "
          f"float {y_ref.round(5).tolist()}")

    assert abs(s_t - 0.09449) < 1e-5 and q_t[0].tolist() == [5, -13, 3, 8]
    assert abs(sq_tensor[0] - 28.1) < 0.05
    assert abs(s_x[0, 0] - 0.009449) < 1e-6 and q_x[0].tolist() == [53, -127, 32, 85]
    assert abs(sq_token[0] - 51.8) < 0.05 and abs(sq_token[1] - 49.0) < 0.05
    assert abs(s_x[1, 0] - s_t) < 1e-12                 # token 1 keeps S = 0.09449
    assert abs(s_w.item() - 0.0031496) < 1e-7 and w_q[0].tolist() == [67, -16, 127, -105]
    assert acc.ravel().tolist() == [722, 16629]
    assert abs(y[0] - 0.02149) < 5e-6 and abs(y[1] - 4.9488) < 5e-5
    assert abs(y_ref[0] - 0.02100) < 1e-9 and abs(y_ref[1] - 4.9400) < 1e-9


def random_layer_check():
    """W8A8 on tokens whose magnitudes differ by 100x stays accurate per token."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 256)) * np.logspace(-1, 1, 16)[:, None]
    w = rng.standard_normal((64, 256)) * 0.05
    w_q, s_w = quantize_per_channel(w)
    y = w8a8_dynamic_linear(x, w_q, s_w)
    y_ref = x @ w.T
    worst = min(sqnr_db(y_ref[t], y[t]) for t in range(len(x)))
    print(f"random 16x256 @ 256x64, token magnitudes 0.1-10: worst-token SQNR {worst:.1f} dB")
    assert worst > 30
    assert np.array_equal(quantize_per_token(np.zeros((1, 4)))[0], np.zeros((1, 4)))


if __name__ == "__main__":
    book_example()
    random_layer_check()
    print("Chapter 15 per-token W8A8 checks passed.")
