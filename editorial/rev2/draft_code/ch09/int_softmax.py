"""Chapter 9, Listing 9.7: integer-only softmax in the style of I-BERT.

exp is computed from integers by writing x = -z ln2 + p with p in (-ln2, 0],
so exp(x) = 2^-z exp(p): a second-order polynomial for exp(p) and a right shift
by z. A normalized integer reciprocal of the row sum, formed like the Q31
multiplier of Listing 9.1, turns the exponentials into UINT8 codes at scale
1/256. The demo reproduces the worked row of Chapter 9 (logits 2.0, 1.0,
0.09375, -1.5 at S = 1/64) step by step, the polynomial's worst-case error on
(-ln2, 0], and the agreement with float softmax on random 4,096-wide rows with
and without the guard bits.
"""
import numpy as np

A, B, C = 0.3585, 1.353, 0.344                 # exp(p) ~ A(p + B)^2 + C


def i_exp(q, S):
    """exp(S*q) for integer q <= 0: returns L at scale A*S^2 and shifts z."""
    q_ln2 = int(np.floor(np.log(2) / S))       # ln 2 in input codes
    z = np.minimum((-q) // q_ln2, 40)          # number of halvings
    p = q + z * q_ln2                          # remainder in (-ln2, 0]
    q_b = int(np.floor(B / S))
    q_c = int(np.floor(C / (A * S * S)))
    return (p + q_b) ** 2 + q_c, z             # exp(x) = L * 2^-z * A*S^2


def i_softmax(q, S, out_bits=8, guard=8):
    """Softmax of one row of integer logits; codes at scale 2^-out_bits."""
    q = np.asarray(q, dtype=np.int64)
    L, z = i_exp(q - q.max(), S)               # all inputs <= 0
    e = (L << guard) >> z                      # guard bits survive the shift
    total = int(e.sum())                       # the common scale cancels
    r = 30 + total.bit_length()                # normalize, as in Listing 9.1
    recip = (1 << r) // total                  # one division per row
    out = (e * recip + (1 << (r - out_bits - 1))) >> (r - out_bits)
    return np.minimum(out, (1 << out_bits) - 1)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def worked_row():
    S = 1 / 64
    q = np.array([128, 64, 6, -96])            # 2.0, 1.0, 0.09375, -1.5
    qs = q - q.max()
    q_ln2 = int(np.floor(np.log(2) / S))
    L, z = i_exp(qs, S)
    p = qs + z * q_ln2
    q_b, q_c = int(np.floor(B / S)), int(np.floor(C / (A * S * S)))
    s_L = A * S * S
    e = (L << 8) >> z
    total = int(e.sum())
    r = 30 + total.bit_length()
    recip = (1 << r) // total
    out = i_softmax(q, S)
    ref = softmax(S * q)
    print("shifted", qs, "q_ln2", q_ln2, "z", z, "p", p)
    print("q_b", q_b, "q_c", q_c, "L", L, f"scale {s_L:.4g}",
          "exp approx", np.round(L * 2.0 ** -z * s_L, 4))
    print("e", e, "sum", total, "r", r, "recip", recip)
    print("codes", out, "->", out / 256, "float", np.round(ref, 4))
    assert q_ln2 == 44 and list(z) == [0, 1, 2, 5] and list(p) == [0, -20, -34, -4]
    assert q_b == 86 and q_c == 3930 and abs(s_L - 8.752e-5) < 1e-8
    assert list(L) == [11326, 8286, 6634, 10654]
    assert list(np.round(L * 2.0 ** -z * s_L, 4)) == [0.9913, 0.3626, 0.1452, 0.0291]
    assert list(e) == [2899456, 1060608, 424576, 85232] and total == 4469872
    assert r == 53 and recip == 2015091093
    assert list(out) == [166, 61, 24, 5]
    assert list(np.rint(ref * 256)) == [166, 61, 25, 5]      # exact rounding
    assert abs(np.max(np.abs(out / 256 - ref)) - 0.0023) < 0.0001


def polynomial_error():
    p = np.linspace(-np.log(2), 0, 100001)
    err = np.abs(A * (p + B) ** 2 + C - np.exp(p))
    print(f"polynomial max error on (-ln2, 0]: {err.max():.2e}")
    assert abs(err.max() - 2.13e-3) < 0.01e-3


def random_rows(guard):
    rng = np.random.default_rng(0)
    S, worst, n_off = 1 / 64, 0.0, 0
    for _ in range(20):
        q = np.rint(rng.normal(0, 2, 4096) / S).astype(np.int64)
        out = i_softmax(q, S, guard=guard)
        ref = softmax(S * q)
        worst = max(worst, np.max(np.abs(out / 256 - ref)) * 256)
        n_off += int(np.sum(out != np.rint(ref * 256)))
    print(f"guard {guard}: worst error {worst:.2f} steps, "
          f"{n_off} of 81,920 codes differ from exact rounding")
    return worst, n_off


if __name__ == "__main__":
    worked_row()
    polynomial_error()
    w8, n8 = random_rows(8)
    w0, n0 = random_rows(0)
    assert w8 < 1.5 and n8 < 50 and w0 > 1.9
    print("all checks passed")
