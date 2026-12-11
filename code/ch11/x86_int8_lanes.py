"""Chapter 11, Listing 11.1: emulate x86 INT8 dot-product instructions.

The demo checks saturation, 7-bit activations and random dot products.
"""
import numpy as np

INT16_MIN, INT16_MAX = -32768, 32767


def vpmaddubsw(a_u8, b_s8):
    """Emulate one int16 lane: a0*b0 + a1*b1 with signed saturation to int16."""
    s = int(a_u8[0]) * int(b_s8[0]) + int(a_u8[1]) * int(b_s8[1])
    return max(-32768, min(32767, s)), s


def vpdpbusd(acc_s32, a_u8, b_s8):
    """Emulate one VNNI INT32 lane: acc plus four u8*s8 products."""
    return acc_s32 + sum(int(a) * int(b) for a, b in zip(a_u8, b_s8))


def dot_pre_vnni(a_u8, b_s8):
    """Use vpmaddubsw pairs, then widen and sum them."""
    pairs = [
        vpmaddubsw(a_u8[i:i + 2], b_s8[i:i + 2])[0]
        for i in range(0, len(a_u8), 2)
    ]
    # Widening INT16 pairs and their INT32 additions are exact.
    return sum(pairs)


def dot_vnni(a_u8, b_s8):
    acc = 0
    for i in range(0, len(a_u8), 4):
        acc = vpdpbusd(acc, a_u8[i:i + 4], b_s8[i:i + 4])
    return acc


def saturation_rate(rng, a_max, trials=2000, K=64):
    """Fraction of K-long u8 x s8 dots that the pre-VNNI sequence gets wrong."""
    wrong = 0
    for _ in range(trials):
        a = rng.integers(0, a_max + 1, K)
        b = rng.integers(-128, 128, K)
        exact = int(np.dot(a.astype(np.int64), b))
        assert dot_vnni(a, b) == exact  # exact while the sum fits INT32
        wrong += dot_pre_vnni(a, b) != exact
    return wrong / trials


def error_magnitudes(rng, trials=2000, K=64):
    """Return absolute pre-VNNI errors for full-range random u8 x s8 dots."""
    errors = []
    for _ in range(trials):
        a = rng.integers(0, 256, K)
        b = rng.integers(-128, 128, K)
        exact = int(np.dot(a.astype(np.int64), b))
        errors.append(abs(dot_pre_vnni(a, b) - exact))
    return np.asarray(errors)


if __name__ == "__main__":
    r1 = vpmaddubsw([255, 255], [127, 127])
    r2 = vpmaddubsw([127, 127], [127, 127])
    r3 = vpmaddubsw([255, 255], [-128, -128])
    r4 = vpdpbusd(0, [255] * 4, [127] * 4)
    print(r1)       # (32767, 64770): saturated
    print(r2)       # (32258, 32258): 7-bit activations fit
    print(r3)       # (-32768, -65280): saturated
    print(r4)       # 129540: exact in INT32
    assert r1 == (32767, 64770) and r2 == (32258, 32258)
    assert r3 == (-32768, -65280) and r4 == 129540

    # 7-bit activations [0, 127]: both worst pair sums fit INT16.
    worst_pos = 2 * 127 * 127
    worst_neg = 2 * 127 * -128
    assert worst_pos == 32258 and worst_neg == -32512
    assert INT16_MIN <= worst_neg and worst_pos <= INT16_MAX

    rng = np.random.default_rng(0)
    rate8 = saturation_rate(rng, a_max=255)
    rate7 = saturation_rate(rng, a_max=127)
    print(
        f"K = 64 random dots wrong after vpmaddubsw: "
        f"8-bit {100 * rate8:.1f}%, 7-bit {100 * rate7:.1f}%"
    )
    assert rate8 > 0 and rate7 == 0

    errors = error_magnitudes(np.random.default_rng(0))
    nonzero = errors[errors != 0]
    print(
        f"absolute error median: {np.median(errors):.0f} over all, "
        f"{np.median(nonzero):.0f} over wrong dots"
    )
    assert np.count_nonzero(errors) == 1355
    assert np.median(errors) == 2488 and np.median(nonzero) == 5335
    print("all checks passed")
