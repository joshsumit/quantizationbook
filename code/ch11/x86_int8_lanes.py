"""Chapter 11, Listing 11.1: the INT16 saturation of vpmaddubsw and the exact INT32
accumulation of vpdpbusd (AVX-512 VNNI), emulated one lane at a time.

The demo reproduces the listing's four results, shows why PyTorch's 7-bit `reduce_range`
activations avoid saturation, and runs the full pre-VNNI sequence (vpmaddubsw -> vpmaddwd
with ones -> vpaddd) against vpdpbusd on random dot products.
"""
import numpy as np

INT16_MIN, INT16_MAX = -32768, 32767


def vpmaddubsw(a_u8, b_s8):
    """Emulate one int16 lane: a0*b0 + a1*b1 with signed saturation to int16."""
    s = int(a_u8[0]) * int(b_s8[0]) + int(a_u8[1]) * int(b_s8[1])
    return max(-32768, min(32767, s)), s


def vpdpbusd(acc_s32, a_u8, b_s8):
    """Emulate one int32 lane of VNNI: acc + sum of four u8*s8 products, no saturation."""
    return acc_s32 + sum(int(a) * int(b) for a, b in zip(a_u8, b_s8))


def dot_pre_vnni(a_u8, b_s8):
    """vpmaddubsw on pairs, then vpmaddwd against ones (pairs of int16 -> int32), then vpaddd."""
    pairs = [vpmaddubsw(a_u8[i:i + 2], b_s8[i:i + 2])[0] for i in range(0, len(a_u8), 2)]
    return sum(pairs)          # the int16 -> int32 widening and the adds are exact


def dot_vnni(a_u8, b_s8):
    acc = 0
    for i in range(0, len(a_u8), 4):
        acc = vpdpbusd(acc, a_u8[i:i + 4], b_s8[i:i + 4])
    return acc


def saturation_rate(rng, a_max, trials=2000, K=64):
    """Fraction of K-long u8 x s8 dot products that the pre-VNNI sequence gets wrong."""
    wrong = 0
    for _ in range(trials):
        a = rng.integers(0, a_max + 1, K)
        b = rng.integers(-128, 128, K)
        exact = int(np.dot(a.astype(np.int64), b))
        assert dot_vnni(a, b) == exact                    # VNNI is exact in INT32
        wrong += dot_pre_vnni(a, b) != exact
    return wrong / trials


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

    # 7-bit activations [0, 127]: the worst pair sums are 32,258 and -32,512; both fit.
    worst_pos = 2 * 127 * 127
    worst_neg = 2 * 127 * -128
    assert worst_pos == 32258 and worst_neg == -32512
    assert INT16_MIN <= worst_neg and worst_pos <= INT16_MAX

    rng = np.random.default_rng(0)
    rate8 = saturation_rate(rng, a_max=255)
    rate7 = saturation_rate(rng, a_max=127)
    print(f"K = 64 random dot products wrong after vpmaddubsw: "
          f"8-bit activations {100 * rate8:.1f}%, 7-bit activations {100 * rate7:.1f}%")
    assert rate8 > 0 and rate7 == 0
    print("all checks passed")
