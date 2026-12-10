"""Chapter 10, "The Numerical Effect of Folding": unfused versus folded BN, swept over
every accumulator value.

One channel of the running block's Linear1 (S_acc = 0.000237) is followed by a BN that acts
as the affine map 0.8 z - 1.5. The unfused path requantizes Linear1 to INT8 at S = 0.0891 and
lets a separate BN operator requantize to INT8 at S = 0.0625; the folded path rounds once, at
S = 0.0625. Sweeping A = 0 .. 47,745 (where the intermediate INT8 tensor does not clip)
reproduces the chapter's numbers: the paths disagree on 28.7% of values, always by one code,
and the RMS error is 0.0181 folded versus 0.0274 unfused, matching the S^2/12 model.
"""
import math

import numpy as np

S_ACC = 0.000237          # Linear1 accumulator scale
S_MID = 0.0891            # unfused intermediate (Linear1 output) scale, INT8, Z = 0
S_OUT = 0.0625            # BN output scale, INT8, Z = 0
BN_GAIN, BN_SHIFT = 0.8, -1.5


def quantize(r, S, q_min=-128, q_max=127):
    """Symmetric INT8 quantization with round-half-to-even."""
    return np.clip(np.rint(r / S), q_min, q_max)


def bn(z):
    return BN_GAIN * z + BN_SHIFT


def folded_path(acc):
    """Linear1 already contains the BN: one boundary, straight to S_OUT."""
    return quantize(bn(acc * S_ACC), S_OUT)


def unfused_path(acc):
    """Boundary B1 to S_MID, then a separate BN operator that requantizes to S_OUT."""
    q_mid = quantize(acc * S_ACC, S_MID)
    return quantize(bn(q_mid * S_MID), S_OUT)


def trace(acc):
    r = acc * S_ACC
    q_mid = quantize(r, S_MID)
    print(f"A = {acc}: real {r:.4f} -> BN {bn(r):.4f}; folded {bn(r) / S_OUT:.2f} -> "
          f"{folded_path(acc):.0f}; unfused B1 code {q_mid:.0f} ({q_mid * S_MID:.4f}) -> "
          f"BN {bn(q_mid * S_MID):.4f} -> {bn(q_mid * S_MID) / S_OUT:.2f} -> "
          f"{unfused_path(acc):.0f}")
    return int(folded_path(acc)), int(unfused_path(acc))


def sweep():
    acc_max = int(127 * S_MID / S_ACC)      # last accumulator before the INT8 intermediate clips
    acc = np.arange(0, acc_max + 1)
    ref = bn(acc * S_ACC)
    fol, unf = folded_path(acc), unfused_path(acc)
    diff = unf - fol
    rms_fol = math.sqrt(np.mean((fol * S_OUT - ref) ** 2))
    rms_unf = math.sqrt(np.mean((unf * S_OUT - ref) ** 2))
    theory_fol = S_OUT / math.sqrt(12)
    theory_unf = math.sqrt((S_OUT**2 + (BN_GAIN * S_MID) ** 2) / 12)
    return acc_max, np.mean(diff != 0), np.abs(diff).max(), rms_fol, rms_unf, theory_fol, theory_unf


if __name__ == "__main__":
    assert trace(47_382) == (120, 120)      # both paths give 120
    assert trace(47_303) == (119, 120)      # collision at B1: one code apart

    acc_max, frac, max_d, rms_fol, rms_unf, th_fol, th_unf = sweep()
    print(f"sweep A = 0..{acc_max}: disagree on {100 * frac:.1f}% (max {max_d:.0f} code)")
    print(f"RMS folded {rms_fol:.4f} (theory {th_fol:.4f}), "
          f"unfused {rms_unf:.4f} (theory {th_unf:.4f})")
    assert acc_max == 47_745
    assert abs(frac - 0.287) < 0.0005 and max_d == 1
    assert round(rms_fol, 4) == 0.0181 and round(th_fol, 4) == 0.0180
    assert round(rms_unf, 4) == 0.0274 and round(th_unf, 4) == 0.0274
    print("all checks passed")
