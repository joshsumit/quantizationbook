"""Chapter 2, Listing 2.2 -- five rounding modes applied to the same inputs.

RNE, round-half-away-from-zero, truncation, floor and stochastic rounding in
NumPy. The demo reproduces the rounding table of Chapter 2 and checks the bias
claims: RNE and stochastic rounding are unbiased, half-away pushes ties
outward, truncation shrinks magnitudes and floor shifts values down by half a
step on average.
"""
import numpy as np


def round_rne(x):
    return np.rint(x)                                  # round half to even


def round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)      # round half away from zero


def round_trunc(x):
    return np.trunc(x)                                 # toward zero (C cast)


def round_floor(x):
    return np.floor(x)                                 # toward minus infinity


def round_stochastic(x, rng):
    return np.floor(x + rng.random(np.shape(x)))       # up with probability = fraction


def main():
    x = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.6])
    rng = np.random.default_rng(0)

    rne, away = round_rne(x), round_half_away(x)
    trunc, floor = round_trunc(x), round_floor(x)
    stoch = round_stochastic(x, rng)
    for name, r in [("rne", rne), ("away", away), ("trunc", trunc),
                    ("floor", floor), ("stoch", stoch)]:
        print(f"{name:6s}", r)

    # Columns of the Chapter 2 rounding table (array_equal ignores the sign of zero).
    assert np.array_equal(rne, [-2, -2, -0.0, 0, 2, 2, 3])
    assert np.array_equal(away, [-3, -2, -1, 1, 2, 3, 3])
    assert np.array_equal(trunc, [-2, -1, -0.0, 0, 1, 2, 2])
    assert np.array_equal(floor, [-3, -2, -1, 0, 1, 2, 2])
    # The book prints RNE of -0.5 as -0: np.rint keeps the sign of zero.
    assert np.signbit(rne[2])
    # Stochastic rounding always lands on one of the two neighbours.
    assert np.all((stoch == np.floor(x)) | (stoch == np.ceil(x)))

    # Bias on uniformly spread values (and on ties alone).
    u = np.random.default_rng(1).uniform(-8, 8, 1_000_000)
    ties = np.arange(-8, 8) + 0.5
    bias = {
        "rne (ties)": np.mean(round_rne(ties) - ties),
        "away (ties, |r|-|x|)": np.mean(np.abs(round_half_away(ties)) - np.abs(ties)),
        "trunc (|r|-|x|)": np.mean(np.abs(round_trunc(u)) - np.abs(u)),
        "floor": np.mean(round_floor(u) - u),
        "stochastic": np.mean(round_stochastic(u, np.random.default_rng(2)) - u),
    }
    print()
    for name, b in bias.items():
        print(f"mean error {name:22s} {b:+.4f}")
    assert bias["rne (ties)"] == 0.0
    assert bias["away (ties, |r|-|x|)"] == 0.5
    assert abs(bias["trunc (|r|-|x|)"] + 0.5) < 0.01
    assert abs(bias["floor"] + 0.5) < 0.01
    assert abs(bias["stochastic"]) < 0.01

    # Python's built-in round is RNE too, as the chapter states.
    assert [round(v) for v in (0.5, 1.5, 2.5)] == [0, 2, 2]
    print("All checks passed.")


if __name__ == "__main__":
    main()
