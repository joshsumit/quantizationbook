"""Chapter 24, Listing 24.2: estimate accuracy uncertainty and flip counts."""

from math import ceil, sqrt

from scipy.stats import binomtest


def main() -> None:
    accuracy = 0.8
    gsm8k_margin = 1.96 * sqrt(accuracy * (1 - accuracy) / 1319)
    mmlu_margin = 1.96 * sqrt(accuracy * (1 - accuracy) / 14000)
    n_per_model = ceil(
        2 * accuracy * (1 - accuracy) * (1.96 + 0.84) ** 2 / 0.01**2
    )
    flips = round(0.03 * 14000)
    paired_p = binomtest(154, n=420, p=0.5).pvalue

    print(f"GSM8K 95% margin: {100 * gsm8k_margin:.2f} pp")
    print(f"MMLU 95% margin: {100 * mmlu_margin:.2f} pp")
    print(f"items per model for 1 pp: {n_per_model}")
    print(f"changed answers at 3%: {flips}")
    print(f"paired McNemar p-value: {paired_p:.2g}")
    assert round(100 * gsm8k_margin, 2) == 2.16
    assert round(100 * mmlu_margin, 2) == 0.66
    assert n_per_model == 25088 and flips == 420
    assert abs(paired_p - 5.1085e-8) < 1e-11


if __name__ == "__main__":
    main()
