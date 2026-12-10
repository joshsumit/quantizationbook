"""Chapter 1, Listing 1.2 -- decode ridge points and batch-size crossover.

Computes ridge points from vendor peak specifications and the H100 batch
where weight-only decode reaches the dense FP16 compute roof.
"""


GPUS = {
    "H100": (989.5, 1979, 3.35),
    "B200": (2250, 4500, 8.0),
}


def crossover_batch(bytes_per_weight, peak_tflops, bandwidth_tbs):
    """Batch size where decode arithmetic intensity reaches the ridge."""
    ridge = peak_tflops / bandwidth_tbs
    return ridge * bytes_per_weight / 2


def main():
    ridge_values = {}
    for name, (fp16, fp8, bandwidth) in GPUS.items():
        ridge_values[name] = (
            int(fp16 / bandwidth + 0.5),
            int(fp8 / bandwidth + 0.5),
        )
        print(f"{name}: FP16 ridge {ridge_values[name][0]}, "
              f"FP8 ridge {ridge_values[name][1]} FLOP/byte")
    assert ridge_values == {"H100": (295, 591), "B200": (281, 563)}

    expected = {"W16A16": 295, "W8A16": 148, "W4A16": 74}
    sizes = [("W16A16", 2), ("W8A16", 1), ("W4A16", 0.5)]
    for name, bytes_per_weight in sizes:
        batch = crossover_batch(bytes_per_weight, 989.5, 3.35)
        print(f"{name}: memory-bound below batch {batch:.0f}")
        assert round(batch) == expected[name]
    print("All checks passed.")


if __name__ == "__main__":
    main()
