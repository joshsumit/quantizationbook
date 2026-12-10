"""Chapter 23, Listing 23.1: bound an expert's calibration-matrix rank."""

import numpy as np


def main() -> None:
    counts = np.array([320, 224, 160, 128, 96, 64, 24, 8])
    features = 4096
    starved_rows = int(counts[-1])
    rng = np.random.default_rng(23)
    inputs = rng.standard_normal((starved_rows, features))
    rank = np.linalg.matrix_rank(inputs)

    print(
        f"assignments={counts.sum()}, rank={rank}, "
        f"nullity={features - rank}"
    )
    assert counts.sum() == 512 * 2
    assert rank <= starved_rows
    assert features - rank >= features - starved_rows


if __name__ == "__main__":
    main()
