"""Chapter 17, Listing 17.2: measure probability mass lost to UINT8 softmax."""
import numpy as np


def main():
    prob = np.r_[0.77, np.full(4095, 0.23 / 4095)]
    code = np.rint(prob * 256).astype(np.uint8)
    reconstructed = code / 256
    lost = 1.0 - reconstructed.sum()
    print(f"nonzero codes: {(code > 0).sum()}")
    print(
        f"retained mass: {reconstructed.sum():.6f}; "
        f"lost mass: {lost:.6f}"
    )
    assert (code > 0).sum() == 1
    assert np.isclose(reconstructed.sum(), 197 / 256)
    assert np.isclose(lost, 1 - 197 / 256)


if __name__ == "__main__":
    main()
