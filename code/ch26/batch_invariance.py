"""Chapter 26, Listing 26.8: an illustrative split-K reduction-order check.

The batch-size branch represents two possible kernel reduction orders; it is
not a model of TensorRT's scheduler or a measured vendor-runtime result.
"""

import numpy as np


def reduce_partials(partials, order):
    total = np.float32(0)
    for index in order:
        total = np.float32(total + partials[index])
    return total


def same_prompt_logit(batch_size):
    partials = np.array([1e8, 100.0, -1e8], dtype=np.float32)
    order = (0, 1, 2) if batch_size == 1 else (0, 2, 1)
    return reduce_partials(partials, order)


def self_test():
    batch_1 = same_prompt_logit(1)
    batch_64 = same_prompt_logit(64)
    assert batch_1 == np.float32(96)
    assert batch_64 == np.float32(100)
    print(f"same synthetic logit: batch 1={batch_1}, batch 64={batch_64}")


if __name__ == "__main__":
    self_test()
