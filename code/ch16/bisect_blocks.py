"""Chapter 16, Listing 16.2: bisection by block on the end-to-end metric.

`bisect_blocks` quantizes the first half of the current block range alone,
then the second half, and recurses into the half whose quantization exceeds
the tolerance. It stops when neither half fails alone, which signals an
interaction or accumulation effect.

The demo runs three scenarios on 32 blocks with a stand-in metric (each
quantized block costs a known number of points):
1. one faulty block -> found exactly, within the chapter's bound of 10
   evaluations for 32 blocks;
2. two blocks that fail only together -> the search stops at the range that
   holds both;
3. many small drops (Cumulative Rounding Noise) -> the search stops at once
   and returns every block.

Run: python3 code/ch16/bisect_blocks.py
"""


def bisect_blocks(blocks, quantize_only, evaluate, baseline, tol):
    """Narrow down the block range whose quantization alone exceeds tol.

    quantize_only(subset) quantizes exactly `subset` and leaves the rest float.
    Returns the smallest range found; if neither half fails alone, returns the
    range whose halves fail only together (a cumulative effect).
    """
    lo, hi = 0, len(blocks)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        quantize_only(blocks[lo:mid])
        if baseline - evaluate() > tol:
            hi = mid
            continue
        quantize_only(blocks[mid:hi])
        if baseline - evaluate() > tol:
            lo = mid
            continue
        break                       # neither half alone: interaction or accumulation
    return blocks[lo:hi]


class StandInModel:
    """End-to-end metric = baseline - sum of the quantized blocks' drops."""

    def __init__(self, drops, baseline=76.0):
        self.drops, self.baseline = drops, baseline
        self.quantized, self.evaluations = set(), 0

    def quantize_only(self, subset):
        self.quantized = set(subset)

    def evaluate(self):
        self.evaluations += 1
        return self.baseline - sum(self.drops[b] for b in self.quantized)


def run(drops, tol=1.0):
    model = StandInModel(drops)
    blocks = list(range(len(drops)))
    found = bisect_blocks(blocks, model.quantize_only, model.evaluate, model.baseline, tol)
    return found, model.evaluations


if __name__ == "__main__":
    n = 32

    # 1. One faulty block among healthy ones.
    drops = [0.01] * n
    drops[21] = 3.0
    found, evals = run(drops)
    print(f"one faulty block:     found {found} in {evals} evaluations")
    assert found == [21] and evals <= 10

    # Worst case for the evaluation count: every halving tests both halves.
    for faulty in range(n):
        drops = [0.0] * n
        drops[faulty] = 3.0
        found, evals = run(drops)
        assert found == [faulty] and evals <= 2 * 5     # log2(32) = 5 halvings

    # 2. Two blocks that exceed the tolerance only together.
    drops = [0.0] * n
    drops[7] = drops[11] = 0.6
    found, evals = run(drops)
    print(f"interaction (7, 11):  stopped at blocks {found[0]}..{found[-1]} "
          f"after {evals} evaluations")
    assert found == list(range(0, 16)) and 7 in found and 11 in found

    # 3. Cumulative Rounding Noise: every block costs a little.
    drops = [0.05] * n
    found, evals = run(drops)
    print(f"cumulative noise:     stopped at blocks {found[0]}..{found[-1]} "
          f"after {evals} evaluations")
    assert found == list(range(n)) and evals == 2
    print("Chapter 16 bisection checks passed.")
