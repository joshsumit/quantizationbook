"""Chapter 14, Listing 14.4: the two-weight QAT toy of Section 'What QAT
Optimizes'.

A neuron y = w1*x1 + w2*x2 + b with float weights (0.26, 0.33), bias 0.05 and
an illustrative step S = 0.1 is trained with the straight-through estimator
(STE) to match its own float outputs on four inputs. The bias stays in float.

The demo reproduces every number in the section:
- Table 14.2: the loss of round-to-nearest, of round-to-nearest plus bias
  correction, and of the best codes with a re-fitted bias;
- one full-batch STE step at learning rate 0.1;
- 2000 steps of plain STE with a cosine learning rate (oscillation);
- the same run with iterative freezing (Nagel et al., 2022), reporting
  latent nearest-code transitions separately from forward codes;
- the contrast case that freezes a weight at its *current* code instead.

Run: python3 code/ch14/qat_toy.py
"""

from collections import Counter
from itertools import product

import numpy as np

X = np.array([[1.0, 0.9], [0.8, 1.0], [1.2, 0.7], [0.9, 1.1]])
W_FLOAT = np.array([0.26, 0.33])
B_FLOAT = 0.05
S = 0.1
TARGET = X @ W_FLOAT + B_FLOAT          # the float neuron's outputs


def loss(codes, b):
    err = X @ (np.asarray(codes) * S) + b - TARGET
    return np.mean(err ** 2)


def refit_bias(codes):
    """Bias that minimizes the loss for fixed codes: cancel the mean error."""
    return B_FLOAT - np.mean(X @ (np.asarray(codes) * S) + B_FLOAT - TARGET)


def gradients(w_hat, b):
    """dL/dw_hat and dL/db for the mean squared error over the four inputs."""
    err = X @ w_hat + b - TARGET
    return X.T @ (2 * err / len(X)), np.sum(2 * err / len(X))


def train_ste(steps=2000, lr0=0.1, freeze_at=None, freeze_to="ema"):
    w, b = W_FLOAT.copy(), B_FLOAT
    code = np.rint(w / S)                        # code used in the forward
    frozen = np.zeros(2, bool)
    flip_freq, code_ema = np.zeros(2), code.copy()
    history = []
    candidate_history = []
    candidate_flips = 0
    last_candidate = code.copy()
    for k in range(steps):
        lr = lr0 * 0.5 * (1 + np.cos(np.pi * k / steps))   # cosine to 0
        g_w, g_b = gradients(code * S, b)        # forward on the grid
        w = np.where(frozen, w, w - lr * g_w)    # STE: apply dL/dw_hat to w
        b -= lr * g_b
        latent_code = np.rint(w / S)
        proposed = np.where(frozen, code, latent_code)
        candidate_flips += int(np.count_nonzero(
            (latent_code != last_candidate) & ~frozen
        ))
        flip_freq = 0.1 * (proposed != code) + 0.9 * flip_freq
        code_ema = 0.1 * proposed + 0.9 * code_ema
        if freeze_at is not None:                # iterative freezing
            hit = (flip_freq > freeze_at) & ~frozen
            pick = np.rint(code_ema) if freeze_to == "ema" else proposed
            code, frozen = np.where(hit, pick, proposed), frozen | hit
        else:
            code = proposed
        candidate_history.append(tuple(int(c) for c in latent_code))
        last_candidate = latent_code.copy()
        history.append(tuple(int(c) for c in code))
    return history[-1], b, history, candidate_history, candidate_flips


def count_flips(history, start=(3, 3)):
    """Count per-weight code transitions in the supplied trajectory."""
    path = [start] + history
    return sum(a != c for p, q in zip(path, path[1:]) for a, c in zip(p, q))


if __name__ == "__main__":
    # Table 14.2
    rtn = (3, 3)
    best = min(
        product(range(5), repeat=2),
        key=lambda c: loss(c, refit_bias(c)),
    )
    print(f"RTN (3,3), b=0.05:            loss {loss(rtn, 0.05):.3e}")
    print(f"RTN + bias corr, b={refit_bias(rtn):.5f}: loss "
          f"{loss(rtn, refit_bias(rtn)):.3e}")
    print(f"best {best}, b={refit_bias(best):.5f}:     loss "
          f"{loss(best, refit_bias(best)):.3e}")
    assert best == (2, 3)
    assert abs(loss(rtn, 0.05) - 2.2775e-4) < 1e-9
    assert abs(refit_bias(rtn) - 0.03875) < 1e-12
    assert abs(loss(rtn, refit_bias(rtn)) - 1.011875e-4) < 1e-10
    assert abs(refit_bias(best) - 0.13625) < 1e-12
    assert abs(loss(best, refit_bias(best)) - 2.86875e-5) < 1e-10
    assert abs(loss((3, 4), refit_bias((3, 4))) - 3.36875e-5) < 1e-10

    # One STE step from the PTQ point
    err = X @ (np.array(rtn) * S) + B_FLOAT - TARGET
    g_w, g_b = gradients(np.array(rtn) * S, B_FLOAT)
    w1, b1 = W_FLOAT - 0.1 * g_w, B_FLOAT - 0.1 * g_b
    print(f"errors {np.round(err, 4)}, dL/dw_hat {g_w}, dL/db {g_b:.4f}")
    print(f"after one step: w {w1}, b {b1:.5f}, codes {np.rint(w1 / S)}, "
          f"loss {loss(np.rint(w1 / S), b1):.3e}")
    assert np.allclose(err, [0.013, 0.002, 0.027, 0.003])
    assert np.allclose(g_w, [0.02485, 0.01795]) and abs(g_b - 0.0225) < 1e-12
    assert np.allclose(w1, [0.257515, 0.328205]) and abs(b1 - 0.04775) < 1e-12
    assert abs(loss(rtn, b1) - 1.821875e-4) < 1e-10

    # Plain STE: oscillation
    codes, b, history, candidates, total_flips = train_ste()
    flips, visited = count_flips(candidates), Counter(history)
    print(f"plain STE: end {codes}, b {b:.4f}, loss {loss(codes, b):.3e}, "
          f"{flips} code flips, steps per code pair {dict(visited)}")
    assert codes == (3, 3) and flips == 2558
    assert visited == {(2, 3): 780, (3, 3): 721, (3, 4): 499}
    assert abs(loss(codes, b) - 3.42e-4) < 0.01e-4

    # Iterative freezing to the rounded EMA code: robust to the threshold
    for th in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
        c, b, _, _, _ = train_ste(freeze_at=th)
        assert c == (3, 3) and abs(b - 0.03875) < 1e-6
    codes, b, history, candidates, total_flips = train_ste(freeze_at=0.02)
    flips = count_flips(candidates)
    committed = count_flips(history)
    print(f"freeze (f > 0.02, rounded EMA): end {codes}, b {b:.5f}, "
          f"loss {loss(codes, b):.3e}, {flips} candidate flips, "
          f"{committed} forward-code flips")
    assert flips == total_flips == 2 and committed == 0
    assert abs(loss(codes, b) - 1.011875e-4) < 1e-9

    # Freezing at the current code instead: the outcome depends on timing
    ends = {th: train_ste(freeze_at=th, freeze_to="current")[0]
            for th in (0.02, 0.1, 0.4)}
    print(f"freeze at current code, threshold -> end codes: {ends}")
    assert ends == {0.02: (2, 4), 0.1: (3, 3), 0.4: (2, 3)}
    print("Chapter 14 QAT toy checks passed.")
