# Chapter 21: GPTQ, AWQ, and Output-Aware Weight Rounding

Chapter 20 fixed the storage side of 4-bit weights: the INT4 grid, group-wise scales, packing, and the fused kernels that consume them. It ended with a weakness. Round-to-nearest gives every weight the closest code on its group's grid, and that choice ignores the activations the weight will multiply. At 8 bits the grid is finer; at 4 bits and below, aligned errors on high-energy channels can dominate the layer's output error.

This chapter replaces per-weight rounding with rounding that targets the layer's output. It extends the round-to-nearest baseline to group scales, states the layer-wise reconstruction objective, explains through the Optimal Brain Surgeon idea why the matrix \\(X^\top X\\) measures sensitivity, and then develops the two methods that dominate practice. GPTQ chooses codes one column at a time and pushes each rounding error onto the columns not yet quantized. AWQ rescales input channels so that the channels carrying large activations get finer effective steps. Both run offline on a small calibration set and produce ordinary group-wise INT4 checkpoints, so the kernels of Chapter 20 run them unchanged. After reading the chapter you will be able to run both algorithms by hand on a small example, explain their hyperparameters, and choose between them.

## Round-to-Nearest and Its Blind Spot

Chapter 13 defined round-to-nearest (RTN): each weight takes the nearest code under its scale, which minimizes the error of every weight in isolation. The 4-bit form used here changes only the scale: each group of \\(g\\) input columns gets its own scale from its absmax (or its minimum and maximum), with the INT4 conventions of Chapter 20, and every weight in the group rounds to the nearest code on that grid. RTN needs no data, runs in seconds, and is the baseline against which every method in this chapter is measured.

The layer, however, is judged by its output. With the matrix convention of Appendix C, a linear layer computes \\(Y = XW^\top\\), where \\(X\\) has shape [tokens, in] and \\(W\\) has shape [out, in]. For one output channel with weight row \\(w\\) and quantized row \\(\hat w\\), write the weight error as \\(\Delta = \hat w - w\\). The output error over all tokens is the vector \\(X\Delta\\), and its squared norm is

\\[
\lVert X\Delta \rVert^2 = \Delta^\top \left(X^\top X\right) \Delta .
\\]

The matrix \\(X^\top X\\) has shape [in, in]. Its diagonal entry \\(k\\) is the total energy \\(\sum_t x_{tk}^2\\) of input channel \\(k\\) over the calibration tokens: an error on a weight in a loud channel costs more than the same error in a quiet one. Its off-diagonal entries measure how strongly two channels move together. When channels \\(j\\) and \\(k\\) are positively correlated, an error \\(+\epsilon\\) on \\(w_j\\) can be partly canceled by an error \\(-\epsilon\\) on \\(w_k\\). RTN uses neither fact. Output-aware methods use one or both.

## The Layer-Wise Reconstruction Objective

GPTQ and AWQ both solve, layer by layer, the problem

\\[
\min_{\hat W} \; \lVert X W^\top - X \hat W^\top \rVert_F^2 ,
\\]

where every row of \\(\hat W\\) must lie on its quantization grid and \\(X\\) holds the layer's inputs on a calibration set. The objective separates into one quadratic per output row, and all rows share the same matrix \\(X^\top X\\). The GPTQ literature calls \\(H = 2X^\top X\\) the Hessian. It is the matrix of second derivatives of this layer-wise reconstruction error with respect to one row of weights, and because the objective is quadratic, the second-order expansion is exact. The factor 2 comes from differentiating a square and cancels in every update rule. For the 4096-wide inputs of the running example, \\(H\\) is a 4096 × 4096 matrix, 64 MiB in FP32. For the down projection, whose input is the 14,336-wide MLP hidden state, \\(H\\) occupies 784 MiB.

This Hessian differs from the one in Chapter 15, where HAWQ uses the Hessian of the task loss with respect to a layer's weights to rank whole layers by sensitivity. The task-loss Hessian needs labels and backpropagation and is only estimated through its trace; the reconstruction Hessian needs only the layer's inputs, is known exactly, and drives the rounding of individual weights. AdaRound (Chapter 13) minimizes the same reconstruction objective by gradient descent on a rounding mask.

The problem is a constrained integer least-squares problem, and solving it exactly is intractable for rows of thousands of weights. The methods in this chapter are efficient approximations.

## The Optimal Brain Surgeon Intuition

Optimal Brain Surgeon (OBS) is a 1990s pruning method that answers a narrow question exactly: if one weight is forced to a given value, how should the remaining weights change to keep the quadratic loss as small as possible? GPTQ applies the same answer to quantization, where "forced to a given value" means "rounded to the grid". In this section \\(j\\) indexes the weight being fixed, the same index GPTQ uses for its columns.

Fix weight \\(j\\) to its grid value and define \\(e = w_j - \hat w_j\\). The
chapter's weight error convention is \\(\Delta_j = \hat w_j - w_j\\), so
\\(e=-\Delta_j\\). The best change \\(\delta\\) to the current weights must satisfy
\\(\delta_j=-e\\). Minimize the quadratic loss increase
\\(\tfrac12\delta^\top H\delta\\) subject to that constraint. Its Lagrangian is
\\(\tfrac12\delta^\top H\delta + \lambda(\delta_j+e)\\), whose derivative gives
\\(H\delta+\lambda e_j=0\\), and therefore

\\[
\delta = -\lambda H^{-1}e_j,\qquad
\lambda = \frac{e}{[H^{-1}]_{jj}},\qquad
\delta = -\frac{e}{[H^{-1}]_{jj}}H^{-1}_{:,j}.
\\]

Substituting this solution into the quadratic gives the loss increase
\\(\tfrac12\delta^\top H\delta=e^2/(2[H^{-1}]_{jj})\\). The column
\\(H^{-1}_{:,j}\\) encodes how the other weights can imitate weight \\(j\\): if
two input channels are nearly collinear, the inverse Hessian has a large entry
linking them, and the update moves the partner weight to absorb the error. After
the update, weight \\(j\\) leaves the free set, and the inverse Hessian of the
remaining weights follows from one rank-one correction (the Schur complement),

\\[
H^{-1} \leftarrow H^{-1} - \frac{H^{-1}_{:,j} \, H^{-1}_{j,:}}{[H^{-1}]_{jj}} .
\\]

The original OBS and its quantization variant, Optimal Brain Quantization (OBQ), choose the next weight greedily by smallest loss increase, separately for every row. That costs too much for billion-parameter models. GPTQ makes the method practical.

## GPTQ

GPTQ quantizes the columns of \\(W\\) in one fixed order for all rows at once. Because the order no longer depends on the row, the inverse-Hessian sequence is the same for every row, and GPTQ computes it once per layer. Processing column \\(j\\) takes three steps for the whole matrix:

1. Quantize column \\(j\\) of every row with the group scale in force.
2. Compute each row's error \\(e = w_j - \hat w_j\\).
3. Update the not-yet-quantized columns \\(j + 1, \dots\\) of every row with the OBS rule.

The Schur-complement downdate explains GPTQ's Cholesky-row update. Factor
\\(H^{-1}=U^\top U\\), where \\(U\\) is upper triangular. Eliminating the
already-quantized columns leaves the Schur complement represented by the
trailing factor \\(U_{j:,j:}\\). Its first row gives the conditional ratios
\\(U_{jk}/U_{jj}\\) for the remaining columns, so the exact compensation
\\(-e[H^{-1}]_{jk}/[H^{-1}]_{jj}\\) becomes \\(-eU_{jk}/U_{jj}\\). GPTQ computes
\\(U\\) once and updates with
\\(W_{:,j+1:} \mathrel{-}= (e/U_{jj})U_{j,j+1:}\\). Each choice narrows the
remaining correction directions, so column order affects the result. A 2025
analysis proves that GPTQ run back-to-front is mathematically identical to
Babai's nearest-plane algorithm on the lattice induced by the layer Hessian;
the practical forward sweep here is not that ordering.

### Worked Example: Error Compensation

This example shows GPTQ reducing output error on a single row where RTN leaves all errors with the same sign. Take an illustrative row of three weights on a fixed grid with step \\(S = 0.1\\) (symmetric INT4, codes −7 to 7):

\\[
w = [0.37,\; 0.56,\; -0.22],
\\]

and four calibration input vectors (the rows of \\(X\\)), in which channels 0 and 1 are strongly correlated:

\\[
X = \begin{bmatrix} 1.0 & 0.8 & 0.1 \\\\ 0.9 & 1.0 & -0.2 \\\\ 1.1 & 0.9 & 0.3 \\\\ 0.2 & -0.1 & 1.0 \end{bmatrix}, \qquad
H = 2X^\top X = \begin{bmatrix} 6.12 & 5.34 & 0.90 \\\\ 5.34 & 4.92 & 0.10 \\\\ 0.90 & 0.10 & 2.28 \end{bmatrix}.
\\]

The exact outputs are \\(Xw = [0.796,\ 0.937,\ 0.845,\ -0.202]\\).

**RTN.** Rounding each weight gives \\(\hat w = [0.4,\ 0.6,\ -0.2]\\). The outputs become \\([0.86,\ 1.00,\ 0.92,\ -0.18]\\), so the output errors are \\([+0.064,\ +0.063,\ +0.075,\ +0.022]\\), with a sum of squares of 0.014174. Both of the first two weights rounded up, and because their channels rise and fall together, their errors add.

**GPTQ, column 0.** The inverse Hessian is

\\[
H^{-1} = \begin{bmatrix} 20.3425 & -21.9354 & -7.0679 \\\\ -21.9354 & 23.8565 & 7.6124 \\\\ -7.0679 & 7.6124 & 2.8947 \end{bmatrix}.
\\]

Weight 0 rounds from 0.37 to 0.4, so \\(e = -0.03\\). The update multiplies column 0 of \\(H^{-1}\\) by \\(-e/[H^{-1}]_{00} = 0.03/20.3425 = 0.0014747\\), giving \\(\delta = [0.0300,\ -0.0323,\ -0.0104]\\). The first entry moves weight 0 onto its code; the others adjust the free weights to \\(w_1 = 0.5277\\) and \\(w_2 = -0.2304\\). The large negative entry linking channels 0 and 1 means "lower weight 1 to offset the rise in weight 0".

**GPTQ, column 1.** After the downdate, the inverse Hessian of the two free weights is \\(\begin{bmatrix} 0.2034 & -0.0089 \\\\ -0.0089 & 0.4390 \end{bmatrix}\\), which equals the inverse of \\(H\\) restricted to channels 1 and 2. Weight 1 now rounds from 0.5277 to 0.5, so \\(e = 0.0277\\). The update to weight 2 is \\(-(0.0277/0.2034) \times (-0.0089) = +0.0012\\), giving \\(w_2 = -0.2292\\).

**GPTQ, column 2.** Weight 2 rounds from −0.2292 to −0.2.

The result is \\(\hat w = [0.4,\ 0.5,\ -0.2]\\). The outputs become \\([0.78,\ 0.90,\ 0.83,\ -0.17]\\), with errors \\([-0.016,\ -0.037,\ -0.015,\ +0.032]\\) and a sum of squares of 0.002874, 4.9 times smaller than RTN.

| Method | \\(\hat w\\) | Sum of \\(\lvert\Delta\rvert\\) in weight space | Output sum of squared errors |
|---|---|---|---|
| RTN | [0.4, 0.6, −0.2] | 0.09 | 0.014174 |
| GPTQ | [0.4, 0.5, −0.2] | 0.11 | 0.002874 |

*Table 21.1 — Weight-space and output-space errors for the illustrative GPTQ sweep.*

Table 21.1 contrasts weight error with the output objective that GPTQ minimizes.
GPTQ rounded 0.56 down to 0.5, the farther code, and its weights sit farther from the originals than RTN's. The output error is nearly five times smaller because the errors on the correlated channels now point in opposite directions. The lesson: the best code for a weight depends on the codes chosen for the weights that share its inputs, and the inverse Hessian is the bookkeeping that tracks this.

### Lazy Batch Updates

Updating all remaining columns after every single column makes GPTQ memory-bound: each step touches the whole trailing matrix for a rank-one change. GPTQ therefore processes columns in blocks of \\(B = 128\\). Within a block it applies the updates only to the block's own columns and accumulates the block's errors. When the block finishes, one matrix multiply applies the accumulated update to all columns to the right. The arithmetic is identical; the trailing update becomes a GEMM that runs at tensor-core speed.

<img src="diagrams/ch21_fig_1.svg" alt="GPTQ block-wise column sweep with local updates and a batched trailing-matrix update." style="width:100%; height:auto; display:block;" />
*Figure 21.1 — GPTQ lazy batch updates. Rank-one updates stay inside the current 128-column block; the trailing columns receive one batched update when the block completes.*

Figure 21.1 shows how the block sweep turns many trailing rank-one updates into
one matrix multiplication.

### Damping

\\(H\\) is singular or badly conditioned whenever an input channel is always zero, two channels are exactly collinear, or the calibration set holds fewer tokens than the layer has input channels. The Cholesky factorization then fails or produces huge updates. GPTQ adds a small multiple of the identity before inverting, \\(H \leftarrow H + \lambda I\\) with \\(\lambda = 0.01 \cdot \mathrm{mean}(\mathrm{diag}(H))\\) by default. Damping limits how far an error can be pushed onto other weights. Raising it toward 0.1 trades a little reconstruction quality for stability when calibration data is scarce.

### Act-Order

GPTQ's quality depends on the column order. Columns quantized early have many free columns to absorb their error; the last columns have none. Act-order (the `desc_act` option in many toolkits) sorts columns by decreasing \\(H_{kk}\\), the energy of the input channel, so that the weights on the loudest channels are quantized first, while the most freedom remains to compensate for them. On 3-bit and small-group configurations it gives a measurable gain.

Act-order interacts with group-wise scales. GPTQ computes a group's scale when the sweep reaches the group's first column, from the weights as updated so far. If groups follow the permuted order, the group of input column \\(k\\) is no longer \\(\lfloor k/g \rfloor\\), and the checkpoint must store a group index for every input column (`g_idx`). The kernel then gathers scales through that index, or the runtime permutes the activations and the weight rows to restore contiguous groups. Both options cost kernel time, which is why some toolkits offer a static-groups mode that computes all group scales from the original weights before the sweep and keeps groups contiguous while still visiting columns in act-order.

Listing 21.1 shows the core of GPTQ without blocking or groups: damping, the
Cholesky factor of the inverse Hessian, and the column sweep. Applied to the
worked example with damping set to zero, it returns [0.4, 0.5, −0.2].

```python
def gptq_quantize_rows(W, X, quant, damp=0.01):
    """W: [out, in]; X: [tokens, in]; quant: rounds a column to the grid."""
    W = W.astype(np.float64).copy()
    H = 2.0 * X.T @ X
    H += damp * np.mean(np.diag(H)) * np.eye(H.shape[0])
    Hinv = np.linalg.inv(H)
    U = np.linalg.cholesky(Hinv).T                         # H^-1 = U^T U
    Q = np.zeros_like(W)
    for j in range(W.shape[1]):
        Q[:, j] = quant(W[:, j])
        err = (W[:, j] - Q[:, j]) / U[j, j]
        W[:, j + 1:] -= np.outer(err, U[j, j + 1:])
    return Q
```

*Listing 21.1 — GPTQ core loop with damping and the Cholesky form of the inverse-Hessian update. Full code: `code/ch21/gptq_core.py`.*

### Running GPTQ on a Model

GPTQ quantizes a model one transformer block at a time. It runs the calibration
set through the already-quantized earlier blocks, collects each linear layer's
inputs, and accumulates \\(H\\) as a running sum of \\(2x_t^\top x_t\\), where
\\(x_t\\) is one token row of \\(X\\). Feeding quantized outputs forward lets
later layers compensate for the errors of earlier ones. The original GPTQ
experiment used 128 segments of 2,048 tokens sampled from C4, a public web-text
corpus; AWQ used the Pile, another public text corpus. These counts describe the
papers' setups, not a guarantee of calibration sufficiency for every model:
longer or more varied inputs can add distinct directions to \\(H\\), while a
small set can leave it rank-deficient. Expert-routed layers can be starved of
calibration tokens when few samples reach an expert. Use Chapter 12's variance,
range-exceedance and domain-shift tests to check calibration stability.

## AWQ

AWQ (activation-aware weight quantization) starts from an observation about salient weights. In LLM layers, a small set of input channels carry systematically large activations (the outlier channels of Chapter 17). Keeping the weights in those channels at FP16 recovers much of the accuracy lost to RTN, but a mixed FP16/INT4 matrix is awkward for kernels. AWQ protects those channels with a scaling transform and leaves every weight in INT4.

### The Scaling Transform

For a diagonal matrix of positive per-input-channel factors \\(\mathrm{diag}(s)\\),

\\[
Y = XW^\top = \left(X\,\mathrm{diag}(s)^{-1}\right)\left(W\,\mathrm{diag}(s)\right)^\top ,
\\]

so multiplying column \\(k\\) of \\(W\\) by \\(s_k\\) and dividing input channel \\(k\\) by \\(s_k\\) leaves the layer unchanged in exact arithmetic. This is the equivalence SmoothQuant used in Chapter 18. AWQ uses it for a different purpose. If scaling column \\(k\\) by \\(s_k > 1\\) leaves the group's absmax, and therefore the group step \\(S\\), unchanged, the rounding error on the scaled weight is still at most \\(S/2\\), and after dividing by \\(s_k\\) the effective error on the original weight is at most \\(S/(2s_k)\\). The salient channel gets an effective step \\(s_k\\) times finer at no storage cost.

AWQ chooses the factors from the mean activation magnitude \\(\bar{x}_k = \mathrm{mean}_t |x_{tk}|\\) over the calibration set:

\\[
s_k = \bar{x}_k^{\,\alpha}, \qquad \alpha \in \{0, 0.05, 0.10, \dots, 0.95\},
\\]

and selects the **scaling exponent** \\(\alpha\\) whose quantized layer gives the smallest output error on the calibration inputs. SmoothQuant's migration strength (Chapter 18) uses the same symbol. This book calls AWQ's \\(\alpha\\) the scaling exponent because it shapes only how the weights round, while the activations stay in 16-bit floating point. The search is a grid because the error, after rounding, is a jagged function of \\(\alpha\\) with no useful derivative. Implementations normalize \\(s\\) by a constant for numerical range; under absmax scaling, multiplying every column of a group by the same constant leaves the quantized result unchanged, so the normalization does not affect the choice. AWQ also runs a second, smaller search that shrinks each group's clipping range slightly below its absmax, trading clipping error on the largest weights for a finer step on the rest.

The division by \\(s\\) has to happen somewhere at no run-time cost. AWQ folds it into the operation that produces \\(X\\). For the query, key and value projections and for the MLP gate and up projections, the input comes from an RMSNorm, and \\(1/s\\) folds into the norm's \\(\gamma\\) vector. For the MLP down projection, \\(1/s\\) folds into the output rows of the up projection. For the attention output projection, it folds into the value projection's output
rows when the shapes match; with grouped-query attention the value projection
has fewer output channels than the output projection has inputs (1024 versus
4096 in the running example), and implementations skip that pair.

### Worked Example: The Alpha Search

This example shows both the benefit of scaling and the limit on it. Take an illustrative 2 × 4 weight matrix whose rows each form one group (\\(g = 4\\)), quantized with symmetric INT4, and four calibration tokens in which input channel 0 is loud:

\\[
W = \begin{bmatrix} 0.23 & -0.31 & 0.50 & 0.12 \\\\ -0.17 & 0.44 & -0.26 & 0.35 \end{bmatrix}, \qquad
X = \begin{bmatrix} 4.1 & 0.6 & -0.5 & 0.9 \\\\ -3.8 & 0.4 & 0.7 & -1.1 \\\\ 4.4 & -0.5 & 0.6 & 0.8 \\\\ -3.7 & 0.7 & -0.4 & 1.0 \end{bmatrix}.
\\]

The mean magnitudes are \\(\bar x = [4.00,\ 0.55,\ 0.55,\ 0.95]\\). For each
\\(\alpha\\), scale the columns of \\(W\\) by \\(s = \bar x^{\alpha}\\), quantize
each row with \\(S = \max|w|/7\\), divide back by \\(s\\), and measure the mean
squared output error over the 4 × 2 outputs. Table 21.2 reports row 0's group
step and the effective steps of its salient and ordinary channels.

| \\(\alpha\\) | \\(s_0\\) | Row 0 step \\(S\\) | Effective step, channel 0 | Effective step, channels 1–2 | Output MSE |
|---|---|---|---|---|---|
| 0.0 | 1.000 | 0.0714 | 0.0714 | 0.0714 | 0.004158 |
| 0.2 | 1.320 | 0.0634 | 0.0480 | 0.0714 | 0.000982 |
| 0.4 | 1.741 | 0.0572 | 0.0329 | 0.0727 | 0.000060 |
| 0.6 | 2.297 | 0.0755 | 0.0329 | 0.1081 | 0.000702 |
| 0.8 | 3.031 | 0.0996 | 0.0329 | 0.1607 | 0.000669 |

*Table 21.2 — AWQ scaling exponent, effective steps and output error for the illustrative group.*

Table 21.2 shows why the search evaluates the layer output instead of selecting
the largest scale: its error falls and then rises as the group maximum changes.
The effective step of a column is \\(S/s_k\\). Up to \\(\alpha = 0.4\\), channel 0's effective step shrinks from 0.0714 to 0.0329 while channels 1 and 2 keep roughly their original step, and the output MSE falls from 0.004158 to 0.000060 (part of that drop is luck: at \\(\alpha = 0.4\\) the scaled weight 0.400 lands exactly on code 7). Beyond \\(\alpha \approx 0.39\\), channel 0's scaled weight becomes the largest in its group. From then on the group step grows with \\(s_0\\): channel 0's effective step stays fixed at \\(0.23/7 = 0.0329\\), and every other channel in the group gets coarser, reaching 0.1607 at \\(\alpha = 0.8\\). The full 20-point grid selects \\(\alpha = 0.40\\). The MSE column jumps up and down between grid points (at \\(\alpha = 0.05\\) it is 0.007400), which is why AWQ searches a grid and keeps the best point.

The lesson is the group-max side effect. Scaling a salient channel helps only while the scaled weight stays below the group's absmax. Once it becomes the maximum, further scaling coarsens its neighbors in the same group. Small groups make the side effect more frequent, because a salient weight is more likely to be the largest in a group of 32 than in a group of 128.

Listing 21.2 shows the search. The `quant_rows` argument is any group-wise quantize-dequantize function, for example a wrapper around Listing 20.1.

```python
def awq_search(W, X, quant_rows, n_grid=20):
    """Pick s = mean|x|^alpha per input channel minimising output MSE."""
    sx = np.abs(X).mean(axis=0)
    Y = X @ W.T
    best = (np.inf, 0.0, np.ones_like(sx))
    for alpha in np.arange(n_grid) / n_grid:
        s = sx ** alpha
        Wq = quant_rows(W * s) / s
        mse = np.mean((X @ Wq.T - Y) ** 2)
        if mse < best[0]:
            best = (mse, alpha, s)
    return best
```

*Listing 21.2 — AWQ grid search over the scaling exponent alpha. Full code: `code/ch21/awq_search.py`.*

In a real model, AWQ searches one \\(\alpha\\) per group of layers that share an input: the query, key and value projections share one scale vector because they read the same normalized hidden state, and the gate and up projections share another. The search runs in minutes for a 7B-class model, and the only statistics it keeps from the calibration data are per-channel mean magnitudes.

## Calibration Data for Output-Aware Rounding

Both methods read calibration data, and both use it differently from the observers of Chapter 12, which record activation ranges. GPTQ uses the full second-moment matrix \\(X^\top X\\). AWQ uses only the per-channel means \\(\bar x_k\\). The usual set holds 128 sequences of a general text corpus: GPTQ's reference implementation draws 2048-token segments from C4, and AWQ's draws 512-token segments from the Pile validation set.

The difference in statistics shows up as different sensitivity to the calibration domain. GPTQ fits the correlation structure of the calibration text, and a model calibrated on prose and evaluated on code or on another language can lose accuracy, an instance of the Calibration Drift pattern of Chapter 16. The AWQ paper reports smaller perplexity changes than GPTQ for its tested domain shifts; that result depends on its models, quantization setup and evaluation metric. For either method, draw calibration text from the deployment distribution when it is known, and run the variance, range-exceedance and domain-shift checks of Chapter 12.

## Choosing Between GPTQ and AWQ

The name AWQ dates to 2023, after GPTQ's 2022 preprint; AWQ appeared at MLSys
2024, while GPTQ appeared at ICLR 2023. Neither chronology establishes a universal
accuracy winner. Table 21.3 reports one controlled comparison on Llama 3.1
instruction models: both methods use W4A16 group size 128, and the study used
MSE-optimal clipping for GPTQ and absmax clipping for AWQ. It averages two
academic leaderboards separately from three real-world tasks, so the two score
columns measure different evaluation mixtures.

| Model | GPTQ academic | AWQ academic | GPTQ real-world | AWQ real-world |
|---|---:|---:|---:|---:|
| Llama 3.1 8B Instruct | 49.82 | 50.05 | 52.3 | 49.4 |
| Llama 3.1 70B Instruct | 62.18 | 62.53 | 73.1 | 72.3 |

*Table 21.3 — Published W4A16 GPTQ and AWQ averages on Llama 3.1 instruction models.*

Table 21.3 shows AWQ ahead by 0.23 and 0.35 points on the academic averages,
while GPTQ leads by 2.9 and 0.8 points on the real-world averages in this study.
Kurtić et al. attribute the difference partly to GPTQ's MSE-optimal clipping and
calibration data, and note that other studies found AWQ ahead on different
benchmark mixes. These are averages from one Llama family, with one calibration
and clipping setup; they do not establish a model-independent winner or a
statistical significance claim. Choose using the target model, calibration
distribution, runtime-supported format and the evaluation tasks that matter.
GPTQ offers second-order compensation and act-order; AWQ's scaling search uses
less calibration state. The transforms can be composed, but that recipe also
requires evaluation on the target workload.

## Vector, Lattice, and Trellis Quantization

A scalar grid chooses each weight independently. Vector quantization (VQ)
instead maps a short vector to one codeword, so a codebook can spend its
representational capacity on correlated patterns. For an illustrative source
of 32 correlated two-weight vectors, the 16-entry VQ codebook and the 4-level
per-weight scalar grid both use 2 bits per weight. Listing 21.3 builds a small
codebook by grouping the source vectors and reports mean squared errors of
0.00601 for VQ and 0.08928 for scalar quantization. This synthetic example
isolates the gain from modeling correlation; it does not predict model-level
perplexity or runtime speed.

```python
def compare_scalar_and_vq():
    t = np.linspace(-1.5, 1.5, 32)
    offset = np.where(np.arange(32) % 2 == 0, -0.05, 0.05)
    x = np.column_stack((t, t + offset))
    levels = np.linspace(x.min(), x.max(), 4)
    scalar = levels[np.abs(x[:, :, None] - levels).argmin(axis=2)]
    groups = np.array_split(np.argsort(x[:, 0]), 16)
    codebook = np.array([x[group].mean(axis=0) for group in groups])
    index = np.square(x[:, None] - codebook).sum(axis=2).argmin(axis=1)
    vector = codebook[index]
    return np.mean((x - scalar) ** 2), np.mean((x - vector) ** 2)
```

*Listing 21.3 — Equal-rate scalar and vector quantization on a correlated toy source. Full code: `code/ch21/vq_vs_scalar.py`.*

AQLM (Additive Quantization of Language Models) assigns each weight vector a
small index into each of several learned codebooks, then adds the selected
codewords to reconstruct the vector. Jointly tuning those codebooks across
transformer blocks uses calibration inputs and can improve the 2–3-bit
accuracy/size trade-off; multiple codebook lookups and their summation add
format and kernel complexity.

QuIP# first uses randomized Hadamard transforms to spread unusually large
coordinates across the transformed weights. It then quantizes eight-coordinate
vectors with E8-lattice codewords. The E8 lattice is an eight-dimensional
regular arrangement whose dense sphere packing gives a compact, structured
codebook; QuIP#'s E8P representation encodes a large set of codewords using a
small lookup table plus sign and shift bits. Its blockwise second-order
rounding and fine-tuning improve the fit, while the transform and code lookup
require runtime support.

QTIP uses trellis-coded vector quantization rather than a fixed low-dimensional
codebook. A trellis decoder selects a sequence of state-dependent codewords,
which lets it represent vectors with effective dimension above 100. Its
bitshift trellis and computed codes target parallel decoding with modest
lookup cost; quantization quality and decode speed depend on the selected
trellis and kernel. PV-Tuning is a representation-agnostic fine-tuning method
that improves 1–2-bit vector-quantized models without relying on the
straight-through estimator.

Ternary weights are another route below 2 bits: BitNet b1.58 trains weights
from scratch for \\(\{-1,0,1\}\\), rather than compressing a pretrained model
with a learned codebook; Chapter 14 covers its training and inference. ParetoQ
unifies binary, ternary and 2–4-bit quantization-aware training. Its reported
accuracy and speed trade-offs depend on the trained model and kernel, so they
do not establish a universal ranking for post-training quantizers.

SpQR stores a sparse set of high-error weights in higher precision and
quantizes the remaining weights and metadata; its reported near-lossless
results are specific to the tested models and bit budgets. HQQ uses
half-quadratic splitting to optimize group zero-points without calibration:
alternating closed-form subproblems make the method useful when representative
inputs are unavailable. OmniQuant learns clipping thresholds and equivalent
transforms block by block using calibration inputs. These methods trade
quantization error against offline cost, metadata and runtime support, so their
reported results need the same model-, dataset- and kernel-level qualification
as GPTQ and AWQ.

The checkpoints these methods produce, and the runtimes that load them, are a
separate concern from the algorithm. Appendix A separates algorithm, format
and runtime and lists which runtime loads which format.

## Summary

Round-to-nearest minimizes each weight's error and ignores the activations. The layer's output error is a quadratic form in the weight errors, weighted by \\(X^\top X\\): its diagonal says which input channels amplify errors and its off-diagonal entries say which errors can cancel. GPTQ and AWQ both minimize this output error on a calibration set and both produce ordinary group-wise INT4 checkpoints.

GPTQ quantizes columns in sequence and uses the Optimal Brain Surgeon update, \\(-e/[H^{-1}]_{jj} \cdot H^{-1}_{:,j}\\), to push each rounding error onto the remaining columns; in the worked example that cut the output error by a factor of 4.9 even though the weights moved farther from their originals. Its Cholesky formulation, lazy batch updates, damping and act-order make it fast, stable and accurate at scale, and act-order requires a group index when groups follow the permuted order.

AWQ scales salient input channels up by \\(\bar x^{\alpha}\\), with \\(\alpha\\)
chosen by grid search, and folds the inverse scale into the preceding RMSNorm or
linear layer. Scaling helps until the salient weight becomes its group's
maximum; further scaling coarsens its neighbors. The published Llama 3.1
comparison favors GPTQ on its three real-world tasks and AWQ narrowly on its
academic averages; neither result establishes a universal winner. VQ methods
such as AQLM, QuIP# and QTIP trade scalar-grid simplicity for correlated
codebooks or trellis decoding. Chapter 22 applies quantization to the KV cache,
the inference state that grows with context.

## Further Reading

- Hassibi, B., Stork, D. G. (1993). *Second Order Derivatives for Network Pruning: Optimal Brain Surgeon*. NeurIPS.
- Frantar, E., Singh, S. P., Alistarh, D. (2022). *Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning*. NeurIPS.
- Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR.
- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., Han, S. (2024). *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*. MLSys.
- Dettmers, T., et al. (2023). *SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression*. arXiv:2306.03078.
- Tseng, A., Chee, J., Sun, Q., Kuleshov, V., De Sa, C. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. ICML.
- Egiazarian, V., Panferov, A., Kuznedelev, D., Frantar, E., Babenko, A., Alistarh, D. (2024). *Extreme Compression of Large Language Models via Additive Quantization*. ICML.
- Tseng, A., Sun, Q., Hou, D., De Sa, C. (2024). *QTIP: Quantization with Trellises and Incoherence Processing*. NeurIPS.
- Malinovskii, V., Mazur, D., Ilin, I., Kuznedelev, D., Burlachenko, K., Yi, K., Alistarh, D., Richtarik, P. (2024). *PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression*. NeurIPS.
- Liu, Z., et al. (2025). *ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization*. NeurIPS.
- Badri, H., Shaji, A. (2023). *Half-Quadratic Quantization of Large Machine Learning Models*. arXiv:2305.14314.
- Shao, W., et al. (2024). *OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models*. ICLR.
- Kurtić, E., Marques, A., Pandit, S., Kurtz, M., Alistarh, D. (2025). *“Give Me BF16 or Give Me Death”? Accuracy-Performance Trade-Offs in LLM Quantization*. ACL.
- Zuo, Y., et al. (2025). *The Geometry of LLM Quantization: GPTQ as Babai's Nearest Plane Algorithm*. arXiv:2507.18553.
