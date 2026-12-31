# Conditioning the full H1 feature gradient

A [fresh AI reviewer](independent-topology-review.md) received the objective, dimensions, BF16 setting and desired outcomes. It worked without the conversation, repository notes, prior proposals or results. Its report is included as written. The following tests and interpretation are separate from that report.

**The matrix formulation works. Conditioning the selected-edge system and keeping gradients stable across changes in selected edges are different goals.** Of the methods tested here, a projection toward the reference-edge gradient gave a useful compromise between stability and fidelity. The experiment leaves the library and training defaults unchanged.

## Independent advice checked against the code

The reviewer recommended representing repeated birth and death edges by a histogram. The loss in [the training benchmark](../benchmarks/bench_bf16_classifier.py) depends only on these counts. Switching which birth pairs with which death leaves the loss unchanged if the counts stay fixed. Changes in the counts themselves can switch the active formula, even in exact arithmetic. See the review's four-point example.

Let Y be one centered n by d feature matrix, s = 2‖Y‖²/n + 10⁻⁸, B the signed incidence matrix of unique selected edges, and a and b the normalized squared edge lengths of the reference and Y. With multiplicities w, batch total M and h = w ⊙ (b − a), the branch gradient is

$$G=\frac{4}{Ms}\left[B^\top\operatorname{diag}(h)B\,Y-\frac{2}{n}(h^\top b)Y\right].$$

The first term is a signed graph Laplacian acting on the full feature matrix. The second differentiates the scale. The signed matrix can be indefinite. Its efficient application needs an n by n operator or sparse edge sums. Neither requires storing a Jacobian with nd columns. The benchmark implements this formula in [pullback](../benchmarks/check_matrix_gradient.py).

The reviewer's proposed packed binary elimination is already central to [the H1 solver](../flashtda/torch/h1.py) and [the small-cloud CUDA path](../flashtda/torch/_compiled.py). The latter already prunes witnesses adjacent to the chosen witness. Reducing to one witness per connected component may prune further but adds work. A specialized endpoint-count output could avoid building full pairs for this specific loss. Positive lifetime filtering and tie conventions still matter. No additional speedup is assumed.

## What changes under perturbation?

We reused one plain seed-11 model per dataset from the [feature study](soft-lune.md). Each of 60 batches per dataset samples 1,024 held-out rows and divides them into 16 clouds of 64. Each cloud has 128 hidden channels. We inject independent multiplicative Gaussian noise with standard deviation 0.002 into the hidden features and round to BF16. The reference stays fixed. We computed H1 endpoints with giotto-ph on CPU, used float32 for matrix arithmetic and rounded final feature directions to BF16. Batches overlap. This is a local diagnostic across two trained models, with no new training runs or GPU timing.

The metric is the median relative Frobenius change ‖G′−G‖ / ‖G‖ over 60 batches. A constant global shrinkage leaves it unchanged. The fixed-edge control reuses the original endpoint counts including their denominator on the perturbed features. It isolates the continuous branch and assumes knowledge unavailable to an independent new batch.

| Measurement | MNIST | CIFAR-10 |
|---|---:|---:|
| Clouds with changed counts | 440/960 | 349/960 |
| Median unique selected edges per cloud | 104 | 47 |
| Ordinary gradient change | 9.52% | 8.50% |
| Fixed-edge gradient change | 0.63% | 0.47% |
| Median condition number of JJᵀ | 30.10 | 12.09 |
| Median condition number after damping | 4.44 | 3.24 |
| Damped direction change | 10.24% | 10.78% |

Here J differentiates the residual vector √w ⊙ (b−a) with respect to Y. We tested a [dual Gauss–Newton](https://arxiv.org/abs/2308.08886) direction with K = JJᵀ and λ = t trace(K)/k for k unique edges. The table uses t = 1. We apply λ(K+λI)⁻¹ to the residual before the ordinary pullback. The λ multiplier keeps the filter close to the original branch gradient as t grows. Varying t over 0.1, 1 and 10 improved conditioning while worsening median perturbation sensitivity in all six comparisons. Ordinary backpropagation does not solve this linear system, so its condition number alone never diagnosed a failure of backpropagation.

The review's isotropy approximation also has a weak worst-case guarantee on these features. Median δ was 0.99964 on MNIST and 0.99591 on CIFAR-10 using the extreme eigenvalues on the centered subspace. This is a reason to measure approximation error before building a specialized solver.

## A regularizer on the gradient matrix

Let A be the gradient with respect to Y obtained by selecting edges from the reference cloud alone. Both G and A use the current distance errors. A can vary with Y while its selection stays fixed. For each cloud define P(H) = A ⟨H,A⟩/‖A‖² using the Frobenius product. If A vanishes, use the identity. Solve

$$\min_H\;\|H-G\|_F^2+t\|(I-P)H\|_F^2.$$

The solution is **H = P(G) + (G − P(G))/(1+t)**. Once G and A are available this costs two reductions and elementwise operations, without factoring any matrix. It preserves the component aligned with A and attenuates only the orthogonal component. It satisfies ⟨H,G⟩ ≥ ‖G‖²/(1+t) before rounding. That bound applies in feature space within a branch. Backpropagating through an encoder can change alignment. This update is a biased optimizer direction and does not generally differentiate the reported scalar objective.

Each cell below reports **relative change / cosine with the original unperturbed H1 gradient**. For the graph and spectral controls we show a strong setting as well as the main alternatives. All settings and norm ratios are in the [raw measurements](../benchmarks/results/assessment/matrix-gradient.json).

| Direction | MNIST | CIFAR-10 |
|---|---:|---:|
| Original | 9.52% / 1.000 | 8.50% / 1.000 |
| Damped Gauss–Newton, t = 1 | 10.24% / 0.935 | 10.78% / 0.943 |
| Regularized whitening, t = 1 | 9.78% / 0.912 | 10.39% / 0.850 |
| Spectral shrinkage, t = 10 | 10.68% / 0.901 | 5.87% / 0.901 |
| Reference graph smoothing, t = 10 | 8.85% / 0.840 | 6.48% / 0.738 |
| Projection, t = 1 | 6.00% / 0.952 | 4.94% / 0.961 |
| Projection, t = 10 | 1.55% / 0.793 | 1.24% / 0.845 |
| Simple average of G and A | 5.09% / 0.930 | 3.02% / 0.911 |
| A alone | 0.67% / 0.739 | 0.45% / 0.805 |

For spectral filters let C = GGᵀ, μ = trace(C)/n. Whitening applies $\sqrt{t\mu}(C+t\mu I)^{-1/2}$ to G. Shrinkage applies C(C+tμI)⁻¹. The [graph smoothing](https://arxiv.org/abs/1806.06317) variant solves (I+tL)H = G with a reference graph using exp(−a/0.1), diagonal removed and mean degree normalized to one.

Projection at t = 1 improved sensitivity on all 120 paired batches and retained 81% and 86% of the original gradient norm. The simpler average was smoother and retained 95% and 143% of the norm, with lower cosine alignment. The methods were explored on these same batches. Validate on new models with matched update magnitudes before picking a strength.

## Where a speedup could come from

Projection still needs both selections. Even a free backward pass leaves the persistence solver on the critical path. Benchmark an exact histogram and matrix pullback against the current automatic differentiation path, then compare reference-only supervision with online selection and with previously prepared input counts on repeated clouds. The reference-only path loses student-specific loops. Caching is valid only when the reference cloud, order or reindexing, and preprocessing match. Include preprocessing and memory costs. Report total time to a common task and topology target, with the original CPU baselines measured separately. This pilot establishes no throughput or training improvement.

## Reproduce

Use the two private NPZ files produced by the [feature preparation instructions](soft-lune.md#reproduce). Install NumPy, ml-dtypes and giotto-ph for the CPU pilot. The tests use PyTorch and JAX automatic differentiation to check both the matrix gradient and the damped solve against explicit small Jacobians. A separate test checks the projection optimality condition.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/check_matrix_gradient.py \
    build/lune/mnist.npz build/lune/cifar10.npz --out build/lune/matrix-gradient.json
JAX_PLATFORMS=cpu python -m pytest -q tests/test_matrix_gradient.py
```
