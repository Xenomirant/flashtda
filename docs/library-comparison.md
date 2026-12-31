# Topological loss benchmarks

We report median wall time in **milliseconds per batch** for the BF16 loss and student gradient. Speedups divide GUDHI time by FlashTDA time before rounding. We keep GUDHI as the baseline even when giotto-ph is faster.

## Batch scaling

Each cloud contains 64 aligned points. We vary the number of clouds processed together, from 128 to 4,096 (8,192 to 262,144 point positions). The README shows the MNIST run. Both runs use the loop loss (H1). Each step on the vertical axis represents a tenfold increase in time.

### MNIST features

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/h1-benchmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/h1-benchmark.svg">
  <img alt="MNIST batch scaling" src="figures/h1-benchmark.svg">
</picture>

<details><summary>Show all five methods, wall times and speedups</summary>

| Loss | Clouds | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | 128 | 27.61 | 25.81 | 30.76 | **0.86** (29.9×) | **0.80** (32.3×) |
| H1 | 256 | 53.62 | 50.13 | 61.16 | **1.01** (49.8×) | **1.00** (50.3×) |
| H1 | 512 | 104.07 | 97.67 | 119.77 | **1.54** (63.6×) | **1.43** (68.5×) |
| H1 | 1,024 | 206.60 | 194.52 | 242.86 | **3.54** (55.0×) | **1.78** (109.0×) |
| H1 | 2,048 | 411.29 | 380.36 | 480.30 | **7.13** (53.4×) | **4.04** (94.1×) |
| H1 | 4,096 | 788.74 | 672.90 | 899.79 | **14.99** (44.9×) | **8.11** (82.9×) |

</details>

### CIFAR-10 features

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/library-wall-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/library-wall.svg">
  <img alt="CIFAR-10 batch scaling" src="figures/library-wall.svg">
</picture>

<details><summary>Show all five methods, wall times and speedups</summary>

| Loss | Clouds | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | 128 | 25.10 | 25.47 | 29.18 | **1.11** (23.0×) | **1.04** (24.5×) |
| H1 | 256 | 44.01 | 34.71 | 49.42 | **1.58** (22.0×) | **1.49** (23.3×) |
| H1 | 512 | 81.26 | 68.47 | 98.73 | **4.02** (17.0×) | **1.76** (39.0×) |
| H1 | 1,024 | 175.53 | 150.36 | 197.80 | **7.58** (19.8×) | **4.28** (35.1×) |
| H1 | 2,048 | 382.82 | 369.59 | 439.24 | **14.62** (25.3×) | **7.79** (47.5×) |
| H1 | 4,096 | 692.52 | 650.95 | 804.56 | **28.28** (23.0×) | **14.95** (43.5×) |

</details>

[Scaling comparisons](../benchmarks/results/assessment/library-scaling.csv) · [Raw scaling runs](../benchmarks/results/assessment/library-scaling.json)

## H1 and H2 comparison

These earlier runs compare loops (H1, 64 points per cloud) and cavities (H2, 32 points per cloud). Shared GPU load varies between runs. Compare methods within each row.

### CIFAR-10

| Loss | Clouds | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | 128 | 26.63 | 24.70 | 30.95 | **1.13** (21.9×) | **1.11** (22.3×) |
| H1 | 256 | 50.39 | 46.62 | 57.64 | **1.53** (30.4×) | **1.30** (35.9×) |
| H1 | 512 | 96.43 | 91.41 | 108.78 | **2.45** (37.3×) | **1.59** (57.6×) |
| H2 | 128 | 31.53 | 22.30 | 35.71 | **0.72** (31.0×) | **0.61** (36.4×) |
| H2 | 256 | 60.89 | 54.03 | 70.23 | **0.97** (55.7×) | **0.78** (69.2×) |
| H2 | 512 | 116.75 | 105.27 | 136.14 | **1.51** (69.6×) | **1.16** (90.8×) |

### MNIST

| Loss | Clouds | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | 128 | 31.51 | 27.39 | 34.85 | **0.62** (44.0×) | **0.53** (52.1×) |
| H1 | 256 | 59.43 | 52.10 | 67.38 | **0.83** (62.7×) | **0.65** (80.2×) |
| H1 | 512 | 113.45 | 103.12 | 133.66 | **1.35** (76.3×) | **1.00** (103.2×) |
| H2 | 128 | 34.98 | 29.82 | 38.47 | **0.67** (44.5×) | **0.65** (45.9×) |
| H2 | 256 | 65.48 | 48.00 | 73.72 | **0.81** (59.2×) | **0.77** (62.4×) |
| H2 | 512 | 119.82 | 91.40 | 135.08 | **1.21** (75.2×) | **1.03** (89.0×) |

[All pairwise comparisons](../benchmarks/results/assessment/library-wall.csv) · [Raw times and numerical checks](../benchmarks/results/assessment/library-wall.json)

## Method

All five routes compute the same feature loss and BF16 student gradient. Each external route uses 12 persistent single-threaded CPU workers for persistence pairing. PyTorch runs the same GPU normalization and backward calculation for all three. The timers include CPU transfers, endpoint mapping and synchronization.

- **giotto-ph 0.2.4** returns the generators directly.
- **GUDHI 3.13.0** runs RipsPersistence over F₂. A stable rank for each edge identifies its endpoints even when lengths tie. The original distances determine the loss.
- **torch-topological 0.1.9** uses its VietorisRipsComplex layer, which calls giotto-ph internally.
- **FlashTDA 0.1.0** uses its released CUDA wheels with PyTorch 2.16.0 CUDA Graph replay or JAX 0.12.2 JIT.

The [benchmark](../benchmarks/bench_library_wall.py) rotates method order over 20 timed batches after five warmups on a shared H100. It excludes model execution, input preparation, compilation and graph capture. Each dataset has 4,096 aligned examples. Independent shuffles reuse examples across groups to reach larger batch sizes. The larger batches measure computational cost with repeated examples.

## Numerical checks

### Batch scaling

Maximum differences from giotto-ph across 240 timed batches per method.

| Method | Absolute loss difference | Relative gradient L2 difference |
|:--|--:|--:|
| GUDHI | 3.23e-06 | 0.474% |
| torch-topological | 0 | 0% |
| PyTorch | 3.23e-06 | 0.474% |
| JAX | 3.98e-06 | 0.9708% |

PyTorch and GUDHI recorded identical losses and identical gradient error norms relative to giotto-ph on every timed batch. Matching norms alone do not establish elementwise equality.

### Earlier H1 and H2 runs

Maximum differences from giotto-ph across 240 timed batches per method.

| Method | Absolute loss difference | Relative gradient L2 difference |
|:--|--:|--:|
| GUDHI | 3.47e-05 | 2.42% |
| torch-topological | 0 | 0% |
| PyTorch | 3.47e-05 | 2.42% |
| JAX | 3.47e-05 | 2.73% |

Two 512-group MNIST batches had exact ties where giotto-ph chose a different edge from FlashTDA PyTorch. Replaying giotto-ph with stable ranks matched the CUDA endpoints on both affected matrices. The largest JAX difference occurred on MNIST H2 at 256 groups. FP32 rounding near ties can change the selected edges. See [numerical limits](endpoint-kernels.md#one-near-tie-changed-a-gradient).

## Reproduce

Use the [released wheels](deployment.md#install-from-github) with Python 3.12 and the [plain classifier feature files](promotion.md#reproduction). Run from the checkout with GPU-enabled PyTorch and JAX.

```sh
python -m pip install giotto-ph==0.2.4 gudhi==3.13.0 torch-topological==0.1.9 scikit-learn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
python -I benchmarks/bench_library_wall.py results/cifar10.npz results/mnist.npz --out results/library-wall.json
python -I benchmarks/bench_library_wall.py results/mnist.npz results/cifar10.npz --dims 1 --groups 128 256 512 1024 2048 4096 --out results/library-scaling.json
```
