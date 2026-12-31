# BF16 loss and gradient by library

Median wall time in **milliseconds per batch**. Percentages compare FlashTDA with GUDHI, the fastest external route in every row. H1 uses 64 points per group and H2 uses 32.

## CIFAR-10

![H1 and H2 wall times for 512 groups](figures/library-wall.svg)

| Loss | Groups | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | 128 | 26.63 | 24.70 | 30.95 | **1.13** (-95.4%) | **1.11** (-95.5%) |
| H1 | 256 | 50.39 | 46.62 | 57.64 | **1.53** (-96.7%) | **1.30** (-97.2%) |
| H1 | 512 | 96.43 | 91.41 | 108.78 | **2.45** (-97.3%) | **1.59** (-98.3%) |
| H2 | 128 | 31.53 | 22.30 | 35.71 | **0.72** (-96.8%) | **0.61** (-97.3%) |
| H2 | 256 | 60.89 | 54.03 | 70.23 | **0.97** (-98.2%) | **0.78** (-98.6%) |
| H2 | 512 | 116.75 | 105.27 | 136.14 | **1.51** (-98.6%) | **1.16** (-98.9%) |

## MNIST

| Loss | Groups | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | 128 | 31.51 | 27.39 | 34.85 | **0.62** (-97.7%) | **0.53** (-98.1%) |
| H1 | 256 | 59.43 | 52.10 | 67.38 | **0.83** (-98.4%) | **0.65** (-98.8%) |
| H1 | 512 | 113.45 | 103.12 | 133.66 | **1.35** (-98.7%) | **1.00** (-99.0%) |
| H2 | 128 | 34.98 | 29.82 | 38.47 | **0.67** (-97.8%) | **0.65** (-97.8%) |
| H2 | 256 | 65.48 | 48.00 | 73.72 | **0.81** (-98.3%) | **0.77** (-98.4%) |
| H2 | 512 | 119.82 | 91.40 | 135.08 | **1.21** (-98.7%) | **1.03** (-98.9%) |

[All pairwise comparisons](../benchmarks/results/assessment/library-wall.csv) · [Raw times and numerical checks](../benchmarks/results/assessment/library-wall.json)

## Method

All five routes compute the same feature loss and BF16 student gradient. Each external route uses 12 persistent single-threaded CPU workers for persistence pairing. PyTorch runs the same GPU normalization and backward calculation for all three. The timers include CPU transfers, endpoint mapping and synchronization.

- **giotto-ph 0.2.4** returns the generators directly.
- **GUDHI 3.13.0** runs RipsPersistence over F₂. A stable rank for each edge identifies its endpoints even when lengths tie. The original distances determine the loss.
- **torch-topological 0.1.9** uses its VietorisRipsComplex layer, which calls giotto-ph internally.
- **FlashTDA 0.1.0** uses its released CUDA wheels with PyTorch 2.16.0 CUDA Graph replay or JAX 0.12.2 JIT.

The [benchmark](../benchmarks/bench_library_wall.py) rotates method order over 20 timed batches after five warmups on a shared H100. It excludes model execution, input preparation, compilation and graph capture. Each dataset has 4,096 aligned examples. Independent shuffles reuse examples across groups to reach larger batch sizes. The larger batches measure computational cost with repeated examples.

## Numerical checks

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
```
