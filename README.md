# FlashTDA

**Differentiable persistent homology for PyTorch and JAX.** Add a geometry loss to BF16 training, compute persistence diagrams on the GPU, or study how a model changes the shape of its input data.

[**Download v0.1.0**](https://github.com/Xenomirant/flashtda/releases/tag/v0.1.0) · [Quick start](#quick-start) · [Performance](#performance) · [Deployment and inference](docs/deployment.md) · [API guide](docs/api-guide.md) · [Stress testing](docs/assessment.md) · [MIT license](LICENSE)

For 512 groups of CIFAR-10 features, FlashTDA used **97.3–98.9% less wall time** than GUDHI, the fastest of the three external methods tested. This measures the BF16 loss and student gradient on a shared H100.

[![Wall time for 512 groups of CIFAR-10 features. H1 took 91.41 ms with GUDHI, 2.45 ms with FlashTDA PyTorch and 1.59 ms with FlashTDA JAX. H2 took 105.27, 1.51 and 1.16 ms respectively.](docs/figures/library-wall.svg)](docs/library-comparison.md)

## What the loss measures

Suppose a teacher represents each example with 768 features and a student uses 128. Which distances between examples should the student preserve? FlashTDA finds the edges where loops (H1) or cavities (H2) appear and disappear as points connect. It selects edges in **both** representations and penalizes disagreement in their normalized squared lengths.

The loss works with different feature widths and a frozen reference. The student receives a first-order gradient. For this objective, counting how often each edge appears gives all the information needed for the loss and its gradient. The GPU can skip constructing a full persistence diagram.

## Quick start

Start with Python 3.12–3.15 and a GPU-enabled installation of your preferred framework. Download the wheels from the [GitHub research preview](https://github.com/Xenomirant/flashtda/releases/tag/v0.1.0) into a directory named `dist`. Run the examples outside the source checkout so Python imports the installed wheel. For CPU use, see [installation and inference](docs/deployment.md).

**PyTorch** includes precompiled CUDA kernels in the preview wheel.

```sh
python -m pip install 'dist/flashtda-0.1.0-py3-none-any.whl[torch]'
```

**JAX** uses the same CUDA source through XLA FFI. The preview includes optional Linux x86-64 CUDA wheels for two versions of `jaxlib`. Check the [platform requirements](docs/deployment.md) and install the matching add-on. For example, with GPU-enabled JAX and `jaxlib` 0.12.2 already installed, run

```sh
python -m pip install 'dist/flashtda-0.1.0-py3-none-any.whl[jax]' dist/flashtda_jax_cuda-0.1.0+jaxlib.0.12.2-py3-none-linux_x86_64.whl
```

For other `jaxlib` releases on Linux NVIDIA systems, install just the main wheel with the JAX extra and run `python -I -m flashtda.build_histogram` with `nvcc` and a C++17 compiler.

Working from a checkout? See [source installation and verification](docs/assessment.md#install-and-identify-your-execution-path).

### Choose a group size

Pass finite tensors shaped **(groups, points, features)**. Match the points in the same order in each group. For example, a batch of 1,024 aligned examples gives 16 groups of 64 for H1. Each group has its own topology, so regrouping examples changes the objective.

| Loss | Structure | Supported points per group | Specialized CUDA path |
|---|---|---:|---:|
| `geometry.h1_loss` | Loops | 3–64 | 64 |
| `geometry.h2_loss` | Cavities | 4–32 | 32 |

These examples require CUDA to make the execution path explicit. Omit `kernel="cuda"` to select an available implementation automatically, including CPU fallback. Both losses accept BF16 and FP16 inputs and compute geometry in FP32.

### PyTorch

```python
import torch
from flashtda.torch.geometry import h1_loss

reference = torch.randn(16, 64, 768, device="cuda", dtype=torch.bfloat16)
student = torch.nn.Linear(768, 128, device="cuda", dtype=torch.bfloat16)
hidden = student(reference)
geometry_loss = h1_loss(reference, hidden, kernel="cuda")
geometry_loss.backward()
```

### Faster PyTorch training with fixed shapes

For repeated batches, create an `H1Loss` or `H2Loss` once outside the training loop. The module captures only the loss and its student gradient in a CUDA Graph. The model and optimizer stay eager. The preview wheel needs no local compiler or `torch.compile` for this path.

```python
from flashtda.torch.geometry import H1Loss

penalty = H1Loss(cuda_graph=True)
for _ in range(3):
    student.zero_grad(set_to_none=True)
    hidden = student(reference)
    geometry_loss = penalty(reference, hidden)
    geometry_loss.backward()
```

The first eligible training call captures the graph. Later calls use fresh features. A smaller final batch runs eagerly. In a [paired H100 benchmark](docs/prepared.md), capture took 8–18 ms and reserved 36–358 MiB of additional GPU memory. After setup, the loss and gradient ran **2.17–3.61× faster than eager PyTorch** across 12 cases.

### JAX

```python
import jax
import jax.numpy as jnp
from flashtda.jax.geometry import h1_loss

def objective(weights, reference):
    hidden = reference @ weights
    return h1_loss(reference, hidden, kernel="cuda")

kx, kw = jax.random.split(jax.random.key(0))
reference = jax.random.normal(kx, (16, 64, 768), dtype=jnp.bfloat16)
weights = jax.random.normal(kw, (768, 128), dtype=jnp.bfloat16)
geometry_loss, grad = jax.jit(jax.value_and_grad(objective))(weights, reference)
```

In a training loop, combine `task_loss + weight * geometry_loss` before differentiation. Tune the weight against held-out task and geometry metrics. For H2, import `h2_loss` and use groups of 32. See [gradient behavior, projection and numerical limits](docs/endpoint-kernels.md).

## Performance

Median **milliseconds per batch** on CIFAR-10 features. Percentages show the change in wall time relative to GUDHI.

<!-- timing-table -->
| Loss | Groups | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |
|:--|--:|--:|--:|--:|--:|--:|
| H1 | 128 | 26.63 | 24.70 | 30.95 | **1.13** (-95.4%) | **1.11** (-95.5%) |
| H1 | 256 | 50.39 | 46.62 | 57.64 | **1.53** (-96.7%) | **1.30** (-97.2%) |
| H1 | 512 | 96.43 | 91.41 | 108.78 | **2.45** (-97.3%) | **1.59** (-98.3%) |
| H2 | 128 | 31.53 | 22.30 | 35.71 | **0.72** (-96.8%) | **0.61** (-97.3%) |
| H2 | 256 | 60.89 | 54.03 | 70.23 | **0.97** (-98.2%) | **0.78** (-98.6%) |
| H2 | 512 | 116.75 | 105.27 | 136.14 | **1.51** (-98.6%) | **1.16** (-98.9%) |
<!-- /timing-table -->

All methods include GPU normalization and backward computation. External libraries use 12 CPU workers for pairing. FlashTDA uses PyTorch CUDA Graphs or JAX JIT. Timings exclude the model step and compilation.

[MNIST and CIFAR-10 results](docs/library-comparison.md) · [Pairwise comparisons](benchmarks/results/assessment/library-wall.csv) · [Smaller batches and eager mode](docs/timings.md)

**What does this cost in training?** In an [earlier classifier study](docs/promotion.md#training-and-refresh), adding H1 raised mean step time from 0.18–0.33 ms to 0.61–1.09 ms. On CIFAR-10, the fraction of the input's five nearest neighbours retained in the learned representation rose from about 46% to 59%. Classification accuracy showed no consistent gain. H2 training quality remains unmeasured.

## How CUDA is used

Upgrading from an earlier 0.1.0 preview? [Reinstall the main wheel and any JAX CUDA add-on together](docs/deployment.md#upgrading-a-preview), then restart Python.

The [H1 kernel](flashtda/cuda/h1_counts.cu) uses bit masks to find common neighbours. The [H2 kernel](flashtda/cuda/h2_counts.cu) propagates triangle labels in parallel. Both count selected edges directly. When many matrices exceed the fast solver’s capacity, [up to 16 CUDA blocks retry them in parallel](docs/retry-study.md). Ordinary batches rarely need recovery. The [matrix backward pass](flashtda/_endpoint.py) uses PyTorch or JAX tensor operations. CUDA Graphs and JIT reduce the overhead of running these operations together.

On identical distance matrices, the GPU selectors matched giotto-ph in all 24,320 comparisons. Nearly tied distances can round differently across frameworks and change which edges receive gradients. [One H2 batch showed a 3.91% relative gradient difference](docs/endpoint-kernels.md#one-near-tie-changed-a-gradient).

## Beyond feature matching

| Goal | Start with |
|---|---|
| Get differentiable H0, H1 or H2 diagrams from points or distances | `bars.cloud_bars`, `bars.rips_bars` |
| Compare representations or summarize diagrams | `rtd`, `summaries`, `subsample` |
| Study sparse graphs, large clouds or attention maps | `sparse`, `clique`, `sparse_rips` |
| Analyze images, volumes or segmentation errors | `cubical`, `betti_matching`, `balance` |

The [API guide](docs/api-guide.md) covers examples and backend requirements. See the [interface contract](docs/contract.md), [architecture](docs/architecture.md), [algorithm costs](docs/algorithms.md) and [correctness proofs](notes/correctness.pdf) for implementation details.

## Stress testing

We welcome results from other architectures and domains. [Report a result or a bug](https://github.com/Xenomirant/flashtda/issues/new/choose) or [contribute a test](CONTRIBUTING.md). The [stress test guide](docs/assessment.md) explains how to verify the installed kernels and capture a reproducible case. Include the wheel hash, GPU, framework versions, input shape and dtype, execution mode, and synchronized forward and backward timings. For numerical differences, include a minimal synthetic reproducer when possible.

## Citation

Please cite the software using [CITATION.cff](CITATION.cff) or the BibTeX entry below.

```bibtex
@software{kudriashov2026flashtda,
  author  = {Kudriashov, Sergei},
  title   = {{FlashTDA}: differentiable persistent homology on the {GPU} for {PyTorch} and {JAX}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Xenomirant/flashtda},
  license = {MIT}
}
```
