<p align="center">
  <img src="docs/figures/flashtda.svg" width="80" alt="">
</p>

<h1 align="center">FlashTDA</h1>

<p align="center">
  A kernel library for batched differentiable topology in PyTorch and JAX
</p>

<p align="center">
  <a href="https://github.com/Xenomirant/flashtda/actions/workflows/tests.yml"><img src="https://github.com/Xenomirant/flashtda/actions/workflows/tests.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://pypi.org/project/flashtda/"><img src="https://img.shields.io/pypi/v/flashtda" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

**FlashTDA** provides accelerator kernels for learning and preserving structure in latent spaces.
PyTorch and JAX share the same API for differentiable persistence barcodes and topological losses.
Inspect how embeddings change across layers, build your own loss from barcode intervals,
or add a geometry-preserving regularizer to a BF16 training loop.

## Why FlashTDA?

FlashTDA processes thousands of point clouds in parallel. Its CUDA loss kernels count the edges
that create and fill loops or cavities, avoiding the cost of building a full barcode for every cloud.

<!-- highlight -->
On batches of 64-point clouds, the loop loss and gradient ran **up to 99× faster in JAX and 60× in PyTorch** than the same loss with [GUDHI CPU pairing](docs/library-comparison.md#gpu-comparison).

<a href="docs/library-comparison.md#gpu-comparison">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gpu-comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/gpu-comparison.svg">
  <img alt="Median wall time for 8 to 4,096 point clouds on a log scale. At 4,096 clouds Ripser++ took 29,729.43 ms, GUDHI 704.60 ms, FlashTDA PyTorch 12.99 ms and FlashTDA JAX 7.15 ms." src="docs/figures/gpu-comparison.svg">
</picture>
</a>

On an NVIDIA H100, a batch of 4,096 BF16 clouds took **7.15 ms in JAX** and **12.99 ms in PyTorch**, compared with 704.60 ms using GUDHI. [Full benchmark results](docs/library-comparison.md#gpu-comparison)
<!-- /highlight -->

## Core features

- **Batched persistence** returns barcodes for connected components (H0), loops (H1) and cavities (H2) from point clouds or distance matrices.
- **[Topological losses](docs/endpoint-kernels.md)** help preserve geometry during distillation and compression, even when embedding dimensions differ.
- **Mixed-precision training** uses FP32 distance calculations for BF16 inputs, with optional [CUDA Graph replay](docs/prepared.md) in PyTorch and JIT-compiled losses in JAX.
- **[Graph and cubical kernels](docs/api-guide.md#modules)** extend persistence to attention maps, images and volumes. Betti matching supports topology-aware segmentation.

## Getting started

### Installation

Install FlashTDA from [PyPI](https://pypi.org/project/flashtda/) for your framework.

- **PyTorch** `pip install "flashtda[torch]"`
- **JAX** `pip install "flashtda[jax]"`

For GPU training, start with a CUDA-enabled build of your framework. FlashTDA ships precompiled
PyTorch kernels. For JAX on Linux x86-64, install the [matching CUDA add-on](docs/deployment.md#jax-cuda)
from [GitHub Releases](https://github.com/Xenomirant/flashtda/releases/tag/v0.2.0).
For PyTorch on Ascend NPUs, see [installation and benchmarks](docs/ascend.md).

### Compute barcodes

Both examples use PyTorch. For JAX, replace `flashtda.torch` with `flashtda.jax`.

Given point clouds `x` shaped `(batch, points, features)`, compute the total lifetime of loops in each cloud.

```python
from flashtda.torch import bars

intervals, valid = bars.persistence(x, dim=1)
birth, death = intervals[..., 0], intervals[..., 1]
total = ((death - birth) * valid).sum(axis=-1)
```

Each valid interval holds a birth and death distance. The mask excludes padding, so each cloud
can have a different number of bars. Gradients flow through the interval values. For barcodes inside
`jax.jit`, use the [static API](docs/api-guide.md#jax-diagrams-inside-jit).

### Add a training loss

Pass two batches with the same points in the same order. The specialized CUDA kernels use
64 points per cloud for `h1_loss` and 32 for `h2_loss`. Only `features` receives gradients from this loss.

```python
from flashtda.torch.geometry import h1_loss

loss = task_loss + weight * h1_loss(reference, features)
```

[PyTorch and JAX examples](docs/quick-start.md) · [API guide](docs/api-guide.md) · [Platform support](docs/deployment.md) · [Contributing](CONTRIBUTING.md)

## Acknowledgements

Our [persistence algorithms](docs/algorithms.md) build on [Ripser’s apparent pairs](https://github.com/Ripser/ripser),
[reduced Vietoris–Rips filtrations](https://arxiv.org/abs/2307.16333) and [homology annotations](https://arxiv.org/abs/1107.3793).
[RTD-AE](https://github.com/danchern97/RTD_AE) and [Betti Matching](https://github.com/nstucki/Betti-Matching-3D)
provided reference implementations for the corresponding losses.

We thank the maintainers of [GUDHI](https://github.com/GUDHI/gudhi-devel),
[giotto-ph](https://github.com/giotto-ai/giotto-ph), [Ripser++](https://github.com/simonzhang00/ripser-plusplus)
and [pytorch-topological](https://github.com/aidos-lab/pytorch-topological) for the tools we used to
[check correctness and benchmark performance](docs/library-comparison.md).
