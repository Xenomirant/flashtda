<p align="center">
  <img src="docs/figures/flashtda.svg" width="80" alt="">
</p>

<h1 align="center">FlashTDA</h1>

<p align="center">
  Preserve the geometry of embeddings during training.<br>
  GPU-accelerated topological losses for PyTorch and JAX, with BF16 support.
</p>

<p align="center">
  <a href="https://github.com/Xenomirant/flashtda/actions/workflows/tests.yml"><img src="https://github.com/Xenomirant/flashtda/actions/workflows/tests.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://pypi.org/project/flashtda/"><img src="https://img.shields.io/pypi/v/flashtda" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

A teacher model might represent each token with 768 features and a student with just 128.
FlashTDA lets the student learn how the tokens are arranged in the teacher’s embedding space.
It uses persistent homology to find the distances at which loops or cavities appear and disappear,
then penalizes changes in those distances.

## Applications

- **Distill a model** while preserving relationships between tokens or image patches.
- **Compress embeddings** with a projection that preserves the shape of a point cloud.
- **Analyze a network** by comparing [persistence diagrams](docs/api-guide.md) across layers.
- **Study spatial data** by measuring connected components and holes in images and volumes.

## Performance

<!-- highlight -->
**Up to 99× faster in JAX and 60× in PyTorch** than [GUDHI CPU pairing](docs/library-comparison.md#gpu-comparison) on batches of 64-point clouds.

<a href="docs/library-comparison.md#gpu-comparison">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gpu-comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/gpu-comparison.svg">
  <img alt="Median wall time for 8 to 4,096 point clouds on a log scale. At 4,096 clouds Ripser++ took 29,729.43 ms, GUDHI 704.60 ms, FlashTDA PyTorch 12.99 ms and FlashTDA JAX 7.15 ms." src="docs/figures/gpu-comparison.svg">
</picture>
</a>

On an H100, the BF16 loop loss and gradient for 4,096 clouds took **7.15 ms in JAX** and **12.99 ms in PyTorch**, compared with 704.60 ms using GUDHI. [Full benchmark results](docs/library-comparison.md#gpu-comparison)
<!-- /highlight -->

## Installation

Install FlashTDA from [PyPI](https://pypi.org/project/flashtda/) for your framework.

- **PyTorch** `pip install "flashtda[torch]"`
- **JAX** `pip install "flashtda[jax]"`

For GPU training, start with a CUDA-enabled build of your framework. FlashTDA ships precompiled
PyTorch kernels. For JAX on Linux x86-64, install the [matching CUDA add-on](docs/deployment.md#jax-cuda)
from [GitHub Releases](https://github.com/Xenomirant/flashtda/releases/tag/v0.1.0).

## Getting started

Pass embeddings shaped `(groups, points, features)` with the same points in the same order.
The specialized GPU kernels process groups in parallel, with 64 points per group for loops (H1)
or 32 for cavities (H2).

In a PyTorch training step, add the loop loss to your usual objective.

```python
from flashtda.torch import geometry

topology = geometry.h1_loss(teacher, student)
loss = task_loss + weight * topology
loss.backward()
```

The topological loss sends gradients only to the student. When you use it for training alone,
you can deploy the model without FlashTDA.

[PyTorch and JAX examples](docs/quick-start.md) · [API guide](docs/api-guide.md) · [Platform support](docs/deployment.md) · [Contributing](CONTRIBUTING.md)
