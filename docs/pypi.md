# FlashTDA

Differentiable persistent homology for PyTorch and JAX. Add a topological loss to BF16 training to preserve the geometry of embeddings across models with different feature dimensions.

```python
loss = task_loss + weight * h1_loss(teacher_features, student_features)
```

## Installation

Choose the extra for your framework. For GPU training, start with a CUDA-enabled build of PyTorch or JAX.

**PyTorch**

```sh
python -m pip install "flashtda[torch]"
```

The wheel includes precompiled PyTorch CUDA kernels and PyTorch kernel sources for Ascend.
For NPU setup and measured coverage, see the [Ascend guide](https://github.com/Xenomirant/flashtda/blob/main/docs/ascend.md).

**JAX**

```sh
python -m pip install "flashtda[jax]"
```

For the accelerated JAX losses on Linux x86-64, install the [CUDA add-on matching your jaxlib version](https://github.com/Xenomirant/flashtda/blob/main/docs/deployment.md#jax-cuda).

## Getting started

Use aligned point clouds with shape `(groups, points, features)`. The specialized CUDA losses use 64 points per cloud for loops (H1) or 32 for cavities (H2).

[PyTorch and JAX examples](https://github.com/Xenomirant/flashtda/blob/main/docs/quick-start.md) · [API guide](https://github.com/Xenomirant/flashtda/blob/main/docs/api-guide.md) · [Benchmarks](https://github.com/Xenomirant/flashtda/blob/main/docs/library-comparison.md)
