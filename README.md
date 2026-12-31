# FlashTDA

**GPU topological losses for PyTorch and JAX.** Compress embeddings while preserving their geometry. Add one term to your training loss, even when the teacher and student have different feature dimensions.

```python
loss = task_loss + weight * h1_loss(teacher_features, student_features)
```

[Quick start](#quick-start) · [API guide](docs/api-guide.md) · [Download v0.1.0](https://github.com/Xenomirant/flashtda/releases/tag/v0.1.0)

## Performance

<!-- highlight -->
Compute the topological loss **up to 99× faster in JAX and 60× faster in PyTorch** compared with [GUDHI CPU pairing](docs/library-comparison.md#gpu-comparison).

<a href="docs/library-comparison.md#gpu-comparison">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gpu-comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/gpu-comparison.svg">
  <img alt="Median wall time for 8 to 4,096 point clouds on a log scale. At 4,096 clouds Ripser++ took 29,729.43 ms, GUDHI 704.60 ms, FlashTDA PyTorch 12.99 ms and FlashTDA JAX 7.15 ms." src="docs/figures/gpu-comparison.svg">
</picture>
</a>

Each cloud has 64 points. [Ripser++](docs/library-comparison.md#gpu-comparison) uses the GPU one cloud at a time. FlashTDA processes the batch together.
<!-- /highlight -->

[Compare H1 and H2 across batch sizes](docs/library-comparison.md) · [Enable CUDA Graphs in PyTorch](docs/prepared.md)

## Quick start

Start with GPU-enabled PyTorch or JAX.

```sh
python -m pip install 'numpy>=2' https://github.com/Xenomirant/flashtda/releases/download/v0.1.0/flashtda-0.1.0-py3-none-any.whl
```

PyTorch CUDA kernels come with the wheel. For JAX, install the [matching CUDA add-on](docs/deployment.md#jax-cuda).

Try compressing **768 features to 128**. FlashTDA uses persistent homology to find the edges that mark when loops appear and disappear. The loss encourages the student to preserve those distances.

Use `(groups, points, features)` tensors with the points in the same order for both models.

### PyTorch

```python
import torch
from flashtda.torch.geometry import h1_loss

teacher = torch.randn(8, 64, 768, device="cuda", dtype=torch.bfloat16)
project = torch.nn.Linear(768, 128, device="cuda", dtype=torch.bfloat16)
loss = h1_loss(teacher, project(teacher))
loss.backward()
```

### JAX

```python
import jax
import jax.numpy as jnp
from flashtda.jax.geometry import h1_loss

def objective(weights, teacher):
    return h1_loss(teacher, teacher @ weights)

kx, kw = jax.random.split(jax.random.key(0))
teacher = jax.random.normal(kx, (8, 64, 768), dtype=jnp.bfloat16)
weights = jax.random.normal(kw, (768, 128), dtype=jnp.bfloat16)
loss, grad = jax.jit(jax.value_and_grad(objective))(weights, teacher)
```

To preserve cavities instead of loops, use [`h2_loss` with groups of 32](docs/endpoint-kernels.md). When you only use FlashTDA for training, you can [deploy the model without it](docs/deployment.md).

## What else could you try?

- How many [nearest neighbours](docs/promotion.md#training-and-refresh) survive when you shrink an embedding?
- Which loops appear or disappear [between transformer layers](docs/api-guide.md#jax-diagrams-inside-jit)?
- Can a [segmentation loss](docs/api-guide.md#modules) catch a broken connection in a vessel mask?

[Share an experiment](https://github.com/Xenomirant/flashtda/issues/new/choose) or explore the [API examples](docs/api-guide.md).

[Stress testing](docs/assessment.md) · [How it works](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [Cite FlashTDA](CITATION.cff) · [MIT license](LICENSE)
