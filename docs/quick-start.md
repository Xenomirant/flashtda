# Quick start

[PyTorch](#pytorch) · [JAX](#jax) · [Installation options](deployment.md)

Start with GPU-enabled PyTorch or JAX. Install the [preview wheel](https://github.com/Xenomirant/flashtda/releases/tag/v0.1.0) in the same environment as your model.

```sh
python -m pip install 'numpy>=2' https://github.com/Xenomirant/flashtda/releases/download/v0.1.0/flashtda-0.1.0-py3-none-any.whl
```

PyTorch CUDA kernels come with the wheel. For JAX, install the [matching CUDA add-on](deployment.md#jax-cuda).

## Compress embeddings

The examples project **768 features to 128**. FlashTDA uses persistent homology to identify the edges where loops appear and disappear. The loss encourages the student to preserve those distances.

Pass tensors shaped `(groups, points, features)` with the points in the same order for both models. Each example uses eight groups of 64 points. Gradients flow through the student projection.

## PyTorch

```python
import torch
from flashtda.torch.geometry import h1_loss

teacher = torch.randn(8, 64, 768, device="cuda", dtype=torch.bfloat16)
project = torch.nn.Linear(768, 128, device="cuda", dtype=torch.bfloat16)
loss = h1_loss(teacher, project(teacher))
loss.backward()
```

For repeated shapes, [enable CUDA Graphs](prepared.md) to reduce PyTorch overhead.

## JAX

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

## Use it in training

Combine the losses before differentiation. Choose the weight using a validation set.

```python
loss = task_loss + weight * h1_loss(teacher_features, student_features)
```

To preserve cavities, use [`h2_loss` with groups of 32](endpoint-kernels.md). When you only use FlashTDA for training, you can [deploy the model without it](deployment.md).

## Further experiments

- Measure how many [nearest neighbours](promotion.md#training-and-refresh) survive compression.
- Track changes in [persistence diagrams](api-guide.md#jax-diagrams-inside-jit) across transformer layers.
- Use [Betti matching](api-guide.md#modules) to detect broken connections in a segmentation mask.

[API guide](api-guide.md) · [Stress testing](assessment.md) · [Contributing](../CONTRIBUTING.md) · [Citation](../CITATION.cff)
