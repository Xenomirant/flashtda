# FlashTDA

**GPU topological losses for PyTorch and JAX.** Preserve the geometry of your embeddings during BF16 training.

```python
loss = task_loss + weight * h1_loss(teacher_features, student_features)
```

[Quick start](docs/quick-start.md) · [API guide](docs/api-guide.md) · [Download v0.1.0](https://github.com/Xenomirant/flashtda/releases/tag/v0.1.0)

## Performance

<!-- highlight -->
**Up to 99× faster in JAX and 60× in PyTorch** for batches of 64-point clouds [vs. GUDHI CPU pairing](docs/library-comparison.md#gpu-comparison).

<a href="docs/library-comparison.md#gpu-comparison">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gpu-comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/gpu-comparison.svg">
  <img alt="Median wall time for 8 to 4,096 point clouds on a log scale. At 4,096 clouds Ripser++ took 29,729.43 ms, GUDHI 704.60 ms, FlashTDA PyTorch 12.99 ms and FlashTDA JAX 7.15 ms." src="docs/figures/gpu-comparison.svg">
</picture>
</a>
<!-- /highlight -->
