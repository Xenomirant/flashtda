# FlashTDA API guide

[Quick start](../README.md#quick-start) · [Interface contract](contract.md) · [Endpoint losses](endpoint-kernels.md)

JAX users need PyTorch for sparse Rips, radius graphs, clique H2 and Betti matching pairs.
On CUDA, JAX widens half-precision coordinates to float32 for Gram multiplication
to avoid an H100 compiler crash. Allow memory for the wider operands. For distances
between very close points, use `order="differences"`.

## Modules

The two backends `flashtda.torch` and `flashtda.jax` share an [interface](contract.md).

| Layer | Modules | Content |
|---|---|---|
| Kernels | `mst`, `h1`, `h2` | Pairs of simplices of the Rips filtration in dimensions 0, 1 and 2 for batches of clouds, no gradient |
| Graphs, images | `sparse`, `cubical`, `clique` | Degree 0 of graphs with vertex values (elder rule), images and volumes (every degree), degrees 1 and 2 of clique complexes of sparse graphs and top-k graphs of attention maps with a certified threshold |
| Sparse filtrations | `sparse_rips` (PyTorch) | One large cloud of low intrinsic dimension at every scale: degrees 0 through 2 within the factor 1 / (1 - eps) of Rips, on O(n) edges |
| Batched H1 in JIT | `adaptive` (JAX) | Calibrate two capacities once, then retry only overflowing clouds on the device. Check the final overflow flags before taking an optimizer step. |
| Static tier | `static`, `bounds` (JAX) | The same functions for one cloud with static shapes, for use inside `jit`. Bounds of the H1 and H2 kernels: calibration with a stated probability of overflow, enlargement on overflow |
| Distances | `distances` | Distance matrices and distances of selected pairs of points (bf16 and fp16 clouds use `order="exact"` by default and combine gradients in float32), `block_distances` for points whose coordinates come in blocks |
| Feature matching | [`geometry.h1_loss` and `geometry.h2_loss`](endpoint-kernels.md) | Frozen reference, first-order feature gradient, optional projection. The PyTorch wheel includes CUDA accelerators for H1 at 64 points and H2 at 32 points. For JAX see [CUDA add-ons and local builds](deployment.md). |
| Eager training | [`geometry.H1Loss` and `geometry.H2Loss`](prepared.md) (PyTorch) | Optional loss-only CUDA Graph replay for repeated input shapes. Use `cuda_graph=True` to opt in. |
| Feature regularization | `geometry.lune_loss` | Experimental local distance matching for aligned feature clouds. Includes tree edges and computes no persistence pairs. |
| Bars | `bars` | [birth, death] values of the pairs, differentiable. For coordinates the values come from the paired points |
| Summaries | `summaries` | Persistence landscapes, total persistence, `diagrams` (lists of (k, 2) arrays for ripser, persim, Gudhi) |
| Segmentation | `betti_matching`, `balance` | 2-D and 3-D Betti matching and gradient-norm balancing |
| Losses | `rtd`, `subsample` | RTD, RTD-Lite, SRTD-Lite, Max-RTD-Lite. Averages over random subsets for clouds of any size; `ph_dimension`, the persistent-homology dimension of a cloud or a distance matrix |

## Choosing a filtration

Choose a filtration based on the guarantee you need. FlashTDA chooses the internal reduction and memory layout.

| Input and question | Function | Result |
|---|---|---|
| Clouds or dissimilarity matrices of up to about 10^4 points (batches of small ones), any symmetric dissimilarity | `bars.cloud_bars`, `bars.rips_bars` | exact, every scale, degrees 0 to 2 |
| A large cloud or matrix, features up to a cutoff: a radius, or the k strongest entries per row (attention maps) | `sparse.radius_graph` or `clique.top_k_graph`, then `sparse.h0_pairs`, `clique.h1_pairs` or `clique.h2_pairs` | exact below the cutoff (certified for top-k), degrees 0 through 2 |
| A large cloud, or a metric space given by its distance matrix (`dist=True`), with low-dimensional structure (curves, surfaces, clusters of such), every scale | `sparse_rips.sparse_rips_bars` (PyTorch) | within the factor 1 / (1 - eps) of exact, degrees 0 through 2 |
| A large cloud without such structure (high-dimensional noise, token embeddings) | `subsample` (subsets, landmarks), or the first row up to its size | estimates of a sample, or 2 x covering radius |

Use `sparse_rips.edges_per_point(x)` to estimate sparsity on up to 4,096 points. The builder raises `NotSparse` when a cloud exceeds its cap of edges per point.

## PyTorch examples

```python
import torch
from flashtda.torch.rtd import rtd_lite        # or flashtda.jax.rtd
inputs, latents = torch.randn(32, 8), torch.randn(32, 3)
loss = rtd_lite(inputs, latents)

from flashtda.torch import bars, subsample    # or flashtda.jax
x = torch.randn(4, 32, 3)
values, mask = bars.persistence(x, dim=1)    # x: (B, n, d) -> (B, P, 2) differentiable [birth, death]; dist=True for (B, n, n)
values, mask = bars.cloud_bars(x)             # the same call by its own name, with its options
values, mask = bars.cloud_bars(x, dim=2)      # H2, clouds of some hundreds of points
values, mask = bars.cloud_bars(x, batch_size=8)   # PyTorch: kernels on pieces of a large batch (memory)

x, y = torch.randn(128, 3), torch.randn(128, 3)
idx = subsample.sample_subsets(len(x), size=64, count=16)     # clouds of any size
grid = torch.linspace(0, 2, 256)
loss = (subsample.mean_landscape(x, idx, grid) - subsample.mean_landscape(y, idx, grid)).square().mean()
```

### A large cloud with low intrinsic dimension

```python
import torch
from flashtda.torch import sparse_rips
x = torch.randn(128, 2, requires_grad=True)
step = 0
few, complete = sparse_rips.edges_per_point(x)             # is x sparse? far below `complete`: yes
bars = sparse_rips.sparse_rips_bars(x, dim=1, eps=0.5)     # (P, 2), within the factor 1 / (1 - eps) of Rips, differentiable
# in a training loop: choose the points of the filtration every so many steps and keep them in between,
# so that the bars move continuously with x from step to step (they jump when the choice is made anew)
if step % 50 == 0:
    rounds = sparse_rips.sparse_rips_graph(x, eps=0.5)[2]
loss = sparse_rips.sparse_rips_bars(x, 1, 0.5, rounds=rounds)[:, 1].sum()
```

## JAX diagrams inside JIT

In JAX the general H1 and H2 kernels have static shapes with the bounds `max_pairs` and
`max_generators`. The functions above find the bounds from the data, so they run eagerly and
under `jax.grad`. Inside `jit` use `flashtda.jax.static` with explicit bounds
(`limits = bounds.calibrate(D, dim)`, then `static.cloud_bars(x, dim, **limits)`).
Always check the overflow flag before using the bars or their gradients.
`bounds.calibrate_bounds` chooses them from sample clouds with a stated probability of
overflow, and `bounds.rips_pairs_batch` enlarges them when they were too small. For clouds of
more than a few hundred points also pass `bounds.calibrate_limits` (`max_kept`, `max_rows`),
which keep the compiled program as small as the eager one.

## PyTorch diagram pairing

On CUDA, PyTorch automatically uses the compiled H1 pairing kernel for 3–64 points
when the kernels are installed. The general solver handles batches with a
cloud above 192 births. See the [training guide](bf16-kernels.md) for
the JAX retry API and how to choose a derivative at zero persistence.
