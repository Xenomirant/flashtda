'''
Bar values from the coordinates of the paired points against distance matrices formed through
the Gram matrix, for float32 points on the accelerator:

    python benchmarks/precision_checks.py [NAME=PATH.npy[:unit] ...]

With the suffix :unit a cloud is centred and its points are scaled to unit norm. For 1024
subsets of 64 points and the loss |average H1 landscape|^2 with its gradient with respect to
all points, per method: the error of the average landscape relative to its height (reference:
float64 points and differences of coordinates), the time and the peak memory.

Methods, see `subsample.subset_bars`: "points" (pairs from differences of coordinates, values
from the paired points), "hybrid" (pairs from the Gram matrix in float32, values from the
paired points), "gram" (pairs and values from the Gram matrix, float64 in PyTorch and float32
in JAX).
'''
import os
import sys
import time

import numpy as np
import torch

from flashtda.torch import bars, distances, subsample
from flashtda.torch.summaries import landscapes

dev = "cuda" if torch.cuda.is_available() else "cpu"
gen = torch.Generator(device=dev).manual_seed(0)
SIZE, COUNT, LEVELS = (32, 64, 3) if os.environ.get("QUICK") else (64, 1024, 3)
try:
    import jax
    import jax.numpy as jnp
    from flashtda.jax import bounds as jax_bounds, distances as jax_distances, static as jax_static, subsample as jax_subsample
    from flashtda.jax.summaries import landscapes as jax_landscapes
except ImportError:
    jax = None


def measure(f, leaf):
    def step():
        leaf.grad = None
        lam = f(leaf)
        lam.square().sum().backward()
        if dev == "cuda":
            torch.cuda.synchronize()
        return lam.detach()
    step()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(3):
        lam = step()
    ms = (time.perf_counter() - start) / 3 * 1e3
    return lam, ms, torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else float("nan")


clouds = {}
for arg in sys.argv[1:]:
    name, path = arg.split("=")
    x = np.load(path.removesuffix(":unit")).astype(np.float64)
    if path.endswith(":unit"):
        x = x - x.mean(0)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    clouds[name] = x
rng = np.random.default_rng(0)
clouds["gauss16"] = rng.normal(size=(50000, 16))
clouds["gauss16+1000"] = clouds["gauss16"] + 1000.0

methods = ["torch points", "torch hybrid", "torch gram (float64)"] + (["jax points", "jax hybrid", "jax gram (float32)"] if jax else [])
print("device", dev, "|", COUNT, "subsets of", SIZE, "points | error of the landscape, ms, MB")
print(f"{'cloud':>14}{'bars':>7} | " + " | ".join(f"{m:^26}" for m in methods))
for name, x in clouds.items():
    x64 = torch.as_tensor(x, device=dev)
    idx = subsample.sample_subsets(len(x), SIZE, COUNT, gen, dev)
    scale = float(distances.pairwise_distances(x64[idx[:8]]).median())
    grid64 = torch.linspace(0, 2 * scale, 256, device=dev, dtype=torch.float64)
    with torch.no_grad():
        ref_bars, ref_mask = subsample.subset_bars(x64, idx)
        ref = landscapes(ref_bars, ref_mask, grid64, LEVELS).mean(0)
    height = float(ref.max())
    x32, grid = x64.float(), grid64.float()
    leaf = x32.clone().requires_grad_(True)
    runs = [measure(lambda z, v=v: subsample.mean_landscape(z, idx, grid, LEVELS, values=v), leaf) for v in ("points", "hybrid", "gram")]
    if jax:
        xj, ij, gj = jnp.asarray(x32.cpu().numpy()), jnp.asarray(idx.cpu().numpy()), jnp.asarray(grid.cpu().numpy())
        b = jax_bounds.calibrate_bounds(jax_subsample.subset_distances(xj, ij))
        for v in ("points", "hybrid", "gram"):
            def f(z, v=v):
                lam, _ = jax_static.mean_landscape(z, ij, gj, LEVELS, max_pairs=b[0], max_generators=b[1], values=v)
                return jnp.sum(lam ** 2), lam
            g = jax.jit(jax.grad(f, has_aux=True))
            g(xj)[0].block_until_ready()
            start = time.perf_counter()
            for _ in range(3):
                grad, lam = g(xj)
                grad.block_until_ready()
            runs.append((torch.as_tensor(np.asarray(lam), device=dev), (time.perf_counter() - start) / 3 * 1e3, float("nan")))
    cells = [(f"{float((lam.double() - ref).abs().max()) / height:>9.1e}" if height > 1e-4 * scale else f"{'no bars':>9}") + f"{ms:>9.1f}{mb:>8.0f}"
             for lam, ms, mb in runs]
    print(f"{name:>14}{float(ref_mask.sum()) / COUNT:>7.1f} | " + " | ".join(cells), flush=True)
print("DONE")
