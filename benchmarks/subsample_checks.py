'''
Checks of subsample averaging (H1) on large point clouds, on the accelerator:

    python benchmarks/subsample_checks.py [NAME=PATH.npy[:unit] ...]

With the suffix :unit a cloud is centred and its points are scaled to unit norm. Every cloud
(n, d) is then divided by the median distance of random pairs of its points. Two synthetic
clouds are added. QUICK=1 in the environment shrinks all sizes for a dry run.

1. Convergence of the average landscape in the number of subsets.
2. Distance between the average landscapes of two halves of one cloud and of different clouds.
3. Dependence on the subset size.
4. Time of one loss with its gradient with respect to all points, and of an exact computation.
'''
import os
import sys
import time

import numpy as np
import torch

from flashtda.torch import subsample
from flashtda.torch.summaries import landscapes, total_persistence

QUICK = bool(os.environ.get("QUICK"))
STEPS = os.environ.get("STEPS", "1234")                         # which of the four parts to run
dev = "cuda" if torch.cuda.is_available() else "cpu"
gen = torch.Generator(device=dev).manual_seed(0)
GRID = torch.linspace(0, 2, 256, device=dev)
SIZE, LEVELS = (16, 3) if QUICK else (64, 3)
REF, COUNTS, REPS, PAIR = (512, (16, 64), 2, 256) if QUICK else (32768, (16, 64, 256, 1024, 4096), 8, 4096)


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def normalised(x):
    x = torch.as_tensor(x, dtype=torch.float32, device=dev)
    i, j = torch.randint(len(x), (2, 100000), generator=gen, device=dev)
    d = (x[i] - x[j]).norm(dim=1)
    return x / d[d > 0].median()


def landscape(x, count, size=SIZE):
    with torch.no_grad():
        return subsample.mean_landscape(x, subsample.sample_subsets(len(x), size, count, gen, dev), GRID, LEVELS)


def sup(a, b):
    return float((a - b).abs().max())


clouds = {}
for arg in sys.argv[1:]:
    name, path = arg.split("=")
    x = np.load(path.removesuffix(":unit"))
    if path.endswith(":unit"):
        x = x - x.mean(0)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    clouds[name] = normalised(x)
n = 2000 if QUICK else 50000
rng = np.random.default_rng(0)
clouds["gauss16"] = normalised(rng.normal(size=(n, 16)))
t = rng.uniform(0, 2 * np.pi, n)
clouds["circle"] = normalised(np.stack((np.cos(t), np.sin(t)), 1) + 0.1 * rng.normal(size=(n, 2)))
print("device", dev, torch.cuda.get_device_name() if dev == "cuda" else "", "| subsets of", SIZE, "points")
for name, x in clouds.items():
    print(f"  {name}: {tuple(x.shape)}")

if "1" in STEPS:
    print(f"\n1. Convergence: sup distance to the average over {REF} subsets, mean of {REPS} repetitions")
    print(f"{'cloud':>12}{'height':>9}" + "".join(f"{c:>9}" for c in COUNTS) + "   error * sqrt(count) / height")
    for name, x in clouds.items():
        ref = landscape(x, REF)
        err = [np.mean([sup(landscape(x, c), ref) for _ in range(REPS)]) for c in COUNTS]
        height = float(ref.max())
        print(f"{name:>12}{height:>9.5f}" + "".join(f"{e:>9.5f}" for e in err) + "   "
              + (" ".join(f"{e * c ** 0.5 / height:.2f}" for e, c in zip(err, COUNTS)) if height > 1e-4 else "no bars"), flush=True)

if "2" in STEPS:
    print(f"\n2. Sup distance between average landscapes of {PAIR} subsets, relative to the larger height.")
    print("   Rows and columns: first and second halves of the clouds. Diagonal: two halves of one cloud.")
    halves = {}
    for name, x in clouds.items():
        p = torch.randperm(len(x), generator=gen, device=dev)
        halves[name] = (landscape(x[p[:len(x) // 2]], PAIR), landscape(x[p[len(x) // 2:]], PAIR))
    print(f"{'':>12}" + "".join(f"{b:>12}" for b in halves))
    for a, (la, _) in halves.items():
        row = [(sup(la, lb), max(float(la.max()), float(lb.max()))) for lb in (h[1] for h in halves.values())]
        print(f"{a:>12}" + "".join(f"{d / h:>12.3f}" if h > 1e-4 else f"{'no bars':>12}" for d, h in row), flush=True)

if "3" in STEPS:
    print("\n3. Subset size: bars per subset, total persistence, height of the first level, time and memory of the bars")
    print(f"{'cloud':>12}{'size':>6}{'count':>7}{'bars':>8}{'total':>9}{'height':>9}{'ms':>9}{'MB':>8}")
    for name, x in clouds.items():
        for size, count in ((16, 64), (32, 64)) if QUICK else ((16, 4096), (32, 4096), (64, 1024), (128, 512), (256, 128)):
            idx = subsample.sample_subsets(len(x), size, count, gen, dev)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                sync()
                start = time.perf_counter()
                bars, mask = subsample.subset_bars(x, idx)
                sync()
                ms = (time.perf_counter() - start) * 1e3
                lam = landscapes(bars, mask, GRID, 1).mean(0)
            mb = torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else float("nan")
            print(f"{name:>12}{size:>6}{count:>7}{float(mask.sum()) / count:>8.1f}{float(total_persistence(bars, mask).mean()):>9.4f}"
                  f"{float(lam.max()):>9.4f}{ms:>9.1f}{mb:>8.0f}", flush=True)

if "4" in STEPS:
    print("\n4. Time of the loss |average landscape|^2 with its gradient with respect to all points, ms")
    count = 64 if QUICK else 1024
    print(f"{'cloud':>12}{'points':>8}{'count':>7}{'torch':>9}{'jax, pairs outside jit':>24}{'jax, one jit':>14}{'grad diff':>12}{'loss diff':>12}")
    try:
        import jax
        import jax.numpy as jnp
        from flashtda.jax import bounds as jax_h1, static as jax_static, subsample as jax_subsample
    except ImportError:
        jax = None
    for name, x in clouds.items():
        idx = subsample.sample_subsets(len(x), SIZE, count, gen, dev)
        leaf = x.clone().requires_grad_(True)

        def step():
            leaf.grad = None
            subsample.mean_landscape(leaf, idx, GRID, LEVELS).square().sum().backward()
            sync()

        step()
        start = time.perf_counter()
        for _ in range(3):
            step()
        t_torch = (time.perf_counter() - start) / 3 * 1e3
        assert bool(torch.isfinite(leaf.grad).all())
        t_pairs = t_jit = diff = vdiff = float("nan")
        if jax:
            xj, ij, gj = jnp.asarray(x.cpu().numpy()), jnp.asarray(idx.cpu().numpy()), jnp.asarray(GRID.cpu().numpy())
            bounds = jax_h1.calibrate_bounds(jax_subsample.subset_distances(xj, ij[:256]))
            grad = jax.jit(jax.grad(lambda x, pairs: jnp.sum(jax_subsample.mean_landscape_from_pairs(x, ij, pairs, gj, LEVELS) ** 2)))

            def step_pairs(bounds):
                pairs, bounds = jax_subsample.subset_pairs(xj, ij, bounds)
                return grad(xj, pairs).block_until_ready(), bounds

            g, bounds = step_pairs(bounds)                               # the bounds grow here if they were too small
            step_pairs(bounds)
            start = time.perf_counter()
            for _ in range(3):
                g, _ = step_pairs(bounds)
            t_pairs = (time.perf_counter() - start) / 3 * 1e3

            def loss(x):
                lam, overflow = jax_static.mean_landscape(x, ij, gj, LEVELS, max_pairs=bounds[0], max_generators=bounds[1])
                return jnp.sum(lam ** 2), overflow

            one = jax.jit(jax.grad(loss, has_aux=True))
            g2, overflow = one(xj)
            g2.block_until_ready()
            start = time.perf_counter()
            for _ in range(3):
                one(xj)[0].block_until_ready()
            t_jit = (time.perf_counter() - start) / 3 * 1e3
            assert not bool(overflow) and np.allclose(np.asarray(g), np.asarray(g2), atol=1e-6)
            # float32 distances differ in the last bits between the frameworks, so a few pairs may differ
            diff = float(np.abs(np.asarray(g) - leaf.grad.cpu().numpy()).max()) / max(float(leaf.grad.abs().max()), 1e-30)
        value = float(subsample.mean_landscape(x, idx, GRID, LEVELS).square().sum())
        vdiff = abs(float(loss(xj)[0]) - value) / max(value, 1e-30)
        print(f"{name:>12}{len(x):>8}{count:>7}{t_torch:>9.1f}{t_pairs:>24.1f}{t_jit:>14.1f}{diff:>12.1e}{vdiff:>12.1e}", flush=True)

    try:
        from ripser import ripser
        print("\n   Exact H1 of one subset with Ripser on the CPU, s")
        for name, x in clouds.items():
            row = []
            for size in (200,) if QUICK else (1000, 2000):
                pts = x[torch.randperm(len(x), generator=gen, device=dev)[:size]].cpu().numpy().astype(np.float64)
                start = time.perf_counter()
                bars = ripser(pts, maxdim=1)["dgms"][1]
                row.append(f"{size} points: {time.perf_counter() - start:.1f} s, {len(bars)} bars")
            print(f"{name:>12}  " + " | ".join(row), flush=True)
    except ImportError:
        pass
print("DONE")
