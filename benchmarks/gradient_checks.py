'''
Where the gradients of the PyTorch and JAX backends differ. For random subsets of a cloud, both
backends find the H1 pairs from the same distances (differences of coordinates). The loss is
|average landscape|^2 as in `subsample_checks.py`, or the average of the sum of squared
lengths of the bars (a summary without a choice among equal values).

1. float64: pairs and gradients of the two backends.
2. float32: subsets whose pairs differ, how far the bars of the two sets of pairs are apart
   (in float64, relative to the longest bar), and the gradients on all subsets and on the
   subsets with equal pairs.
3. float32, PyTorch alone: pairs from differences of coordinates against pairs through the
   Gram matrix (the default of `subsample`), the bars in units of the median distance.

    python benchmarks/gradient_checks.py [POINTS] [SIZE] [COUNT]
'''
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from flashtda.jax import subsample as jax_subsample  # noqa: E402
from flashtda.jax.summaries import landscapes as jax_landscapes, total_persistence as jax_total_persistence  # noqa: E402
from flashtda.torch import bars as torch_bars, subsample  # noqa: E402
from flashtda.torch.distances import gram_distances, pairwise_distances  # noqa: E402
from flashtda.torch.summaries import landscapes, total_persistence  # noqa: E402

N, SIZE, COUNT = (int(a) for a in sys.argv[1:4]) if len(sys.argv) > 3 else (20000, 64, 256)
LEVELS = 3


def pair_sets(birth, death, mask):
    '''Per subset the set of (birth edge, death edge) of its pairs.'''
    birth, death, mask = (np.asarray(a) for a in (birth, death, mask))
    return [{(*b, *d) for b, d in zip(birth[i][mask[i]].tolist(), death[i][mask[i]].tolist())} for i in range(len(mask))]


def sorted_bars(x64, row, pairs, tol=1e-9):
    '''Bars longer than tol (relative) of a set of pairs from float64 coordinates, sorted.'''
    p = np.array(sorted(pairs)).reshape(-1, 4)
    c = x64[row]
    bars = np.stack((np.linalg.norm(c[p[:, 0]] - c[p[:, 1]], axis=1), np.linalg.norm(c[p[:, 2]] - c[p[:, 3]], axis=1)), 1)
    bars = bars[bars[:, 1] - bars[:, 0] > tol * bars.max(initial=1.0)]      # equal distances give bars of zero length
    return np.sort(bars, axis=0)                                             # equal births may differ in the last bit


def run(x64, idx, dtype):
    x = x64.astype(dtype)
    grid = np.linspace(0, 2, 256).astype(dtype)
    xt, it, gt = torch.tensor(x), torch.tensor(idx), torch.tensor(grid)
    with torch.no_grad():
        tb, td, tm, _ = torch_bars.rips_pairs(pairwise_distances(xt[it]), 1)
    xj, ij, gj = jnp.asarray(x), jnp.asarray(idx), jnp.asarray(grid)
    (jb, jd, jm), _ = jax_subsample.subset_pairs(xj, ij)
    a, b = pair_sets(tb, td, tm), pair_sets(jb, jd, jm)
    same = np.array([p == q for p, q in zip(a, b)])
    gaps = []
    for i in np.nonzero(~same)[0]:
        p, q = sorted_bars(x64, idx[i], a[i]), sorted_bars(x64, idx[i], b[i])
        gaps.append(np.abs(p - q).max(initial=0.0) / p.max(initial=1.0) if p.shape == q.shape else np.inf)

    def grads(keep, summary):
        wt, wj = torch.tensor((keep / len(keep)).astype(dtype)), jnp.asarray((keep / len(keep)).astype(dtype))
        leaf = xt.clone().requires_grad_(True)
        bars = torch_bars.bars_from_points(leaf[it], tb, td, tm)
        if summary == "landscape":
            (landscapes(bars, tm, gt, LEVELS) * wt[:, None, None]).sum(0).square().sum().backward()
        else:
            (total_persistence(bars, tm, 2.0) * wt).sum().backward()

        def loss(x):
            bars, mask = jax_subsample.bars_from_pairs(x, ij, (jb, jd, jm))
            if summary == "landscape":
                return jnp.sum(jnp.sum(jax_landscapes(bars, mask, gj, LEVELS) * wj[:, None, None], axis=0) ** 2)
            return jnp.sum(jax_total_persistence(bars, mask, 2.0) * wj)

        g, h = leaf.grad.numpy(), np.asarray(jax.grad(loss)(xj))
        return np.abs(g - h).max() / np.abs(g).max()

    print(f"{np.dtype(dtype).name}: {int((~same).sum())} of {len(same)} subsets with different pairs, "
          f"their bars of positive length apart by at most {max(gaps, default=0.0):.1e} of the longest bar")
    for summary in ("landscape", "total persistence"):
        print(f"  {summary}, largest difference of the gradients relative to the largest gradient: "
              f"all subsets {grads(np.ones(len(same)), summary):.1e}, subsets with equal pairs {grads(same.astype(float), summary):.1e}")


def routes(x64, idx):
    '''PyTorch alone in float32: pairs from differences of coordinates against pairs through the Gram matrix.'''
    xt, it = torch.tensor(x64.astype(np.float32)), torch.tensor(idx)
    gt = torch.linspace(0, 2, 256)
    out = []
    for order in ("exact", "gram"):
        leaf = xt.clone().requires_grad_(True)
        with torch.no_grad():
            pairs = torch_bars.rips_pairs(pairwise_distances(leaf[it]) if order == "exact" else gram_distances(leaf[it], leaf.dtype), 1)[:3]
        landscapes(torch_bars.bars_from_points(leaf[it], *pairs), pairs[2], gt, LEVELS).mean(0).square().sum().backward()
        out.append((pair_sets(*pairs), leaf.grad.numpy()))
    (a, g), (b, h) = out
    differ = [i for i in range(len(idx)) if a[i] != b[i]]
    gaps = []
    for i in differ:                                               # float32 turns equal distances into bars of length 1e-7
        p, q = sorted_bars(x64, idx[i], a[i], 1e-5), sorted_bars(x64, idx[i], b[i], 1e-5)
        gaps.append(np.abs(p - q).max(initial=0.0) if p.shape == q.shape else np.inf)
    print(f"float32, PyTorch, exact order against Gram order: {len(differ)} of {len(idx)} subsets with different pairs, their bars "
          f"apart by at most {max(gaps, default=0.0):.1e}, gradients differ by {np.abs(g - h).max() / np.abs(g).max():.1e} of the largest")


rng = np.random.default_rng(0)
for name, cloud in (("gauss16", rng.normal(size=(N, 16))), ("integer grid", rng.integers(0, 6, size=(N, 4)).astype(float))):
    cloud = cloud / np.median(np.linalg.norm(cloud[:1000, None] - cloud[None, :1000], axis=-1))
    idx = subsample.sample_subsets(N, SIZE, COUNT, generator=torch.Generator().manual_seed(0)).numpy()
    print(f"{name}: {COUNT} subsets of {SIZE} out of {N} points")
    run(cloud, idx, np.float64)
    run(cloud, idx, np.float32)
    routes(cloud, idx)
