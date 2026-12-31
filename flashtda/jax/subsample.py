'''
Persistence of random subsamples of a point cloud, averaged over the subsamples (JAX), the same
interface as `flashtda.torch.subsample`. See there for the definitions and the references.

    idx = sample_subsets(key, len(x), size=64, count=512)
    loss = jnp.sum((mean_landscape(x, idx, grid) - mean_landscape(y, idx, grid)) ** 2)

`subset_bars`, `mean_landscape` and `mean_total_persistence` find the bounds of the kernels
themselves, so they work eagerly and under `jax.grad`, not inside `jit` (see
`flashtda.jax.bars`). For a jitted loss either find the pairs outside,

    pairs, bounds = subset_pairs(x, idx, bounds)                 # no gradient, always valid
    loss = jax.jit(lambda x: jnp.sum(mean_landscape_from_pairs(x, idx, pairs, grid) ** 2))

or use the functions of `flashtda.jax.static` with static bounds and an overflow flag.
'''
from functools import partial

import jax
import jax.numpy as jnp

from . import _tuning, bars as _bars, static
from .bounds import rips_pairs_batch
from .distances import _working, gram_distances, pairwise_distances
from .summaries import landscapes, total_persistence
from .._checks import require


def sample_subsets(key, n: int, size: int, count: int):
    '''`count` subsets of `size` distinct indices out of n, uniformly at random, (count, size) int32.'''
    require(0 < size <= n, 'size must be between 1 and the number of points')

    def one(k):
        return jax.lax.top_k(jax.random.uniform(k, (n,)), size)[1]

    return jax.lax.map(one, jax.random.split(key, count), batch_size=max(1, min(count, _tuning.SUBSAMPLE_CHUNK // n))).astype(jnp.int32)


@partial(jax.jit, static_argnames=("size", "dist"))
def _landmarks(x, first, size, dist):
    # Wide half-precision clouds can overflow their squared norms or lose
    # all separation in the Gram subtraction. Keep supplied distances intact.
    if not dist:
        x = _working(x)
    sq = jnp.sum(x * x, axis=1)
    # NaN is +inf (user, 2026-12-07); a point with NaN coordinates (NaN distances) is left out: never chosen but at random
    nan = jnp.isnan(x)
    out = jnp.any(nan, axis=1) & jnp.all(nan | jnp.eye(x.shape[0], dtype=bool), axis=1) if dist else jnp.any(nan, axis=1)

    def distances(i):
        # full precision: on GPUs a float32 product defaults to TF32 (relative error about 1e-3)
        d = x[i] if dist else jnp.sqrt(jnp.maximum(sq[i][:, None] + sq[None, :] - 2.0 * jnp.matmul(x[i], x.T, precision=jax.lax.Precision.HIGHEST), 0.0))
        return jnp.where(out, -jnp.inf, jnp.where(jnp.isnan(d), jnp.inf, d))

    def step(far, _):                                              # far: (count, n) distance to the chosen points
        i = jnp.argmax(far, axis=1)
        return jnp.minimum(far, distances(i)), i

    rest = jax.lax.scan(step, distances(first), None, length=size - 1)[1]
    return jnp.concatenate((first[None], rest)).T.astype(jnp.int32)


def landmark_subsets(key, x, size: int, count: int, dist: bool = False):
    '''
    `count` subsets of `size` points of the cloud x (n, d), or of a distance matrix x (n, n) if
    dist = True, by farthest-point sampling from a uniformly random first point, (count, size)
    int32. See `flashtda.torch.subsample.landmark_subsets`.
    '''
    require(0 < size <= x.shape[0], 'size must be between 1 and the number of points')
    return _landmarks(jax.lax.stop_gradient(x), jax.random.randint(key, (count,), 0, x.shape[0]), size, dist)


def _left_out(x, idx, D):
    '''The distances D (count, size, size) of the subsets with those of a point with a NaN coordinate at +inf: left out
    (user, 2026-12-07); D is computed with 0 for NaN, which keeps the centre and the gradients finite.'''
    out = jnp.any(jnp.isnan(x), axis=-1)[idx]
    return jnp.where(out[:, :, None] | out[:, None, :], jnp.inf, D)


@jax.jit
def _exact_distances(x, idx):
    y = jnp.where(jnp.any(jnp.isnan(x), axis=-1, keepdims=True), 0.0, x)
    return _left_out(x, idx, jax.lax.map(lambda i: pairwise_distances(y[i]), idx, batch_size=static._rows(x, idx, 0, False)))


@jax.jit
def _gram_distances(x, idx):
    y = jnp.where(jnp.any(jnp.isnan(x), axis=-1, keepdims=True), 0.0, x)
    return _left_out(x, idx, jax.vmap(lambda i: gram_distances(y[i]))(idx))


def subset_distances(x, idx, dist: bool = False):
    '''
    Distance matrices (count, size, size) of the subsets `idx` of the cloud x (n, d),
    or of the points of a distance matrix x (n, n) if dist = True.
    '''
    return x[idx[:, :, None], idx[:, None, :]] if dist else _exact_distances(x, idx)


def subset_bars(x, idx, dim: int = 1, dist: bool = False, values: str = "hybrid"):
    '''
    Bars of the subsets `idx` (count, size) of the cloud x.

    Args:
    x: (n, d) points, or an (n, n) distance matrix if dist = True
    dim: 0, 1 or 2
    values: for points. "hybrid" (default): pairs from the Gram matrix in the precision of x,
    bar values from the coordinates of the paired points. Fast, and nearly equal distances may
    be ordered differently. "points": pairs from distances by differences of coordinates,
    values as in "hybrid". Exact in the precision of x. "gram": pairs and values from distance
    matrices formed through the Gram matrix (in float32 the small distances lose precision)

    Returns
    bars: (count, P, 2) array of [birth, death], differentiable with respect to x, zero on the padding
    mask: (count, P) bool array, False on the padding
    '''
    if dist:
        return _bars.rips_bars(subset_distances(x, idx, True), dim)
    if values == "gram":
        return _bars.rips_bars(_gram_distances(x, idx), dim)
    require(values in ("points", "hybrid"), "values must be 'points', 'hybrid' or 'gram'")
    D = (_exact_distances if values == "points" else _gram_distances)(jax.lax.stop_gradient(x), idx)
    birth, death, mask, _ = _bars.rips_pairs(D, dim)
    return _bars.bars_from_points(x[idx], birth, death, mask), mask


def mean_landscape(x, idx, grid, levels: int = 3, dim: int = 1, dist: bool = False, values: str = "hybrid"):
    '''
    Average persistence landscape (levels, T) of the subsets `idx` of the cloud x,
    differentiable with respect to x. See `subset_bars` for the arguments.
    '''
    bars, mask = subset_bars(x, idx, dim, dist, values)
    return jnp.mean(landscapes(bars, mask, grid, levels), axis=0)


def mean_total_persistence(x, idx, p: float = 1.0, dim: int = 1, dist: bool = False, values: str = "hybrid"):
    '''Average total persistence of the subsets `idx` of the cloud x, differentiable with respect to x.'''
    bars, mask = subset_bars(x, idx, dim, dist, values)
    return jnp.mean(total_persistence(bars, mask, p))


def ph_dimension(key, x, dim: int = 0, alpha: float = 1.0, sizes=None, subsets: int = 7, dist: bool = False, values: str = "hybrid"):
    '''
    Persistent-homology dimension of the cloud x in degree `dim`: alpha / (1 - m), with m the
    least-squares slope of log E against log n over `sizes` (by default 8 sizes from 40 to n at
    equal steps) and E(n) the mean over `subsets` random subsets of n points of the sum of
    (death - birth)^alpha over their bars. See `flashtda.torch.subsample.ph_dimension` for the
    sources, the arguments and the reading of the result. For concrete x (one compilation per size).

    Returns the dimension (differentiable with respect to x), the sizes (S,) and E (S, subsets).
    '''
    n = x.shape[0]
    if sizes is None:
        require(n >= 80, "sizes: the default ones start at 40 points; give `sizes` for a cloud of fewer than 80 points")
        sizes = [int(round(40 + i * (n - 40) / 7)) for i in range(8)]
    sizes = sorted({int(size) for size in sizes})
    require(len(sizes) >= 2 and sizes[0] >= 2 and sizes[-1] <= n, "sizes: at least two different numbers of points between 2 and n")
    rows = []
    for i, size in enumerate(sizes):
        idx = jnp.arange(n)[None] if size == n else sample_subsets(jax.random.fold_in(key, i), n, size, subsets)
        bars, mask = subset_bars(x, idx, dim, dist, values)
        rows.append(jnp.broadcast_to(total_persistence(bars, mask, alpha), (subsets,)))
    E = jnp.stack(rows)
    mean = jnp.mean(E, axis=1)
    if not bool(jnp.all(mean > 0)):                              # the message only then: under grad `mean` is traced (2026-12-08)
        raise ValueError(f"no bars of degree {dim} at {[size for size, e in zip(sizes, mean.tolist()) if e <= 0]} points: use larger sizes")
    u = jnp.log(jnp.asarray(sizes, dtype=E.dtype))
    u = u - jnp.mean(u)
    slope = jnp.sum(u * jnp.log(mean)) / jnp.sum(u * u)
    return alpha / (1 - slope), jnp.asarray(sizes), E


# Pairs found outside `jit`, bars and summaries inside

def subset_pairs(x, idx, bounds: tuple[int, int] | None = None, dist: bool = False, dim: int = 1):
    '''
    Pairs of dimension `dim` (1 or 2) of the subsets `idx` of the cloud x through
    `bounds.rips_pairs_batch`. Returns (birth, death, mask) and the bounds that were used, to
    be passed to the next call.
    '''
    birth, death, mask, bounds = rips_pairs_batch(subset_distances(x, idx, dist), bounds, dim)
    return (birth, death, mask), bounds


def bars_from_pairs(x, idx, pairs, dist: bool = False):
    '''Bars (count, max_pairs, 2) and mask of the pairs of `subset_pairs`, differentiable with respect to x, jit compatible.'''
    birth, death, mask = pairs
    f = static.bars_from_distances if dist else static.bars_from_points
    return jax.vmap(lambda i, b, d, m: f(static._cloud(x, i, dist), b, d, m))(idx, birth, death, mask), mask


def mean_landscape_from_pairs(x, idx, pairs, grid, levels: int = 3, dist: bool = False):
    '''Average persistence landscape (levels, T) for the pairs of `subset_pairs`, differentiable with respect to x.'''
    bars, mask = bars_from_pairs(x, idx, pairs, dist)
    return jnp.mean(landscapes(bars, mask, grid, levels), axis=0)
