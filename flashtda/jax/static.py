'''
Static tier of the JAX backend: functions for one cloud with static shapes, for use inside
`jit`, `grad` and `vmap`. In dimensions 1 and 2 they take the bounds `max_pairs` and
`max_generators` and return the flag `overflow`, see `flashtda.jax.h1`, `flashtda.jax.h2` and
`flashtda.jax.bounds`. The keyword bounds `max_kept` (dimension 1) and `max_rows` (dimensions 1
and 2), measured by `bounds.calibrate_limits`, cut the memory of large clouds to that of the
eager wrappers; `rips_pairs`, `rips_bars`, `cloud_bars`, `h1_bars` and `h2_bars` take them
(the subset functions below work on small clouds, where they gain nothing). The interface shared with PyTorch (batches, no bounds) is in
`flashtda.jax.bars` and `flashtda.jax.subsample`.

Bars of one cloud in dimensions 0, 1 and 2, and averages over the subsets of a cloud.
'''
import functools

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

from . import _tuning
from .distances import _differences, _pair_distances, gram_distances, pair_distances
from .h1 import rips_h1_pairs
from .h2 import rips_h2_pairs
from .mst import mst_edges
from .summaries import landscapes, total_persistence
from .._checks import require


def rips_pairs(D, dim: int = 1, max_pairs: int | None = None, max_generators: int | None = None, **limits):
    '''
    Pairs of a distance matrix D (n, n) in dimension 0, 1 or 2.

    Returns
    birth, death: (P, 2) int32 arrays of edges. In dimension 0 the birth is (v, v), of length
    zero, and the deaths are the n - 1 edges of the minimum spanning tree (the infinite bar is
    omitted). In dimensions 1 and 2, P = max_pairs and an edge stands for the simplex whose
    longest edge it is
    mask: (P,) bool array, True only for finite deaths. Essential classes are omitted
    overflow: bool scalar, True when a bound was too small (the result is then not valid)
    '''
    D = jax.lax.stop_gradient(D)
    if dim == 0:
        death = mst_edges(D)
        birth = jnp.repeat(death[:, :1], 2, axis=1)
        mask, overflow = jnp.ones(death.shape[0], bool), jnp.array(False)
    else:
        require(dim in (1, 2), "Only dimensions 0, 1 and 2 are implemented")
        require(max_pairs is not None and max_generators is not None, "dim = 1, 2 need max_pairs and max_generators")
        require(max_pairs > 0 and max_generators > 0, "max_pairs and max_generators must be positive")
        for key in ("max_rows", "max_kept", "max_rank", "chunk"):
            require(limits.get(key) is None or limits[key] > 0, f"{key} must be positive")
        D = jnp.where(jnp.isnan(D), jnp.inf, D)
        if dim == 1:
            birth, death, mask, overflow = rips_h1_pairs(D, max_pairs, max_generators, **limits)
        else:
            kernel = functools.partial(rips_h2_pairs, max_pairs=max_pairs, max_generators=max_generators,
                                       max_rows=limits.get("max_rows"), chunk=limits.get("chunk"))
            birth, death, mask, overflow = _by_memory(kernel, D, 2)
    # The finite filtration is a prefix. Test the selected deaths before
    # reading lengths from coordinates where NaN padding has become zero.
    mask = mask & jnp.isfinite(D[death[:, 0], death[:, 1]])
    return jnp.where(mask[:, None], birth, 0), jnp.where(mask[:, None], death, 0), mask, overflow


def _by_memory(kernel, D, dim: int):
    '''`kernel(D)` with a batching rule: under `vmap` the clouds go as many at a time as fit in
    `_tuning.BATCH_BYTES` (XLA's figure for one cloud when the bound of `bounds._rows` would split the
    batch), one after the other when one is all that fits. The default rule vectorises the while loops of the kernel over the whole batch: every
    step of a loop then selects between the old and the new state of every cloud, label tables
    included (H2 of one cloud of 1,024 points under `vmap`: 39.6 against 2.6 s on a sphere, 20.9
    against 1.0 s on patches, shared GPU, 2026-12-08), and the memory grows with the batch. Used in
    dimension 2 only: the loops of H1 carry little, and its batches of 256 and 512 points were 30 to
    40% slower in pieces (32 clouds of 256 points 7.8 -> 10.8 ms).'''
    from .bounds import _rows
    f = custom_vmap(kernel)

    @f.def_vmap
    def rule(axis_size, in_batched, D):
        if not in_batched[0]:
            out = kernel(D)
        else:
            rows = _rows(D.shape[-1], dim)
            if rows < axis_size:                                   # the bound would split the batch: XLA's own figure
                per = _cloud_bytes(kernel.func, tuple(sorted(kernel.keywords.items())), D.shape[-1], D.dtype)
                rows = min(axis_size, max(1, _tuning.BATCH_BYTES // per)) if per else rows
            out = jax.lax.map(kernel, D, batch_size=rows if rows > 1 else None)
        return out, jax.tree.map(lambda _: in_batched[0], out)

    return f(D)


@functools.lru_cache(maxsize=64)
def _cloud_bytes(func, keywords, n: int, dtype):
    '''The bytes per cloud of `func(D, **keywords)` under `vmap`, by XLA's memory analysis of the kernel over two clouds
    (arguments, outputs and temporaries, halved); 0 when the backend gives none. Over one cloud `vmap` compiles the
    kernel without batching (128 points: 46 MB, as one cloud alone), over two the batched loops carry selects and copies
    (179 MB), and the share per cloud falls as the batch grows (8 clouds 580 MB; 256 points 674 MB over 2, 2,299 over
    8): half the figure of two bounds it. The bound of `bounds._rows`, 4 n^4 bytes in dimension 2, is above it from
    about 48 points on (64 points: 64 MB against 42; 128: 1,070 against 90; 256: 17,000 against 337) and split batches
    of small clouds that fit at once (128 clouds of 64 points 29.2 -> 23.9 ms, 64 of 128 153 -> 91 ms; GPU 0,
    2026-12-09); below it is under it (24 points: 1.3 against 2.2-2.5 MB, 32: 4.0 against 6.1-6.4). The figure costs
    one more compile of the kernel, so it is asked only where the bound would split the batch (where the bound says a
    batch fits and it does not: more than 800 clouds of at most 32 points, up to twice the budget). A sum of the
    kernel's arrays from the bounds fell 2-3 times short of XLA's figure.'''
    kernel = functools.partial(func, **dict(keywords))
    m = jax.jit(jax.vmap(kernel)).lower(jax.ShapeDtypeStruct((2, n, n), dtype)).compile().memory_analysis()
    if m is None:
        return 0
    return int(m.temp_size_in_bytes + m.argument_size_in_bytes + m.output_size_in_bytes) // 2


def bars_from_distances(D, birth, death, mask):
    '''Bars (P, 2) of the pairs, read from the distance matrix D (n, n). Zero on the padding.'''
    bars = jnp.stack((D[birth[:, 0], birth[:, 1]], D[death[:, 0], death[:, 1]]), axis=1)
    return jnp.where(mask[:, None], bars, 0.0)


def bars_from_points(x, birth, death, mask):
    '''Bars (P, 2) of the pairs, computed from the coordinates x (n, d). Zero on the padding.'''
    x = jnp.where(jnp.isnan(x), 0.0, x)                            # a padding row may name a point left out for NaN
    # Accumulate all endpoint contributions before rounding back to half.
    pairs = jnp.stack((birth, death), axis=1).reshape(-1, 2)
    bars = pair_distances(x, pairs).reshape(mask.shape[0], 2)
    return jnp.where(mask[:, None], bars, 0.0)


def rips_bars(D, dim: int = 1, max_pairs: int | None = None, max_generators: int | None = None, **limits):
    '''
    Bars of a distance matrix D (n, n).

    Returns
    bars: (P, 2) array of [birth, death], differentiable with respect to D, zero on the padding
    mask: (P,) bool array, True only for finite deaths. Essential classes are omitted
    overflow: bool scalar, True when a bound was too small (the result is then not valid)
    '''
    birth, death, mask, overflow = rips_pairs(D, dim, max_pairs, max_generators, **limits)
    return bars_from_distances(D, birth, death, mask), mask, overflow


def cloud_bars(x, dim: int = 1, max_pairs: int | None = None, max_generators: int | None = None, order: str = "auto",
               **limits):
    '''
    Bars of a cloud x (n, d), differentiable with respect to x. See `rips_bars` for the result.
    The values always come from the coordinates of the paired points. The pairs are found from
    distances as in `flashtda.jax.bars.cloud_bars` (order = "exact", "differences" or "gram",
    with "auto" equivalent to "exact").
    '''
    from .bars import ORDERS, _without_nan
    require(order in ORDERS, "order must be 'auto', 'exact', 'differences' or 'gram'")
    if order == "auto":
        order = "exact"
    x, absent = _without_nan(x)
    distances = {"exact": _pair_distances, "differences": _differences, "gram": gram_distances}[order]
    D = distances(jax.lax.stop_gradient(x))
    D = jnp.where(absent[:, None] | absent[None, :], jnp.inf, D)
    birth, death, mask, overflow = rips_pairs(D, dim, max_pairs, max_generators, **limits)
    return bars_from_points(x, birth, death, mask), mask, overflow


def h0_bars(D):
    '''`rips_bars` in dimension 0.'''
    return rips_bars(D, 0)


def h1_bars(D, max_pairs: int, max_generators: int, **limits):
    '''`rips_bars` in dimension 1.'''
    return rips_bars(D, 1, max_pairs, max_generators, **limits)


def h2_bars(D, max_pairs: int, max_generators: int, **limits):
    '''`rips_bars` in dimension 2.'''
    return rips_bars(D, 2, max_pairs, max_generators, **limits)


# Subsets of a cloud, see `flashtda.jax.subsample`

def _rows(x, idx, dim, dist):
    # clouds processed at a time for about 2 GB: the tables of the kernels take about
    # 8 size^3 bytes per cloud, the differences of coordinates size^2 d numbers
    size = idx.shape[1]
    per = (0, 8 * size ** 3, 4 * size ** 4)[dim] + (0 if dist else size * size * x.shape[-1] * x.dtype.itemsize)
    return max(1, min(idx.shape[0], _tuning.BATCH_BYTES // max(per, 1)))


def _gram_left_out(c):
    '''`gram_distances` of a cloud with a point of a NaN coordinate left out (+inf distances, user 2026-12-07).'''
    from .bars import _without_nan
    c, out = _without_nan(c)
    return jnp.where(out[:, None] | out[None, :], jnp.inf, gram_distances(c))


def _cloud(x, i, dist):
    return x[i[:, None], i[None, :]] if dist else x[i]


def subset_bars(x, idx, dim: int = 1, dist: bool = False, max_pairs: int | None = None,
                max_generators: int | None = None, batch_size: int | None = None, values: str = "hybrid"):
    '''
    Bars of the subsets `idx` (count, size) of the cloud x.

    Args:
    x: (n, d) points, or an (n, n) distance matrix if dist = True
    dim: 0, 1 or 2
    max_pairs, max_generators: static bounds, required for dim = 1 and 2
    batch_size: subsets processed at a time (None: chosen for about 2 GB of working memory)

    Returns
    bars: (count, P, 2) array of [birth, death], differentiable with respect to x, zero on the
    padding
    values: for points. "hybrid" (default): pairs from the Gram matrix, bar values from the
    coordinates of the paired points. Fast, and nearly equal distances may be ordered
    differently. "points": pairs from distances by differences of coordinates, values as in
    "hybrid". Exact, several times slower in high dimension. "gram": pairs and values from
    the Gram matrix (in float32 the small distances lose precision)
    mask: (count, P) bool array, False on the padding
    overflow: bool scalar, True when a bound was too small for one of the subsets
    '''
    if dist:
        f = lambda c: rips_bars(c, dim, max_pairs, max_generators)
    elif values in ("points", "hybrid"):
        f = lambda c: cloud_bars(c, dim, max_pairs, max_generators, "exact" if values == "points" else "gram")
    else:
        require(values == "gram", "values must be 'points', 'hybrid' or 'gram'")
        f = lambda c: rips_bars(_gram_left_out(c), dim, max_pairs, max_generators)
    exact = not dist and values == "points"
    bars, mask, overflow = jax.lax.map(lambda i: f(_cloud(x, i, dist)), idx,
                                       batch_size=batch_size or _rows(x, idx, dim, not exact))
    return bars, mask, jnp.any(overflow)


def mean_landscape(x, idx, grid, levels: int = 3, dim: int = 1, dist: bool = False, max_pairs: int | None = None,
                   max_generators: int | None = None, batch_size: int | None = None, values: str = "hybrid"):
    '''
    Average persistence landscape (levels, T) of the subsets `idx` of the cloud x, differentiable
    with respect to x, and the overflow flag.
    '''
    bars, mask, overflow = subset_bars(x, idx, dim, dist, max_pairs, max_generators, batch_size, values)
    return jnp.mean(landscapes(bars, mask, grid, levels), axis=0), overflow


def mean_total_persistence(x, idx, p: float = 1.0, dim: int = 1, dist: bool = False, max_pairs: int | None = None,
                           max_generators: int | None = None, batch_size: int | None = None, values: str = "hybrid"):
    '''Average total persistence of the subsets `idx` of the cloud x and the overflow flag.'''
    bars, mask, overflow = subset_bars(x, idx, dim, dist, max_pairs, max_generators, batch_size, values)
    return jnp.mean(total_persistence(bars, mask, p)), overflow


def volume_h1_pairs(volume, max_pairs: int, max_generators: int, max_rows: int, construction: str = "T"):
    '''The middle degree of one volume with static bounds (`bounds.calibrate_volumes`): birth, death (max_pairs,)
    flat voxel indices, mask, overflow. See `flashtda.jax.cubical.static_h1_pairs`.'''
    from .cubical import static_h1_pairs
    return static_h1_pairs(volume, max_pairs, max_generators, max_rows, construction)


def volume_h1_bars(volume, max_pairs: int, max_generators: int, max_rows: int, construction: str = "T"):
    '''Bars (max_pairs, 2) of the middle degree of one volume, differentiable with respect to it, mask and overflow:

        limits = bounds.calibrate_volumes(volumes)
        step = jax.jit(jax.vmap(lambda v: static.volume_h1_bars(v, **limits)))
    '''
    from .cubical import _no_nan
    birth, death, mask, overflow = volume_h1_pairs(volume, max_pairs, max_generators, max_rows, construction)
    flat = _no_nan(volume).reshape(-1)
    return jnp.where(mask[:, None], jnp.stack((flat[birth], flat[death]), axis=-1), 0.0), mask, overflow
