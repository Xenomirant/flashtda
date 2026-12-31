'''
Static bounds `max_pairs` and `max_generators` of the JAX kernels `flashtda.jax.h1` and
`flashtda.jax.h2`.

`calibrate_bounds` turns the sizes of sample clouds into bounds with a stated probability of
overflow, `rips_pairs_batch` enlarges the bounds when they were too small. These functions
run outside `jit`: they return Python integers or decide on concrete values.
'''
import functools

import jax
import jax.numpy as jnp
import numpy as np

from . import _tuning
from ._f2 import list_width
from .h1 import h1_extent, h1_pairs_from_tables, h1_sizes, h1_tables, rips_h1_pairs
from .h2 import h2_compress, h2_last, h2_pairs_from_tables, h2_sizes, h2_tables, rips_h2_pairs


def quantile_bound(values, delta: float | None = None):
    '''
    Bound b on a quantity from N sampled values such that a new value exceeds b with probability
    at most delta, provided that the new value and the samples are exchangeable (for instance
    independent draws from one distribution): the ceil((1 - delta) (N + 1))-th smallest sample.
    This needs N >= 1 / delta - 1. For delta = None the bound is the largest sample, with
    probability at most 1 / (N + 1) of being exceeded.
    '''
    values = np.sort(np.asarray(values).reshape(-1))
    N = values.size
    rank = N if delta is None else int(np.ceil((1 - delta) * (N + 1)))
    if rank > N:
        raise ValueError(f"{N} samples cannot guarantee delta = {delta}, at least {int(np.ceil(1 / delta)) - 1} are needed")
    return int(values[rank - 1])


def round_bounds(max_pairs: int, max_generators: int):
    '''
    Rounds the bounds up, `max_pairs` to a multiple of 32 (one word of label bits) and
    `max_generators` to j 2^k with j in 4..7, so that close bounds share one compiled kernel.
    '''
    g = max(int(max_generators), 64)
    step = 1 << max(g.bit_length() - 3, 0)
    return max(32, -(-int(max_pairs) // 32) * 32), -(-g // step) * step


def _rows(n, dim=1):
    # clouds processed at a time: the rank tables take about 8 n^3 bytes per cloud in dimension 1
    # and 4 n^4 bytes in dimension 2
    return max(1, _tuning.BATCH_BYTES // (8 * n ** 3 if dim == 1 else 4 * n ** 4))


def _map(f, D, dim=1, n=None):
    '''f over the clouds of D (an array, or a tuple of arrays with the clouds first, then n is
    the number of points), vectorised over as many clouds as fit in memory. When one cloud is
    all that fits, a sequential map: the vectorised kernel is then 2.7 times slower (one cloud of
    4096 points: 4392 against 1627 ms) and has nothing to gain.'''
    rows = _rows(D.shape[-1] if n is None else n, dim)
    g = f if n is None else (lambda xs: f(*xs))
    return jax.lax.map(g, D, batch_size=rows if rows > 1 else None)


@jax.jit
def _sizes(D):
    return _map(h1_sizes, D)


@jax.jit
def _extent(D):
    return _map(h1_extent, D)


@functools.lru_cache(maxsize=32)
def _h1_sizes_kernel(max_rank):
    return jax.jit(lambda D: _map(lambda d: h1_sizes(d, max_rank), D))


@jax.jit
def _h2_sizes(D, limit=None):
    return _map(h2_sizes, D, 2) if limit is None else _map(h2_sizes, (D, limit), 2, D.shape[-1])


@jax.jit
def _h2_last(D):
    return _map(h2_last, D, 2)


def sizes(D, dim: int = 1):
    '''
    Sizes of the clouds of a batch D (N, n, n): the smallest valid `max_pairs` and
    `max_generators` of every cloud, two (N,) arrays.
    '''
    if dim == 1:
        return _sizes(D)
    assert dim == 2
    return _h2_sizes(D)


def calibrate_bounds(D, delta: float | None = None, dim: int = 1):
    '''
    Bounds (max_pairs, max_generators) of dimension `dim` (1 or 2) for clouds like those of the
    batch D (N, n, n). A new cloud that is exchangeable with the N given ones overflows with
    probability at most delta (2 / (N + 1) for delta = None), see `quantile_bound`. A batch of B
    such clouds contains an overflow with probability at most B delta.
    '''
    K, G = sizes(D, dim)
    half = None if delta is None else delta / 2
    return round_bounds(quantile_bound(K, half), quantile_bound(G, half))


def calibrate(D, dim: int = 1, delta: float | None = None):
    '''
    Every static bound of the kernels of `flashtda.jax.static` for clouds like those of the batch D
    (N, n, n), as one dict of keyword arguments:

        limits = bounds.calibrate(D, dim)
        step = jax.jit(jax.grad(lambda x: loss(*static.cloud_bars(x, dim, **limits))))

    In dimension 1 with the early stop (`max_rank`, the rank the eager wrappers end at on D: without
    it the compiled kernel runs over all edges, 2 to 30 times slower from 2,048 points on); in
    dimension 2 with the chunk shared by the clouds of a batch. `delta` as in `calibrate_bounds`
    (dimension 2 and the limits; `max_pairs`, `max_generators` and `max_rank` of dimension 1 are
    those of D itself). A cloud that needs more sets `overflow`.
    '''
    if dim == 1:
        P, G, M = rips_pairs_batch(D, None, 1)[3]
        return dict(max_pairs=P, max_generators=G, max_rank=M, **calibrate_limits(D, (P, G), delta, 1, M))
    found = calibrate_bounds(D, delta, dim)
    return dict(max_pairs=found[0], max_generators=found[1], **calibrate_limits(D, found, delta, dim))


def calibrate_volumes(volumes, construction: str = "T", delta: float | None = None):
    '''
    The static bounds of `static.volume_h1_bars` (the middle degree of volumes inside `jit`) for
    volumes like those of the batch (N, *S), as a dict of keyword arguments; a new volume that is
    exchangeable with the N given ones overflows with probability at most delta (1 / (N + 1) per
    bound for delta = None), see `quantile_bound`.
    '''
    from .cubical import volume_sizes
    third = None if delta is None else delta / 3
    pairs, generators, rows = (quantile_bound(sizes, third) for sizes in volume_sizes(volumes, construction))
    return dict(max_pairs=round_bounds(pairs, 0)[0], max_generators=round_bounds(0, generators)[1], max_rows=round_bounds(0, rows)[1],
                construction=construction)


def calibrate_limits(D, bounds, delta: float | None = None, dim: int = 1, max_rank: int | None = None):
    '''
    The keyword bounds of the static kernels for clouds like those of the batch D (N, n, n), with
    `bounds` = (max_pairs, max_generators) valid for them (from `calibrate_bounds`): `max_kept`
    (dimension 1, the candidates that pass the component rule) and `max_rows` (the label rows
    the generators or relations need), as a dict to pass on, e.g.
    `static.cloud_bars(x, 1, *bounds, **limits)`. Same probability statement as
    `calibrate_bounds`; a too small value sets `overflow`.
    '''
    n = D.shape[-1]
    half = None if delta is None else delta / 2
    if dim == 1:
        m = n * (n - 1) // 2
        M = m if max_rank is None else max(1, min(int(max_rank), m))
        kept, rows = _tables_kernel(int(bounds[1]), M)(D)[3:]
        return {"max_kept": round_bounds(0, quantile_bound(kept, half))[1],
                "max_rows": round_rank(max(1, quantile_bound(rows, half)), M)}
    assert dim == 2
    rows = _h2_tables_kernel(int(bounds[1]), _h2_chunk(D))(D, jnp.full(D.shape[0], (n * (n - 1)) // 2, jnp.int32))[4]
    return {"max_rows": round_rank(max(1, quantile_bound(rows, delta)), (n * (n - 1) // 2) * n), "chunk": _h2_chunk(D)}


@functools.lru_cache(maxsize=32)
def _batch_kernel(max_pairs, max_generators, dim=1, max_rank=None):
    if dim == 1:
        return jax.jit(lambda D: _map(lambda d: rips_h1_pairs(d, max_pairs, max_generators, max_rank), D))
    return jax.jit(lambda D: _map(lambda d: rips_h2_pairs(d, max_pairs, max_generators), D, 2))


@functools.lru_cache(maxsize=32)
def _tables_kernel(max_generators, max_rank):
    return jax.jit(lambda D: _map(lambda d: h1_tables(d, max_generators, max_rank), D))


@functools.lru_cache(maxsize=32)
def _pairs_kernel(max_pairs, max_kept, max_rows, max_rank, n, width=None):
    return jax.jit(lambda *xs: _map(lambda *x: h1_pairs_from_tables(*x, max_pairs, max_kept, max_rows, max_rank, width), xs, n=n))


def _h1_staged(D, max_pairs, max_generators, max_rank):
    '''
    H1 pairs of the batch D in two jitted stages: the lune tables with the kept candidates and the
    reached ranks, then labels for the reached ranks only and vectors for the kept candidates
    only, sized by what the first stage measured (Gaussian 2048 points: 12,809 of 291,189 listed
    candidates are kept, 7.6% of the ranks reached). Labels and generators are packed bits, or
    lists of coordinates when packed bits would exceed the memory budget (`_f2.list_width`); lists
    that overflow are repeated wider. Returns birth, death, mask, overflow.
    '''
    if D.shape[-1] < 3:
        return _batch_kernel(max_pairs, max_generators, 1, max_rank)(D)
    tables, keep, need, kept, rows = _tables_kernel(max_generators, max_rank)(D)
    max_kept = round_bounds(0, int(jnp.max(kept)))[1]
    max_rows = round_rank(max(1, int(jnp.max(rows))), max_rank)
    count = (max_rows + 1 + max_kept) * min(D.shape[0], _rows(D.shape[-1], 1))      # vectors held at once
    width = list_width(max_pairs, count)
    while True:
        birth, death, mask, overflow, cut = _pairs_kernel(max_pairs, max_kept, max_rows, max_rank, D.shape[-1], width)(tables, keep, need)
        if width is None or not bool(jnp.any(cut)):
            return birth, death, mask, overflow
        width = list_width(max_pairs, count, 4 * width)


@functools.lru_cache(maxsize=32)
def _h2_tables_kernel(max_generators, chunk=None):
    return jax.jit(lambda D, limit: _map(lambda d, l: h2_tables(d, max_generators, chunk, l), (D, limit), 2, D.shape[-1]))


def _h2_chunk(D):
    '''The chunk of the tetrahedra stage for one cloud of the batch D: `_tuning.CHUNK` shared by the clouds
    taken at a time, a power of two (256 clouds of 48 points: 125 -> 15 ms).'''
    clouds = max(1, min(D.shape[0], _rows(D.shape[-1], 2)))
    return min(_tuning.CHUNK, max(1 << 14, 1 << (max(1, _tuning.CHUNK // clouds).bit_length() - 1)))


@functools.lru_cache(maxsize=32)
def _h2_compress_kernel(max_births, max_pairs, n):
    return jax.jit(lambda t: _map(lambda *x: h2_compress(x, max_births, max_pairs), t, 2, n))


@functools.lru_cache(maxsize=32)
def _h2_pairs_kernel(max_pairs, max_rows, n):
    return jax.jit(lambda *xs: _map(lambda *x: h2_pairs_from_tables(*x, max_pairs, max_rows), xs, 2, n))


def _h2_staged(D, max_pairs, max_generators, limit=None):
    '''H2 pairs of the batch D in two jitted stages: forest tables, listed tetrahedra and the
    needed label rows, then labels for those rows only. Returns birth, death, mask, overflow, and
    per cloud whether a class has no death (with `limit` (B,), the ranks looked at: too early).'''
    n = D.shape[-1]
    if n < 4:
        return (*_batch_kernel(max_pairs, max_generators, 2)(D), jnp.zeros(D.shape[0], bool))
    if limit is None:
        limit = jnp.full(D.shape[0], (n * (n - 1)) // 2, jnp.int32)
    tables, tets, count, need, rows, births, critical = _h2_tables_kernel(max_generators, _h2_chunk(D))(D, limit)
    max_rows = round_rank(max(1, int(jnp.max(rows))), (n * (n - 1) // 2) * n)
    # compression (Lemma 10): the critical triangles that kill classes of H1 get no coordinate,
    # so the labels and the reduction of the second stage are narrower (about 40%)
    max_births = round_bounds(max(1, int(jnp.max(births))), 0)[0]
    tables, left, overflow = _h2_compress_kernel(max_births, max(max_pairs, round_bounds(int(jnp.max(critical)), 0)[0]), n)(tables)
    birth, death, mask, over, open_ = _h2_pairs_kernel(round_bounds(max(1, int(jnp.max(left))), 0)[0], max_rows, n)(tables, tets, count, need)
    pad = max(0, max_pairs - mask.shape[1])                        # the result has max_pairs rows, as the contract says
    birth, death = (jnp.pad(t, ((0, 0), (0, pad), (0, 0))) for t in (birth, death))
    return birth, death, jnp.pad(mask, ((0, 0), (0, pad))), over | overflow | (critical > max_pairs), open_


def round_rank(max_rank: int, m: int):
    '''`max_rank` rounded up to j 2^k with j in 4..7, at most m, so that close values share one compiled kernel.'''
    r = max(int(max_rank), 64)
    step = 1 << max(r.bit_length() - 3, 0)
    return min(m, -(-r // step) * step)


def _h1_batch(D, bounds):
    '''
    `rips_pairs_batch` in dimension 1 with early stop: the kernel covers the ranks up to
    max_rank. The first max_rank is the rank of the last birth (`h1.h1_extent`) plus
    1 / `_tuning.EXTEND` of it; when a class has
    no death by then, the extension doubles, as the segments of the PyTorch kernel do.
    '''
    n = D.shape[-1]
    m = n * (n - 1) // 2
    P = G = 0
    M = None
    if bounds is not None:
        P, G = round_bounds(*bounds[:2])
        M = bounds[2] if len(bounds) > 2 else None
        birth, death, mask, overflow = _h1_staged(D, P, G, m if M is None else M)
        if not bool(jnp.any(overflow)):
            return birth, death, mask, (P, G) if M is None else (P, G, M)
        if M is None:                                              # bounds without max_rank: all edges, as given
            K, C = sizes(D, 1)
            P, G = max(P, round_bounds(int(jnp.max(K)), 0)[0]), max(G, round_bounds(0, int(jnp.max(C)))[1])
            return (*_h1_staged(D, P, G, m)[:3], (P, G))
    E = int(jnp.max(_extent(D)[0]))
    extend = max(1, E // _tuning.EXTEND)
    target = E + extend if M is None else max(E + extend, M + 1)
    while True:
        M = round_rank(target, m)
        K, C = _h1_sizes_kernel(M)(D)
        P, G = max(P, round_bounds(int(jnp.max(K)), 0)[0]), max(G, round_bounds(0, int(jnp.max(C)))[1])
        birth, death, mask, overflow = _h1_staged(D, P, G, M)
        if M >= m or not bool(jnp.any(overflow)):
            return birth, death, mask, (P, G, M)
        extend *= 2
        target = max(E + extend, M + 1)


def rips_pairs_batch(D, bounds: tuple[int, int] | None = None, dim: int = 1):
    '''
    Pairs of dimension `dim` (1 or 2) of a batch D (B, n, n) with bounds that are enlarged when
    they turn out too small, so the result is always valid. Runs outside `jit` (the pairs carry
    no gradient, the bars are then computed by `bars_from_points` or `bars_from_distances` inside the differentiated
    function).

    Args:
    bounds: (max_pairs, max_generators) to try first, for example from `calibrate_bounds`, or
    the bounds returned by the previous call, which in dimension 1 carry a third bound
    max_rank (early stop). None: the bounds are measured on D itself, with early stop in
    dimension 1. A pair of bounds without max_rank runs the kernel over all edges

    Returns:
    birth, death: (B, max_pairs, 2) int32 arrays
    mask: (B, max_pairs) bool array
    bounds: the bounds that were used, to be passed to the next call
    '''
    if dim == 1:
        return _h1_batch(D, bounds)
    # Early stop on large problems, as in `flashtda.torch.h2`: every class is born by the last edge with
    # a critical triangle (the forests of all ranks, without the tetrahedra); the tetrahedra, the labels
    # and the reduction are formed for the ranks up to a limit a quarter behind it, which doubles while a
    # class has no death. The pairs found under a limit are those of the whole filtration (prefix property)
    n = D.shape[-1]
    m = n * (n - 1) // 2
    limit = None
    if n >= 4 and D.shape[0] * m * n >= _tuning.H2_STOP_MIN:
        last = _h2_last(D)
        limit = jnp.minimum(m, jnp.maximum(last + last // 4, n)).astype(jnp.int32)
    while True:
        out = None
        if bounds is not None:
            bounds = round_bounds(*bounds)
            out = _h2_staged(D, *bounds, limit)
            if bool(jnp.any(out[3])):
                out = None
        if out is None:
            K, G = _h2_sizes(D) if limit is None else _h2_sizes(D, limit)
            exact = round_bounds(int(jnp.max(K)), int(jnp.max(G)))
            bounds = exact if bounds is None else (max(bounds[0], exact[0]), max(bounds[1], exact[1]))
            out = _h2_staged(D, *bounds, limit)
        grow = out[4] & (limit < m) if limit is not None else None
        if grow is None or not bool(jnp.any(grow)):
            return out[0], out[1], out[2], bounds
        limit = jnp.where(grow, jnp.minimum(2 * limit, m), limit)


def rips_h1_pairs_batch(D, bounds: tuple[int, int] | None = None):
    '''`rips_pairs_batch` in dimension 1.'''
    return rips_pairs_batch(D, bounds, 1)


def rips_h2_pairs_batch(D, bounds: tuple[int, int] | None = None):
    '''`rips_pairs_batch` in dimension 2.'''
    return rips_pairs_batch(D, bounds, 2)
