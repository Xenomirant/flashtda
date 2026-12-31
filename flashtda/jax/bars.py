'''
Bars of the Vietoris-Rips filtration in dimensions 0, 1 and 2 for batches of clouds (JAX), the
same interface as `flashtda.torch.bars`. See there for the design.

The kernels of dimensions 1 and 2 have static shapes with bounds that depend on the data. Here
the bounds are found and enlarged automatically (`flashtda.jax.bounds.rips_pairs_batch`), which
needs concrete values: these functions work eagerly and under `jax.grad`, not inside `jit` or
`vmap`. Inside `jit` use `flashtda.jax.static`, or find the pairs outside and pass them to
`bars_from_points` or `bars_from_distances`, which are jit compatible.
'''
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import static
from ._bridge import room, route, to_jax, to_torch
from .bounds import rips_pairs_batch
from .distances import _differences, _pair_distances, gram_distances
from .mst import mst_edges
from .._checks import require


class Pairs(NamedTuple):
    '''
    birth, death: (B, P, 2) int32 arrays of edges. In dimension 0 the birth is (v, v), of length
    zero, and the deaths are the n - 1 edges of the minimum spanning tree (the infinite bar is
    omitted). In dimensions 1 and 2 an edge stands for the simplex whose longest edge it is
    mask: (B, P) bool array, True on the pairs, False on the padding and on essential classes
    essential: (B, P) bool array, True on the classes that are born and never die because
    edges are missing (`threshold`, infinite distances). Their `death` is zero. In dimension 0
    one of the components that never die is omitted
    '''
    birth: jax.Array
    death: jax.Array
    mask: jax.Array
    essential: jax.Array


_bounds = {}                                                       # (n, dim) -> bounds of the last call, tried first by the next
# jitted, because eager operations cost more than the kernels on small batches (the NaN rule's masks as separate eager
# operations: +2 ms a call, 2026-12-09)
_without_absent = lambda D, absent: jnp.where(absent[:, :, None] | absent[:, None, :], jnp.inf, D)
_exact = jax.jit(lambda x, absent: _without_absent(jax.vmap(_pair_distances)(x), absent))
_gram = jax.jit(lambda x, absent: _without_absent(jax.vmap(gram_distances)(x), absent))
_by_differences = jax.jit(lambda x, absent: _without_absent(jax.vmap(_differences)(x), absent))
ORDERS = ("auto", "exact", "differences", "gram")                 # the ways the pairs of `cloud_bars` are found
_nan_inf = jax.jit(lambda D: jnp.where(jnp.isnan(D), jnp.inf, D))
_from_distances = jax.jit(jax.vmap(static.bars_from_distances))
_from_points = jax.jit(jax.vmap(static.bars_from_points))


@jax.jit
def _h0(D):
    death = jax.vmap(mst_edges)(D)
    return jnp.repeat(death[..., :1], 2, axis=-1), death, jnp.ones(death.shape[:2], bool)


@jax.jit
def _cut(D, birth, death, mask, limit):
    batch = jnp.arange(D.shape[0])[:, None]

    def present(edge):
        d = D[batch, edge[..., 0], edge[..., 1]]
        return mask & (d <= limit) & (d < jnp.inf)

    finite = present(death)
    essential = present(birth) & ~finite
    return Pairs(birth * (finite | essential)[..., None], death * finite[..., None], finite, essential)


def _torch_pairs(D, dim: int, threshold: float | None):
    '''The pairs of `rips_pairs` found by `flashtda.torch.bars.rips_pairs` (PyTorch installed; concrete D).'''
    from ..torch import bars as torch_bars
    D = jnp.asarray(D)
    with room():
        pairs = torch_bars.rips_pairs(to_torch(D, "rips_pairs(kernel='torch')"), dim, threshold)
    return Pairs(*(to_jax(t, D) for t in pairs))


def rips_pairs(D, dim: int = 1, threshold: float | None = None, kernel: str = "jax"):
    '''
    Pairs of a batch (B, n, n) of distance matrices in dimension 0, 1 or 2, see `Pairs`.
    Edges longer than `threshold` and edges of infinite length are absent from the complexes.
    kernel: "jax", or "torch": the pairs from the PyTorch kernels (as `flashtda.torch.bars` takes
    those of JAX with kernel="jax"), for the inputs on which they are ahead: large clouds with
    many equal distances, batches of large clouds in H1 and H2. Pairs carry no gradient, so the
    bars and their gradients are the same. "auto": "torch" whenever it can run (`_bridge.route`).
    '''
    kernel = route(kernel, D)
    D = jax.lax.stop_gradient(D)
    if kernel == "torch":
        return _torch_pairs(D, dim, threshold)
    if dim:                                                        # NaN is +inf: absent (`mst_edges` takes it so itself)
        D = _nan_inf(D)
    if dim == 0:
        birth, death, mask = _h0(D)
    else:
        require(dim in (1, 2), "Only dimensions 0, 1 and 2 are implemented")
        key = (D.shape[-1], dim)
        birth, death, mask, _bounds[key] = rips_pairs_batch(D, _bounds.get(key), dim)
    # The complex without the absent edges is a prefix of the filtration, so its pairs are those
    # of the whole filtration whose death is present, and a class is essential if only its birth is
    return _cut(D, birth, death, mask, jnp.inf if threshold is None else threshold)


def bars_from_distances(D, birth, death, mask):
    '''Bars (B, P, 2) of the pairs, read from the distance matrices D (B, n, n). Zero on the padding.'''
    return _from_distances(D, birth, death, mask)


def bars_from_points(x, birth, death, mask):
    '''Bars (B, P, 2) of the pairs, computed from the coordinates x (B, n, d). Zero on the padding.'''
    return _from_points(x, birth, death, mask)


@jax.jit
def _with_essential(bars, mask, alive, value):
    if value is None:
        return jnp.where(mask[..., None], bars, 0.0), mask
    return jnp.where(jnp.stack((jnp.zeros_like(alive), alive), axis=-1), value, bars), mask | alive


def rips_bars(D, dim: int = 1, threshold: float | None = None, essential: float | None = None, kernel: str = "jax"):
    '''
    Bars of a batch (B, n, n) of distance matrices.

    Args:
    threshold: edges longer than this, and edges of infinite length, are absent
    essential: None: classes that never die are left out. A number: they are bars
    [birth, essential], for instance with the threshold or infinity as the death

    Returns
    bars: (B, P, 2) array of [birth, death], differentiable with respect to D, zero on the padding
    mask: (B, P) bool array, False on the padding
    '''
    birth, death, mask, alive = rips_pairs(D, dim, threshold, kernel)
    return _with_essential(bars_from_distances(D, birth, death, mask | alive), mask, alive, essential)


def cloud_bars(x, dim: int = 1, order: str = "auto", threshold: float | None = None, essential: float | None = None,
               kernel: str = "jax"):
    '''
    Bars of a batch (B, n, d) of clouds, differentiable with respect to x. See `rips_bars` for
    the result. The values always come from the coordinates of the paired points. The pairs are
    found from `distances.pairwise_distances` (order = "auto" or "exact": differences of coordinates up to 128
    coordinates, above, the float64 Gram matrix, with or without `jax_enable_x64`), from differences at
    every width (order = "differences": the values of the bars to the bit; with x64, 5 to 8 times the time of
    "exact" in many coordinates) or through the Gram matrix in the precision of x (order = "gram",
    half inputs use float32 accumulation
    and are widened before multiplication on CUDA, `distances.gram_distances`; one matrix
    product, but nearly equal distances may be ordered differently). `threshold` and `essential` as in
    `rips_bars`.
    '''
    require(order in ORDERS, "order must be 'auto', 'exact', 'differences' or 'gram'")
    if order == "auto":
        order = "exact"
    x, absent = _without_nan(x)
    xs = jax.lax.stop_gradient(x)
    pairs = None
    if dim == 0 and order in ("exact", "differences") and route(kernel, xs) == "torch":
        pairs = _torch_points_pairs(xs, absent, threshold)        # (up to 128 coordinates: the two are the same)
    if pairs is None:
        D = {"exact": _exact, "differences": _by_differences, "gram": _gram}[order](xs, absent)
        pairs = rips_pairs(D, dim, threshold, kernel)
    birth, death, mask, alive = pairs
    return _with_essential(bars_from_points(x, birth, death, mask | alive), mask, alive, essential)


def _torch_points_pairs(x, absent, threshold: float | None):
    '''Degree 0 of `cloud_bars` from the points by the PyTorch kernels where they take that route
    (`flashtda.torch.bars._points_route`: CUDA with the compiled kernels): no n x n matrix. None elsewhere.'''
    from ..torch import bars as torch_bars
    xt = to_torch(x, "cloud_bars(kernel='torch')")
    if not torch_bars._points_route(xt):
        return None
    with room():
        pairs = torch_bars._h0_pairs_of_points(xt, to_torch(absent, "cloud_bars(kernel='torch')"), threshold)
    return Pairs(*(to_jax(t, x) for t in pairs))


@jax.jit
def _without_nan(x):
    '''A point with a NaN coordinate is left out (its distances are +inf, as NaN is): its coordinates become 0, which
    keeps the centring of the Gram matrix and the gradient of the other points finite, and (..., n) marks it.'''
    out = jnp.any(jnp.isnan(x), axis=-1)
    return jnp.where(out[..., None], 0.0, x), out


def h0_bars(D):
    '''`rips_bars` in dimension 0.'''
    return rips_bars(D, 0)


def h1_bars(D):
    '''`rips_bars` in dimension 1.'''
    return rips_bars(D, 1)


def h2_bars(D):
    '''`rips_bars` in dimension 2.'''
    return rips_bars(D, 2)


def persistence(x, dim: int = 1, dist: bool = False, **options):
    '''
    Bars of the Vietoris-Rips filtration of a batch of clouds x (B, n, d), or of distance matrices
    x (B, n, n) if dist = True, in dimension 0, 1 or 2: `(bars (B, P, 2), mask (B, P))`,
    differentiable with respect to x. The first call to make: `cloud_bars` or `rips_bars` with their
    options. For large clouds see the routes in the README (a cutoff, sparse filtrations, subsets):
    those compute something else and are chosen by the caller.
    '''
    return rips_bars(x, dim, **options) if dist else cloud_bars(x, dim, **options)
