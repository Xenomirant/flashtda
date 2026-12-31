'''
Differentiable RTD-Lite family of losses in JAX, see `flashtda.torch.rtd` for the definitions.
All functions work under `jax.jit` and `jax.grad` and run on the accelerator; `rtd` under `jax.grad` only, since its pairs
are found outside `jit` (as `bars.rips_bars`).
'''

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .bars import rips_pairs
from .distances import _differences, gram_distances, pairwise_distances
from .mst import mst_edges
from .._checks import require


def normalize_by_quantile(r, q: float = 0.9, pairs_only: bool = False):
    '''
    Divides the distance matrix by its q-quantile.

    pairs_only = False: the quantile of all n^2 entries, as in the RTD-Lite reference code
    pairs_only = True: the quantile of the positive distances between distinct points,
    as in the SRTD reference code
    Infinite entries (absent: NaN, or a point left out) are not counted.
    '''
    if pairs_only:
        values = r[np.triu_indices(r.shape[0], 1)]
        scale = jnp.nanquantile(jnp.where((values > 0) & jnp.isfinite(values), values, jnp.nan), q)
    else:
        scale = jnp.nanquantile(jnp.where(jnp.isfinite(r), r, jnp.nan).reshape(-1), q)
    finite = jnp.isfinite(r)                                       # inf / scale would give the scale a NaN gradient
    return jnp.where(finite, jnp.where(finite, r, 0.0) / scale, r)


def _distances(x, y, dist, q, pairs_only, order):
    require(order in ("exact", "differences", "gram"), "order must be 'exact', 'differences' or 'gram'")
    if dist:                                                       # NaN is +inf (user, 2026-12-07): absent
        r1, r2 = (jnp.where(jnp.isnan(r), jnp.inf, r) for r in (x, y))
    else:
        # a point with a NaN coordinate in either cloud is left out of both (user, 2026-12-07), see `flashtda.torch.rtd`
        out = jnp.any(jnp.isnan(x), axis=-1) | jnp.any(jnp.isnan(y), axis=-1)
        x, y = (jnp.where(out[:, None], 0.0, c) for c in (x, y))
        if order in ("exact", "differences"):                      # as `cloud_bars`: differences up to 128 coordinates
            f = pairwise_distances if order == "exact" else _differences
            r1, r2 = f(x), f(y)
        else:                                                      # one matrix product, O(n^2) memory in the backward pass
            r1, r2 = gram_distances(x), gram_distances(y)
        far = out[:, None] | out[None, :]
        r1, r2 = (jnp.where(far, jnp.inf, r) for r in (r1, r2))
    require(r1.shape == r2.shape and r1.ndim == 2 and r1.shape[0] == r1.shape[1], "Inputs must describe the same number of points")
    if q is not None:
        r1 = normalize_by_quantile(r1, q, pairs_only)
        r2 = normalize_by_quantile(r2, q, pairs_only)
    return r1, r2


def mst_weights(r, method: str = "auto"):
    '''
    Total weights of the minimum spanning trees of a batch (B, n, n) of weight matrices.
    Differentiable w.r.t. `r` through the weights of the tree edges. Infinite and NaN weights are
    absent edges: a tree joins the components they leave with one such edge each, which counts 0.
    '''
    e = jax.vmap(partial(mst_edges, method=method))(r)            # (B, n - 1, 2), no gradient
    batch = jnp.arange(r.shape[0])[:, None]
    w = r[batch, e[..., 0], e[..., 1]]
    return jnp.sum(jnp.where(jnp.isfinite(w), w, 0.0), axis=1)


_STATIC = ("dist", "q", "pairs_only", "method", "order")


@partial(jax.jit, static_argnames=_STATIC)
def lite_scores(x, y, dist: bool = False, q: float | None = 0.9, pairs_only: bool = False, method: str = "auto", order: str = "exact"):
    '''
    Computes all scores of the RTD-Lite family with a single batched spanning tree pass.

    Args:
    x, y: point clouds of shapes (n, d1) and (n, d2) with one-to-one correspondence between
    rows, or (n, n) distance matrices if dist = True

    dist: bool, whether x and y are precomputed distance matrices

    q: quantile used to normalize each distance matrix, None to skip the normalization

    pairs_only: see `normalize_by_quantile`

    method: spanning tree algorithm, see `jax_mst.mst_edges`

    order: distances of point clouds as `cloud_bars` finds them: `distances.pairwise_distances` ("exact":
    differences up to 128 coordinates, above, the float64 Gram matrix with `jax_enable_x64`, differences without), differences at every width ("differences") or the Gram matrix
    in the precision of the input ("gram", O(n^2) memory; nearly equal distances may be ordered differently,
    and in float32 small distances lose precision)

    Returns a dict of scalars with keys
    "rtd_lite", "rtd_lite_12", "rtd_lite_21", "srtd_lite", "max_rtd_lite"
    '''
    r1, r2 = _distances(x, y, dist, q, pairs_only, order)
    w1, w2, wmin, wmax = mst_weights(jnp.stack((r1, r2, jnp.minimum(r1, r2), jnp.maximum(r1, r2))), method)
    return {
        "rtd_lite": 0.5 * (w1 + w2) - wmin,
        "rtd_lite_12": w1 - wmin,
        "rtd_lite_21": w2 - wmin,
        "srtd_lite": wmax - wmin,
        "max_rtd_lite": wmax - 0.5 * (w1 + w2),
    }


@partial(jax.jit, static_argnames=_STATIC)
def rtd_lite(x, y, dist: bool = False, q: float | None = 0.9, pairs_only: bool = False, method: str = "auto", order: str = "exact"):
    '''RTD-Lite between two representations of the same points, see `lite_scores` for the arguments.'''
    r1, r2 = _distances(x, y, dist, q, pairs_only, order)
    w1, w2, wmin = mst_weights(jnp.stack((r1, r2, jnp.minimum(r1, r2))), method)
    return 0.5 * (w1 + w2) - wmin


@partial(jax.jit, static_argnames=_STATIC)
def srtd_lite(x, y, dist: bool = False, q: float | None = 0.9, pairs_only: bool = False, method: str = "auto", order: str = "exact"):
    '''SRTD-Lite between two representations of the same points, see `lite_scores` for the arguments.'''
    r1, r2 = _distances(x, y, dist, q, pairs_only, order)
    wmin, wmax = mst_weights(jnp.stack((jnp.minimum(r1, r2), jnp.maximum(r1, r2))), method)
    return wmax - wmin


def max_rtd_lite(x, y, dist: bool = False, q: float | None = 0.9, pairs_only: bool = False, method: str = "auto", order: str = "exact"):
    '''Max-RTD-Lite between two representations of the same points, see `lite_scores` for the arguments.'''
    return lite_scores(x, y, dist=dist, q=q, pairs_only=pairs_only, method=method, order=order)["max_rtd_lite"]


def _blocks(off, low):
    '''[[0, off^T], [off, low]]'''
    return jnp.block([[jnp.zeros_like(off), off.T], [off, low]])


def cross_matrices(r1, r2, mode: str = "minimum"):
    '''The 2n x 2n matrix of the R-Cross-Barcode as the RTD-AE reference code builds it, see `flashtda.torch.rtd.cross_matrices`.'''
    if mode == "minimum":
        return _blocks(r1, jnp.minimum(r1, r2))
    return _blocks(jnp.maximum(r1, r2), r2)


def _value_matrix(r1, r2, mode: str, forward: bool):
    '''The matrix the reference reads one end of every bar from, see `flashtda.torch.rtd._value_matrix`.'''
    if mode == "minimum":
        return _blocks(r1, r2 if forward else r1)
    return _blocks(r2 if forward else r1, r2)


def _tied(M, e, to_low: bool):
    '''Edges moved to their tied twin (cross / low edge of one pair), see `flashtda.torch.rtd._tied`.'''
    n = M.shape[-1] // 2
    lo, hi = e.min(axis=-1), e.max(axis=-1)
    batch = jnp.arange(M.shape[0])[:, None]
    if to_low:
        move, twin = (lo < n) & (hi >= n), jnp.stack((hi, lo + n), axis=-1)
    else:
        move, twin = (lo >= n) & (lo != hi), jnp.stack((hi, lo - n), axis=-1)
    t, f = jnp.clip(twin, 0, 2 * n - 1), jnp.clip(e, 0, 2 * n - 1)  # the padding of the pairs may point anywhere
    move = move & (M[batch, t[..., 0], t[..., 1]] == M[batch, f[..., 0], f[..., 1]])
    return jnp.where(move[..., None], twin, e)


def rtd(x, y, dist: bool = False, q: float | None = None, card: int | None = 50, dim: int = 1, mode: str = "minimum",
        sym: bool = True, p: float = 1.0, transfer: bool = True, pairs_only: bool = False, order: str = "exact",
        kernel: str = "jax"):
    '''
    RTD of RTD-AE as its reference code computes it, see `flashtda.torch.rtd.rtd` for the definition, the arguments and the
    rule for tied ends. kernel: that of `bars.rips_pairs`. Returns (rtd_xy, rtd_yx, (rtd_xy + rtd_yx) / 2).
    '''
    require(mode in ("minimum", "maximum"), "mode must be 'minimum' or 'maximum'")
    require(dim in (1, 2), "dim must be 1 or 2")
    require(card is None or card >= 0, "card must be None or >= 0")
    r1, r2 = _distances(x, y, dist, q, pairs_only, order)
    sides = [(r1, r2, True)] + ([(r2, r1, False)] if sym else [])
    M = jnp.stack([cross_matrices(a, b, mode) for a, b, _ in sides])
    V = M if not transfer else jnp.stack([_value_matrix(a, b, mode, forward) for a, b, forward in sides])
    births, deaths = (M, V) if mode == "minimum" else (V, M)
    fixed = jax.lax.stop_gradient(M)
    batch = jnp.arange(M.shape[0])[:, None]
    total = jnp.zeros(M.shape[0], M.dtype)
    for degree in range(1, dim + 1):
        b, d, mask, _ = rips_pairs(fixed, degree, kernel=kernel)
        if transfer and mode == "minimum":                         # the deaths of RTD(x, y): low edges read y
            d = jnp.concatenate((_tied(fixed[:1], d[:1], True), d[1:]))
        elif transfer and sym:                                     # the births of RTD(y, x): cross edges read y
            b = jnp.concatenate((b[:1], _tied(fixed[1:], b[1:], False)))
        length = fixed[batch, d[..., 0], d[..., 1]] - fixed[batch, b[..., 0], b[..., 1]]
        mask = mask & (length > 0)                                 # pairs of length 0 (ties): no bar, as in Ripser
        if card is not None and card < mask.shape[1]:              # the longest bars by the matrix's own values
            keep = jax.lax.top_k(jnp.where(mask, length, -jnp.inf), card)[1]
            mask = jnp.zeros_like(mask).at[batch, keep].set(jnp.take_along_axis(mask, keep, axis=1))
        value = deaths[batch, d[..., 0], d[..., 1]] - births[batch, b[..., 0], b[..., 1]]
        value = jnp.where(mask, value, 1.0)                        # the padding: no 0 ** p in the gradient (p < 1)
        total = total + jnp.where(mask, jnp.abs(value) ** p, 0.0).sum(axis=1)
    xy = total[0]
    yx = total[1] if sym else jnp.zeros_like(xy)
    return xy, yx, (xy + yx) / 2
