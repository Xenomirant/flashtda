'''
Sparse Vietoris-Rips filtrations and the cutoff route for JAX, with the pairs found by the PyTorch
kernels (`flashtda.torch.sparse_rips`, `flashtda.torch.clique`; PyTorch has to be installed).

The pairs carry no gradient, so they can come from the other backend, as the PyTorch functions take
theirs from JAX with `kernel="jax"`: the points go to PyTorch, the paired edges come back as index
arrays, and values and gradients are computed here. The JAX graph kernels are far behind the
PyTorch ones on large graphs (a radius graph of 200,000 points in 4-D: 7.2 s and 21 GB against
0.2 s and 0.9 GB), which is why this is a bridge and not a port.

Two steps, as in `static`: `sparse_rips_pairs` (or `radius_pairs`) outside the differentiated
function, on concrete points; `bars_from_pairs` inside it (jit, grad and vmap compatible).
`sparse_rips_bars` and `radius_bars` do both for concrete points.
'''
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ._bridge import room, to_jax, to_torch
from .._checks import require


class SparsePairs(NamedTuple):
    '''
    birth, death: (P, 2) int32 vertex pairs, the edges whose values are the ends of the bars (in
    dimension 0 the birth is (v, v), of value zero)
    scale, anchors: per end, (P, 2) factors and (P, 2, 2) vertex pairs: the value of an end is
    scale * (length of the edge) - (2 / eps) * (length of the anchor pair), see
    `flashtda.torch.sparse_rips.sparse_rips_graph` (scale 1 and anchors (v, v) on the cutoff route)
    eps: the eps of the filtration (1 on the cutoff route, where the anchors have length zero)
    rounds: the limit of every vertex, to keep the rounds in a later call (None on the cutoff route)
    '''
    birth: jax.Array
    death: jax.Array
    scale: jax.Array
    anchors: jax.Array
    eps: float
    rounds: jax.Array | None


def _torch(x, device, call):
    '''PyTorch and a view of x on `device`; by default where x is, or on PyTorch's GPU for a cloud on the CPU.'''
    import torch
    xt = to_torch(x, call)
    if device is not None:
        return torch, xt.to(device)
    return torch, xt if xt.is_cuda or not torch.cuda.is_available() else xt.to("cuda")


def _pack(torch, edges, birth, death, scale, anchors, eps, rounds, like):
    b = edges[death] if birth is None else edges[birth]
    one = torch.ones_like(scale[death])
    zero = torch.stack((edges[death][:, 0], edges[death][:, 0]), dim=1)
    if birth is None:                                              # dimension 0: every bar is born at zero
        b, sb, ab = zero, one, zero
    else:
        sb, ab = scale[birth], anchors[birth]
    arrays = (b, edges[death], torch.stack((sb, scale[death]), dim=1), torch.stack((ab, anchors[death]), dim=1))
    return SparsePairs(*(to_jax(t, like) for t in arrays), eps, None if rounds is None else to_jax(rounds, like))


def sparse_rips_pairs(x, dim: int = 1, eps: float = 0.5, ratio: float | None = None, max_edges_per_point: float = 512, rounds=None,
                      device: str | None = None, dist: bool = False):
    '''
    The pairs of the sparse Rips filtration of one cloud x (n, d), or of the metric space with the
    distance matrix x (n, n) if dist = True, in dimension 0, 1 or 2, found by
    `flashtda.torch.sparse_rips` (arguments as there; `rounds`: the `rounds` of an earlier result, to
    keep its choice of points). device: where PyTorch computes; by default where x is, or PyTorch's GPU for x on the CPU.
    '''
    require(dim in (0, 1, 2), 'dim must be 0, 1 or 2')
    x = jnp.asarray(x)
    torch, xt = _torch(x, device, "sparse_rips_pairs")
    from ..torch import clique, sparse, sparse_rips
    kept = None if rounds is None else to_torch(rounds, "sparse_rips_pairs").to(xt.device)
    with room():
        edges, values, limit, scale, anchors = sparse_rips.sparse_rips_graph(xt, eps, ratio, max_edges_per_point, kept, dist)
        if dim == 0:
            _, death, mask, _ = sparse.h0_pairs(edges[None], values[None], torch.zeros((1, xt.shape[0]), dtype=values.dtype, device=xt.device))
            return _pack(torch, edges, None, death[0][mask[0]], scale, anchors, eps, limit, x)
        birth, death, mask, _ = (clique.h1_pairs if dim == 1 else clique.h2_pairs)(edges[None], values[None], xt.shape[0], limit[None])
    birth, death = birth[0][mask[0]], death[0][mask[0]]
    keep = values[death] > values[birth]
    return _pack(torch, edges, birth[keep], death[keep], scale, anchors, eps, limit, x)


def radius_pairs(x, r: float, dim: int = 1, device: str | None = None):
    '''The pairs of the Rips filtration of one cloud x (n, d) up to the scale r in dimension 0, 1 or 2 (the bars
    that end by r), found by `flashtda.torch.sparse.radius_graph` and the PyTorch graph kernels.'''
    require(dim in (0, 1, 2), 'dim must be 0, 1 or 2')
    x = jnp.asarray(x)
    torch, xt = _torch(x, device, "radius_pairs")
    from ..torch import clique, sparse
    with room():
        edges, values = sparse.radius_graph(xt, r)
        scale = torch.ones_like(values)
        anchors = torch.stack((edges[:, 0], edges[:, 0]), dim=1)
        if dim == 0:
            _, death, mask, _ = sparse.h0_pairs(edges[None], values[None], torch.zeros((1, xt.shape[0]), dtype=values.dtype, device=xt.device))
            return _pack(torch, edges, None, death[0][mask[0]], scale, anchors, 1.0, None, x)
        birth, death, mask, _ = (clique.h1_pairs if dim == 1 else clique.h2_pairs)(edges[None], values[None], xt.shape[0])
    birth, death = birth[0][mask[0]], death[0][mask[0]]
    keep = values[death] > values[birth]
    return _pack(torch, edges, birth[keep], death[keep], scale, anchors, 1.0, None, x)


def _lengths(x, pairs):
    sq = jnp.sum(jnp.square(x[pairs[..., 0]] - x[pairs[..., 1]]), axis=-1)
    pos = sq > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


def _entries(D, pairs):
    '''The distances of pairs in a distance matrix: the upper triangle, and zero from a point to itself.'''
    lo, hi = jnp.minimum(pairs[..., 0], pairs[..., 1]), jnp.maximum(pairs[..., 0], pairs[..., 1])
    return jnp.where(lo == hi, 0.0, D[lo, hi])


def bars_from_pairs(x, pairs: SparsePairs, dist: bool = False):
    '''Bars (P, 2) of [birth, death] of the pairs, differentiable with respect to x (n, d), or to the distance
    matrix x (n, n) if dist = True; jit, grad and vmap compatible.'''
    ends = jnp.stack((pairs.birth, pairs.death), axis=1)           # (P, 2, 2)
    lengths = _entries if dist else _lengths
    return pairs.scale * lengths(x, ends) - (2 / pairs.eps) * lengths(x, pairs.anchors)


def sparse_rips_bars(x, dim: int = 1, eps: float = 0.5, ratio: float | None = None, max_edges_per_point: float = 512, rounds=None,
                     dist: bool = False):
    '''`flashtda.torch.sparse_rips.sparse_rips_bars` for concrete points x (n, d) or a concrete distance matrix
    (dist = True): bars (P, 2) within the factor 1 / (1 - eps) of the Rips bars. Under grad or jit use
    `sparse_rips_pairs` outside and `bars_from_pairs` inside.'''
    return bars_from_pairs(x, sparse_rips_pairs(x, dim, eps, ratio, max_edges_per_point, rounds, dist=dist), dist)
