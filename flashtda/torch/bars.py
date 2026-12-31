'''
Bars of the Vietoris-Rips filtration in dimensions 0, 1 and 2 for batches of clouds (PyTorch).

The pairs of simplices come from the kernels and carry no gradient. A bar is [d(birth edge),
d(death edge)], so its value and gradient need only the distances of the paired edges. For
clouds given by coordinates these are computed from the coordinates of the paired points
(`cloud_bars`): exact in the precision of the input, without a distance matrix in the
differentiated part.

The pairs can also be found by the JAX kernels (`kernel="jax"`, JAX installed): the distance
matrices go to JAX and the pairs come back through DLPack, without a copy on the GPU, and
values and gradients stay in PyTorch. For H1 with up to 64 points, native CUDA first tries a
block per cloud, falling back to the tensor implementation above 192 births.
The JAX bridge compiles once per size and again when the data need larger static
bounds. Float64 distances need
`jax.config.update("jax_enable_x64", True)`. JAX takes 75% of the GPU memory when it starts;
this module sets XLA_PYTHON_CLIENT_PREALLOCATE=false if JAX was not imported before.
'''
import os
from typing import NamedTuple

import torch

from . import _compiled, _npu, _tuning
from .distances import _differences, _working, gram_distances, pair_distances, pairwise_distances
from .h1 import rips_h1_pairs
from .h2 import rips_h2_pairs
from .mst import mst_edges
from .._checks import require


class Pairs(NamedTuple):
    '''
    birth, death: (B, P, 2) long tensors of edges. In dimension 0 the birth is (v, v), of
    length zero, and the deaths are the n - 1 edges of the minimum spanning tree (the infinite
    bar is omitted). In dimensions 1 and 2 an edge stands for the simplex whose longest edge
    it is
    mask: (B, P) bool tensor, True on the pairs, False on the padding and on essential classes
    essential: (B, P) bool tensor, True on the classes that are born and never die because
    edges are missing (`threshold`, infinite distances). Their `death` is zero. In dimension 0
    one of the components that never die is omitted
    '''
    birth: torch.Tensor
    death: torch.Tensor
    mask: torch.Tensor
    essential: torch.Tensor


def _jax_pairs(D: torch.Tensor, dim: int, threshold: float | None):
    '''The pairs of `rips_pairs` found by `flashtda.jax.bars.rips_pairs`, see the module docstring.'''
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")        # only acts before JAX starts
    import jax

    from ..jax import bars as jax_bars
    if D.dtype == torch.float64 and not jax.config.jax_enable_x64:
        raise ValueError("float64 distances need jax.config.update('jax_enable_x64', True) for kernel='jax'")
    pairs = jax_bars.rips_pairs(jax.dlpack.from_dlpack(D.detach().contiguous()), dim, threshold)
    birth, death, mask, essential = (torch.from_dlpack(a) for a in pairs)
    return Pairs(birth.long(), death.long(), mask, essential)


def rips_pairs(D: torch.Tensor, dim: int = 1, threshold: float | None = None, kernel: str = "torch",
               batch_size: int | None = None):
    '''
    Pairs of a batch (B, n, n) of distance matrices in dimension 0, 1 or 2, see `Pairs`.
    Edges longer than `threshold` and edges of infinite length are absent from the complexes.
    kernel: "torch", or "jax" for the JAX kernels (see the module docstring)
    batch_size: clouds per call of the kernels (None: all). The kernels treat a batch jointly,
    so their memory grows with it (28 attention heads of 2048 tokens needed 9.6 GB of generators
    in H1); smaller pieces bound it, with the same pairs
    '''
    require(D.ndim == 3 and D.shape[1] == D.shape[2] and D.shape[1] > 0, "rips_pairs expects (B, n, n) with n > 0")
    require(kernel in ("torch", "jax"), "kernel must be 'torch' or 'jax'")
    if batch_size is not None and D.shape[0] > batch_size:
        parts = [rips_pairs(D[i:i + batch_size], dim, threshold, kernel) for i in range(0, D.shape[0], batch_size)]
        P = max(p.mask.shape[1] for p in parts)

        def pad(t):
            return torch.nn.functional.pad(t, (0, 0, 0, P - t.shape[1]) if t.dim() == 3 else (0, P - t.shape[1]))

        return Pairs(*(torch.cat([pad(getattr(p, f)) for p in parts]) for f in Pairs._fields))
    if kernel == "jax":
        return _jax_pairs(D, dim, threshold)
    if dim:                                                        # NaN is +inf: absent (`mst_edges` takes it so itself)
        D = torch.where(D.isnan(), float("inf"), D)
    if dim == 1:
        small = D.shape[0] > 0 and 3 <= D.shape[1] <= 64 and _compiled.available(D.device)
        pairs = _compiled.small_h1(D, threshold) if small else None
        if pairs is not None:
            # The block processes only the present prefix. A birth with
            # no death is essential, while padding has both indices zero.
            birth, death, mask = pairs
            return Pairs(birth, death, mask, (birth[..., 1] != 0) & ~mask)
        birth, death, mask = rips_h1_pairs(D, threshold=threshold)
    elif dim == 2:
        birth, death, mask = rips_h2_pairs(D, threshold=threshold)
    else:
        require(dim == 0, "Only dimensions 0, 1 and 2 are implemented")
        death = mst_edges(D)
        birth, mask = death[..., :1].expand_as(death), torch.ones(death.shape[:2], dtype=torch.bool, device=D.device)
    # The complex without the absent edges is a prefix of the filtration, so its pairs are those
    # of the whole filtration whose death is present, and a class is essential if only its birth
    # is. The kernels of dimensions 1 and 2 leave out the absent edges themselves and return the
    # births of the essential classes without a death
    batch = torch.arange(D.shape[0], device=D.device)[:, None]
    limit = float("inf") if threshold is None else threshold

    def present(edge):
        d = D[batch, edge[..., 0], edge[..., 1]]
        return (d <= limit) & (d < float("inf"))

    finite = mask & present(death)
    essential = (mask if dim == 0 else birth[..., 0] != birth[..., 1]) & present(birth) & ~finite
    return Pairs(birth * (finite | essential)[..., None], death * finite[..., None], finite, essential)


def bars_from_distances(D: torch.Tensor, birth: torch.Tensor, death: torch.Tensor, mask: torch.Tensor):
    '''Bars (B, P, 2) of the pairs, read from the distance matrices D (B, n, n). Zero on the padding.'''
    batch = torch.arange(D.shape[0], device=D.device)[:, None]
    bars = torch.stack((D[batch, birth[..., 0], birth[..., 1]], D[batch, death[..., 0], death[..., 1]]), dim=-1)
    return torch.where(mask[..., None], bars, torch.zeros_like(bars))


def bars_from_points(x: torch.Tensor, birth: torch.Tensor, death: torch.Tensor, mask: torch.Tensor):
    '''Bars (B, P, 2) of the pairs, computed from the coordinates x (B, n, d). Zero on the padding.'''
    x = torch.where(x.isnan(), 0.0, x)                             # a padding row may name a point left out for NaN
    # One gather lets all endpoint contributions accumulate in float32
    # before rounding the gradient back to half precision.
    pairs = torch.stack((birth, death), dim=2).flatten(1, 2)
    bars = pair_distances(x, pairs).reshape(*mask.shape, 2)
    return torch.where(mask[..., None], bars, torch.zeros_like(bars))


def _with_essential(bars, mask, alive, value):
    if value is None:
        return torch.where(mask[..., None], bars, torch.zeros_like(bars)), mask
    ends = torch.stack((torch.zeros_like(alive), alive), dim=-1)
    return torch.where(ends, torch.full_like(bars, value), bars), mask | alive


def rips_bars(D: torch.Tensor, dim: int = 1, threshold: float | None = None, essential: float | None = None,
              kernel: str = "torch", batch_size: int | None = None):
    '''
    Bars of a batch (B, n, n) of distance matrices.

    Args:
    threshold: edges longer than this, and edges of infinite length, are absent
    essential: None: classes that never die are left out. A number: they are bars
    [birth, essential], for instance with the threshold or infinity as the death
    kernel: "torch", or "jax" to find the pairs with the JAX kernels (see the module docstring)
    batch_size: clouds per call of the kernels, see `rips_pairs`

    Returns
    bars: (B, P, 2) tensor of [birth, death], differentiable with respect to D, zero on the padding
    mask: (B, P) bool tensor, False on the padding
    '''
    birth, death, mask, alive = rips_pairs(D, dim, threshold, kernel, batch_size)
    return _with_essential(bars_from_distances(D, birth, death, mask | alive), mask, alive, essential)


ORDERS = ("auto", "exact", "differences", "gram")                 # the ways the pairs of `cloud_bars` are found


def cloud_bars(x: torch.Tensor, dim: int = 1, order: str = "auto", threshold: float | None = None,
               essential: float | None = None, kernel: str = "torch", batch_size: int | None = None):
    '''
    Bars of a batch (B, n, d) of clouds, differentiable with respect to x. See `rips_bars` for
    the result. The values always come from the coordinates of the paired points. The pairs are
    found from `distances.pairwise_distances` (order = "auto" or "exact": differences of coordinates up to 128
    coordinates, the float64 Gram matrix above, exact to the precision of float32), from differences at
    every width (order = "differences": the values of the bars to the bit; `torch.cdist` above 128
    coordinates, 30 times the time of "exact" there) or through the Gram matrix in the precision of x
    (order = "gram", in half precision one product on tensor cores with float32 accumulation and no copy of
    the cloud, `distances.gram_distances`; one matrix product, but nearly equal
    distances may be ordered differently; in float32 the product runs in TF32 where it is enabled, as
    NVIDIA containers do with TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, and a cloud far from the origin
    relative to its spread then gets distances wrong by more than the short ones: use "exact" there).
    `threshold`, `essential`, `kernel` and `batch_size` as in `rips_bars`. For thresholded H0
    the tiled CUDA point kernel selects the tree in float64 and applies the cutoff to
    the reported lengths in the usual working dtype.
    '''
    require(x.ndim == 3 and x.shape[1] > 0 and not x.is_complex(), "cloud_bars expects real (B, n, d) points with n > 0")
    require(order in ORDERS, "order must be 'auto', 'exact', 'differences' or 'gram'")
    use_npu_distances = (order == "auto" and threshold is None and kernel == "torch"
                         and 0 < x.shape[0] * x.shape[1] ** 2 < 2**31
                         and 0 < x.shape[2] <= _tuning.DIFFERENCES_MAX_COORDINATES
                         and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
                         and _npu.available(x.device))
    if order == "auto":
        order = "exact"
    x, absent = _without_nan(x)
    with torch.no_grad():
        if dim == 0 and order in ("exact", "differences") and kernel == "torch" and _points_route(x):
            birth, death, mask, alive = _h0_pairs_of_points(x, absent, threshold)   # (up to 128 coordinates: the same)
        else:
            D = _npu.distances(_working(x)) if use_npu_distances else {"exact": pairwise_distances, "differences": _differences, "gram": lambda c: gram_distances(c, c.dtype)}[order](x)
            D.masked_fill_(absent[:, :, None], float("inf")).masked_fill_(absent[:, None, :], float("inf"))
            birth, death, mask, alive = rips_pairs(D, dim, threshold, kernel, batch_size)
    return _with_essential(bars_from_points(x, birth, death, mask | alive), mask, alive, essential)


def _points_route(x: torch.Tensor):
    '''Whether degree 0 (order "exact") of the clouds x (B, n, d) takes `_h0_pairs_of_points` (also from JAX).'''
    return x.shape[1] > 1 and x.shape[-1] <= _tuning.DIFFERENCES_MAX_COORDINATES and _compiled.available(x.device)


def _h0_pairs_of_points(x: torch.Tensor, absent: torch.Tensor, threshold: float | None):
    '''
    `rips_pairs` in degree 0 of the `pairwise_distances` of clouds (B, n, d), from spanning trees whose distances are
    computed where the rounds need them (`_compiled.mst_points`): no n x n matrix (4.3 GB at 16,384 points), memory
    O(B n d). The points marked `absent` are left out (their distances are +inf).
    '''
    # Near a hard cutoff a float32 tie in the tile can discard the only
    # eligible edge. Widen just the point coordinates for thresholded trees.
    # The usual training path keeps the original tiled float32 computation.
    points = _working(x) if threshold is None else x.double()
    a, b = _compiled.mst_points(points, absent)
    death = torch.stack((a, b), dim=-1)
    batch = torch.arange(x.shape[0], device=x.device)[:, None]
    gone = absent[batch, a] | absent[batch, b]
    length = pair_distances(x, death).masked_fill(gone, float("inf"))
    finite = (length <= (float("inf") if threshold is None else threshold)) & (length < float("inf"))
    essential = ~absent[batch, a] & ~finite                         # the birth (a, a) has length 0 unless a is absent
    birth = death[..., :1].expand_as(death)
    return Pairs(birth * (finite | essential)[..., None], death * finite[..., None], finite, essential)


def _without_nan(x: torch.Tensor):
    '''A point with a NaN coordinate is left out (its distances are +inf, as NaN is): its coordinates become 0, which
    keeps the centring of the Gram matrix and the gradient of the other points finite, and (B, n) marks it.'''
    out = x.isnan().any(dim=-1)
    return torch.where(out[..., None], 0.0, x), out


def h0_bars(D: torch.Tensor):
    '''`rips_bars` in dimension 0.'''
    return rips_bars(D, 0)


def h1_bars(D: torch.Tensor):
    '''`rips_bars` in dimension 1.'''
    return rips_bars(D, 1)


def h2_bars(D: torch.Tensor):
    '''`rips_bars` in dimension 2.'''
    return rips_bars(D, 2)


def persistence(x: torch.Tensor, dim: int = 1, dist: bool = False, **options):
    '''
    Bars of the Vietoris-Rips filtration of a batch of clouds x (B, n, d), or of distance matrices
    x (B, n, n) if dist = True, in dimension 0, 1 or 2: `(bars (B, P, 2), mask (B, P))`,
    differentiable with respect to x. The first call to make: `cloud_bars` or `rips_bars` with their
    options. For large clouds see the routes in the README (a cutoff, sparse filtrations, subsets):
    those compute something else and are chosen by the caller.
    '''
    return rips_bars(x, dim, **options) if dist else cloud_bars(x, dim, **options)
