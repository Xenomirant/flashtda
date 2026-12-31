'''
Differentiable RTD-Lite family of losses in PyTorch, computed on the device of the input.

Let r1, r2 be distance matrices of two point clouds with one-to-one correspondence between
points, and MST(r) be the total weight of the minimum spanning tree of the complete graph
weighted by r. Then

    RTD-Lite(r1, r2)     = (MST(r1) + MST(r2)) / 2 - MST(min(r1, r2))
    Max-RTD-Lite(r1, r2) = MST(max(r1, r2)) - (MST(r1) + MST(r2)) / 2
    SRTD-Lite(r1, r2)    = MST(max(r1, r2)) - MST(min(r1, r2)) = RTD-Lite + Max-RTD-Lite

RTD-Lite: Tulchinskii et al., "RTD-Lite: Scalable Topological Analysis for Comparing Weighted
Graphs in Learning Tasks", AISTATS 2025. SRTD-Lite and Max-RTD-Lite: the SRTD / NTS paper
(arXiv 2606.06342).

`rtd` is RTD itself as RTD-AE computes it (Trofimov et al., ICLR 2023): degree 1 (and 2) of the Rips
filtration of a 2n x 2n matrix, through the dense kernels of `bars.rips_pairs`.

All spanning trees are found in one batched pass (see `mst.mst_edges`). The tree
structure is piecewise constant, so gradients flow through the weights of the selected edges.
'''

import torch

from .bars import rips_pairs
from .distances import _differences, gram_distances, pairwise_distances
from .mst import mst_edges
from .._checks import require


def normalize_by_quantile(r: torch.Tensor, q: float = 0.9, pairs_only: bool = False):
    '''
    Divides the distance matrix by its q-quantile.

    pairs_only = False: the quantile of all n^2 entries, as in the RTD-Lite reference code
    pairs_only = True: the quantile of the positive distances between distinct points,
    as in the SRTD reference code
    Infinite entries (absent: NaN, or a point left out) are not counted.
    '''
    if pairs_only:
        iu = torch.triu_indices(r.shape[0], r.shape[1], offset=1, device=r.device)
        values = r[iu[0], iu[1]]
        values = values[values > 0]
    else:
        values = r.flatten()
    scale = torch.nanquantile(torch.where(torch.isfinite(values), values, float("nan")), q)
    finite = torch.isfinite(r)                                     # inf / scale would give the scale a NaN gradient
    return torch.where(finite, torch.where(finite, r, 0.0) / scale, r)


def _distances(x, y, dist, q, pairs_only, order):
    require(order in ("exact", "differences", "gram"), "order must be 'exact', 'differences' or 'gram'")
    if dist:                                                       # NaN is +inf (user, 2026-12-07): absent
        r1, r2 = (torch.where(r.isnan(), float("inf"), r) for r in (x, y))
    else:
        # a point with a NaN coordinate in either cloud is left out of both (user, 2026-12-07): its coordinates become 0
        # (finite gradients, a finite centre), then its distances +inf, which the trees and the quantile do not count
        out = x.isnan().any(dim=-1) | y.isnan().any(dim=-1)
        x, y = (torch.where(out[:, None], 0.0, c) for c in (x, y))
        if order in ("exact", "differences"):                      # as `cloud_bars`: differences up to 128 coordinates
            f = pairwise_distances if order == "exact" else _differences
            r1, r2 = f(x), f(y)
        else:                                                      # one matrix product, O(n^2) memory in the backward pass
            r1, r2 = gram_distances(x[None])[0], gram_distances(y[None])[0]
        far = out[:, None] | out[None, :]
        r1, r2 = (torch.where(far, float("inf"), r) for r in (r1, r2))
    require(r1.shape == r2.shape and r1.dim() == 2 and r1.shape[0] == r1.shape[1], "Inputs must describe the same number of points")
    if q is not None:
        r1 = normalize_by_quantile(r1, q, pairs_only)
        r2 = normalize_by_quantile(r2, q, pairs_only)
    return r1, r2


def mst_weights(r: torch.Tensor, method: str = "auto"):
    '''
    Total weights of the minimum spanning trees of a batch (B, n, n) of weight matrices.
    Differentiable w.r.t. `r` through the weights of the tree edges. Infinite and NaN weights are
    absent edges: a tree joins the components they leave with one such edge each, which counts 0.
    '''
    e = mst_edges(r, method=method)                               # (B, n - 1, 2), no gradient
    batch = torch.arange(r.shape[0], device=r.device)[:, None]
    w = r[batch, e[..., 0], e[..., 1]]
    return torch.where(torch.isfinite(w), w, 0.0).sum(dim=1)


def lite_scores(x: torch.Tensor, y: torch.Tensor, dist: bool = False, q: float | None = 0.9,
                pairs_only: bool = False, method: str = "auto", order: str = "exact"):
    '''
    Computes all scores of the RTD-Lite family with a single batched spanning tree pass.

    Args:
    x, y: point clouds of shapes (n, d1) and (n, d2) with one-to-one correspondence between
    rows, or (n, n) distance matrices if dist = True

    dist: bool, whether x and y are precomputed distance matrices

    q: quantile used to normalize each distance matrix, None to skip the normalization

    pairs_only: see `normalize_by_quantile`

    method: spanning tree algorithm, see `mst.mst_edges`

    order: distances of point clouds as `cloud_bars` finds them: `distances.pairwise_distances` ("exact":
    differences up to 128 coordinates, the float64 Gram matrix above, exact to the precision of float32), differences at every width ("differences") or the Gram matrix
    in the precision of the input ("gram", O(n^2) memory; nearly equal distances may be ordered differently,
    and in float32 small distances lose precision)

    Returns a dict of scalar tensors with keys
    "rtd_lite", "rtd_lite_12", "rtd_lite_21", "srtd_lite", "max_rtd_lite"
    '''
    r1, r2 = _distances(x, y, dist, q, pairs_only, order)
    w1, w2, wmin, wmax = mst_weights(torch.stack((r1, r2, torch.minimum(r1, r2), torch.maximum(r1, r2))), method)
    return {
        "rtd_lite": 0.5 * (w1 + w2) - wmin,
        "rtd_lite_12": w1 - wmin,
        "rtd_lite_21": w2 - wmin,
        "srtd_lite": wmax - wmin,
        "max_rtd_lite": wmax - 0.5 * (w1 + w2),
    }


def rtd_lite(x: torch.Tensor, y: torch.Tensor, dist: bool = False, q: float | None = 0.9,
             pairs_only: bool = False, method: str = "auto", order: str = "exact"):
    '''RTD-Lite between two representations of the same points, see `lite_scores` for the arguments.'''
    r1, r2 = _distances(x, y, dist, q, pairs_only, order)
    w1, w2, wmin = mst_weights(torch.stack((r1, r2, torch.minimum(r1, r2))), method)
    return 0.5 * (w1 + w2) - wmin


def srtd_lite(x: torch.Tensor, y: torch.Tensor, dist: bool = False, q: float | None = 0.9,
              pairs_only: bool = False, method: str = "auto", order: str = "exact"):
    '''SRTD-Lite between two representations of the same points, see `lite_scores` for the arguments.'''
    r1, r2 = _distances(x, y, dist, q, pairs_only, order)
    wmin, wmax = mst_weights(torch.stack((torch.minimum(r1, r2), torch.maximum(r1, r2))), method)
    return wmax - wmin


def max_rtd_lite(x: torch.Tensor, y: torch.Tensor, dist: bool = False, q: float | None = 0.9,
                 pairs_only: bool = False, method: str = "auto", order: str = "exact"):
    '''Max-RTD-Lite between two representations of the same points, see `lite_scores` for the arguments.'''
    return lite_scores(x, y, dist, q, pairs_only, method, order)["max_rtd_lite"]


def _blocks(off: torch.Tensor, low: torch.Tensor):
    '''[[0, off^T], [off, low]]'''
    zero = torch.zeros_like(off)
    return torch.cat((torch.cat((zero, off.T), 1), torch.cat((off, low), 1)), 0)


def cross_matrices(r1: torch.Tensor, r2: torch.Tensor, mode: str = "minimum"):
    '''
    The 2n x 2n matrix of the R-Cross-Barcode of r1 against r2 as the RTD-AE reference code builds it (`RTD_differentiable`
    in src/rtd.py of github.com/danchern97/RTD_AE):
        mode "minimum": [[0, r1^T], [r1, min(r1, r2)]]          mode "maximum" (App. G): [[0, max^T], [max, r2]]
    The off-diagonal blocks hold all of r1, where App. B of the paper has r1 above its diagonal and +inf below (the bars
    differ in general); the reference code is followed.
    '''
    if mode == "minimum":
        return _blocks(r1, torch.minimum(r1, r2))
    return _blocks(torch.maximum(r1, r2), r2)


def _value_matrix(r1: torch.Tensor, r2: torch.Tensor, mode: str, forward: bool):
    '''The matrix the reference reads one end of every bar from (`DX_2`; forward: immovable = 1, RTD(x, z); else
    immovable = 2, RTD(z, x) with r1 = z): the deaths in mode "minimum", the births in mode "maximum".'''
    if mode == "minimum":
        return _blocks(r1, r2 if forward else r1)
    return _blocks(r2 if forward else r1, r2)


def _tied(M: torch.Tensor, e: torch.Tensor, to_low: bool):
    '''
    Edges e (B, P, 2) of matrices M from `cross_matrices` (n = half the size), each moved to its tied twin: the cross edge
    (n + i, j) and the low edge (n + i, n + j) of the same pair, where M has the same value on both. to_low: cross edges
    to low ones, else low to cross. The bar is the same; which one is read from the value matrix is not (see `rtd`).
    '''
    n = M.shape[-1] // 2
    lo, hi = e.min(dim=-1).values, e.max(dim=-1).values
    batch = torch.arange(M.shape[0], device=M.device)[:, None]
    if to_low:
        move, twin = (lo < n) & (hi >= n), torch.stack((hi, lo + n), dim=-1)
    else:
        move, twin = (lo >= n) & (lo != hi), torch.stack((hi, lo - n), dim=-1)
    t, f = twin.clamp(0, 2 * n - 1), e.clamp(0, 2 * n - 1)          # the padding of the pairs may point anywhere
    move = move & (M[batch, t[..., 0], t[..., 1]] == M[batch, f[..., 0], f[..., 1]])
    return torch.where(move[..., None], twin, e)


def rtd(x: torch.Tensor, y: torch.Tensor, dist: bool = False, q: float | None = None, card: int | None = 50, dim: int = 1,
        mode: str = "minimum", sym: bool = True, p: float = 1.0, transfer: bool = True, pairs_only: bool = False,
        order: str = "exact", kernel: str = "torch"):
    '''
    RTD of RTD-AE (Trofimov et al., "Learning Topology-Preserving Data Representations", ICLR 2023), as its reference code
    computes it (`RTDLoss`): RTD(x, y) is the sum of |death - birth|^p over the `card` longest bars (None: all) of the
    R-Cross-Barcode in degrees 1 .. dim, the barcode of the Rips filtration of `cross_matrices` (2n points). As in the
    reference, x is the data and y the codes, and the values move y: in mode "minimum" the deaths of RTD(x, y) read y
    where the matrix has min(x, y), and those of RTD(y, x) read y everywhere (mode "maximum": the births, likewise).
    The matrices tie by construction (min(x, y) = x on the low block wherever x <= y, the value of the cross edges), so
    which edge ends a bar, and so what is read, depends on the order of the tool that breaks the ties: Ripser++, giotto-ph
    and Gudhi give different values (2026-12-09: up to 8% of RTD at 64 points) on the same bars. Here a tie between the
    cross and the low edge of one pair reads the moving cloud y, the intent of the reference ("transfer gradient ... to
    edges in cloud #2"): a definite value, and every tied end moves y.

    Args:
    x, y: (n, d1) and (n, d2) clouds with one-to-one correspondence between rows, or (n, n) distance matrices if dist
    q: quantile normalisation as in `normalize_by_quantile`; None (the reference: the caller scales the distances)
    dim: 1, or 2 for degrees 1 and 2
    sym: also RTD(y, x)
    transfer: False reads every end from the cross matrix (the reference's immovable = None): the sum of the bars' lengths,
    the RTD of the paper, which no tie changes; the gradient then reaches y only where y is the smaller distance.
    True (default) for training, as RTD-AE trained; False to measure: comparing representations, reporting a value
    kernel: that of `bars.rips_pairs` ("torch", or "jax" for the pairs of the JAX kernels)

    Returns (rtd_xy, rtd_yx, (rtd_xy + rtd_yx) / 2) as scalar tensors, like the reference (rtd_yx = 0 when not sym).
    Both directions go through the kernels as one batch of two matrices.
    '''
    require(mode in ("minimum", "maximum"), "mode must be 'minimum' or 'maximum'")
    require(dim in (1, 2), "dim must be 1 or 2")
    require(card is None or card >= 0, "card must be None or >= 0")
    r1, r2 = _distances(x, y, dist, q, pairs_only, order)
    sides = [(r1, r2, True)] + ([(r2, r1, False)] if sym else [])
    M = torch.stack([cross_matrices(a, b, mode) for a, b, _ in sides])
    V = M if not transfer else torch.stack([_value_matrix(a, b, mode, forward) for a, b, forward in sides])
    births, deaths = (M, V) if mode == "minimum" else (V, M)
    batch = torch.arange(M.shape[0], device=M.device)[:, None]
    total = torch.zeros(M.shape[0], dtype=M.dtype, device=M.device)
    for degree in range(1, dim + 1):
        b, d, mask, _ = rips_pairs(M.detach(), degree, kernel=kernel)
        if transfer and mode == "minimum":                         # the deaths of RTD(x, y): low edges read y
            d = torch.cat((_tied(M[:1].detach(), d[:1], True), d[1:]))
        elif transfer and sym:                                     # the births of RTD(y, x): cross edges read y
            b = torch.cat((b[:1], _tied(M[1:].detach(), b[1:], False)))
        length = M[batch, d[..., 0], d[..., 1]] - M[batch, b[..., 0], b[..., 1]]
        mask = mask & (length.detach() > 0)                        # pairs of length 0 (ties): no bar, as in Ripser
        if card is not None and card < mask.shape[1]:              # the longest bars by the matrix's own values
            keep = torch.topk(torch.where(mask, length.detach(), -float("inf")), card, dim=1).indices
            mask = torch.zeros_like(mask).scatter_(1, keep, mask.gather(1, keep))
        value = deaths[batch, d[..., 0], d[..., 1]] - births[batch, b[..., 0], b[..., 1]]
        value = torch.where(mask, value, 1.0)                     # the padding: no 0 ** p in the gradient (p < 1)
        total = total + torch.where(mask, value.abs() ** p, 0.0).sum(dim=1)
    xy = total[0]
    yx = total[1] if sym else torch.zeros_like(xy)
    return xy, yx, (xy + yx) / 2
