'''
Minimum spanning trees of complete weighted graphs with tensor operations only (PyTorch).
The MST edges are the zero-dimensional persistence pairs of the Vietoris-Rips filtration.
'''

import math

import torch

from . import _compiled, _tuning
from .sparse import _row_cumsum
from .._checks import require


def _mst_prim(D: torch.Tensor):
    '''Prim's algorithm: n - 1 sequential steps of O(n) work. Returns (child, parent) index tensors.'''
    n = D.shape[0]
    in_tree = torch.zeros(n, dtype=torch.bool, device=D.device)
    in_tree[0] = True
    best = D[0].clone()
    parent = torch.zeros(n, dtype=torch.long, device=D.device)
    child = torch.empty(n - 1, dtype=torch.long, device=D.device)
    par = torch.empty(n - 1, dtype=torch.long, device=D.device)
    inf = torch.tensor(float("inf"), dtype=D.dtype, device=D.device)
    for t in range(n - 1):
        j = torch.argmin(torch.where(in_tree, inf, best))
        child[t], par[t] = j, parent[j]
        in_tree[j] = True
        upd = D[j] < best
        best = torch.where(upd, D[j], best)
        parent = torch.where(upd, j, parent)
    return child, par


def _mst_minimax(D: torch.Tensor, max_elements: int | None = None):
    '''
    MST through the minimax (bottleneck) path matrix. An edge belongs to the MST iff its weight
    equals the minimax distance between its ends. The minimax matrix is the closure of the weight
    matrix under the (min, max) matrix product, obtained with ceil(log2(n - 1)) squarings, each
    of which is one large parallel operation. Weights are replaced by their ranks, so ties are
    broken consistently and exactly n - 1 edges are returned.

    D: (n, n) or a batch (B, n, n) of symmetric weight matrices.
    Returns (child, parent) index tensors of shape (n - 1,) or (B, n - 1).
    '''
    batched = D.dim() == 3
    D = D if batched else D[None]
    B, n = D.shape[0], D.shape[-1]
    iu = torch.triu_indices(n, n, offset=1, device=D.device)
    order = torch.argsort(D[:, iu[0], iu[1]], dim=1, stable=True)
    rank = torch.empty_like(order, dtype=torch.int32)
    rank.scatter_(1, order, torch.arange(1, order.shape[1] + 1, dtype=torch.int32, device=D.device).expand(B, -1))
    R = torch.zeros((B, n, n), dtype=torch.int32, device=D.device)
    R[:, iu[0], iu[1]] = rank
    R = R + R.transpose(1, 2)
    M = R
    rows = max(1, (max_elements or _tuning.MINIMAX_CHUNK) // (B * n * n))
    for _ in range(max(1, math.ceil(math.log2(max(n - 1, 2))))):
        if rows >= n:
            M = torch.maximum(M[:, :, :, None], M[:, None, :, :]).amin(dim=2)
        else:
            M = torch.cat([torch.maximum(M[:, r:r + rows, :, None], M[:, None, :, :]).amin(dim=2)
                           for r in range(0, n, rows)], dim=1)
    edges = torch.nonzero(torch.triu(R == M, diagonal=1))        # sorted by batch, n - 1 rows each
    a, b = edges[:, 1].reshape(B, n - 1), edges[:, 2].reshape(B, n - 1)
    return (a, b) if batched else (a[0], b[0])


def _mst_boruvka(D: torch.Tensor):
    '''
    Boruvka's algorithm for a batch (B, n, n) of weight matrices: ceil(log2(n)) rounds,
    each of O(n^2) parallel work. In a round every component takes its lightest edge to another
    component and the joined components merge, so a round at least halves their number and
    rounds after the last merge change nothing. Edges are compared by (weight, smaller end,
    larger end), a total order, so the chosen edges form no cycle besides an edge chosen from
    both sides. The number of rounds and of pointer-jumping steps is fixed, as in the JAX
    version: no step waits for the host. Returns (child, parent)
    index tensors of shape (B, n - 1), in the order in which the edges were found.
    '''
    B, n = D.shape[0], D.shape[-1]
    dev = D.device
    bar, ar = torch.arange(B, device=dev)[:, None], torch.arange(n, device=dev)
    comp = ar.repeat(B, 1)                                         # component of a vertex: its smallest vertex
    inf = float("inf") if D.is_floating_point() else torch.iinfo(D.dtype).max
    none = n * n
    rounds = max(1, math.ceil(math.log2(n)))
    check = B * n * n >= _tuning.BORUVKA_CHECK_WORK                # a host check per round pays when a round is large
    ends = torch.zeros((2, B, n), dtype=torch.long, device=dev)    # slot n - 1 takes the edges not kept
    count = torch.zeros((B, 1), dtype=torch.long, device=dev)
    for _ in range(rounds):
        # An infinite edge still joins two components of the completed graph.
        # Only a vertex with no outside neighbour has no candidate (v == n).
        outside = comp[:, :, None] != comp[:, None, :]
        W = torch.where(outside, D, inf)
        w = W.amin(dim=2)
        v = torch.where(outside & (W == w[:, :, None]), ar, n).amin(dim=2)
        del W, outside
        low = torch.full_like(w, inf).scatter_reduce(1, comp, w, "amin")
        code = torch.where((w == low[bar, comp]) & (v < n), torch.minimum(ar, v) * n + torch.maximum(ar, v), none)
        # edge of a component, at its label; vertices without a candidate write the neutral value at their own place
        code = torch.full_like(code, none).scatter_reduce(1, torch.where(code < none, comp, ar), code, "amin")
        has = code < none
        a, b = (code // n).clamp(max=n - 1), code % n
        ptr = torch.where(has, torch.where(comp[bar, a] == ar, comp[bar, b], comp[bar, a]), ar)
        if check and not bool(has.any()):                          # one component left: the remaining rounds would change nothing
            break
        twice = has & (ptr[bar, ptr] == ar)                        # the edge was chosen from both sides
        keep = has & ~(twice & (ar > ptr))
        place = torch.where(keep, count + _row_cumsum(keep) - 1, n - 1)
        ends[0].scatter_(1, place, a)
        ends[1].scatter_(1, place, b)
        count = count + keep.sum(dim=1, keepdim=True)
        ptr = torch.where(twice & (ar < ptr), ar, ptr)
        for _ in range(rounds):                                    # pointer jumping
            ptr = ptr[bar, ptr]
        comp = ptr[bar, comp]
    return ends[0, :, :n - 1], ends[1, :, :n - 1]


def mst_edges(D: torch.Tensor, method: str = "auto"):
    '''
    Edges of the minimum spanning tree of a complete weighted graph, computed on the device of `D`.

    D: (n, n) or a batch (B, n, n) of symmetric weight matrices (gradients are not needed here)
    method: "minimax" (log n squarings of O(n^3) work), "boruvka" (log n rounds of O(n^2) work),
    "prim" (n sequential steps on the CPU, one cloud after another) or "auto" (minimax for small
    inputs, Boruvka otherwise)

    Returns a long tensor of shape (n - 1, 2) or (B, n - 1, 2)
    '''
    require(D.dim() in (2, 3) and D.shape[-2] == D.shape[-1] and D.shape[-1] > 0,
            "mst_edges expects nonempty square matrices")
    # Keep absent edges last. A finite sentinel can overflow and a batch-wide
    # maximum makes the forest depend on the other graphs in the batch.
    inf = float("inf")
    D = torch.nan_to_num(D.detach(), nan=inf, posinf=inf, neginf=inf)
    n = D.shape[-1]
    compiled = method == "auto" and n > 1 and D.dtype in (torch.float32, torch.float64) and _compiled.available(D.device)
    if method == "auto":
        small = D[..., 0, 0].numel() * n ** 3 <= _tuning.MINIMAX_MAX_WORK if D.device.type == "cuda" else n <= _tuning.MINIMAX_MAX_POINTS
        method = "minimax" if small else "boruvka"
    if method != "prim":
        batch = D if D.dim() == 3 else D[None]
        if compiled:                                               # the rounds of `_mst_boruvka` as kernels: the same edges
            a, b = _compiled.mst(batch)
        else:
            a, b = _mst_minimax(batch) if method == "minimax" else _mst_boruvka(batch)
        edges = torch.stack((a, b), dim=-1)
        return edges if D.dim() == 3 else edges[0]

    def prim(d):
        # many tiny sequential steps are slow on accelerators: run them on CPU, only indices travel back.
        # Prim takes the first of equal weights, so it runs on the ranks of the edges: equal
        # distances are then ordered as by the other methods and the kernels (stable order)
        n = d.shape[0]
        iu = torch.triu_indices(n, n, offset=1)
        r = torch.zeros((n, n), dtype=torch.float64)
        r[iu[0], iu[1]] = torch.argsort(torch.argsort(d.cpu()[iu[0], iu[1]], stable=True)).double() + 1
        return torch.stack([i.to(d.device) for i in _mst_prim(r + r.T)], dim=-1)

    return prim(D) if D.dim() == 2 else torch.stack([prim(d) for d in D])
