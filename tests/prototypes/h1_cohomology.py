'''
Prototype: Vietoris-Rips H1 persistence pairs with positive persistence, tensor operations only.

Structure used
--------------
1. Births. For distinct distances an edge creates an H1 class with positive persistence iff it
   is an edge of the relative neighbourhood graph (no vertex w with max(d(u, w), d(v, w)) < d(u, v))
   that does not belong to the minimum spanning tree. Both tests are (min, max) products of the
   distance matrix. All other edges are killed at their own filtration value (apparent pairs,
   Bauer 2021) or kill an H0 class.
2. Deaths. Persistent cohomology with clearing: only the K columns of these critical edges are
   stored, as bit rows over all triangles in filtration order. In every round each column looks
   at its pivot (earliest triangle). If the pivot belongs to an apparent pair, the coboundary of
   that apparent edge is generated on the fly and added. If several stored columns share a
   pivot, the one of the longest edge is added to the others. Additions only go from later to
   earlier edges, hence the pivots at convergence are the persistence pairs.

Memory is K x C(n, 3) booleans, with K of the order of n.
'''
import torch

from flashtda.torch.mst import mst_edges


def critical_edges(D: torch.Tensor):
    '''Boolean (n, n) upper-triangular mask of the edges that create H1 classes of positive persistence.'''
    n = D.shape[0]
    lune_free = torch.maximum(D[:, :, None], D[None, :, :]).amin(dim=1) >= D     # relative neighbourhood graph
    mst = mst_edges(D)
    is_mst = torch.zeros((n, n), dtype=torch.bool, device=D.device)
    is_mst[mst[:, 0], mst[:, 1]] = True
    is_mst = is_mst | is_mst.T
    return torch.triu(lune_free & ~is_mst, diagonal=1)


def rips_h1_pairs(D: torch.Tensor, max_rounds: int = 10 ** 6, return_stats: bool = False):
    '''
    Args:
    D: (n, n) symmetric distance matrix with distinct off-diagonal entries

    Returns:
    birth: (K, 2) long tensor, vertices of the birth edges
    death: (K, 2) long tensor, vertices of the longest edge of the death triangle of each birth edge
    (the bar is [D[birth], D[death]]), optionally a dict of statistics
    '''
    D = D.detach()
    n = D.shape[0]
    dev = D.device
    iu = torch.triu_indices(n, n, offset=1, device=dev)
    m = iu.shape[1]
    order = torch.argsort(D[iu[0], iu[1]], stable=True)
    ev = iu[:, order].T                                             # vertices of the edge with rank r
    rank = torch.empty(m, dtype=torch.long, device=dev)
    rank[order] = torch.arange(m, device=dev)
    R = torch.zeros((n, n), dtype=torch.long, device=dev)
    R[iu[0], iu[1]] = rank
    R = R + R.T

    # triangles in filtration order (diameter, then index)
    tri = torch.combinations(torch.arange(n, device=dev), 3)
    er = torch.stack((R[tri[:, 0], tri[:, 1]], R[tri[:, 0], tri[:, 2]], R[tri[:, 1], tri[:, 2]]), 1)
    diam = er.max(dim=1).values
    col_order = torch.argsort(diam, stable=True)
    tri, diam = tri[col_order], diam[col_order]
    T = tri.shape[0]
    pos = torch.full((n, n, n), -1, dtype=torch.long, device=dev)   # position of the triangle on three vertices
    tpos = torch.arange(T, device=dev)
    for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        pos[tri[:, p[0]], tri[:, p[1]], tri[:, p[2]]] = tpos

    def coboundary(edges):
        '''(len(edges), n - 2) positions of the triangles containing each edge (by rank).'''
        u, v = ev[edges, 0], ev[edges, 1]
        p = pos[u, v]                                               # (E, n), -1 at w in {u, v}
        return torch.sort(p, dim=1).values[:, 2:]

    # apparent pairs: the earliest triangle having a given edge as its longest edge
    first_of_diam = torch.full((m,), T, dtype=torch.long, device=dev)
    first_of_diam.scatter_reduce_(0, diam, tpos, reduce="amin")
    is_apparent_tri = first_of_diam[diam] == tpos

    crit = critical_edges(D)
    crit_rank = torch.sort(R[crit]).values                          # (K,) ranks of the critical edges
    K = crit_rank.shape[0]
    if K == 0:
        empty = torch.zeros((0, 2), dtype=torch.long, device=dev)
        return (empty, empty, dict(n=n, K=0, rounds=0, additions=0)) if return_stats else (empty, empty)

    M = torch.zeros((K, T), dtype=torch.bool, device=dev)
    rows = torch.arange(K, device=dev)
    M[rows[:, None], coboundary(crit_rank)] = True

    rounds = app_add = col_add = 0
    while rounds < max_rounds:
        piv = torch.argmax(M.to(torch.uint8), dim=1)               # earliest triangle of every column
        app = is_apparent_tri[piv]
        # stored columns sharing a non-apparent pivot: keep the one of the longest edge
        owner = torch.full((T,), -1, dtype=torch.long, device=dev)
        owner.scatter_reduce_(0, piv[~app], rows[~app], reduce="amax")
        own = owner[piv]
        coll = ~app & (own != rows)
        if not bool(app.any()) and not bool(coll.any()):
            break
        if bool(coll.any()):
            c = torch.nonzero(coll)[:, 0]
            M[c] ^= M[own[c]]
            col_add += c.numel()
        if bool(app.any()):
            a = torch.nonzero(app)[:, 0]
            cof = coboundary(diam[piv[a]])
            M[a[:, None], cof] = ~M[a[:, None], cof]
            app_add += a.numel()
        rounds += 1

    birth, death = ev[crit_rank], ev[diam[piv]]
    if return_stats:
        return birth, death, dict(n=n, K=K, triangles=T, rounds=rounds, apparent_additions=app_add,
                                  column_additions=col_add)
    return birth, death


def h1_bars(D: torch.Tensor):
    '''Differentiable (K, 2) tensor of [birth, death] values of the H1 bars with positive persistence.'''
    b, d = rips_h1_pairs(D)
    return torch.stack((D[b[:, 0], b[:, 1]], D[d[:, 0], d[:, 1]]), dim=1)
