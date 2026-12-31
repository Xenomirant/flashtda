'''
Prototype: exact Vietoris-Rips H1 persistence pairs with tensor operations only (PyTorch).

Idea
----
Rows of the boundary matrix are the edges that do not belong to the minimum spanning tree
(MST edges kill H0 classes and never create or carry the lowest entry of a 1-cycle, so their
rows can be dropped), columns are all triangles ordered by diameter. The matrix is reduced
over F2 by parallel rounds: in every round each column whose lowest entry collides with a
column to its left gets the leftmost such column added. Additions go left to right only, so
by the Pairing Uniqueness Lemma the lowest entries at convergence are the persistence pairs,
whatever the schedule.

This is a correctness-first dense version (memory ~ n^2/2 x n^3/6 bits stored as bytes).
'''
import torch

from flashtda.torch.mst import mst_edges


def rips_h1_pairs(D: torch.Tensor, max_rounds: int = 100000, return_stats: bool = False):
    '''
    Args:
    D: (n, n) symmetric distance matrix with distinct off-diagonal entries

    Returns:
    birth: (P, 2) long tensor, vertices of the birth edge of every pair with positive persistence
    death: (P, 2) long tensor, vertices of the longest edge of the death triangle
    (the bar is [D[birth], D[death]]), optionally a dict of statistics
    '''
    D = D.detach()
    n = D.shape[0]
    dev = D.device
    iu = torch.triu_indices(n, n, offset=1, device=dev)
    m = iu.shape[1]
    order = torch.argsort(D[iu[0], iu[1]], stable=True)            # edges by length
    ev = iu[:, order].T                                             # (m, 2) vertices of edge with rank r
    rank = torch.empty(m, dtype=torch.long, device=dev)
    rank[order] = torch.arange(m, device=dev)
    R = torch.zeros((n, n), dtype=torch.long, device=dev)          # rank of the edge between two vertices
    R[iu[0], iu[1]] = rank
    R = R + R.T

    mst = mst_edges(D)
    is_mst = torch.zeros(m, dtype=torch.bool, device=dev)
    is_mst[R[mst[:, 0], mst[:, 1]]] = True
    row_of_rank = torch.cumsum(~is_mst, 0) - 1                      # row index of a non-MST edge
    rank_of_row = torch.nonzero(~is_mst)[:, 0]
    rows = rank_of_row.shape[0]

    tri = torch.combinations(torch.arange(n, device=dev), 3)       # (T, 3)
    er = torch.stack((R[tri[:, 0], tri[:, 1]], R[tri[:, 0], tri[:, 2]], R[tri[:, 1], tri[:, 2]]), 1)
    diam = er.max(dim=1).values
    col_order = torch.argsort(diam, stable=True)
    er, diam = er[col_order], diam[col_order]
    T = er.shape[0]

    M = torch.zeros((rows, T), dtype=torch.bool, device=dev)
    cols = torch.arange(T, device=dev)
    for k in range(3):
        keep = ~is_mst[er[:, k]]
        M[row_of_rank[er[keep, k]], cols[keep]] = True

    def lows(sub):
        # index of the lowest (latest) nonzero row of every column, -1 for zero columns
        last = sub.shape[0] - 1 - torch.argmax(torch.flip(sub, [0]).to(torch.uint8), dim=0)
        return torch.where(sub.any(dim=0), last, torch.full_like(last, -1))

    low = lows(M)
    rounds = additions = 0
    big = T
    while rounds < max_rounds:
        has = low >= 0
        first = torch.full((rows,), big, dtype=torch.long, device=dev)
        first.scatter_reduce_(0, low[has], cols[has], reduce="amin")
        src = first[low.clamp(min=0)]
        collide = has & (src != cols)
        idx = torch.nonzero(collide)[:, 0]
        if idx.numel() == 0:
            break
        M[:, idx] ^= M[:, src[idx]]
        low[idx] = lows(M[:, idx])
        rounds += 1
        additions += idx.numel()

    has = low >= 0
    birth_rank = rank_of_row[low[has]]
    death_rank = diam[has]
    pos = death_rank > birth_rank                                    # positive persistence
    birth, death = ev[birth_rank[pos]], ev[death_rank[pos]]
    if not return_stats:
        return birth, death

    # relative neighbourhood graph test: an edge uv has a cofacet of the same diameter iff
    # some w satisfies max(d(u, w), d(v, w)) < d(u, v). One (min, max) product of D with itself.
    minimax2 = torch.maximum(D[:, :, None], D[None, :, :]).amin(dim=1)
    rng = torch.triu(minimax2 >= D, diagonal=1)
    stats = dict(n=n, edges=m, rows=rows, triangles=T, pairs=int(has.sum()), positive=int(pos.sum()),
                 rng_non_mst=int(rng.sum()) - (n - 1), rounds=rounds, additions=additions)
    return birth, death, stats


def h1_bars(D: torch.Tensor):
    '''Differentiable (P, 2) tensor of [birth, death] values of the H1 bars with positive persistence.'''
    b, d = rips_h1_pairs(D)
    return torch.stack((D[b[:, 0], b[:, 1]], D[d[:, 0], d[:, 1]]), dim=1)
