'''
Prototype: Vietoris-Rips H1 pairs of positive persistence through a retraction onto the
relative neighbourhood graph (RNG). Tensor operations only, PyTorch.

Derivation (distinct distances, coefficients in F2)
---------------------------------------------------
Let MST be the minimum spanning tree and RNG the relative neighbourhood graph: uv is an RNG
edge iff its lune {w : max(d(u, w), d(v, w)) < d(u, v)} is empty. MST is a subgraph of RNG,
the K edges of RNG outside MST are called critical.

1. Retraction. For an edge uv outside RNG and any w in its lune the triangle uvw has diameter
   d(u, v), so uv is homologous to uw + wv at its own scale. Recursively this replaces uv by a
   path in RNG made of shorter edges. Let rho(uv) in F2^K be the parity with which this path
   uses each critical edge (rho of a critical edge is its unit vector, rho of an MST edge is 0).
   Then rho(uv) = rho(uw) + rho(wv) for the chosen w. Any choice of w is valid, it corresponds
   to a choice of the first triangle among those of equal diameter (an apparent pair).
2. Homology. Cycles of RNG restricted to scale s are spanned by the fundamental cycles of the
   critical edges shorter than s, i.e. F2^K with coordinates ordered by birth. A triangle t
   kills the class rho(boundary of t). Hence H1 at scale s is F2^{K(s)} modulo the span of
   rho(uv) + rho(uw) + rho(wv) over all w in the lune of uv with d(u, v) <= s.
3. Pairing. Reducing these K-bit generators in the order of d(u, v), with the latest critical
   coordinate as the pivot, pairs every critical edge with the edge uv at which its class dies.

Depth. The recursion in 1 is a fixed-point iteration on an (n, n, K) bit tensor, its depth is
the longest chain of nested witnesses. Choosing w as the minimiser of max(d(u, w), d(w, v))
(the argmin of the (min, max) product) makes the chain short. The elimination in 3 runs on
K-bit vectors, so the number of rounds no longer depends on the number of triangles between
the birth and the death of a bar.
'''
import torch

from flashtda.torch.mst import mst_edges


def rips_h1_pairs(D: torch.Tensor, return_stats: bool = False, max_rounds: int = 10 ** 6, hops: int = 1):
    '''
    Args:
    D: (n, n) symmetric distance matrix with distinct off-diagonal entries
    hops: number of propagation steps used to discard witnesses in the lune component of the
    reference witness (1 is one O(n^3) comparison, every further step costs O(n^4))

    Returns:
    birth: (K, 2) long tensor, vertices of the birth edges
    death: (K, 2) long tensor, vertices of the edge at whose length the class dies
    (the bar is [D[birth], D[death]]), optionally a dict of statistics
    '''
    D = D.detach()
    n = D.shape[0]
    dev = D.device
    ar = torch.arange(n, device=dev)
    iu = torch.triu_indices(n, n, offset=1, device=dev)
    m = iu.shape[1]
    order = torch.argsort(D[iu[0], iu[1]], stable=True)
    ev = torch.cat((torch.zeros((1, 2), dtype=torch.long, device=dev), iu[:, order].T))   # vertices by rank, ranks from 1
    R = torch.zeros((n, n), dtype=torch.long, device=dev)
    R[iu[0, order], iu[1, order]] = torch.arange(1, m + 1, device=dev)
    R = R + R.T                                                    # rank of every edge, 0 on the diagonal

    # (min, max) product: X[u, w, v] = max(R[u, w], R[w, v]), its minimum over w and the minimiser
    X = torch.maximum(R[:, :, None], R[None, :, :])
    best, w0 = X.min(dim=1)
    lune = X < R[:, None, :]                                       # lune[u, w, v]
    rng = best == R                                                # empty lune (includes the diagonal)
    # the tree is taken from the ranks, so that equal distances are ordered in it as in R
    mst = mst_edges(R.to(D.dtype))
    is_mst = torch.zeros((n, n), dtype=torch.bool, device=dev)
    is_mst[mst[:, 0], mst[:, 1]] = True
    is_mst = is_mst | is_mst.T
    crit = torch.triu(rng & ~is_mst, diagonal=1)
    crit_rank = torch.sort(R[crit]).values
    K = crit_rank.shape[0]
    empty = torch.zeros((0, 2), dtype=torch.long, device=dev)
    if K == 0:
        return (empty, empty, dict(n=n, K=0)) if return_stats else (empty, empty)

    # 1. retraction labels rho as an (n, n, K) bit tensor, fixed-point iteration
    P = torch.zeros((n, n, K), dtype=torch.bool, device=dev)
    cu, cv = ev[crit_rank, 0], ev[crit_rank, 1]
    k = torch.arange(K, device=dev)
    P[cu, cv, k] = True
    P[cv, cu, k] = True
    outside = ~rng
    depth = 0
    while True:
        new = torch.where(outside[:, :, None], P[ar[:, None], w0] ^ P[w0, ar[None, :]], P)
        if torch.equal(new, P):
            break
        P = new
        depth += 1

    # 2. generators: classes of the triangles, rho(uv) + rho(uw) + rho(wv) for w in the lune of uv.
    # A witness w that is connected to the reference witness w0 inside the lune by edges shorter
    # than uv gives a class that is already killed by earlier triangles (uww' and vww' have a
    # smaller diameter), so only witnesses outside the component of w0 are needed.
    Ruv = R[:, None, :]                                            # [u, 1, v]
    reached = R[w0].permute(0, 2, 1) < Ruv                         # [u, w, v]: w adjacent to w0(u, v), includes w0
    for _ in range(hops - 1):
        nxt = torch.empty_like(reached)
        for u in range(n):
            adj = (R[None, :, :] < R[u][:, None, None]).to(D.dtype)        # [v, w, w']
            hit = torch.einsum("vwx,xv->wv", adj, (reached[u] & lune[u]).to(D.dtype)) > 0
            nxt[u] = reached[u] | hit
        reached = nxt
    cand = lune & ~reached & (ar[None, None, :] > ar[:, None, None])
    idx = torch.nonzero(cand)                                      # (G, 3): u, w, v
    u_, w_, v_ = idx[:, 0], idx[:, 1], idx[:, 2]
    vecs = P[u_, w_] ^ P[w_, v_] ^ P[u_, v_]
    times = R[u_, v_]
    raw = vecs.shape[0]
    nz = vecs.any(dim=1)
    vecs, times = vecs[nz], times[nz]
    o = torch.argsort(times, stable=True)
    vecs, times = vecs[o], times[o]
    # identical classes: only the earliest occurrence can matter
    _, inv = torch.unique(vecs, dim=0, return_inverse=True)
    pos = torch.arange(vecs.shape[0], device=dev)
    first = torch.full((int(inv.max()) + 1,), vecs.shape[0], dtype=torch.long, device=dev)
    first.scatter_reduce_(0, inv, pos, reduce="amin")
    keep = torch.sort(first).values
    vecs, times = vecs[keep], times[keep]
    G = vecs.shape[0]

    # 3. pairing: left-to-right reduction of K-bit vectors, pivot = latest critical coordinate
    def lows(v):
        last = K - 1 - torch.argmax(torch.flip(v, [1]).to(torch.uint8), dim=1)
        return torch.where(v.any(dim=1), last, torch.full_like(last, -1))

    low = lows(vecs)
    cols = torch.arange(G, device=dev)
    rounds = 0
    while rounds < max_rounds:
        has = low >= 0
        owner = torch.full((K,), G, dtype=torch.long, device=dev)
        owner.scatter_reduce_(0, low[has], cols[has], reduce="amin")
        src = owner[low.clamp(min=0)]
        idx = torch.nonzero(has & (src != cols))[:, 0]
        if idx.numel() == 0:
            break
        vecs[idx] ^= vecs[src[idx]]
        low[idx] = lows(vecs[idx])
        rounds += 1

    has = low >= 0
    birth = ev[crit_rank[low[has]]]
    death = ev[times[has]]
    if return_stats:
        return birth, death, dict(n=n, K=K, paired=int(has.sum()), depth=depth, generators_raw=raw,
                                  generators=G, rounds=rounds)
    return birth, death


def h1_bars(D: torch.Tensor):
    '''Differentiable (K, 2) tensor of [birth, death] values of the H1 bars with positive persistence.'''
    b, d = rips_h1_pairs(D)
    return torch.stack((D[b[:, 0], b[:, 1]], D[d[:, 0], d[:, 1]]), dim=1)
