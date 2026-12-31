'''
Prototype: Vietoris-Rips H2 pairs of positive persistence, one dimension above `h1_morse`.
Tensor operations only, PyTorch. Distinct distances, coefficients in F2.

Derivation
----------
Let uv be an edge of rank r, L its lune and G the graph on L with the edges shorter than uv.
The simplices with longest edge uv are uv * s for the cliques s of G: triangles uvw for the
vertices w of G and tetrahedra uvwx for the edges wx of G.

1. Matching. Choose a spanning forest of G with one root per connected component. The edge uv
   (if L is not empty) is matched with the triangle uvw of the root w of the first component,
   and every triangle uvw with w not a root is matched with the tetrahedron uvw p(w), where
   p(w) is the parent of w. Along a gradient path the rank of the longest edge does not
   increase and the depth in the forest decreases, so the matching is acyclic. The critical
   triangles are uvw for the roots w of the other components: one per component, as in the
   reduced Rips complex of Koyama, Memoli, Robins, Turner.
2. Labels. rho(t) in F2^K is the image of the triangle t in the Morse complex, K being the
   number of critical triangles: the unit vector of a critical triangle, 0 for a triangle
   matched with its longest edge, and rho(uvw) = rho(uv p) + rho(uwp) + rho(vwp), p = p(w),
   for a triangle matched with a tetrahedron (the other three faces of that tetrahedron).
3. Pairing. A tetrahedron uvwx gives the relation rho(uvw) + rho(uvx) + rho(uwx) + rho(vwx) at
   the scale of uv (zero for the edges wx of the forest). Reducing these K-bit vectors in the
   order of the scale, with the latest critical triangle as the pivot, pairs a critical
   triangle (birth) with a tetrahedron (death). Critical triangles that stay unpaired are the
   deaths of H1. Pairs with the same longest edge have zero persistence and are dropped.
'''
import torch


def rips_h2_pairs(D: torch.Tensor, return_stats: bool = False):
    '''
    Args:
    D: (n, n) symmetric distance matrix with distinct off-diagonal entries

    Returns:
    birth: (K, 2) long tensor, the longest edge of the birth triangle
    death: (K, 2) long tensor, the longest edge of the death tetrahedron
    (the bar is [D[birth], D[death]]), optionally a dict of statistics
    '''
    D = D.detach()
    n = D.shape[0]
    dev = D.device
    empty = torch.zeros((0, 2), dtype=torch.long, device=dev)
    if n < 4:
        return (empty, empty, dict(n=n, K=0)) if return_stats else (empty, empty)
    iu = torch.triu_indices(n, n, offset=1, device=dev)
    m = iu.shape[1]
    order = torch.argsort(D[iu[0], iu[1]], stable=True)
    eu, ev = iu[0][order], iu[1][order]                            # ends of the edge of rank r, r = index + 1
    r = torch.arange(1, m + 1, device=dev)
    R = torch.zeros((n, n), dtype=torch.long, device=dev)
    R[eu, ev] = r
    R = R + R.T
    ar = torch.arange(n, device=dev)

    # lune graphs: G[r, w, x] for w, x in the lune of the edge of rank r joined by a shorter edge
    lune = torch.maximum(R[eu], R[ev]) < r[:, None]               # (m, n)
    G = lune[:, :, None] & lune[:, None, :] & (R[None] < r[:, None, None]) & ~torch.eye(n, dtype=torch.bool, device=dev)

    # components: the smallest vertex of a component is its root
    label = torch.where(lune, ar[None, :], n)
    while True:
        new = torch.minimum(label, torch.where(G, label[:, None, :], n).amin(dim=2))
        if torch.equal(new, label):
            break
        label = new
    root = lune & (label == ar[None, :])
    first = label.amin(dim=1)                                      # root of the first component, n for an empty lune
    crit = root & (ar[None, :] != first[:, None])                  # critical triangles (r, w)
    # spanning forest: breadth-first levels from the roots, the parent is a neighbour one level up
    level = torch.where(root, 0, n)
    while True:
        new = torch.minimum(level, torch.where(G, level[:, None, :], n).amin(dim=2) + 1)
        if torch.equal(new, level):
            break
        level = new
    parent = torch.where(G, level[:, None, :], n).argmin(dim=2)    # (m, n), meaningful on the tails
    tail = lune & ~root

    ci = torch.nonzero(crit)                                       # sorted by rank, then by vertex
    K = ci.shape[0]
    if K == 0:
        return (empty, empty, dict(n=n, K=0)) if return_stats else (empty, empty)

    def triangle(a, b, c):
        '''Table position (rank of the longest edge, opposite vertex) of the triangles abc.'''
        ab, ac, bc = R[a, b], R[a, c], R[b, c]
        top = torch.maximum(ab, torch.maximum(ac, bc))
        return top, torch.where(top == ab, c, torch.where(top == ac, b, a))

    # 1. labels rho as an (m + 1, n, K) bit table, row 0 is zero. Fixed-point iteration on the tails
    L = torch.zeros((m + 1, n, K), dtype=torch.bool, device=dev)
    L[ci[:, 0] + 1, ci[:, 1], torch.arange(K, device=dev)] = True
    tr, tw = torch.nonzero(tail, as_tuple=True)
    tp = parent[tr, tw]
    s1 = triangle(eu[tr], tw, tp)
    s2 = triangle(ev[tr], tw, tp)
    depth = 0
    while True:
        new = L.clone()
        new[tr + 1, tw] = L[tr + 1, tp] ^ L[s1[0], s1[1]] ^ L[s2[0], s2[1]]
        if torch.equal(new, L):
            break
        L = new
        depth += 1

    # 2. relations of the tetrahedra uvwx, w < x an edge of the lune graph outside the forest
    forest = torch.zeros_like(G)
    forest[tr, tw, tp] = True
    gr, gw, gx = torch.nonzero(torch.triu(G & ~forest & ~forest.transpose(1, 2), diagonal=1), as_tuple=True)
    vecs, times = [], []
    for i in range(0, gr.shape[0], 1 << 16):
        a, w, x = gr[i:i + (1 << 16)], gw[i:i + (1 << 16)], gx[i:i + (1 << 16)]
        t1, t2 = triangle(eu[a], w, x), triangle(ev[a], w, x)
        v = L[a + 1, w] ^ L[a + 1, x] ^ L[t1[0], t1[1]] ^ L[t2[0], t2[1]]
        nz = v.any(dim=1)
        vecs.append(v[nz])
        times.append(a[nz] + 1)
    raw = gr.shape[0]
    if raw == 0:
        return (empty, empty, dict(n=n, K=K, paired=0, positive=0)) if return_stats else (empty, empty)
    vecs, times = torch.cat(vecs), torch.cat(times)               # sorted by the rank of the longest edge
    N = vecs.shape[0]

    # 3. pairing: left-to-right reduction of K-bit vectors, pivot = latest critical triangle
    def lows(v):
        last = K - 1 - torch.argmax(torch.flip(v, [1]).to(torch.uint8), dim=1)
        return torch.where(v.any(dim=1), last, torch.full_like(last, -1))

    low = lows(vecs) if N else torch.zeros(0, dtype=torch.long, device=dev)
    cols = torch.arange(N, device=dev)
    rounds = 0
    while N:
        has = low >= 0
        owner = torch.full((K,), N, dtype=torch.long, device=dev)
        owner.scatter_reduce_(0, low[has], cols[has], reduce="amin")
        src = owner[low.clamp(min=0)]
        idx = torch.nonzero(has & (src != cols))[:, 0]
        if idx.numel() == 0:
            break
        vecs[idx] ^= vecs[src[idx]]
        low[idx] = lows(vecs[idx])
        rounds += 1

    has = low >= 0
    rb, rd = ci[low[has], 0] + 1, times[has]
    keep = rb < rd                                                 # positive persistence
    birth = torch.stack((eu[rb[keep] - 1], ev[rb[keep] - 1]), dim=1)
    death = torch.stack((eu[rd[keep] - 1], ev[rd[keep] - 1]), dim=1)
    if return_stats:
        return birth, death, dict(n=n, K=K, paired=int(has.sum()), positive=int(keep.sum()), depth=depth,
                                  tetrahedra=raw, relations=N, rounds=rounds)
    return birth, death


def h2_bars(D: torch.Tensor):
    '''Differentiable (K, 2) tensor of [birth, death] values of the H2 bars with positive persistence.'''
    b, d = rips_h2_pairs(D)
    return torch.stack((D[b[:, 0], b[:, 1]], D[d[:, 0], d[:, 1]]), dim=1)
