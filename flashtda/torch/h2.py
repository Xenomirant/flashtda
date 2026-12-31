'''
Kernel: Vietoris-Rips H2 pairs of positive persistence for a batch of point clouds of equal
size. Tensor operations only, PyTorch. Distinct distances, coefficients in F2. The construction
of `flashtda.torch.h1` one dimension up.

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
   triangles are uvw for the roots w of the other components.
2. Labels. rho(t) in F2^K is the image of the triangle t in the Morse complex, K being the
   number of critical triangles: the unit vector of a critical triangle, 0 for a triangle
   matched with its longest edge, and rho(uvw) = rho(uv p) + rho(uwp) + rho(vwp), p = p(w),
   for a triangle matched with a tetrahedron (the other three faces of that tetrahedron).
3. Pairing. A tetrahedron uvwx gives the relation rho(uvw) + rho(uvx) + rho(uwx) + rho(vwx) at
   the scale of uv (zero for the edges wx of the forest). Reducing these K-bit vectors in the
   order of the scale, with the latest critical triangle as the pivot, pairs a critical
   triangle (birth) with a tetrahedron (death). Critical triangles that stay unpaired are the
   deaths of H1. Pairs with the same longest edge have zero persistence and are dropped.

Layout. A triangle is addressed by the rank r of its longest edge and its third vertex w, so
the labels are a table over (r, w) of packed bits with a zero row for r = 0. The lune graphs
are a table over (r, w, x), which is n^4 / 2 entries per cloud and is formed in blocks of ranks.
'''
import torch

from . import _tuning
from ._f2 import reduce, unit, word_bits
from .mst import mst_edges


def _forests(G: torch.Tensor, lune: torch.Tensor):
    '''
    Spanning forests of the graphs G (..., n, n) on the vertex sets lune (..., n) by propagation
    of the smallest vertex of a component: label[w] is that vertex (n outside the vertex set),
    and parent[w] is the neighbour from which w received its final label. That neighbour had
    the label one step earlier, so the parents form a forest rooted at the smallest vertices.
    '''
    n = lune.shape[-1]
    dtype = torch.uint8 if n < 255 else torch.int16
    if G.device.type == "npu":                                      # MinDim does not accept the narrow integer dtypes
        dtype = torch.int64
    label = torch.where(lune, torch.arange(n, device=G.device), n).to(dtype)
    parent = torch.zeros_like(label)
    while True:
        for _ in range(_tuning.FOREST_CHECK):                      # a host check every few passes; passes after the last change change nothing
            best, arg = torch.where(G, label[..., None, :], n).min(dim=-1)
            better = best < label
            label, parent = torch.where(better, best, label), torch.where(better, arg.to(dtype), parent)
        if not bool(better.any()):
            return label.long(), parent.long()


def _ranked(D: torch.Tensor, threshold: float | None):
    '''The edges of the clouds D (B, n, n) by rank: R (B, n, n) int32 the rank of every edge (from 1), eu, ev
    (B, m) the ends of the edge of every rank, count (B,) the ranks the tables need (the present edges up
    to the enclosing radius), and whether some edge is absent.'''
    B, n = D.shape[0], D.shape[-1]
    dev = D.device
    iu = torch.triu_indices(n, n, offset=1, device=dev)
    m = iu.shape[1]
    bar = torch.arange(B, device=dev)[:, None]
    order = torch.argsort(D[:, iu[0], iu[1]], dim=1, stable=True)
    eu, ev = iu[0][order], iu[1][order]                            # (B, m) ends of the edge of rank r, r = column + 1
    R = torch.zeros((B, n, n), dtype=torch.int32, device=dev)
    R[bar, eu, ev] = torch.arange(1, m + 1, dtype=torch.int32, device=dev)
    R = R + R.transpose(1, 2)
    # The present edges of a cloud are those of the ranks 1..count, and everything below needs
    # only shorter edges. So the tables over ranks stop at the largest count, m from here on
    length = D[:, iu[0], iu[1]]
    count = ((length <= (float("inf") if threshold is None else threshold)) & (length < float("inf"))).sum(dim=1)
    cut = bool((count < m).any())                                  # some edge is absent
    # From the enclosing radius min_v max_w d(v, w) on, the complex is a cone with apex v: no
    # class of positive length is born or dies there (as in Ripser), so longer edges are left out
    count = torch.minimum(count, (length <= D.amax(dim=2).amin(dim=1)[:, None]).sum(dim=1))
    return R, eu, ev, count, cut


def _last_critical(R: torch.Tensor, eu: torch.Tensor, ev: torch.Tensor, count: torch.Tensor):
    '''
    For every cloud the largest rank of an edge with a critical triangle, that is, whose lune graph
    is not connected (0: none), without tables over all ranks: the ranks are taken in blocks from
    the last one down, until every cloud has such an edge; the apex is tried on the deepest
    vertices of the lune as in the kernel, and the graphs are formed for the edges that are left.
    Every class of degree 2 is born at such an edge.
    '''
    B, n = R.shape[0], R.shape[-1]
    dev = R.device
    m = int(count.max())
    eu, ev = eu[:, :m], ev[:, :m]
    bar = torch.arange(B, device=dev)[:, None]
    eye = torch.eye(n, dtype=torch.bool, device=dev)
    last = torch.zeros(B, dtype=torch.long, device=dev)
    piece = _tuning.on(dev, _tuning.H2_PIECE)
    step = max(1, _tuning.CHUNK // (B * n * min(_tuning.APEX, n)))
    for i in reversed(range(0, m, step)):                          # from the last ranks down: the blocks below the first hit are not needed
        if bool((last > 0).all()):
            break
        rank = torch.arange(i + 1, min(i + step, m) + 1, dtype=torch.int32, device=dev)
        X = torch.maximum(R[bar, eu[:, i:i + step]], R[bar, ev[:, i:i + step]])
        l = (X < rank[:, None]) & (rank <= count[:, None])[:, :, None]
        deep = X.topk(min(_tuning.APEX, n), largest=False).indices
        cone = l.gather(2, deep) & ((R[bar[:, :, None], deep] < rank[:, None, None]) | ~l[:, :, None, :]).all(dim=3)
        b, e = torch.nonzero(~cone.any(dim=2) & l.any(dim=2), as_tuple=True)
        size, order = torch.sort(l[b, e].sum(dim=1))               # pieces of graphs of at most `piece` entries, by the size of the lune
        j = 0
        while j < order.shape[0]:
            c = max(1, piece // max(1, int(size[j])) ** 2)
            c = max(1, piece // max(1, int(size[min(j + c, order.shape[0]) - 1])) ** 2)
            pb, pe = b[order[j:j + c]], e[order[j:j + c]]
            j += c
            used, verts = torch.sort(l[pb, pe].to(torch.uint8), dim=1, descending=True, stable=True)
            S = int(used.sum(dim=1).max())
            used, verts = used[:, :S].bool(), verts[:, :S]
            G = (R[pb[:, None, None], verts[:, :, None], verts[:, None, :]] <= (i + pe)[:, None, None]) & used[:, :, None] & used[:, None, :] & ~eye[:S, :S]
            none = ~(used & (G | ~used[:, None, :] | eye[:S, :S]).all(dim=2)).any(dim=1)
            label, _ = _forests(G[none], used[none])
            first = torch.where(used[none], label, S).amin(dim=1, keepdim=True)
            several = (used[none] & (label != first)).any(dim=1)   # a vertex outside the first component
            last.scatter_reduce_(0, pb[none][several], i + pe[none][several] + 1, "amax")
    return last


def rips_h2_pairs(D: torch.Tensor, threshold: float | None = None):
    '''
    Args:
    D: (B, n, n) batch of symmetric distance matrices with distinct off-diagonal entries
    threshold: edges longer than this, and edges of infinite length, are absent. The tables
    then have one row per present edge, and a class that does not die has its birth edge, a
    zero death and mask False

    Returns:
    birth: (B, P, 2) long tensor, the longest edge of the birth triangle. P is the largest
    number of pairs in a cloud, the pairs of a cloud are ordered by birth
    death: (B, P, 2) long tensor, the longest edge of the death tetrahedron
    (the bar is [D[birth], D[death]])
    mask: (B, P) bool tensor, False on the padding (birth and death are zero there)
    '''
    D = D.detach()
    B, n = D.shape[0], D.shape[-1]
    if n < 4 or B * (n * (n - 1) // 2) * n < _tuning.H2_STOP_MIN:
        return _h2_pairs(D, threshold)
    # Stopping early (large problems): every class is born at an edge whose lune graph is not
    # connected, and those edges are found first without the tables (`_last_critical`). The
    # kernel then runs on the ranks up to a limit behind the last of them; the pairs it finds
    # are those of the whole filtration (prefix property), and when every class it found has died
    # there is nothing left: no later birth. Otherwise the limit doubles. On Gaussian clouds the
    # last death is at 18 to 33% of the edges within the enclosing radius, and the tables,
    # tetrahedra and labels of the rest were most of the time and the memory
    R, eu, ev, count, _ = _ranked(D, threshold)
    last = _last_critical(R, eu, ev, count)
    del R, eu, ev
    limit = torch.maximum(last + last // _tuning.H2_STOP_AHEAD, torch.full_like(last, n))
    while True:
        birth, death, mask = _h2_pairs(D, threshold, limit)
        open_ = (~mask & birth.any(dim=2)).any(dim=1) & (limit < count)    # a class that has not died, and ranks left
        if not bool(open_.any()):
            return birth, death, mask
        limit = torch.where(open_, 2 * limit, limit)


def _h2_pairs(D: torch.Tensor, threshold: float | None = None, limit: torch.Tensor | None = None):
    '''`rips_h2_pairs` on the ranks up to `limit` (B,) of every cloud (None: all): classes that have not
    died by then are reported as with a threshold.'''
    D = D.detach()
    B, n = D.shape[0], D.shape[-1]
    dev = D.device

    def padded(P):
        return (torch.zeros((B, P, 2), dtype=torch.long, device=dev), torch.zeros((B, P, 2), dtype=torch.long, device=dev),
                torch.zeros((B, P), dtype=torch.bool, device=dev))

    if n < 4:
        return padded(0)
    bar = torch.arange(B, device=dev)[:, None]
    R, eu, ev, count, cut = _ranked(D, threshold)
    if limit is not None:
        cut = cut or bool((limit < count).any())
        count = torch.minimum(count, limit)
    m = int(count.max())
    if m == 0:
        return padded(0)
    eu, ev = eu[:, :m], ev[:, :m]
    r = torch.arange(1, m + 1, dtype=torch.int32, device=dev)

    # Lune graphs: for the edge of rank r, the vertices of its lune, joined when the edge between
    # them is shorter. A graph is n^2 entries, so the graphs are formed for lists of edges, once
    # for the forests and once for the tetrahedra, and only tables over (rank, vertex) are kept.
    #
    # Most lune graphs have an apex, a vertex joined to all others. Then the star at the apex is
    # a spanning tree, no propagation is needed, and no tetrahedron of this edge gives a
    # relation: for w, x other than the apex a, the boundary of uvwxa writes the relation of
    # uvwx as the sum of those of uvwa and uvxa, which are zero (tetrahedra of the forest), and
    # of two tetrahedra with a shorter longest edge. So the graphs are formed only for the
    # edges without an apex. The `_tuning.APEX` deepest vertices of the lune are tried first, in tables
    # over (rank, vertex); the other vertices are tried on the graph itself.
    # A lune has few vertices, so its graph is formed on these vertices only
    eye = torch.eye(n, dtype=torch.bool, device=dev)
    ar = torch.arange(n, device=dev)

    def graphs(b, e):
        '''
        Lune graphs of the edges of ranks e + 1 of the clouds b on their own vertices: the
        vertices (c, S) of every lune in increasing order, S the size of the largest of these
        lunes, which of the S places are used (c, S), and the graphs (c, S, S).
        '''
        used, verts = torch.sort(lune[b, e].to(torch.uint8), dim=1, descending=True, stable=True)
        S = int(used.sum(dim=1).max())
        used, verts = used[:, :S].bool(), verts[:, :S]
        G = (R[b[:, None, None], verts[:, :, None], verts[:, None, :]] <= e[:, None, None]) & used[:, :, None] & used[:, None, :] & ~eye[:S, :S]
        return verts, used, G

    def chunks(b, e, entries):
        '''The edges in the order of the sizes of their lunes, in pieces whose graphs have at most `entries` entries.'''
        size, order = torch.sort(lune[b, e].sum(dim=1))
        i = 0
        while i < order.shape[0]:
            c = max(1, entries // max(1, int(size[i])) ** 2)
            c = max(1, entries // max(1, int(size[min(i + c, order.shape[0]) - 1])) ** 2)
            yield b[order[i:i + c]], e[order[i:i + c]]
            i += c

    lune = torch.empty((B, m, n), dtype=torch.bool, device=dev)
    apex = torch.full((B, m), n, device=dev)                       # n: no apex
    step = max(1, _tuning.CHUNK // (B * n * min(_tuning.APEX, n)))
    for i in range(0, m, step):
        rank = r[i:i + step]
        X = torch.maximum(R[bar, eu[:, i:i + step]], R[bar, ev[:, i:i + step]])
        l = lune[:, i:i + step] = (X < rank[:, None]) & (rank <= count[:, None])[:, :, None]
        deep = X.topk(min(_tuning.APEX, n), largest=False).indices        # (B, s, APEX)
        cone = l.gather(2, deep) & ((R[bar[:, :, None], deep] < rank[:, None, None]) | ~l[:, :, None, :]).all(dim=3)
        first = cone.int().argmax(dim=2)
        apex[:, i:i + step] = torch.where(cone.any(dim=2), deep.gather(2, first[:, :, None])[:, :, 0], n)
    del X
    piece = _tuning.on(dev, _tuning.H2_PIECE)                     # entries of the graphs of one piece
    forests = []
    for b, e in chunks(*torch.nonzero((apex == n) & lune.any(dim=2), as_tuple=True), piece):
        verts, used, G = graphs(b, e)
        S = verts.shape[1]
        cone = used & (G | ~used[:, None, :] | eye[:S, :S]).all(dim=2)
        none = ~cone.any(dim=1)
        apex[b, e] = torch.where(none, n, verts.gather(1, cone.int().argmax(dim=1, keepdim=True))[:, 0])
        a, p = _forests(G[none], used[none])                       # places in the lune; the parent is meaningful on the tails
        verts, used = verts[none], used[none]
        forests.append((b[none], e[none], verts, torch.where(used, verts.gather(1, a.clamp(max=S - 1)), n), verts.gather(1, p)))
        del G
    star = apex.int()[:, :, None].expand(B, m, n)
    label, parent = torch.where(lune, star, n), star.clone()       # (B, m, n) int32: vertices, n outside the lune
    for b, e, verts, a, p in forests:
        label[b[:, None], e[:, None], verts], parent[b[:, None], e[:, None], verts] = a.int(), p.int()
    fb = torch.cat([f[0] for f in forests]) if forests else apex[:0, 0]       # the edges whose lune graph has no apex
    fe = torch.cat([f[1] for f in forests]) if forests else apex[:0, 0]
    del star, forests
    root = lune & (label == ar)
    crit = root & (ar != label.amin(dim=2, keepdim=True))         # critical triangles: roots outside the first component
    bits = word_bits(dev)
    if cut or int(crit.sum(dim=(1, 2)).max()) > _tuning.COMPRESS:
        # Critical triangles that kill classes of H1 are never pivots: the last triangle of a
        # cycle is not one of them. They get no coordinate (the "compression" of the boundary
        # matrix), which leaves about 40% of the coordinates. They are found by the reduction
        # in degree 1 of the same matching: an edge outside the relative neighbourhood graph is
        # matched with the triangle on the first vertex w1 of its lune, lam(uv) = lam(u w1) +
        # lam(w1 v), the edges of that graph outside the spanning tree are the coordinates, and
        # a critical triangle kills a class when lam of its boundary is not zero after the
        # reduction by the triangles before it
        present = r <= count[:, None]                              # (B, m)
        empty = ~lune.any(dim=2) & present
        mst = mst_edges(R if dev.type == "npu" else R.double())
        tree = torch.zeros((B, n * (n - 1) // 2 + 1), dtype=torch.bool, device=dev)
        tree[bar, R[bar, mst[..., 0], mst[..., 1]].long()] = True
        eb, er = torch.nonzero(empty & ~tree[:, 1:m + 1], as_tuple=True)
        number = torch.bincount(eb, minlength=B)
        if eb.shape[0]:
            lam = torch.zeros((B, m + 1, (int(number.max()) + bits - 1) // bits), dtype=torch.long, device=dev)
            word, value = unit(torch.arange(eb.shape[0], device=dev) - (torch.cumsum(number, 0) - number)[eb], bits)
            lam[eb, er + 1, word] = value
            w1 = label.amin(dim=2)
            er, eb = torch.nonzero((present & ~empty).T, as_tuple=True)    # sorted by rank
            a, c = R[eb, eu[eb, er], w1[eb, er]].long(), R[eb, ev[eb, er], w1[eb, er]].long()
            while True:                                            # a row needs rows of smaller rank
                new = lam[eb, a] ^ lam[eb, c]
                if torch.equal(new, lam[eb, er + 1]):
                    break
                lam[eb, er + 1] = new
            cb, cr, cw = torch.nonzero(crit, as_tuple=True)
            vecs = lam[cb, cr + 1] ^ lam[cb, R[cb, eu[cb, cr], cw].long()] ^ lam[cb, R[cb, ev[cb, cr], cw].long()]
            reduce(vecs, cb, B, int(number.max()), bits)
            kills = vecs.any(dim=1)
            crit[cb[kills], cr[kills], cw[kills]] = False
            del lam, vecs
    K = crit.sum(dim=(1, 2))
    Kmax = int(K.max())
    if Kmax == 0:
        return padded(0)
    tail = lune & ~root

    def triangle(b, a, c, d):
        '''Row of the label table (cloud, rank of the longest edge, third vertex) of the triangles acd of the clouds b.'''
        ac, ad, cd = R[b, a, c], R[b, a, d], R[b, c, d]
        top = torch.maximum(ac, torch.maximum(ad, cd))
        return (b * (m + 1) + top) * n + torch.where(top == ac, d, torch.where(top == ad, c, a))

    # 1. tetrahedra uvwx that give relations: w < x an edge of a lune graph outside its forest.
    # An edge wx whose own lune meets the lune of uv in a vertex y is skipped: the boundary of
    # the 4-simplex uvwxy writes its relation as the sum of those of wy and xy, which are shorter
    # edges of the same graph, and of two tetrahedra with a shorter longest edge. So only the
    # edges of the relative neighbourhood graph of the lune graph give relations.
    # The rule is tested first on the `_tuning.NEAR` vertices y deepest in the lune of wx (smallest
    # max(R[w, y], R[x, y])), which do not depend on uv, and then on all y for the tetrahedra
    # that are left. `deep` is n, a vertex outside every lune, where wx has fewer such y
    deep = torch.empty((B, n, n, min(_tuning.NEAR, n)), dtype=torch.int16, device=dev)
    step = max(1, _tuning.CHUNK // (B * n * n))
    for i in range(0, n, step):
        low = torch.maximum(R[:, i:i + step, None, :], R[:, None]).topk(deep.shape[3], largest=False)
        deep[:, i:i + step] = torch.where(low.values < R[:, i:i + step, :, None], low.indices, n)
    inside = torch.nn.functional.pad(lune, (0, 1))                 # (B, m, n + 1)
    tets = []
    for b, e in chunks(fb, fe, piece):                          # at most piece / 2 tetrahedra at a time
        verts, used, G = graphs(b, e)
        forest = (tail[b[:, None], e[:, None], verts] & used)[:, :, None] & (parent[b[:, None], e[:, None], verts][:, :, None] == verts[:, None, :])
        G &= ~(forest | forest.transpose(1, 2))
        row, gw, gx = torch.nonzero(torch.triu(G, diagonal=1), as_tuple=True)
        gb, gr, gw, gx = b[row], e[row], verts[row, gw], verts[row, gx]
        del G
        keep = torch.empty_like(gb, dtype=torch.bool)
        for c in range(0, gb.shape[0], piece):
            b, e, w, x = (t[c:c + piece] for t in (gb, gr, gw, gx))
            keep[c:c + piece] = ~inside[b[:, None], e[:, None], deep[b, w, x].long()].any(dim=1)
        keep = torch.nonzero(keep)[:, 0]
        gb, gr, gw, gx = gb[keep], gr[keep], gw[keep], gx[keep]
        covered = torch.empty_like(gb, dtype=torch.bool)
        for c in range(0, gb.shape[0], max(1, _tuning.CHUNK // n)):
            b, e, w, x = (t[c:c + max(1, _tuning.CHUNK // n)] for t in (gb, gr, gw, gx))
            top = R[b, w, x][:, None]
            covered[c:c + b.shape[0]] = (lune[b, e] & (R[b, w] < top) & (R[b, x] < top)).any(dim=1)
        tets.append(torch.stack((gb, gr, gw, gx))[:, ~covered])
    del deep, inside
    gb, gr, gw, gx = torch.cat(tets, dim=1) if tets else torch.zeros((4, 0), dtype=torch.long, device=dev)
    by_rank = torch.argsort(gb * (m + 1) + gr, stable=True)        # the pieces were in the order of the lune sizes
    gb, gr, gw, gx = gb[by_rank], gr[by_rank], gw[by_rank], gx[by_rank]

    # 2. labels rho of triangles as packed bits. A triangle is addressed by (cloud, rank of the
    # longest edge, third vertex); rho is a unit vector on a critical triangle, zero on the
    # other roots, and on a tail w with parent p in the forest of the lune of uv it is
    # rho(uvp) + rho(uwp) + rho(vwp). The relation of uvwx is rho of its boundary. The
    # relations reach 15 to 45% of the tails through these formulas, so the table L has rows
    # for those only: slot is the row of a triangle, 0 the zero row, -1 a tail not reached
    cb, cr, cw = torch.nonzero(crit, as_tuple=True)                # sorted by cloud, rank, vertex
    ck = torch.arange(cb.shape[0], device=dev) - (torch.cumsum(K, 0) - K)[cb]     # position within the cloud
    slot = torch.zeros((B, m + 1, n), dtype=torch.int32, device=dev)
    slot[:, 1:][tail] = -1
    slot[cb, cr + 1, cw] = 1 + torch.arange(cb.shape[0], dtype=torch.int32, device=dev)
    slot = slot.view(-1)

    def needs(q):
        '''The three rows that the tails q (rows of the table) are the sum of.'''
        b, e, w = q // ((m + 1) * n), q // n % (m + 1) - 1, q % n
        p = parent[b, e, w]
        return q - w + p, triangle(b, eu[b, e], w, p), triangle(b, ev[b, e], w, p)

    base = (gb * (m + 1) + gr + 1) * n
    ends = base + gw, base + gx, triangle(gb, eu[gb, gr], gw, gx), triangle(gb, ev[gb, gr], gw, gx)
    want = torch.zeros(slot.shape[0], dtype=torch.bool, device=dev)
    for q in ends:
        want[q] = True
    want &= slot < 0
    search = slot.shape[0] * ((Kmax + bits - 1) // bits) > _tuning.H2_SEARCH_MIN    # a small table: all tails
    if not search:
        want = slot < 0
    q = torch.nonzero(want)[:, 0]
    while search and q.shape[0]:                                   # the rows that the new rows need
        more = torch.zeros_like(want)
        for t in needs(q):
            more[t] = True
        more &= (slot < 0) & ~want
        want |= more
        q = torch.nonzero(more)[:, 0]
    q = torch.nonzero(want)[:, 0]
    by_rank = torch.sort(q // n % (m + 1), stable=True)
    q, of = q[by_rank.indices], by_rank.values                     # the rows by rank, and their ranks
    rows = 1 + cb.shape[0]
    slot[q] = rows + torch.arange(q.shape[0], dtype=torch.int32, device=dev)
    L = torch.zeros((rows + q.shape[0], (Kmax + bits - 1) // bits), dtype=torch.long, device=dev)
    word, value = unit(ck, bits)
    L[1 + torch.arange(cb.shape[0], device=dev), word] = value
    s0, s1, s2 = (slot[t].long() for t in needs(q))
    del want, q
    # The rows are updated in place in blocks of whole ranks, in increasing order. A row needs
    # rows of smaller rank, or of its own rank and smaller depth in the forest, so the blocks
    # before the current one are final and one pass over the table suffices. (A block must not
    # end inside a rank: a row could then precede its parent's block and keep a wrong value.)
    # More blocks mean less work and more passes (32 blocks: about 190 passes over 1 / 32 of the
    # rows, 4 blocks: about 50 over 1 / 4). On CUDA the passes are the cost
    blocks, least = _tuning.on(dev, _tuning.H2_LABEL_BLOCKS), _tuning.on(dev, _tuning.H2_LABEL_LEAST)
    step = max(1, min(max(least // L.shape[1], s0.shape[0] // blocks), _tuning.LABEL_BLOCK // L.shape[1]))
    i = 0
    while i < s0.shape[0]:
        j = int(torch.searchsorted(of, of[min(i + step, s0.shape[0]) - 1], right=True))
        while True:
            new = L[s0[i:j]] ^ L[s1[i:j]] ^ L[s2[i:j]]
            if torch.equal(new, L[rows + i:rows + j]):
                break
            L[rows + i:rows + j] = new
        i = j
    vecs = torch.cat([L[slot[ends[0][i:i + step]].long()] ^ L[slot[ends[1][i:i + step]].long()] ^ L[slot[ends[2][i:i + step]].long()] ^ L[slot[ends[3][i:i + step]].long()]
                      for i in range(0, gb.shape[0], step)]) if gb.shape[0] else L[:0]
    keep = torch.nonzero(vecs.any(dim=1))[:, 0]                    # only the nonzero relations are reduced
    vecs, cloud, rank = vecs[keep], gb[keep], gr[keep]
    del L, slot, ends

    # 3. pairing: the column with pivot k of a cloud is the death of its k-th critical triangle
    owner = reduce(vecs, cloud, B, Kmax, bits)
    birth_rank = torch.zeros((B, Kmax), dtype=torch.long, device=dev)
    birth_rank[cb, ck] = cr
    k = torch.nonzero(owner < vecs.shape[0])[:, 0]                 # paired critical triangles as cloud * Kmax + k
    pb, rb, rd = k // Kmax, birth_rank.flatten()[k], rank[owner[k]]
    keep = rb < rd                                                 # positive persistence
    pb, rb, rd = pb[keep], rb[keep], rd[keep]
    paired = torch.ones_like(pb, dtype=torch.bool)
    if cut:
        # A critical triangle without a tetrahedron gives a class of H2 that does not die (those
        # that kill a class of H1 have no coordinate, see above)
        free = torch.zeros((B, Kmax), dtype=torch.bool, device=dev)
        free[cb, ck] = True
        free.view(-1)[k] = False
        fb, fk = torch.nonzero(free, as_tuple=True)
        left = torch.bincount(fb * m + birth_rank[fb, fk], minlength=B * m)
        e = torch.repeat_interleave(torch.arange(B * m, device=dev), left)
        # rows of a cloud: its pairs in the order of the births, then its classes that do not die
        pb, rb, rd = torch.cat((pb, e // m)), torch.cat((rb, e % m)), torch.cat((rd, e % m))
        paired = torch.cat((paired, torch.zeros_like(e, dtype=torch.bool)))
        by_cloud = torch.argsort(pb, stable=True)
        pb, rb, rd, paired = pb[by_cloud], rb[by_cloud], rd[by_cloud], paired[by_cloud]
    number = torch.bincount(pb, minlength=B)
    birth, death, mask = padded(int(number.max()) if number.numel() else 0)
    pos = torch.arange(pb.shape[0], device=dev) - (torch.cumsum(number, 0) - number)[pb]
    birth[pb, pos] = torch.stack((eu[pb, rb], ev[pb, rb]), dim=1)
    death[pb, pos] = torch.stack((eu[pb, rd], ev[pb, rd]), dim=1) * paired[:, None]
    mask[pb, pos] = paired
    return birth, death, mask
