'''
Kernel: Vietoris-Rips H1 pairs of positive persistence for a batch of point clouds of equal
size, through a retraction onto the relative neighbourhood graph (RNG). Tensor operations
only, PyTorch.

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

The recursion in 1 is evaluated as a fixed-point iteration with the witness
w = argmin max(d(u, w), d(w, v)). Its depth is studied in `notes/depth.pdf`.

Layout. The algorithm uses an edge uv only through its rank r in the order of lengths, so edges
are addressed by rank. A tensor over triples (u, w, v) becomes a tensor over (r, w) with
r = 1..m, m = n (n - 1) / 2, which is half the size because v > u is built in. The labels rho
become a table with one row per rank and a zero row for r = 0 (the diagonal). Candidate
generators listed in this layout are already sorted by death time.

Bits. A label is a vector of F2^K, stored as packed bits or, when the births are many or packed bits
would not fit (`_f2.packed_fits`), as a row of its set coordinates modulo the classes that have died
(`_f2.Alive`): labels and generators have few set coordinates.
'''
import torch

from . import _compiled, _npu, _tuning
from ._f2 import Alive, Packed, packed_fits
from .mst import mst_edges



def rips_h1_pairs(D: torch.Tensor, components: bool = True, threshold: float | None = None):
    '''
    Args:
    D: (B, n, n) batch of symmetric distance matrices with distinct off-diagonal entries
    components: whether candidate generators in one component of a lune graph are dropped
    before the reduction (see step 2 in the code). The pairs are the same either way
    threshold: edges longer than this, and edges of infinite length, are absent. A class that
    does not die has its birth edge, a zero death and mask False

    Returns:
    birth: (B, Kmax, 2) long tensor, vertices of the birth edges, Kmax is the largest number of
    pairs in a cloud. Row k of a cloud is its k-th birth edge in the order of lengths
    death: (B, Kmax, 2) long tensor, vertices of the edge at whose length the class dies
    (the bar is [D[birth], D[death]])
    mask: (B, Kmax) bool tensor, False on the padding (birth and death are zero there)
    '''
    D = D.detach()
    B, n = D.shape[0], D.shape[-1]
    dev = D.device

    def padded(K):
        return (torch.zeros((B, K, 2), dtype=torch.long, device=dev), torch.zeros((B, K, 2), dtype=torch.long, device=dev),
                torch.zeros((B, K), dtype=torch.bool, device=dev))

    if n < 3:
        return padded(0)
    iu = torch.triu_indices(n, n, offset=1, device=dev)
    m = iu.shape[1]
    bar = torch.arange(B, device=dev)[:, None]
    order = torch.argsort(D[:, iu[0], iu[1]], dim=1, stable=True)
    eu, ev = iu[0][order], iu[1][order]                            # (B, m) ends of the edge of rank r, r = column + 1
    R = torch.zeros((B, n, n), dtype=torch.int32, device=dev)
    R[bar, eu, ev] = torch.arange(1, m + 1, dtype=torch.int32, device=dev)
    R = R + R.transpose(1, 2)                                      # rank of every edge, 0 on the diagonal
    # The present edges of a cloud are those of the ranks 1..count, and everything below needs
    # only shorter edges
    length = D[:, iu[0], iu[1]]
    count = ((length <= (float("inf") if threshold is None else threshold)) & (length < float("inf"))).sum(dim=1)
    # From the enclosing radius min_v max_w d(v, w) on, the complex is a cone with apex v: no
    # class of positive length is born or dies there (as in Ripser), so longer edges are left out
    count = torch.minimum(count, (length <= D.amax(dim=2).amin(dim=1)[:, None]).sum(dim=1))

    # 0. Births: the edges of the relative neighbourhood graph (empty lune) outside the spanning
    # tree. They are found without the tables over (edge, vertex): an edge is not in the graph
    # when one of the 16 nearest vertices of one of its ends is in its lune, and the edges that
    # pass this are tested on all vertices.
    # The tree is taken from the ranks, so that equal distances are ordered in it as in R
    mst = mst_edges(R if dev.type == "npu" else R.double())                                    # float32 is exact only up to 2^24 ranks
    tree = torch.zeros((B, m + 1), dtype=torch.bool, device=dev)
    tree[bar, R[bar, mst[..., 0], mst[..., 1]]] = True
    near = (R + torch.eye(n, dtype=R.dtype, device=dev) * (n * n)).topk(min(_tuning.NEAREST, n - 1), largest=False)
    left = torch.ones((B, n, n), dtype=torch.bool, device=dev).triu(1)
    for j in range(near.indices.shape[2]):
        inside = (near.values[:, :, j, None] < R) & (R[bar, near.indices[:, :, j]] < R)
        left &= ~(inside | inside.transpose(1, 2))
        if j % 4 == 3 and int(left.sum()) <= 8 * B * n:           # few edges are left for the test on all vertices
            break
    cb, u, v = torch.nonzero(left, as_tuple=True)
    cr = R[cb, u, v].long()
    step = max(1, _tuning.CHUNK // n)
    empty = torch.cat([~(torch.maximum(R[cb[i:i + step], u[i:i + step]], R[cb[i:i + step], v[i:i + step]]) < cr[i:i + step, None]).any(dim=1)
                       for i in range(0, cb.shape[0], step)]) if cb.shape[0] else torch.zeros(0, dtype=torch.bool, device=dev)
    born = empty.clone()
    born[empty] = ~tree[cb[empty], cr[empty]] & (cr[empty] <= count[cb[empty]])
    by_rank = torch.argsort(cb[born] * (m + 1) + cr[born])
    cb, cr = cb[born][by_rank], cr[born][by_rank] - 1              # critical edges: cloud and rank - 1, sorted
    K = torch.bincount(cb, minlength=B)
    Kmax = int(K.max())
    if Kmax == 0:
        return padded(0)
    birth, death, mask = padded(Kmax)
    ck = torch.arange(cb.shape[0], device=dev) - (torch.cumsum(K, 0) - K)[cb]     # position within the cloud
    birth[cb, ck] = torch.stack((eu[cb, cr], ev[cb, cr]), dim=1)

    # X[b, r, w] = max(R[u, w], R[w, v]) for the edge uv of rank r, its minimum over w and the minimiser.
    # The table has n^3 / 2 entries per cloud, so it is formed in blocks of ranks and only its
    # minimum, the minimiser w0 and the list of candidates are kept
    def lune_ranks(b, e):
        return torch.maximum(R[b, eu[b, e]], R[b, ev[b, e]])

    # Ascend MinDim accepts float32 and int64 but not int32.
    rank_dtype = torch.float32 if m <= 2**24 else torch.int64
    npu_lunes = 3 <= n <= 1024 and _npu.available(dev)
    if components and not npu_lunes:
        # First test of the rule of step 2, on the 16 nearest vertices x < w of every vertex w
        # instead of all x: it drops about 99% of the candidates before they are stored
        near = R.masked_fill(torch.ones((n, n), dtype=torch.bool, device=dev).triu(), n * n).topk(min(_tuning.NEAREST, n), largest=False)

    def dropped(b, e, w):
        out = torch.empty_like(b, dtype=torch.bool)
        for i in range(0, b.shape[0], _tuning.SMALL_CHUNK):
            c, k, x = b[i:i + (_tuning.SMALL_CHUNK)], e[i:i + (_tuning.SMALL_CHUNK)], w[i:i + (_tuning.SMALL_CHUNK)]
            rank, y = (k + 1)[:, None], near.indices[c, x]
            out[i:i + (_tuning.SMALL_CHUNK)] = ((near.values[c, x] < rank) & (R[c[:, None], eu[c, k][:, None], y] < rank)
                                    & (R[c[:, None], ev[c, k][:, None], y] < rank)).any(dim=1)
        return out

    if not npu_lunes:
        nearest_rank, nearest = torch.sort(R, dim=2)                   # the vertices by distance from every vertex (itself first)
        # place is read by single lookups, so int32 (4 bytes less per entry); nearest is an index of
        # every table block and stays int64 (int32 indices cost a conversion per use: 8192 points 3.0 -> 3.2 s)
        place = torch.empty_like(nearest, dtype=torch.int32).scatter_(2, nearest, torch.arange(n, dtype=torch.int32, device=dev).expand(B, n, n))

    # The deaths usually end long before the last edge. So the steps 1 to 3 advance through the
    # ranks in segments and stop when every birth of every cloud has its death (as proposed by
    # Koyama, Memoli, Robins and Turner). The first segment ends at the last birth; the last
    # death is often close behind it, so the next one adds 1 / 16 of that and each further one
    # twice the one before. A problem whose whole table is one block is done in one segment
    F = Packed(Kmax, dev)
    L = F.zeros(1)                                                 # the zero row
    slot = torch.zeros((B, 1), dtype=torch.long, device=dev)       # rank 0
    w0 = torch.zeros((B, 0), dtype=torch.long, device=dev)
    vecs, gb, gr = L[:0], cb[:0], cb[:0]                           # reduced generators that own a pivot: cloud, rank - 1
    done = K == 0
    m = int(count.max())
    alive = _tuning.H1_ALIVE if _tuning.H1_ALIVE is not None else Kmax > _tuning.H1_ALIVE_MIN_BIRTHS
    lo, hi = 0, m if B * m * n <= _tuning.ONE_SEGMENT else min(m, int(cr.max()) + 1)
    grow = max(1, hi // _tuning.EXTEND)
    while True:
        best, w1, sb, sr, sw = [], [], [], [], []
        compiled = _compiled.available(dev)
        if compiled:
            # the table step as two launches with a warp per edge (`_compiled.lunes`), the same lunes and witnesses, and
            # the component rule of step 1 below on the lune of each candidate's edge only (`_compiled.lune_keep`)
            small, w, pieces = _compiled.lunes(R, nearest, nearest_rank, place, eu, ev, lo, hi, count, done)
            best, w1 = [small], [w]
            for b, k, x in pieces:
                if components:
                    keep = _compiled.lune_keep(R, nearest, nearest_rank, place, eu, ev, b, k, x, w[b, k - lo])
                    b, k, x = b[keep], k[keep], x[keep]
                sb.append(b), sr.append(k), sw.append(x)
        elif npu_lunes:
            small, w, (b, k, x) = _npu.lunes(R, eu, ev, lo, hi, count, done)
            best, w1, sb, sr, sw = [small], [w], [b], [k], [x]
        else:
            # ranks per block of the table: larger blocks are fewer operations, which is the cost
            # on CUDA (8192 points: 12 -> 7 s), and are slower on the CPU
            step = max(1, _tuning.on(dev, _tuning.H1_TABLE_BLOCK) // (B * n))
            # the width of every block of the segment, read with one host synchronisation
            span = torch.arange(lo, hi, device=dev)
            near_end = torch.minimum(place[bar, eu[:, span], ev[:, span]], place[bar, ev[:, span], eu[:, span]])
            widths = (torch.nn.functional.pad(near_end.amax(dim=0), (0, (-span.shape[0]) % step)).view(-1, step).amax(dim=1) + 1).tolist()
            for i in range(lo, hi, step):
                e = torch.arange(i, min(i + step, hi), device=dev)
                rank = (e + 1)[:, None]
                # The lune of uv lies among the vertices nearer to u than v, and among those nearer
                # to v than u. So the table has columns for the nearest vertices of one end only,
                # the end a with fewer of them, as many as the largest lune of the block needs.
                # If that is more than half of the vertices, the table has a column for every vertex
                u, v = eu[:, e], ev[:, e]
                first = place[bar, u, v] <= place[bar, v, u]
                a, o = torch.where(first, u, v), torch.where(first, v, u)
                width = widths[(i - lo) // step]
                live = (e + 1 <= count[:, None]) & ~done[:, None]
                if 2 * width > n:
                    X = lune_ranks(bar, e)
                    small, w = (X.to(rank_dtype) if dev.type == "npu" else X).min(dim=2)
                    # witnesses that give a generator: w in the lune of uv, not joined to w0 by an edge shorter than uv
                    b, k, x = torch.nonzero((X < rank) & (R[bar, w] >= rank) & live[:, :, None], as_tuple=True)
                else:
                    W = nearest[:, :, :width][bar, a]                  # (B, block, width) vertices
                    X = torch.maximum(nearest_rank[:, :, :width][bar, a], R[bar[:, :, None], o[:, :, None], W])
                    small, w = (X.to(rank_dtype) if dev.type == "npu" else X).min(dim=2)
                    w = W.gather(2, w[:, :, None])[:, :, 0]
                    b, k, x = torch.nonzero((X < rank) & (R[bar[:, :, None], w[:, :, None], W] >= rank) & live[:, :, None], as_tuple=True)
                    x = W[b, k, x]
                if components:
                    keep = torch.nonzero(~dropped(b, k + i, x))[:, 0]
                    b, k, x = b[keep], k[keep], x[keep]
                best.append(small), w1.append(w), sb.append(b), sr.append(k + i), sw.append(x)
            del X
        rng = torch.cat(best, dim=1) == torch.arange(lo + 1, hi + 1, device=dev)             # empty lune
        w0 = torch.cat([w0] + w1, dim=1)

        # 1. candidates (uv, w): the order of the list is the order of the reduction. Identical
        # generators are kept: the reduction turns every repetition into zero, and finding the
        # repetitions first (torch.unique over rows) costs more than it saves.
        # Within a cloud they are listed by rank; the clouds are separate in the reduction.
        sb, sr, sw = torch.cat(sb), torch.cat(sr), torch.cat(sw)
        if components and not compiled:
            # One generator per connected component of the lune graph suffices (two witnesses joined
            # by an edge shorter than uv differ by classes of earlier triangles), and the component
            # of w0 gives none. So w is dropped when a vertex x of the lune is joined to it by a
            # shorter edge and x is adjacent to w0 or x < w: the smallest vertex of every other
            # component stays. This leaves about 3 K of the candidates and costs n comparisons for
            # each of those that passed the first test above.
            keep = torch.empty_like(sb, dtype=torch.bool)
            ar = torch.arange(n, device=dev)
            step = max(1, _tuning.CHUNK // n)
            for i in range(0, sb.shape[0], step):
                b, e, w = sb[i:i + step], sr[i:i + step], sw[i:i + step]
                rank = (e + 1)[:, None]
                joined = (lune_ranks(b, e) < rank) & (R[b, w] < rank) & (ar != w[:, None])       # x in the lune, adjacent to w
                keep[i:i + step] = ~(joined & ((R[b, w0[b, e]] < rank) | (ar < w[:, None]))).any(dim=1)
            sb, sr, sw = sb[keep], sr[keep], sw[keep]

        if not alive:
            # 2. retraction labels rho as packed bits, the fixed point of rho(uv) = rho(u w0) + rho(w0 v)
            # on the edges outside RNG, a unit vector on a critical edge and zero on the other edges
            # of RNG. A generator is rho(uv) + rho(uw) + rho(wv). The generators reach 10 to 25% of
            # the edges through these formulas (under 3% after the first segment), so the table L
            # has rows for those only: slot[b, r] is the row of the edge of rank r, 0 the zero row,
            # -1 an edge outside RNG that was not reached yet.
            slot = torch.cat((slot, rng.long() - 1), dim=1)
            new = (cr >= lo) & (cr < hi)
            units = int(new.sum())
            slot[cb[new], cr[new] + 1] = L.shape[0] + torch.arange(units, device=dev)
            ends = R[sb, eu[sb, sr], sw].long(), R[sb, ev[sb, sr], sw].long(), sr + 1
            want = torch.zeros(slot.shape, dtype=torch.bool, device=dev)
            for r in ends:
                want[sb, r] = True
            want &= slot < 0
            if slot.numel() * L.shape[1] <= _tuning.H1_SEARCH_MIN:      # a small table: all rows, the search costs more
                want = slot < 0
            b, e = torch.nonzero(want & (slot.numel() * L.shape[1] > _tuning.H1_SEARCH_MIN), as_tuple=True)
            while b.shape[0]:                                          # the rows that the new rows need
                more = torch.zeros_like(want)
                more[b, R[b, eu[b, e - 1], w0[b, e - 1]]] = True
                more[b, R[b, ev[b, e - 1], w0[b, e - 1]]] = True
                more &= (slot < 0) & ~want
                want |= more
                b, e = torch.nonzero(more, as_tuple=True)
            e, b = torch.nonzero(want.T, as_tuple=True)                # sorted by rank
            if lo == 0 and not packed_fits(Kmax, 1 + units + b.shape[0] + sb.shape[0], dev):
                # the packed vectors would not fit (most rows and candidates are in the first segment): rows modulo
                # the dead classes from here on, with the births and this segment's lunes and candidates as they are
                del slot, want, ends
                alive = True

        if alive:
            if lo == 0:
                # labels and pairing by `_f2.Alive`: rows cloud * stride + rank, coordinates the births by rank
                stride = m + 1
                by = torch.argsort(cr, stable=True)
                kb, kk = cb[by], ck[by]
                state = Alive(B * stride, kb * stride + cr[by] + 1)
                paired = torch.zeros(B, dtype=torch.long, device=dev)
            # 2. and 3. with every vector modulo the classes that have died (`_f2.Alive`): the labels
            # rho(uv) = rho(u w0) + rho(w0 v) of the segment's edges outside RNG are declared, formed
            # only where a generator rho(uv) + rho(uw) + rho(wv) reaches them, and the generators of
            # the segment are reduced in the order of their ranks
            row = bar * stride + torch.arange(lo + 1, hi + 1, device=dev)
            state.lune[row] = ~rng
            state.sa[row] = bar * stride + R[bar, eu[:, lo:hi], w0[:, lo:hi]].long()
            state.sc[row] = bar * stride + R[bar, ev[:, lo:hi], w0[:, lo:hi]].long()
            by = torch.argsort(sr, stable=True)
            gs, ge, gw = sb[by], sr[by], sw[by]
            coord, at = state.advance(gs * stride + ge + 1, gs * stride + R[gs, eu[gs, ge], gw].long(), gs * stride + R[gs, ev[gs, ge], gw].long(),
                                      _tuning.CLIQUE_SEGMENT)
            pb, pk, pe = kb[coord], kk[coord], ge[at]
            death[pb, pk] = torch.stack((eu[pb, pe], ev[pb, pe]), dim=1)
            mask[pb, pk] = True
            paired += torch.bincount(pb, minlength=B)
            done = paired == K
            if hi == m or bool(done.all()):
                break
            lo, hi, grow = hi, min(m, hi + grow), 2 * grow
            continue

        slot[b, e] = L.shape[0] + units + torch.arange(b.shape[0], device=dev)
        rows = L.shape[0] + units
        L = torch.cat((L, F.units(ck[new]), F.zeros(b.shape[0])))
        a, c = slot[b, R[b, eu[b, e - 1], w0[b, e - 1]]], slot[b, R[b, ev[b, e - 1], w0[b, e - 1]]]
        # The rows are updated in place in blocks of increasing rank. A row needs rows of smaller
        # rank only, so the blocks before the current one are final and one pass suffices
        step = max(1, _tuning.LABEL_BLOCK // L.shape[1])
        for i in range(0, b.shape[0], step):
            while True:
                new = F.add(L[a[i:i + step]], L[c[i:i + step]])
                current = L[rows + i:rows + i + step]
                # The Ascend Equal operator can report premature convergence on packed labels.
                converged = bool((new == current).all()) if dev.type == "npu" else torch.equal(new, current)
                if converged:
                    break
                L[rows + i:rows + i + step] = new

        # 3. pairing: the column with pivot k of a cloud is the death of its k-th critical edge.
        # The reduced columns of the segments before come first and keep their pivots. The
        # candidates enter in pieces of at most H1_GENERATOR_WORDS words, in rank order within
        # every cloud like the segments, so that long tied maps with millions of candidates fit
        piece = max(1, _tuning.H1_GENERATOR_WORDS // L.shape[1])
        for i in range(0, max(1, sb.shape[0]), piece):
            p = slice(i, i + piece)
            new = F.add(F.add(L[slot[sb[p], ends[0][p]]], L[slot[sb[p], ends[1][p]]]), L[slot[sb[p], ends[2][p]]])
            vecs, gb, gr = torch.cat((vecs, new)), torch.cat((gb, sb[p])), torch.cat((gr, sr[p]))
            owner = F.reduce(vecs, gb, B, Kmax)
            k = torch.nonzero(owner < vecs.shape[0])[:, 0]         # paired critical edges as cloud * Kmax + k
            vecs, gb, gr = vecs[owner[k]], gb[owner[k]], gr[owner[k]]
        done = torch.bincount(gb, minlength=B) == K
        if hi == m or bool(done.all()):
            break
        lo, hi, grow = hi, min(m, hi + grow), 2 * grow
    if alive:
        return birth, death, mask
    death[gb, k % Kmax] = torch.stack((eu[gb, gr], ev[gb, gr]), dim=1)
    mask[gb, k % Kmax] = True
    return birth, death, mask
