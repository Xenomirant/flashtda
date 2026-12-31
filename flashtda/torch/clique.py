'''
Persistence in degree 1 of the clique (flag) complex of a sparse weighted graph, PyTorch, batched.

The filtration: an edge enters at its value, a simplex with its last edge. Graphs are padded
edge lists as in `sparse`: edges (B, E, 2), values (B, E) with inf for absent edges and padding;
edges are ordered by (value, index). This is the Vietoris-Rips kernel of `h1` with the missing
edges ordered last (a prefix of the complete filtration, Corollary 3 of notes/correctness.pdf),
so the same rules hold: the lune of an edge uv is the set of common neighbours w of u and v whose
edges uw and wv come earlier; births are the edges with an empty lune outside the minimum
spanning forest; a label rho(uv) = rho(u w0) + rho(w0 v) with w0 the first vertex of the lune;
one generator per component of the lune graph other than that of w0. What changes is the layout:
- edges are found by binary search in sorted keys (O(E) memory, no table padded to the largest
  degree, which hub tokens of attention maps make close to n);
- a lune is searched among the neighbours of the end with fewer of them (the order used to list
  triangles), and its graph is formed on its own vertices only;
- labels are formed only for the edges that the generators reach, and only the births among them
  get a coordinate: a birth in no relation is never a pivot and never dies. On top-k graphs of
  attention maps most births are of that kind (8.8% of them are reached at k = 16).
Measured on the CPU (top-k graphs of random attention, k = 32): 4,000 tokens 84 -> 1.0 s against
the first version with padded lists and full tables; 32,000 tokens (1M edges, 900k births) in 3.6 s.

A class can stay alive: a cycle of the graph that no triangle fills is an essential class.
'''
import torch

from . import _tuning
from ._f2 import Alive, Packed, Rows, lows, packed_fits, reduce_entries, word_bits, xor_rows
from .h2 import _forests
from .distances import pair_distances
from .sparse import _nonempty, _row_cumsum, h0_pairs, msf_edges, radius_graph
from .._checks import require

BIG = 2 ** 62


def _keys(edges, rank, n):
    '''
    The present edges in both directions as sorted keys src * (n + 1) + dst (one flat array per
    batch, absent entries last) with their ranks, and the degrees. An edge is looked up by binary
    search in O(E) memory, without a table padded to the largest degree (attention maps have
    hub tokens whose degree is close to n).
    '''
    B, E = rank.shape
    dev = rank.device
    ok = torch.cat((rank >= 0, rank >= 0), dim=1)
    src = torch.cat((edges[..., 0], edges[..., 1]), dim=1)
    dst = torch.cat((edges[..., 1], edges[..., 0]), dim=1)
    key = torch.where(ok, src * (n + 1) + dst, (n + 1) * (n + 1))
    key, order = torch.sort(key, dim=1, stable=True)
    ranks = torch.cat((rank, rank), dim=1).gather(1, order)
    degree = torch.zeros((B, n + 1), dtype=torch.long, device=dev).scatter_add_(1, torch.where(ok, src, n), ok.long())[:, :n]
    start = _row_cumsum(degree) - degree                           # first key of every vertex
    return key, ranks, degree, start


def _flat(key, n):
    '''The keys of the whole batch in one sorted flat array: those of graph b offset by b * span.'''
    span = (n + 1) * (n + 1) + 1
    return (key + span * torch.arange(key.shape[0], device=key.device)[:, None]).reshape(-1)


def _rank_of(flat, ranks, b, a, x, n):
    '''
    Rank of the edge a x (BIG when absent) for vertices a and x of equal shapes (C, ...) in the
    graphs b (C,): one binary search in the keys of the whole batch (`_flat`, formed once per call
    of the kernel: formed here it cost O(E) per chunk, and a chunk of hub edges holds few edges).
    '''
    span = (n + 1) * (n + 1) + 1
    q = (a * (n + 1) + x + span * b.view((-1,) + (1,) * (a.dim() - 1))).reshape(-1)
    pos = torch.searchsorted(flat, q).clamp(max=flat.shape[0] - 1)
    miss = flat[pos] != q
    del q
    return ranks.reshape(-1)[pos].masked_fill_(miss, BIG).reshape(a.shape)   # in place: a chunk of the lune search less


def _simple(edges: torch.Tensor, values: torch.Tensor, n: int):
    '''
    Which entries of the edge lists are edges of a simple graph: not a loop, and the first of the
    entries of their vertex pair in the order (value, index). A list with both (i, j) and (j, i), as
    nearest-neighbour searches return, would otherwise count the second entry as a cycle of two
    edges: a class of H1 that never dies.
    '''
    B, E = values.shape
    u, v = edges[..., 0], edges[..., 1]
    order = torch.argsort(values, dim=1, stable=True)
    pair = (torch.minimum(u, v) * (n + 1) + torch.maximum(u, v)).gather(1, order)
    pair, by_pair = torch.sort(pair, dim=1, stable=True)           # equal pairs stay in the order (value, index)
    repeat = torch.zeros((B, E), dtype=torch.bool, device=values.device)
    repeat[:, 1:] = pair[:, 1:] == pair[:, :-1]
    repeat = torch.zeros_like(repeat).scatter_(1, order.gather(1, by_pair), repeat)
    return (u != v) & ~repeat


def _prepared(edges: torch.Tensor, values: torch.Tensor, n: int, limit: torch.Tensor | None):
    '''The graphs of `h1_pairs` and `h2_pairs` made ready for the lune search: the values with the absent entries at inf,
    ranks 1..m of the present edges by (value, index) (-1: absent), the edge of every rank, the sorted keys.'''
    edges, values = _nonempty(edges, values)
    B, E = values.shape
    dev = values.device
    bar = torch.arange(B, device=dev)[:, None]
    values = torch.where(_simple(edges, values, n), values, float("inf"))
    if limit is not None:
        limit = torch.where(limit.isnan(), float("inf"), limit)    # NaN is +inf
        values = torch.where(values <= torch.minimum(limit[bar, edges[..., 0]], limit[bar, edges[..., 1]]), values, float("inf"))
    present = torch.isfinite(values)
    order = torch.argsort(values, dim=1, stable=True)              # absent edges last
    rank = torch.empty((B, E), dtype=torch.long, device=dev).scatter_(1, order, torch.arange(1, E + 1, device=dev).expand(B, E))
    rank = torch.where(present, rank, -1)                          # ranks 1..m of the present edges
    edge_of = torch.zeros((B, E + 1), dtype=torch.long, device=dev).scatter_(1, rank.clamp(min=0), torch.arange(E, device=dev).expand(B, E))
    key, key_rank, degree, start = _keys(edges, rank, n)
    flat = _flat(key, n)

    return edges, values, limit, present, rank, edge_of, key, key_rank, degree, start, flat


def _lune_chunks(values, n, limit, present, rank, edges, key, key_rank, degree, start, flat):
    '''
    The lunes of all present edges, searched from the end with fewer neighbours (the lune lies in both neighbourhoods);
    the edges in order of that degree, in chunks whose width is the largest degree in the chunk. Yields for every chunk
    the clouds b, edge indices e and ranks r (C,) of its edges, the neighbours w (C, width) of their smaller ends (n on
    the padding), the lune (C, width) and the ranks r_uw, r_wv (C, width) of the edges from u and from v to w.
    '''
    dev = values.device
    bi, ei = torch.nonzero(present, as_tuple=True)
    u_all, v_all = edges[bi, ei, 0], edges[bi, ei, 1]
    du, dv = degree[bi, u_all], degree[bi, v_all]
    small_end = torch.where(du <= dv, u_all, v_all)
    other_end = torch.where(du <= dv, v_all, u_all)
    by_degree = torch.argsort(torch.minimum(du, dv), stable=True)
    bi, ei, small_end, other_end = bi[by_degree], ei[by_degree], small_end[by_degree], other_end[by_degree]
    width_all = degree[bi, small_end]
    i = 0
    while i < bi.shape[0]:
        # A chunk holds room / width edges, width the largest degree of a smaller end in it, room a
        # quarter of CHUNK: the temporaries over (edge, neighbour) are of 8 bytes. (It held CHUNK /
        # width^2 edges while the lune graphs were formed on all pairs of the smaller end's neighbours:
        # 19,801 chunks for 2.9M edges of a sparse Rips filtration in 3-D, each a few edges.)
        room = max(1, _tuning.CHUNK // 4)
        width = max(1, int(width_all[min(i + max(1, room // max(1, int(width_all[i]))), bi.shape[0]) - 1]))
        j = min(bi.shape[0], i + max(1, room // width))
        b, e, s, o = bi[i:j], ei[i:j], small_end[i:j], other_end[i:j]
        i = j
        r = rank[b, e]
        slot = torch.arange(width, device=dev)
        real = slot < degree[b, s][:, None]
        at = (start[b, s][:, None] + slot).clamp(max=key.shape[1] - 1)
        w = torch.where(real, key[b[:, None], at] % (n + 1), n)    # the neighbours of the smaller end
        r_sw = torch.where(real, key_rank[b[:, None], at], BIG)
        r_wo = _rank_of(flat, key_rank, b, o[:, None].expand_as(w), w, n)
        lune = (r_sw < r[:, None]) & (r_wo < r[:, None])
        if limit is not None:                                      # w has left the filtration before uv enters
            lune &= limit[b[:, None], w.clamp(max=n - 1)] >= values[b, e][:, None]
        del at, real
        # a and c are the ranks of u w0 and w0 v: r_sw, r_wo are those where s is u, swapped in place on the other rows
        # (two new tensors of the chunk here were the peak of the kernel, with the ones they come from: +0.13 GB)
        swap = torch.nonzero(s != edges[b, e, 0])[:, 0]
        held = r_sw[swap]
        r_sw[swap] = r_wo[swap]
        r_wo[swap] = held
        del held
        yield b, e, r, w, lune, r_sw, r_wo


def _births(edges, values, n, present, rank, a):
    '''The births of degree 1: the edges with an empty lune (a = 0 at their rank) outside the minimum spanning forest,
    sorted, as clouds cb and ranks cr, their positions ck within the cloud and their numbers K (B,).'''
    B, E = values.shape
    dev = values.device
    forest, _ = msf_edges(edges, values, n)
    in_forest = torch.zeros((B, E + 1), dtype=torch.bool, device=dev).scatter_(1, torch.where(forest >= 0, forest, E), True)[:, :E]
    born = present & ~in_forest & (a.gather(1, rank.clamp(min=0)) == 0)
    born_by_rank = torch.zeros((B, E + 1), dtype=torch.bool, device=dev).scatter_(1, torch.where(born, rank, 0), born)
    born_by_rank[:, 0] = False
    cb, cr = torch.nonzero(born_by_rank, as_tuple=True)            # births, sorted by cloud and rank
    K = torch.bincount(cb, minlength=B)
    Kmax = int(K.max()) if cb.numel() else 0
    ck = torch.arange(cb.shape[0], device=dev) - (torch.cumsum(K, 0) - K)[cb]
    return cb, cr, ck, K


def h1_pairs(edges: torch.Tensor, values: torch.Tensor, n: int, limit: torch.Tensor | None = None, segment: int | None = None):
    '''
    Pairs in degree 1 of the clique complexes of a batch of sparse weighted graphs.

    Args:
    edges, values: (B, E, 2) vertex pairs and (B, E) values, inf for absent edges and padding. Loops
    and repeated entries of a vertex pair (all but the first in the order (value, index)) are absent
    limit: None, or (B, n) values of the vertices: a simplex is in the complex only while its value
    is at most the limits of all its vertices (a vertex leaves the filtration at its limit, as in
    sparse Vietoris-Rips filtrations, `sparse_rips`). An edge above the limit of an end is absent,
    and the lune of an edge holds only the vertices whose limit is at least its value
    segment: generators reduced at a time (`_tuning.CLIQUE_SEGMENT` by default); does not change the pairs

    Returns birth, death: (B, K) edge indices (K = the largest number of births), mask: (B, K)
    True on the pairs, essential: (B, K) True on the births that never die. The bar of a pair is
    [values[birth], values[death]]; of an essential class [values[birth], inf).
    '''
    edges, values, limit, present, rank, edge_of, key, key_rank, degree, start, flat = _prepared(edges, values, n, limit)
    B, E = values.shape
    dev = values.device
    a = torch.zeros((B, E + 1), dtype=torch.long, device=dev)      # by rank: ranks of u w0 and w0 v, 0 for an empty lune
    c = torch.zeros((B, E + 1), dtype=torch.long, device=dev)
    gens = []                                                      # (cloud, rank of uv, rank of uw, rank of wv)
    # The tensors of a chunk (edges x width) are released before the next is made: the loop variables would hold them
    # while the generator forms the next chunk (two chunks at the peak: +0.19 GB on every graph, 20,000 to 1M points)
    for b, e, r, w, lune, r_uw, r_wv in _lune_chunks(values, n, limit, present, rank, edges, key, key_rank, degree, start, flat):
        size = lune.sum(dim=1)
        le, col = torch.nonzero(lune, as_tuple=True)               # the lune entries (edge of the chunk, vertex), edge after edge
        if le.numel() == 0:                                        # no lune: births and tree edges
            del w, lune, r_uw, r_wv
            continue
        first = torch.where(lune, torch.maximum(r_uw, r_wv), BIG).argmin(dim=1)     # w0: the first vertex of the lune
        has = torch.nonzero(size > 0)[:, 0]
        a[b[has], r[has]] = r_uw[has, first[has]]
        c[b[has], r[has]] = r_wv[has, first[has]]
        lw, luw, lwv = w[le, col], r_uw[le, col], r_wv[le, col]
        del lune, r_uw, r_wv
        # Lune graph: x is joined to w by an edge earlier than uv. One generator per component other
        # than that of w0: w stays when it is not joined to w0 and no lune vertex x joined to w is
        # joined to w0 or smaller than w (the smallest vertex of every other component stays). Most
        # of a lune is joined to w0 (97% on sparse Rips filtrations), so first the entries are tested
        # against w0, and only the rest (the candidates) against the lune of their edge
        near = _rank_of(flat, key_rank, b[le], w[le, first[le]], lw, n) < r[le]
        del w
        cand = torch.nonzero(~near & (col != first[le]))[:, 0]
        if cand.numel() == 0:
            continue
        offset = torch.cumsum(size, 0) - size                      # first entry of every edge
        pieces = torch.bincount((torch.cumsum(size[le[cand]], 0) - 1) // _tuning.CHUNK).tolist()    # about CHUNK pairs (candidate, lune vertex) at a time
        t = 0
        for count in pieces:
            cs = cand[t:t + count]
            t += count
            ce = le[cs]
            seg = torch.repeat_interleave(torch.arange(count, device=dev), size[ce])
            x = offset[ce][seg] + torch.arange(seg.shape[0], device=dev) - (torch.cumsum(size[ce], 0) - size[ce])[seg]
            joined = _rank_of(flat, key_rank, b[ce][seg], lw[cs][seg], lw[x], n) < r[ce][seg]
            drop = torch.zeros(count, dtype=torch.bool, device=dev)
            drop[seg[joined & (near[x] | (lw[x] < lw[cs][seg]))]] = True
            keep = cs[~drop]
            gens.append(torch.stack((b[le[keep]], r[le[keep]], luw[keep], lwv[keep]), dim=1))
    gens = torch.cat(gens) if gens else torch.zeros((0, 4), dtype=torch.long, device=dev)

    # 2. births: edges with an empty lune outside the minimum spanning forest
    cb, cr, ck, K = _births(edges, values, n, present, rank, a)
    Kmax = int(K.max()) if cb.numel() else 0
    birth = torch.zeros((B, max(Kmax, 1)), dtype=torch.long, device=dev)
    death = torch.zeros_like(birth)
    mask = torch.zeros_like(birth, dtype=torch.bool)
    if Kmax == 0:
        return birth, death, mask, mask.clone()
    birth[cb, ck] = edge_of[cb, cr]
    essential = (torch.arange(birth.shape[1], device=dev) < K[:, None])
    if gens.shape[0]:
        # 3. the deaths: which generator kills which birth. With many generators the vectors are kept
        # modulo the classes that have died (`_deaths_alive`); with few, in the coordinates of all
        # births as packed bits (`_deaths_packed`), which has less to set up. Same pairs
        # (and the rows also when packed bits would not fit, `_f2.packed_fits`)
        alive = _tuning.CLIQUE_ALIVE if _tuning.CLIQUE_ALIVE is not None else gens.shape[0] > _tuning.CLIQUE_ALIVE_MIN_GENERATORS
        out = None if alive else _deaths_packed(a, c, cb, cr, ck, gens, fit=_tuning.CLIQUE_ALIVE is None)
        pb, pk, dr = _deaths_alive(a, c, cb, cr, ck, gens, segment) if out is None else out
        death[pb, pk] = edge_of[pb, dr]
        mask[pb, pk] = True
    return birth, death, mask, essential & ~mask


def _triangles(flat, key_rank, b, x, y, z, n):
    """The rank of the longest edge of the triangles xyz of the graphs b and the vertex opposite it: the address of a
    triangle (rank, third vertex)."""
    rxy, rxz, ryz = (_rank_of(flat, key_rank, b, p, q, n) for p, q in ((x, y), (x, z), (y, z)))
    top = torch.maximum(rxy, torch.maximum(rxz, ryz))
    return top, torch.where(top == rxy, z, torch.where(top == rxz, y, x))


def h2_pairs(edges: torch.Tensor, values: torch.Tensor, n: int, limit: torch.Tensor | None = None):
    """
    Pairs in degree 2 of the clique complexes of a batch of sparse weighted graphs; arguments as `h1_pairs`.

    The construction of `h2.rips_h2_pairs` on the lunes of `h1_pairs`. The simplices whose longest edge is uv are uv * s
    for the cliques s of the lune graph of uv (its lune: the common neighbours w whose edges to u and v come earlier and
    whose limit is at least the value of uv; joined when their edge is earlier than uv), and every face of a simplex is
    in the complex (also with limits: a face has the smaller value). On that alone rest the matching and the rules:
    - uv is matched with the triangle uv w0 (w0 the first vertex of the lune, as in `h1_pairs`), so the matching in
      degree 1 is that of `h1_pairs`;
    - an edge whose lune is joined to w0 everywhere has w0 as an apex: its other triangles are matched with
      tetrahedra uvw w0 and none of its tetrahedra gives a relation (the apex lemma of `h2`);
    - the other edges get a spanning forest of their lune graph rooted at w0; the roots of the other components are the
      critical triangles, and the edges wx outside the forest give relations unless covered (a lune vertex y with wy
      and xy earlier than wx);
    - a critical triangle that kills a class of degree 1 (found by the pairing of `h1_pairs` with the critical
      triangles as its generators) gets no coordinate; the others are the births, reduced against the relations.
    Returns birth, death (B, K) edge indices (K the largest number of births), mask (B, K) True on the pairs of positive
    length in the order of the edges, essential (B, K) True on the births that never die.
    """
    edges, values, limit, present, rank, edge_of, key, key_rank, degree, start, flat = _prepared(edges, values, n, limit)
    B, E = values.shape
    require(E < 2 ** 31 and n < 2 ** 31, "more than 2^31 edges or points (lune entries and label rows are held in int32)")
    dev = values.device
    bar = torch.arange(B, device=dev)[:, None]
    a = torch.zeros((B, E + 1), dtype=torch.long, device=dev)      # by rank: ranks of u w0 and w0 v, 0 for an empty lune
    c = torch.zeros((B, E + 1), dtype=torch.long, device=dev)
    w0_of = torch.full((B, E + 1), n, dtype=torch.long, device=dev)
    ends = edges[bar, edge_of]                                     # (B, E + 1, 2): the ends of the edge of every rank
    crit, tail_keys, tail_parents, rels, found = [], [], [], [], []
    for b, e, r, w, lune, r_uw, r_wv in _lune_chunks(values, n, limit, present, rank, edges, key, key_rank, degree, start, flat):
        size = lune.sum(dim=1)                                     # (the chunk's tensors released before the next, as in h1_pairs)
        has = torch.nonzero(size > 0)[:, 0]
        if has.numel() == 0:
            del w, lune, r_uw, r_wv
            continue
        first = torch.where(lune, torch.maximum(r_uw, r_wv), BIG).argmin(dim=1)
        w0 = w.gather(1, first[:, None])[:, 0]
        a[b[has], r[has]] = r_uw[has, first[has]]
        c[b[has], r[has]] = r_wv[has, first[has]]
        w0_of[b[has], r[has]] = w0[has]
        le, col = torch.nonzero(lune, as_tuple=True)
        near = _rank_of(flat, key_rank, b[le], w0[le], w[le, col], n) < r[le]
        hard = torch.unique(le[~near & (col != first[le])])         # edges without an apex at w0
        if hard.numel() == 0:
            del w, lune, r_uw, r_wv
            continue
        # their lunes, w0 first (place 0: the root of its component, the smallest label), as flat entries edge after edge
        prio = torch.where(lune[hard], w[hard], n + 1)
        prio[torch.arange(hard.shape[0], device=dev), first[hard]] = -1
        prio, idx = torch.sort(prio, dim=1)
        hh, hj = torch.nonzero(prio <= n, as_tuple=True)
        found.append((b[hard], r[hard], size[hard], *(t[hard][hh, idx[hh, hj]].int() for t in (w, r_uw, r_wv))))   # int32 entries
        del w, lune, r_uw, r_wv, prio, idx
    # The edges without an apex at w0 in the order of the sizes of their lunes, in pieces of at most CHUNK entries of
    # their tables (S^2 for a lune of S vertices; the full cover test on what the others leave, in its own pieces). Sized
    # by S^3 and by the largest lune of a chunk of the search, a piece held 46 edges at S = 90: thousands of pieces
    if found:
        hb, hr, hs, fv, fuw, fwv = (torch.cat(t) for t in zip(*found))
        del found
        start_of = torch.cumsum(hs, 0) - hs
        order = torch.argsort(hs, stable=True)
        sizes = hs[order].tolist()
        i = 0
        while i < len(sizes):
            S = sizes[min(len(sizes), i + max(1, _tuning.CHUNK // max(1, sizes[i]) ** 2)) - 1]
            step = max(1, _tuning.CHUNK // S ** 2)
            k = order[i:i + step]
            i += step
            require(S < 32767, "a lune of more than 32,766 vertices (the forests are numbered in int16)")
            places = torch.arange(S, device=dev)
            U = places < hs[k][:, None]
            at = torch.where(U, start_of[k][:, None] + places, 0)
            V, uw, wv = torch.where(U, fv[at].long(), n), fuw[at].long(), fwv[at].long()
            pb, pr = hb[k], hr[k]
            C = V.shape[0]
            iu, ju = torch.triu_indices(S, S, 1, device=dev)               # the table is symmetric: each pair looked up once
            half = _rank_of(flat, key_rank, pb, V[:, iu], V[:, ju], n)
            RG = torch.full((C, S, S), BIG, dtype=torch.long, device=dev)
            RG[:, iu, ju] = RG[:, ju, iu] = torch.where(U[:, iu] & U[:, ju], half, BIG)
            del half
            G = RG < pr[:, None, None]
            label, parent = _forests(G, U)
            root = U & (label == places)
            cr_, cw = torch.nonzero(root & (places != 0), as_tuple=True)
            crit.append(torch.stack((pb[cr_], pr[cr_], V[cr_, cw], uw[cr_, cw], wv[cr_, cw]), dim=1))
            tail = U & ~root
            tr, tw = torch.nonzero(tail, as_tuple=True)
            tail_keys.append((pb[tr] * (E + 1) + pr[tr]) * (n + 1) + V[tr, tw])
            tail_parents.append(V[tr, parent[tr, tw]].int())
            forest = tail[:, :, None] & (parent[:, :, None] == places)
            forest = forest | forest.transpose(1, 2)
            G &= ~forest
            gc, gw, gx = torch.nonzero(torch.triu(G, diagonal=1), as_tuple=True)
            # covered: a lune vertex y with wy and xy each in the forest or earlier than wx. The boundary of uvwxy gives
            # the relation of uvwx as those of uvwy and uvxy (zero on the forest, by induction on the rank of wx
            # otherwise) and of two tetrahedra of earlier edges (the rule of `h2` with the forest added). First the y
            # found without a search, then all y for the rest (5.6 of 8.8 s with all y for every edge, 20,000 points):
            # a common parent, a grandparent, w0
            tw, tx = tail[gc, gw], tail[gc, gx]
            pw, px = parent[gc, gw], parent[gc, gx]
            top = RG[gc, gw, gx]
            covered = (tw & tx & (pw == px)) | (tw & tail[gc, pw] & (parent[gc, pw] == gx)) | (tx & tail[gc, px] & (parent[gc, px] == gw))
            covered |= (forest[gc, gw, 0] | (RG[gc, gw, 0] < top)) & (forest[gc, gx, 0] | (RG[gc, gx, 0] < top)) & (gw != 0)
            gc, gw, gx, top = gc[~covered], gw[~covered], gx[~covered], top[~covered][:, None]
            covered = torch.cat([(U[c] & (forest[c, w_] | (RG[c, w_] < t)) & (forest[c, x_] | (RG[c, x_] < t))).any(dim=1)
                                 for c, w_, x_, t in zip(*(z.split(max(1, _tuning.CHUNK // S)) for z in (gc, gw, gx, top)))]
                                + [gc.new_zeros(0, dtype=torch.bool)])
            gc, gw, gx = gc[~covered], gw[~covered], gx[~covered]
            rels.append(torch.stack((pb[gc], pr[gc], V[gc, gw], V[gc, gx]), dim=1))
            del RG, G, forest
        del hb, hr, hs, fv, fuw, fwv, start_of, order
    empty = torch.zeros((B, 1), dtype=torch.long, device=dev)
    nothing = (empty, empty, empty.bool(), empty.bool())
    if not crit:
        return nothing
    crit = torch.cat(crit)
    crit = crit[torch.argsort((crit[:, 0] * (E + 1) + crit[:, 1]) * (n + 1) + crit[:, 2])]     # by cloud, rank, vertex

    # critical triangles that kill a class of degree 1 get no coordinate (they are never pivots)
    negative = torch.zeros(crit.shape[0], dtype=torch.bool, device=dev)
    cb, cr, ck, _ = _births(edges, values, n, present, rank, a)
    if cb.numel():
        negative[_deaths_alive(a, c, cb, cr, ck, crit[:, [0, 1, 3, 4]], killers=True)[3]] = True
    pos, neg = crit[~negative], crit[negative]
    kb = pos[:, 0]
    K = torch.bincount(kb, minlength=B)
    Kmax = int(K.max()) if kb.numel() else 0
    if Kmax == 0:
        return nothing
    kk = torch.arange(kb.shape[0], device=dev) - (torch.cumsum(K, 0) - K)[kb]
    birth = torch.zeros((B, Kmax), dtype=torch.long, device=dev)
    death = torch.zeros_like(birth)
    mask = torch.zeros_like(birth, dtype=torch.bool)
    birth[kb, kk] = edge_of[kb, pos[:, 1]]
    born = torch.arange(Kmax, device=dev) < K[:, None]
    rels = torch.cat(rels) if rels else crit.new_zeros((0, 4))
    if rels.shape[0] == 0:
        return birth, death, mask, born

    # labels of the triangles (cloud, rank, vertex) as keys; rho: 0 on uv w0 and on the negative critical triangles, a
    # unit on the positive ones, rho(uvp) + rho(uzp) + rho(vzp) on a tail z with parent p (w0 on edges with an apex)
    def address(b, r, z):
        return (b * (E + 1) + r) * (n + 1) + z

    # the tails, parents as int32; sorted by key for each rank limit below, only those up to the limit (all of them as one
    # (N, 2) table and its sort were the peak: 7.9 of 9.1 GB on 30,000 points of a solid cube, 120M tails)
    all_key = torch.cat(tail_keys) if tail_keys else crit.new_zeros(0)
    all_parent = torch.cat(tail_parents) if tail_parents else crit.new_zeros(0, dtype=torch.int32)
    del tail_keys, tail_parents
    pos_key, neg_key = address(pos[:, 0], pos[:, 1], pos[:, 2]), address(neg[:, 0], neg[:, 1], neg[:, 2])

    def find(sorted_keys, q):
        at = torch.searchsorted(sorted_keys, q).clamp(max=max(sorted_keys.shape[0] - 1, 0))
        return at, (sorted_keys[at] == q) if sorted_keys.shape[0] else torch.zeros_like(q, dtype=torch.bool)

    def split(q):
        z = q % (n + 1)
        br = q // (n + 1)
        return br // (E + 1), br % (E + 1), z

    def needs(q):
        """For the triangles q: whether each is a tail, and the three triangles its label is the sum of."""
        b, r, z = split(q)
        at, hit = find(tail_key, q)
        p = torch.where(hit, tail_parent[at], w0_of[b, r])
        tail = (z != w0_of[b, r]) & ~find(pos_key, q)[1] & ~find(neg_key, q)[1]
        u, v = ends[b, r, 0], ends[b, r, 1]
        r1, z1 = _triangles(flat, key_rank, b, u, z, p, n)
        r2, z2 = _triangles(flat, key_rank, b, v, z, p, n)
        return tail, (address(b, r, p), address(b, r1, z1), address(b, r2, z2))

    # Stopping early (as `h2.rips_h2_pairs`): the relations up to a rank limit behind the last birth, then twice the
    # limit while a class has not died. The pairs found are those of the whole filtration: later columns do not change
    # earlier ones. On 20,000 points of a solid cube every class died by 23 % of the ranks (labels and reduction of the
    # rest were the cost); a cavity dies late (a sphere at 99.9 %, a torus at 97 %), and the limit doubles. A label does
    # not depend on the limit: the labels reached and the nonzero relations are kept from pass to pass, and a pass
    # searches and evaluates only the labels not reached before (100,000 points of a noisy sphere: three passes reached
    # 13M, 55M and 78M labels when each started over).
    birth_rank = torch.zeros((B, Kmax), dtype=torch.long, device=dev)
    birth_rank[kb, kk] = pos[:, 1]
    top = present.sum(dim=1)                                       # the largest rank of every cloud
    last = birth_rank.amax(dim=1)
    limit = torch.minimum(last + last // _tuning.H2_STOP_AHEAD, top)
    done = torch.full((B,), -1, dtype=torch.long, device=dev)      # the ranks of every cloud whose relations are in
    known = crit.new_zeros(0)                                      # the labels reached, sorted keys,
    row_of = torch.zeros(0, dtype=torch.int32, device=dev)         # their rows (1, 2, ...; row 0 is zero)
    Q = 0
    table = Rows(dev)
    at = torch.zeros(1, dtype=torch.long, device=dev)              # the row of every nonzero label in `table` (0: zero)
    kept = []                                                      # the nonzero relations: (cloud, rank, count, coordinates)
    word = None                                                    # projected: the word of every label (row), see below
    dies = torch.zeros_like(born)

    def rows(t):
        at_, hit = find(known, t)
        return torch.where(hit, row_of[at_], 0)

    while True:
        final = bool((limit >= top).all())
        # the tails a label up to the limit can need: those up to the limit (a label needs smaller ranks or its own)
        if final:                                                  # the last limit: all tails, the unsorted ones dropped
            tail_key, order = _sort_in_pieces(all_key)
            tail_parent = all_parent[order]
            del all_key, all_parent, order
        else:
            ends_key = address(torch.arange(B, device=dev), limit, n)
            keep = torch.cat([k <= ends_key[torch.div(k, (E + 1) * (n + 1), rounding_mode="floor")]
                              for k in all_key.split(_tuning.CHUNK)]) if all_key.numel() else all_key.bool()
            tail_key, order = _sort_in_pieces(all_key[keep])
            tail_parent = all_parent[keep][order]
            del keep, order
        part = rels[(rels[:, 1] > done[rels[:, 0]]) & (rels[:, 1] <= limit[rels[:, 0]])]
        done = limit.clone()
        if part.shape[0]:
            rb, rr, rw, rx = part.unbind(1)
            r3, z3 = _triangles(flat, key_rank, rb, ends[rb, rr, 0], rw, rx, n)
            r4, z4 = _triangles(flat, key_rank, rb, ends[rb, rr, 1], rw, rx, n)
            faces = (address(rb, rr, rw), address(rb, rr, rx), address(rb, r3, z3), address(rb, r4, z4))
            front = torch.unique(torch.cat(faces))
            front = front[~find(known, front)[1]]
            fresh = front
            while front.numel():                                       # the labels that the labels need, the front in pieces
                new = []
                for piece in front.split(max(1, _tuning.CHUNK // 8)):
                    tail, deps = needs(piece)
                    new.append(torch.unique(torch.cat([d[tail] for d in deps])))
                new = torch.unique(torch.cat(new))
                new = new[~find(known, new)[1] & ~find(fresh, new)[1]]
                fresh = torch.unique(torch.cat((fresh, new)))
                front = new
            # the new labels get the rows after the old ones, in the order of their keys: by cloud and rank, so blocks of
            # whole (cloud, rank) pairs (a stable sort by rank across the clouds took 10.5 of 32 GB on 300,000 points)
            q, of = fresh, torch.div(fresh, n + 1, rounding_mode="floor")
            F, base = q.shape[0], Q + 1
            ids = torch.arange(base, base + F, dtype=torch.int32, device=dev)
            # merged with the old ones: both sorted and disjoint, places by search (a sort of both was the peak: 17 of
            # 40.6 GB on 300,000 points of a noisy sphere)
            place_old = torch.searchsorted(fresh, known) + torch.arange(known.shape[0], device=dev)
            place_new = torch.searchsorted(known, fresh) + torch.arange(F, device=dev)
            merged = torch.empty(known.shape[0] + F, dtype=known.dtype, device=dev)
            merged[place_old], merged[place_new] = known, fresh
            rows_merged = torch.empty(known.shape[0] + F, dtype=torch.int32, device=dev)
            rows_merged[place_old], rows_merged[place_new] = row_of, ids
            known, row_of = merged, rows_merged
            del ids, fresh, place_old, place_new, merged, rows_merged
            if word is None:
                at = torch.cat((at, at.new_zeros(F)))
            else:
                word = torch.cat((word, word.new_zeros(F)))
            Q += F

            # the relations by cloud and rank, and the rows of their four faces
            order = torch.argsort(rb * (E + 1) + rr, stable=True)
            cloud, at_rank = rb[order], rr[order]
            face_rows = [rows(f[order]) for f in faces]
            del faces, order
            # The labels as rows of sorted coordinates (`_f2.Rows`): 86-94% of them are zero and the others hold 0.1-0.5
            # coordinates on average (20,000 points of a sphere and a torus), where packed bits over all births took 3.6 GB
            # there and 97 GB at 100,000 points. Updated in blocks of whole (cloud, rank) pairs in increasing order: a label
            # needs labels of smaller rank, or of its own rank and smaller depth in the forest, so the blocks before are
            # final (and the labels of passes before). In a block the first round takes the tails with a nonzero row among their three,
            # and each further round those whose rows changed in the round before, until none did: a tail whose rows stay
            # zero is zero (100,000 points of a noisy sphere: 146M labels, nearly all zero; each round over all tails of
            # a block took 5.8 GB for its sort)
            k_at, hit = find(pos_key, q)                               # (a row for every label, zero or not, was the peak:
            h = torch.nonzero(hit)[:, 0]                               # 3.5 of 13 GB on 100,000 points of a noisy sphere)
            if word is None:
                at[base + h] = table.append(torch.ones_like(h), kk[k_at[h]], 0)
            else:
                word[base + h] = pi[pos[k_at[h], 0] * Kmax + kk[k_at[h]]]
            del k_at, hit, h
            tail = torch.empty(F, dtype=torch.bool, device=dev)
            src = [torch.zeros(F, dtype=torch.int32, device=dev) for _ in range(3)]  # the three rows of every tail (0 for the others)
            for lo in range(0, F, max(1, _tuning.CHUNK // 8)):
                hi = min(F, lo + max(1, _tuning.CHUNK // 8))
                t, deps = needs(q[lo:hi])
                tail[lo:hi] = t
                for k in range(3):
                    src[k][lo:hi] = torch.where(t, rows(deps[k]), 0)
            del q
            if final:
                del known, row_of
            if word is None:
                blocks = _tuning.on(dev, _tuning.H2_LABEL_BLOCKS)
                step = max(1, F // blocks)
                changed = torch.zeros(Q + 1, dtype=torch.bool, device=dev)
                look, look_rows = max(1 << 22, 2 * table.used), 2 * table.rows + (1 << 20)
                i = 0
                while i < F:
                    j = int(torch.searchsorted(of, of[min(i + step, F) - 1], right=True))
                    nonzero = table.count[at] > 0
                    T = i + torch.nonzero(tail[i:j] & (nonzero[src[0][i:j]] | nonzero[src[1][i:j]] | nonzero[src[2][i:j]]))[:, 0]
                    del nonzero
                    while T.numel():
                        count, coords = xor_rows(T.shape[0], Kmax, [table.gather(at[t[T]]) for t in src])
                        seg = torch.repeat_interleave(torch.arange(T.shape[0], device=dev), count)
                        change = xor_rows(T.shape[0], Kmax, [(seg, coords), table.gather(at[base + T])])[0] > 0
                        C = base + T[change]
                        if C.numel() == 0:
                            break
                        nz = count[change] > 0
                        at[C] = 0
                        at[C[nz]] = table.append(count[change][nz], coords[change[seg]], 0)
                        changed[C] = True                                  # the next round: tails of the block on a changed row
                        T = i + torch.nonzero(tail[i:j] & (changed[src[0][i:j]] | changed[src[1][i:j]] | changed[src[2][i:j]]))[:, 0]
                        changed[C] = False
                        # rows are only appended: drop the replaced ones when they are most of the coordinates or of the rows
                        # (on a solid cube of 30,000 points the replaced rows held 4.1 GB of row headers when dropped per block
                        # only; the live counts are sums over all labels: looked at only when a buffer has doubled since)
                        if table.used > look or table.rows > look_rows:
                            live = torch.nonzero(at)[:, 0]
                            held = table.count[at[live]]
                            if table.used > 4 * int(held.sum()) or table.rows > 4 * live.shape[0] + (1 << 20):
                                coords = table.gather(at[live])[1]
                                table = Rows(dev)
                                at[live] = table.append(held, coords, 0)
                            del live, held
                            look, look_rows = max(1 << 22, 2 * table.used), 2 * table.rows + (1 << 20)
                    i = j
            else:                                                      # projected: the same rounds on one word a label
                step = max(1, F // _tuning.on(dev, _tuning.H2_LABEL_BLOCKS))
                changed = torch.zeros(Q + 1, dtype=torch.bool, device=dev)
                i = 0
                while i < F:
                    j = int(torch.searchsorted(of, of[min(i + step, F) - 1], right=True))
                    nonzero = word != 0
                    T = i + torch.nonzero(tail[i:j] & (nonzero[src[0][i:j]] | nonzero[src[1][i:j]] | nonzero[src[2][i:j]]))[:, 0]
                    del nonzero
                    while T.numel():
                        new = word[src[0][T]] ^ word[src[1][T]] ^ word[src[2][T]]
                        change = new != word[base + T]
                        C = base + T[change]
                        if C.numel() == 0:
                            break
                        word[C] = new[change]
                        changed[C] = True
                        T = i + torch.nonzero(tail[i:j] & (changed[src[0][i:j]] | changed[src[1][i:j]] | changed[src[2][i:j]]))[:, 0]
                        changed[C] = False
                    i = j
            del src, tail, of, changed
            if word is None:
                # the relations in pieces of about CHUNK entries of their faces (in one piece the sort of all entries was the
                # peak: 5.8 of 25.4 GB on 30,000 points of a solid cube, whose labels are far less sparse than on surfaces)
                entries = sum(table.count[at[r]] for r in face_rows)
                cut = torch.bincount(torch.cumsum(entries, 0) // _tuning.CHUNK, minlength=1).tolist()
                counts, pieces, lo = [], [], 0
                for size in cut:
                    hi = lo + size
                    c_, p_ = xor_rows(hi - lo, Kmax, [table.gather(at[r[lo:hi]]) for r in face_rows])
                    counts.append(c_)
                    pieces.append(p_)
                    lo = hi
                count, coords = torch.cat(counts), torch.cat(pieces)
                del face_rows, entries, counts, pieces
                nz = count > 0                                             # only the nonzero relations are reduced
                kept.append((cloud[nz], at_rank[nz], count[nz], coords))
            else:
                # a relation's word reduced by the basis of the passes before, in reduced echelon form (a basis word is
                # zero at the other pivots, so the order of the pivots does not matter); then, while a cloud has a
                # nonzero word, its first one (by rank) kills the open class of its top bit and joins the basis: the
                # standard pivot, as the echelon word has the lowest top bit in its class modulo the earlier columns
                x = word[face_rows[0]] ^ word[face_rows[1]] ^ word[face_rows[2]] ^ word[face_rows[3]]
                del face_rows
                for t in range(nb):
                    x = torch.where(basis_has[cloud, t] & (((x >> t) & 1) == 1), x ^ basis[cloud, t], x)
                R = x.shape[0]
                while True:
                    nzi = torch.nonzero(x)[:, 0]
                    if nzi.numel() == 0:
                        break
                    first = torch.full((B,), R, dtype=torch.long, device=dev).scatter_reduce_(0, cloud[nzi], nzi, reduce="amin")
                    fb = torch.nonzero(first < R)[:, 0]
                    fj = first[fb]
                    v = x[fj]
                    p = lows(v[:, None], bits)
                    k, rd = open_k[fb, p], at_rank[fj]
                    dies[fb, k] = True
                    longer = birth_rank[fb, k] < rd                     # positive length in the order of the edges
                    death[fb[longer], k[longer]] = edge_of[fb[longer], rd[longer]]
                    mask[fb[longer], k[longer]] = True
                    vb = torch.zeros(B, dtype=torch.long, device=dev)
                    vb[fb] = v
                    pb = torch.full((B,), -1, dtype=torch.long, device=dev)
                    pb[fb] = p
                    sel = (pb[:, None] >= 0) & basis_has & (((basis >> pb.clamp(min=0)[:, None]) & 1) == 1)
                    basis = torch.where(sel, basis ^ vb[:, None], basis)
                    basis[fb, p] = v
                    basis_has[fb, p] = True
                    x = torch.where((pb[cloud] >= 0) & (((x >> pb[cloud].clamp(min=0)) & 1) == 1), x ^ vb[cloud], x)
            if final and word is None:
                del table, at

        if word is None and kept:
            dies.zero_()
            mask.zero_()
            # all nonzero relations so far (a pass after the first adds higher ranks of some clouds: sorted again)
            cloud, at_rank, count, coords = (torch.cat(t) for t in zip(*kept))
            kept = [(cloud, at_rank, count, coords)]
            order = torch.argsort(cloud * (E + 1) + at_rank, stable=True)
            place = torch.empty_like(order)
            place[order] = torch.arange(order.shape[0], device=dev)
            reduction = reduce_entries(torch.repeat_interleave(place, count), coords, cloud[order], B, Kmax, columns=not final)
            owner, columns = (reduction[0], reduction[1:]) if not final else (reduction, None)
            G, at_rank, column_cloud = order.shape[0], at_rank[order], cloud[order]
            del order, place, reduction
            # pairs: the column with pivot k of a cloud is the death of its k-th birth
            k = torch.nonzero(owner < G)[:, 0]
            pb, pk, rd = k // Kmax, k % Kmax, at_rank[owner[k]]
            dies[pb, pk] = True
            longer = birth_rank[pb, pk] < rd                        # positive length in the order of the edges
            death[pb[longer], pk[longer]] = edge_of[pb[longer], rd[longer]]
            mask[pb[longer], pk[longer]] = True
        open_ = (born & ~dies).any(dim=1) & (limit < top)
        if not bool(open_.any()):
            return birth, death, mask, born & ~dies
        # Projected labels: after a pass every coordinate but the open classes is the pivot of a reduced column, so a
        # later column reduces to zero or to a pivot on an open class, and only its class modulo the columns so far
        # matters: a word of one bit per open class (`_projection`). Labels and later relations become one word each,
        # and their reduction a basis of at most `bits` words a cloud (100,000 points of a noisy sphere: one class open
        # after the first pass, whose death took a reduction of 4.8M later relations, 2.4 of 6 s). With more open
        # classes than bits in a word the rows go on.
        still = born & ~dies
        bits = word_bits(dev)
        if word is None and int(still.sum(dim=1).max()) <= bits:
            if not kept:                                           # no relation so far: no pivot
                owner = torch.zeros(B * Kmax, dtype=torch.long, device=dev)
                columns, column_cloud = (crit.new_zeros(0), crit.new_zeros(0)), crit.new_zeros(0)
            pi, nb = _projection(owner, *columns, column_cloud, still)
            lab_cloud = torch.zeros(Q + 1, dtype=torch.long, device=dev)
            lab_cloud[row_of.long()] = split(known)[0]
            lseg, lcoords = table.gather(at)
            word = _xor_segments(lseg, pi[lab_cloud[lseg] * Kmax + lcoords], Q + 1, nb)
            del table, at, kept, lab_cloud, lseg, lcoords, owner, columns, column_cloud
            open_k = torch.zeros((B, nb), dtype=torch.long, device=dev)            # the coordinate of every bit
            ob, ok = torch.nonzero(still, as_tuple=True)
            open_k[ob, (torch.cumsum(still.long(), dim=1) - 1)[ob, ok]] = ok
            basis = torch.zeros((B, nb), dtype=torch.long, device=dev)
            basis_has = torch.zeros((B, nb), dtype=torch.bool, device=dev)
        limit = torch.where(open_, torch.minimum(2 * limit, top), limit)


def _sort_in_pieces(key: torch.Tensor):
    '''`torch.sort(key)` (values, order) with temporaries of about CHUNK keys: pieces of key ranges between quantiles of a
    strided sample, sorted one by one (the sort of all tails at once took 16.5 of 33 GB on 300,000 points of a noisy
    sphere).'''
    N = key.shape[0]
    pieces = -(-N // _tuning.CHUNK)
    if pieces <= 1:
        return torch.sort(key)
    sample = torch.sort(key[::max(1, N // (64 * pieces))]).values
    bounds = torch.unique(sample[torch.linspace(0, sample.shape[0] - 1, pieces + 1, device=key.device).long()[1:-1]]).tolist()
    values, order, at = torch.empty_like(key), torch.empty_like(key), 0
    for lo, hi in zip([None] + bounds, bounds + [None]):
        sel = torch.ones_like(key, dtype=torch.bool) if lo is None else key > lo
        if hi is not None:
            sel &= key <= hi
        idx = torch.nonzero(sel)[:, 0]
        del sel
        v, o = torch.sort(key[idx])
        values[at:at + idx.shape[0]], order[at:at + idx.shape[0]] = v, idx[o]
        at += idx.shape[0]
    return values, order


def _xor_segments(seg: torch.Tensor, words: torch.Tensor, m: int, nb: int):
    '''The XOR of the words (N,) of every segment seg (N,) in [0, m), on their nb lowest bits.'''
    out = torch.zeros(m, dtype=torch.long, device=words.device)
    for t in range(nb):
        out |= (torch.zeros(m, dtype=torch.long, device=words.device).index_add_(0, seg, (words >> t) & 1) & 1) << t
    return out


def _projection(owner: torch.Tensor, seg: torch.Tensor, coords: torch.Tensor, cloud: torch.Tensor, open_: torch.Tensor):
    '''
    The projection of the coordinates (births) of a reduced matrix on its open classes (born, no pivot): owner (B * K,)
    and the reduced columns as entries (seg, coords), cloud (G,) of every column, open_ (B, K). The open classes of a
    cloud are its bits 0, 1, ... in the order of the coordinates. Returns the word (B * K,) of every coordinate: its
    class modulo the columns, which is unique as every other coordinate is a pivot. A pivot k of column R is the sum of
    the other entries of R, all below k: solved in rounds as long as the longest such chain.
    '''
    B, K = open_.shape
    G, dev = cloud.shape[0], cloud.device
    bit = torch.cumsum(open_.long(), dim=1) - 1
    word = torch.where(open_, torch.ones_like(bit) << bit.clamp(min=0), 0).view(-1)
    nb = int(open_.sum(dim=1).max())
    k = cloud[seg] * K + coords                                    # the entries as global coordinates
    pivot = torch.full((G,), -1, dtype=torch.long, device=dev)
    has = torch.nonzero(owner < G)[:, 0]
    pivot[owner[has]] = has
    below = k != pivot[seg]
    target, src = pivot[seg][below], k[below]
    if target.numel() == 0:
        return word, nb
    while True:                                                    # Jacobi rounds (2 on 100,000 points of a noisy sphere)
        new = word.clone()
        new[has] = _xor_segments(target, word[src], B * K, nb)[has]
        if torch.equal(new, word):
            return word, nb
        word = new


def _deaths_alive(a: torch.Tensor, c: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor, ck: torch.Tensor, gens: torch.Tensor,
                  segment: int | None = None, killers: bool = False):
    '''
    The pairs of `h1_pairs` from its tables: a, c (B, E + 1) the ranks of u w0 and w0 v of the edge of
    every rank (0: empty lune); the births, sorted, as clouds cb, ranks cr and positions ck within
    their cloud; gens (G, 4) the generators as (cloud, rank of uv, rank of uw, rank of wv), G > 0.
    Returns, for every pair, the cloud, the position of the birth within the cloud and the rank of
    the death; with `killers`, also the index in `gens` of the generator of every death (the negative triangles of
    `h2_pairs`).

    Every vector is kept modulo the classes that have died (`_f2.Alive`), as a row of sorted
    coordinates of any length: no width to choose, no overflow. In the coordinates of all births,
    dead or alive, with one pivot cleared per addition (`_deaths_packed`), a late generator of a filtration over many
    scales holds the births along a long path, nearly all of them long dead, and is reduced through
    them one by one: on the sparse Rips filtration of 20,000 points of a torus one column needs
    2,131 additions in a row, where H1 at that scale has two classes; and packed bits over all
    births took 19 GB on a radius graph of 200,000 points. Here a step clears every owned
    coordinate of a column at once, and the generators are taken in segments of
    `_tuning.CLIQUE_SEGMENT` between which the dead coordinates are replaced. Substituting below the
    pivot does not change the pivot, so the pairs are those of the reference (tested). Coordinates
    and rows are numbered over the whole batch, so graphs of a batch, and components of one graph,
    never meet.
    '''
    B, span = a.shape
    by_rank = torch.argsort(cr, stable=True)                       # coordinates by rank: within a cloud a later birth is a larger coordinate
    kb, kr, kk = cb[by_rank], cr[by_rank], ck[by_rank]
    by_gen = torch.argsort(gens[:, 1], stable=True)
    gens = gens[by_gen]                                            # generators by rank: the order of the reduction within every cloud
    bar = torch.arange(B, device=a.device)[:, None]
    state = Alive(B * span, kb * span + kr)
    state.lune, state.sa, state.sc = (a > 0).reshape(-1), (bar * span + a).reshape(-1), (bar * span + c).reshape(-1)
    coord, at = state.advance(*(gens[:, 0] * span + gens[:, col] for col in (1, 2, 3)), segment or _tuning.CLIQUE_SEGMENT)
    if killers:
        return kb[coord], kk[coord], gens[at, 1], by_gen[at]
    return kb[coord], kk[coord], gens[at, 1]


def _reach(a: torch.Tensor, c: torch.Tensor, gens: torch.Tensor):
    '''
    The rows (cloud, rank) that the generators need (a mask (B, E + 1)), through rho(uv) = rho(u w0)
    + rho(w0 v): on attention-like graphs 11-52% of the edges. Only the births among them get a
    coordinate: a birth that is in no relation is never a pivot and never dies (8.8-46.5% of the
    births are reached there).
    '''
    need = torch.zeros(a.shape, dtype=torch.bool, device=a.device)
    for col in (1, 2, 3):
        need[gens[:, 0], gens[:, col]] = True
    front = need.clone()
    while bool(front.any()):
        fb, fr = torch.nonzero(front & (a > 0), as_tuple=True)
        nxt = torch.zeros_like(need)
        nxt[fb, a[fb, fr]] = True
        nxt[fb, c[fb, fr]] = True
        front = nxt & ~need
        need |= nxt
    need[:, 0] = False
    return need


def _deaths_packed(a: torch.Tensor, c: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor, ck: torch.Tensor, gens: torch.Tensor,
                   fit: bool = False):
    '''
    The pairs of `h1_pairs` from its tables: a, c (B, E + 1) the ranks of u w0 and w0 v of the edge of
    every rank (0: empty lune); the births, sorted, as clouds cb, ranks cr and positions ck within
    their cloud; gens (G, 4) the generators as (cloud, rank of uv, rank of uw, rank of wv), G > 0.
    Returns, for every pair, the cloud, the position of the birth within the cloud and the rank of
    the death. Coordinates are the reached births of the whole filtration, vectors are packed bits,
    reduced pivot by pivot; with `fit`, None when those would not fit (`_f2.packed_fits`). The kernel's only
    algebra until 2026-11-20; kept for graphs with few generators, where a step of `_deaths_alive`
    costs more than it saves (`_tuning.CLIQUE_ALIVE_MIN_GENERATORS`). Same pairs (tested).
    '''
    B, E = a.shape[0], a.shape[1] - 1
    dev = a.device
    empty = cb[:0]
    need = _reach(a, c, gens)
    reached = need[cb, cr]                                         # births with a coordinate
    kb, kr, kk = cb[reached], cr[reached], ck[reached]
    Kc = torch.bincount(kb, minlength=B)
    Kcmax = int(Kc.max()) if kb.numel() else 0
    if Kcmax == 0:
        return empty, empty, empty
    coord = torch.arange(kb.shape[0], device=dev) - (torch.cumsum(Kc, 0) - Kc)[kb]    # coordinate, in the order of the births
    slot = torch.zeros((B, E + 1), dtype=torch.long, device=dev)   # row of the label table of every rank, 0: the zero row
    rb, rr = torch.nonzero(need, as_tuple=True)
    if fit and not packed_fits(Kcmax, rb.shape[0] + 1 + gens.shape[0], dev):
        return None
    rr_order = torch.argsort(rr, stable=True)                      # rows in increasing rank: earlier rows come first
    rb, rr = rb[rr_order], rr[rr_order]
    slot[rb, rr] = torch.arange(1, rb.shape[0] + 1, device=dev)

    # labels: a unit vector at a reached birth, zero on the other edges of the relative
    # neighbourhood graph, rho(u w0) + rho(w0 v) elsewhere; a row needs earlier rows only.
    # generators rho(uv) + rho(uw) + rho(wv), by rank of uv, and their reduction
    gens = gens[torch.argsort(gens[:, 0] * (E + 1) + gens[:, 1], stable=True)]
    gb, gr = gens[:, 0], gens[:, 1]
    lune_row = a[rb, rr] > 0
    rows = torch.nonzero(lune_row)[:, 0] + 1                       # table rows of reached edges with a lune
    src_a, src_c = slot[rb[rows - 1], a[rb[rows - 1], rr[rows - 1]]], slot[rb[rows - 1], c[rb[rows - 1], rr[rows - 1]]]
    F = Packed(Kcmax, dev)
    L = F.zeros(rb.shape[0] + 1)
    L[slot[kb, kr]] = F.units(coord)
    step = max(1, _tuning.LABEL_BLOCK // L.shape[1])
    for i in range(0, rows.shape[0], step):
        while True:
            new = F.add(L[src_a[i:i + step]], L[src_c[i:i + step]])
            if torch.equal(new, L[rows[i:i + step]]):
                break
            L[rows[i:i + step]] = new
    vecs = F.add(F.add(L[slot[gb, gr]], L[slot[gb, gens[:, 2]]]), L[slot[gb, gens[:, 3]]])
    del L
    owner = F.reduce(vecs, gb, B, Kcmax)
    hit = torch.nonzero(owner < vecs.shape[0])[:, 0]
    pb, pc = hit // Kcmax, hit % Kcmax
    # coordinate pc of cloud pb is the birth kk of that cloud with this coordinate
    position = torch.full((B, Kcmax), -1, dtype=torch.long, device=dev)
    position[kb, coord] = kk
    return pb, position[pb, pc], gr[owner[hit]]


def radius_bars(x: torch.Tensor, r: float, dim: int = 1, essential: float | None = None):
    '''
    Bars of the Vietoris-Rips filtration of one cloud x (n, d) up to the scale r, in dimension 0, 1
    or 2, differentiable with respect to x, without the n x n matrix: the edges of length at most r
    (`sparse.radius_graph`), then `sparse.h0_pairs`, `h1_pairs` or `h2_pairs`. The bars that end by r are exactly
    those of the whole filtration; the same bars as `bars.cloud_bars(x[None], dim, threshold=r)`,
    for clouds that the dense kernels cannot hold. The cost follows the number of edges, so r is to
    be a few times the spacing of the points; for every scale at once see `sparse_rips`.

    Returns bars (P, 2) of [birth, death]: of positive length in dimensions 1 and 2, the bars [0, death] of
    the spanning forest in dimension 0 (length zero for copies of a point). A class
    that does not end by r (a component, or a cycle that no triangle of edges up to r fills) is
    left out for essential = None, and is a bar [birth, essential] for a number (for instance r).
    '''
    require(dim in (0, 1, 2), "Only dimensions 0, 1 and 2 are implemented for graphs")
    n = x.shape[0]
    with torch.no_grad():
        edges, values = radius_graph(x, r)
        if dim == 0:
            _, death, mask, alive = h0_pairs(edges[None], values[None], torch.zeros((1, n), dtype=values.dtype, device=x.device))
            death, births = death[0][mask[0]], int(alive.sum()) - 1               # one component is the class that never ends
        else:
            birth, death, mask, alive = (h1_pairs if dim == 1 else h2_pairs)(edges[None], values[None], n)
            open_birth = birth[0][alive[0]]
            birth, death = birth[0][mask[0]], death[0][mask[0]]
            keep = values[death] > values[birth]
            birth, death = birth[keep], death[keep]
    end = pair_distances(x[None], edges[death][None])[0]
    start = torch.zeros_like(end) if dim == 0 else pair_distances(x[None], edges[birth][None])[0]
    bars = torch.stack((start, end), dim=1)
    if essential is None:
        return bars
    start = torch.zeros(births, dtype=end.dtype, device=x.device) if dim == 0 else pair_distances(x[None], edges[open_birth][None])[0]
    return torch.cat((bars, torch.stack((start, torch.full_like(start, essential)), dim=1)))


def top_k_graph(D: torch.Tensor, k: int):
    '''
    The graph of the k smallest dissimilarities of every row of a batch D (B, n, n) (for an
    attention map, d = 1 - max(W, W^T): the k strongest weights), as padded edge lists for
    `h1_pairs`, and its certified threshold: the smallest dissimilarity of an edge left out.
    Every edge below it is in the graph, so the bars of the graph that die below it are exactly
    those of the full matrix, and the classes born below it are those of the full matrix
    (Corollary 3 of notes/correctness.pdf). Raise k until the certificate covers what is needed.

    Returns edges (B, n k, 2), values (B, n k) with inf on duplicates and padding, certified (B,).
    '''
    B, n, _ = D.shape
    dev = D.device
    k = min(k, n - 1)
    D = torch.where(D.isnan(), float("inf"), D)                    # NaN is +inf (user, 2026-12-07)
    off = D + torch.diag(torch.full((n,), float("inf"), dtype=D.dtype, device=dev))
    near = off.topk(k, dim=2, largest=False).indices               # (B, n, k)
    a = torch.arange(n, device=dev)[None, :, None].expand(B, n, k).reshape(B, -1)
    b = near.reshape(B, -1)
    edges = torch.stack((torch.minimum(a, b), torch.maximum(a, b)), dim=-1)
    key = edges[..., 0] * n + edges[..., 1]
    key, order = torch.sort(key, dim=1, stable=True)
    edges = edges.gather(1, order[..., None].expand(-1, -1, 2))
    first = torch.ones_like(key, dtype=torch.bool)
    first[:, 1:] = key[:, 1:] != key[:, :-1]                       # one copy of every edge
    bar = torch.arange(B, device=dev)[:, None]
    values = torch.where(first, D[bar, edges[..., 0], edges[..., 1]], torch.full_like(key, float("inf"), dtype=D.dtype))
    kept = torch.zeros((B, n, n), dtype=torch.bool, device=dev)
    kept[bar, edges[..., 0], edges[..., 1]] = True
    kept = kept | kept.transpose(1, 2) | torch.eye(n, dtype=torch.bool, device=dev)
    certified = torch.where(kept, torch.full_like(D, float("inf")), D).flatten(1).amin(dim=1)
    return edges, values, certified
