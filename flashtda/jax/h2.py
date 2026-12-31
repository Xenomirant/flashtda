'''
Vietoris-Rips H2 pairs of positive persistence in JAX, jit, grad and vmap compatible.
Kernel. See `flashtda.torch.h2` for the derivation and the layout: a triangle is addressed by
the rank r of its longest edge and its third vertex w, the labels are a table over (r, w) of
packed bits (uint32 words) with a zero row for r = 0.

Shapes are static. The caller gives the bounds `max_pairs` on the number of critical triangles
and `max_generators` on the number of tetrahedra that may give a relation, and receives the flag
`overflow`, which is True when one of them was too small (the result is then not valid).
`h2_sizes` gives the exact sizes of a cloud, see `flashtda.jax.bounds`.

The lune graphs, n^2 entries per edge, are formed in blocks of ranks and never kept. Edges beyond
the enclosing radius give neither births nor relations.
'''
import jax
import jax.numpy as jnp
import numpy as np

from . import _tuning
from .mst import _mst_boruvka
from ._f2 import nonzero, prefix, reduce, reduce_blocks, select
from .._checks import require

i32 = jnp.int32


def _forests(G, lune):
    '''
    Spanning forests of the graphs G (m, n, n) on the vertex sets lune (m, n) by propagation of
    the smallest vertex of a component: label[w] is that vertex (n outside the vertex set), and
    parent[w] is a neighbour that received this label before w did, so the parents form a forest
    rooted at the smallest vertices.
    '''
    n = lune.shape[-1]
    dtype = jnp.uint8 if n < 255 else jnp.int16
    big = jnp.asarray(n, dtype)

    def body(state):
        label, when, step, _ = state
        best = jnp.min(jnp.where(G, label[:, None, :], big), axis=2)
        better = best < label
        return jnp.where(better, best, label), jnp.where(better, step, when), step + 1, jnp.any(better)

    label = jnp.where(lune, jnp.arange(n, dtype=i32), n).astype(dtype)
    # `when` is the step at which a vertex received its final label, at most n
    label, when = jax.lax.while_loop(lambda state: state[3], body, (label, jnp.zeros_like(label), jnp.ones((), dtype), jnp.array(True)))[:2]
    same = G & (label[:, None, :] == label[:, :, None])
    parent = jnp.argmin(jnp.where(same, when[:, None, :], big), axis=2)     # a neighbour that had the label earlier
    return label.astype(i32), parent.astype(i32)


def _ranks(D, limit=None):
    '''Ends eu, ev of the edge of rank r = index + 1, the rank matrix R, and the rank of the last edge
    not longer than the enclosing radius (no pair has an end beyond it, Corollary 4).'''
    n = D.shape[0]
    # Rows are indexed by rank * n + vertex even with compressed labels.
    require((n * (n - 1) // 2 + 1) * n < 2 ** 31,
            "dense JAX H2 supports at most 1625 points with int32 row indices")
    iu = np.triu_indices(n, 1)
    m = iu[0].size
    length = D[iu]
    order = jnp.argsort(length, stable=True)
    eu, ev = jnp.asarray(iu[0], i32)[order], jnp.asarray(iu[1], i32)[order]
    R = jnp.zeros((n, n), i32).at[eu, ev].set(jnp.arange(1, m + 1, dtype=i32))
    cut = jnp.sum(length <= jnp.min(jnp.max(D, axis=1)), dtype=i32)
    return eu, ev, R + R.T, cut if limit is None else jnp.minimum(cut, limit)      # limit: the ranks an early stop looks at


def _graphs(R, eu, ev, e):
    '''Lunes (s, n) and lune graphs (s, n, n) of the edges of ranks e + 1.'''
    n = R.shape[0]
    rank = e + 1
    lune = jnp.maximum(R[eu[e]], R[ev[e]]) < rank[:, None]
    G = lune[:, :, None] & lune[:, None, :] & (R[None] < rank[:, None, None]) & ~jnp.eye(n, dtype=bool)
    return lune, G


def _step(n, m):
    '''Ranks per block, so that the lune graphs of a block have at most `_tuning.CHUNK` entries.'''
    return min(m, max(1, _tuning.CHUNK // (n * n)))


def _ranks_of(mask, size: int):
    '''The positions of the True entries of `mask` (m,) in increasing order, padded with `size`
    beyond their number, and their number: blocks of a while_loop then take the listed ranks only.'''
    idx, count = nonzero(mask, mask.shape[0])
    return jnp.where(jnp.arange(mask.shape[0]) < count, idx, size), count


def _forest(D, limit=None):
    '''
    Tables over the ranks r = 1..m of a distance matrix D (n, n), n >= 4: ends eu, ev, the rank
    matrix R, the rank of the enclosing radius, the parents in the spanning forests of the lune
    graphs (m, n), the roots (m, n), the lunes (m, n), whether the lune graph has an apex (m,),
    and the critical triangles (m, n).

    A lune graph with an apex, a vertex joined to all others, gets the star at the apex as its
    forest: then no tetrahedron of the edge gives a relation (Lemma 8). Most lune graphs have one
    (Gaussian 256 points: 85%), so the `_tuning.APEX` deepest vertices of every lune are tried
    first on tables over (rank, vertex), without the graph, as in PyTorch. Only the edges left
    within the enclosing radius get their lune graph (n^2 entries each), in blocks taken from
    the list of their ranks. Edges beyond the enclosing radius give neither births nor relations.
    '''
    n = D.shape[0]
    eu, ev, R, cut = _ranks(D, limit)
    m = eu.shape[0]
    ar = jnp.arange(n, dtype=i32)
    tries = min(_tuning.APEX, n)
    step = min(m, max(1, _tuning.CHUNK // (n * tries)))

    def deepest(_, first):
        e = jnp.minimum(first + jnp.arange(step, dtype=i32), m - 1)
        rank = (e + 1)[:, None]
        X = jnp.maximum(R[eu[e]], R[ev[e]])
        lune = X < rank
        deep = jax.lax.top_k(-X, tries)[1].astype(i32)            # (step, tries), the deepest vertices first
        # a deep vertex is an apex when it is in the lune and joined to every lune vertex by an edge shorter than uv
        cone = jnp.take_along_axis(lune, deep, 1) & jnp.all((R[deep] < rank[:, :, None]) | ~lune[:, None, :], axis=2)
        return None, (lune, jnp.where(jnp.any(cone, axis=1), jnp.take_along_axis(deep, jnp.argmax(cone, axis=1)[:, None], 1)[:, 0], n))

    lune, apex = (t.reshape((-1,) + t.shape[2:])[:m] for t in jax.lax.scan(deepest, None, jnp.arange(0, m, step, dtype=i32))[1])
    star = apex < n
    label = jnp.where(lune, apex[:, None], n)                      # star forests; the other edges are overwritten below
    parent = jnp.broadcast_to(apex[:, None], (m, n)).astype(i32)
    left, count = _ranks_of(jnp.any(lune, axis=1) & ~star & (jnp.arange(m) < cut), m)
    gstep = _step(n, m)
    left = jnp.pad(left, (0, gstep), constant_values=m)

    def graphs(state):
        i, label, parent, star = state
        e = jax.lax.dynamic_slice(left, (i,), (gstep,))            # ranks - 1, m on the padding
        lune_e, G = _graphs(R, eu, ev, jnp.minimum(e, m - 1))
        lab, par = _forests(G, lune_e)
        cone = lune_e & jnp.all(G | ~lune_e[:, None, :] | jnp.eye(n, dtype=bool), axis=2)
        has, top = jnp.any(cone, axis=1), jnp.argmax(cone, axis=1).astype(i32)
        lab = jnp.where(has[:, None], jnp.where(lune_e, top[:, None], n), lab)
        par = jnp.where(has[:, None], top[:, None], par)
        return (i + gstep, label.at[e].set(lab, mode="drop"), parent.at[e].set(par, mode="drop"),
                star.at[e].set(has, mode="drop"))

    _, label, parent, star = jax.lax.while_loop(lambda state: state[0] < count, graphs, (jnp.zeros((), i32), label, parent, star))
    root = lune & (label == ar)
    crit = root & (ar != jnp.min(label, axis=1)[:, None]) & (jnp.arange(1, m + 1) <= cut)[:, None]    # roots outside the first component
    return eu, ev, R, cut, parent, root, lune, star, crit


def _tetrahedra(D, size: int, chunk: int | None = None, limit=None):
    '''
    The tables of `_forest` and the first `size` tetrahedra uvwx that may give a relation, as
    (rank - 1 of uv, w, x) in the order of the ranks, with their number: wx an edge of a lune
    graph outside its forest, no apex, and wx passes the lune rule (Lemma 7): its own lune does
    not meet the lune of uv. No labels are needed to list them. `chunk`: the entries of a block of
    lune graphs and of a piece of candidates (`_tuning.CHUNK` for one cloud; a batch under vmap pays
    for the whole of it for every cloud, so the wrappers divide it by the clouds taken at a time).
    '''
    chunk = _tuning.CHUNK if chunk is None else chunk
    n = D.shape[0]
    eu, ev, R, cut, parent, root, lune, star, crit = tables = _forest(D, limit)
    m = eu.shape[0]
    tail = lune & ~root
    ar = jnp.arange(n, dtype=i32)
    # tested first on the `_tuning.H2_NEAR` vertices y deepest in the lune of wx, which do not
    # depend on uv (`deep` is n, outside every lune, where wx has fewer such y), and on all y for
    # the tetrahedra that pass
    low, deep = jax.lax.top_k(-jnp.maximum(R[:, None, :], R[None, :, :]), min(_tuning.H2_NEAR, n))
    deep = jnp.where(-low < R[:, :, None], deep, n)
    inside = jnp.pad(lune, ((0, 0), (0, 1)))                       # (m, n + 1)
    step = min(m, max(1, chunk // (n * n)))
    piece = max(1, min(chunk // n, step * (n * (n - 1) // 2)))    # candidates tested on all y at a time: no more than a block holds
    slots = jnp.arange(piece, dtype=i32)
    # only edges without an apex and within the enclosing radius can give relations: blocks of their ranks
    listed_ranks, number = _ranks_of(jnp.any(lune, axis=1) & ~star & (jnp.arange(m) < cut), m)
    listed_ranks = jnp.pad(listed_ranks, (0, step), constant_values=m)

    def block(state):
        b, tets, count = state
        e = jax.lax.dynamic_slice(listed_ranks, (b,), (step,))
        valid = e < m
        e = jnp.minimum(e, m - 1)
        p, t = parent[e], tail[e] & valid[:, None]
        _, G = _graphs(R, eu, ev, e)
        forest = t[:, :, None] & (p[:, :, None] == ar)
        cand = jnp.triu(G & ~forest & ~jnp.swapaxes(forest, 1, 2), 1)
        cand &= valid[:, None, None]
        near = inside[e]
        for j in range(deep.shape[2]):
            cand &= ~near[:, deep[:, :, j]]
        words, ones, total = prefix(cand)                          # listed in pieces: the cost follows what is found
        found = total[-1]

        def form(state):
            i, tets, count = state
            idx = select(words, ones, total, i + slots)
            gr, gw, gx = e[idx // (n * n)], idx // n % n, idx % n
            top = R[gw, gx][:, None]
            covered = jnp.any(lune[gr] & (R[gw] < top) & (R[gx] < top), axis=1)
            keep = (i + slots < found) & ~covered
            at = jnp.where(keep, count + jnp.cumsum(keep) - 1, size)       # beyond the end: dropped
            tets = tets.at[at].set(jnp.stack((gr, gw, gx), axis=1), mode="drop")
            return i + piece, tets, count + jnp.sum(keep, dtype=i32)

        _, tets, count = jax.lax.while_loop(lambda state: state[0] < found, form, (jnp.zeros((), i32), tets, count))
        return b + step, tets, count

    state = (jnp.zeros((), i32), jnp.zeros((size, 3), i32), jnp.zeros((), i32))
    _, tets, count = jax.lax.while_loop(lambda state: state[0] < number, block, state)
    return tables, tets, count


def _triangle(R, a, c, d):
    '''Table position (rank of the longest edge, third vertex) of the triangles acd.'''
    ac, ad, cd = R[a, c], R[a, d], R[c, d]
    top = jnp.maximum(ac, jnp.maximum(ad, cd))
    return top, jnp.where(top == ac, d, jnp.where(top == ad, c, a))


def _faces(tables, tets):
    '''Rows (rank * n + vertex) of the four faces uvw, uvx, uwx, vwx of the tetrahedra uvwx.'''
    eu, ev, R = tables[:3]
    n = R.shape[0]
    gr, gw, gx = tets[:, 0], tets[:, 1], tets[:, 2]
    t1, t2 = _triangle(R, eu[gr], gw, gx), _triangle(R, ev[gr], gw, gx)
    return (gr + 1) * n + gw, (gr + 1) * n + gx, t1[0] * n + t1[1], t2[0] * n + t2[1]


def _sources(tables, q):
    '''The three rows that the tails q (rows rank * n + vertex) are the sum of: rho(uvw) = rho(uvp) + rho(uwp) + rho(vwp), p = p(w).'''
    eu, ev, R, parent = tables[0], tables[1], tables[2], tables[4]
    n = R.shape[0]
    r, w = q // n, q % n
    e = jnp.maximum(r - 1, 0)
    p = parent[e, w]
    t1, t2 = _triangle(R, eu[e], w, p), _triangle(R, ev[e], w, p)
    return r * n + p, t1[0] * n + t1[1], t2[0] * n + t2[1]


def _reached(tables, tets, count):
    '''The rows of the label table (a mask over (m + 1) n) that the listed relations need: their
    faces and, through the formula of the tails, the rows these need.'''
    R, root, lune = tables[2], tables[5], tables[6]
    n = R.shape[0]
    # row r * n + w, rank 0 first; only ranks within the radius cut: the forests of the edges beyond it are
    # not formed (their parents are placeholders), and no relation needs them
    within = (jnp.arange(1, lune.shape[0] + 1) <= tables[3])[:, None]
    tail = jnp.pad((lune & ~root & within).reshape(-1), (n, 0))
    ok = jnp.arange(tets.shape[0]) < count
    need = jnp.zeros(tail.shape[0], bool)
    for q in _faces(tables, tets):
        need = need.at[jnp.where(ok, q, need.shape[0])].set(True, mode="drop")
    rows = jnp.arange(tail.shape[0], dtype=i32)
    sources = _sources(tables, rows)

    def grow(state):
        need, _ = state
        via = need & tail
        more = need
        for q in sources:
            more = more.at[jnp.where(via, q, need.shape[0])].set(True, mode="drop")      # masked writes dropped
        return more, jnp.any(more != need)

    need = jax.lax.while_loop(lambda state: state[1], grow, (need, jnp.array(True)))[0]
    return need & (rows >= n)                                      # rank 0 is the zero row


def _pairs(tables, tets, count, need, max_pairs: int, max_rows: int, killers=0):
    '''
    Pairs from the forest tables, the listed tetrahedra and the needed rows: labels rho for the
    first `max_rows` needed rows, the relations rho(boundary) of the tetrahedra, their reduction.
    `killers`: the critical triangles that kill a class of H1 (never pivots), when the tables cover
    every rank up to the enclosing radius: the reduction stops once the others own a pivot.
    Returns birth, death, mask, overflow as `rips_h2_pairs`, and whether a class has no death (under a
    limit of the ranks: the limit was too early).
    '''
    eu, ev, R, cut, parent, root, lune, star, crit = tables
    n = R.shape[0]
    m = eu.shape[0]
    flat, K = nonzero(crit, max_pairs)
    cr = flat // n                                                 # rank - 1 of the critical triangles
    k = jnp.arange(max_pairs, dtype=i32)
    W = (max_pairs + 31) // 32
    q, rows = nonzero(need, max_rows)                              # needed rows, by rank and vertex
    live = jnp.arange(max_rows) < rows
    row_of = jnp.zeros((m + 1) * n, i32).at[jnp.where(live, q, (m + 1) * n)].set(jnp.arange(1, max_rows + 1, dtype=i32), mode="drop").at[0].set(0)
    bit = jnp.where((k < K) & need[flat + n], jnp.uint32(1) << (k % 32).astype(jnp.uint32), jnp.uint32(0))
    L = jnp.zeros((max_rows + 1, W), jnp.uint32).at[row_of[flat + n], k // 32].add(bit)
    tail = jnp.pad((lune & ~root & (jnp.arange(1, m + 1) <= cut)[:, None]).reshape(-1), (n, 0))    # ranks within the radius cut:
    # beyond it the forests are not formed, and a row given every (rank, vertex) would follow placeholder parents (a cycle)
    has = live & tail[q]
    s0, s1, s2 = (row_of[t] for t in _sources(tables, q))
    # The rows are updated in windows of whole ranks, in increasing order. A tail needs rows of
    # smaller rank, final from the windows before, and its parent of the same rank, in the window
    # (a window must not end inside a rank: a row could then precede its parent's window and
    # keep a wrong value). A rank has at most n rows, so a window of more rows always advances
    step = max(n + 1, min(max_rows, _tuning.CHUNK // W))
    rank = jnp.where(live, q // n, jnp.iinfo(i32).max)

    def window(state):
        start, L = state
        nxt = jnp.minimum(start + step, rows)
        end = jnp.where(nxt >= rows, rows, jnp.searchsorted(rank, rank[jnp.minimum(nxt, max_rows - 1)]).astype(i32))
        i = jnp.minimum(start + jnp.arange(step, dtype=i32), max_rows - 1)
        active = has[i] & (i >= start) & (i < end)                 # a function of i: clipped repeats agree

        def update(state):
            L = state[0]
            new = jnp.where(active[:, None], L[s0[i]] ^ L[s1[i]] ^ L[s2[i]], L[i + 1])
            return L.at[i + 1].set(new), jnp.any(new != L[i + 1])

        return end, jax.lax.while_loop(lambda state: state[1], update, (L, jnp.array(True)))[0]

    L = jax.lax.while_loop(lambda state: state[0] < rows, window, (jnp.zeros((), i32), L))[1]
    G = tets.shape[0]
    size = max(1, _tuning.CHUNK // W)

    def relations(start):
        i = start + jnp.arange(min(size, G), dtype=i32)
        t = tets[jnp.minimum(i, G - 1)]
        vecs = jnp.zeros((t.shape[0], W), jnp.uint32)
        for f in _faces(tables, t):
            vecs = vecs ^ L[row_of[f]]
        return jnp.where((i < count)[:, None], vecs, jnp.uint32(0)), t[:, 0] + 1

    # 3. pairing: the column with pivot k is the death of the k-th critical triangle; zero
    # relations and the rows beyond the number of tetrahedra are zero columns. The relations
    # are formed and reduced a block at a time when they are more than one block
    if G <= size:
        found = reduce(*relations(jnp.zeros((), i32)), max_pairs)    # rank of the death, 0 without a death
    else:
        found = reduce_blocks(relations, jnp.minimum(count, G), size, W, max_pairs, jnp.minimum(K - killers, max_pairs))
    mask = (k < K) & (found > cr + 1)                              # positive persistence
    birth = jnp.where(mask[:, None], jnp.stack((eu[cr], ev[cr]), axis=1), 0)
    death = jnp.where(mask[:, None], jnp.stack((eu[found - 1], ev[found - 1]), axis=1), 0)
    return birth, death, mask, (K > max_pairs) | (count > tets.shape[0]) | (rows > max_rows), jnp.any((k < K) & (found == 0))


def _degree1_births(tables):
    '''The births of degree 1 (edges with an empty lune within the radius cut, outside the minimum
    spanning tree) as a mask over the ranks 1..m.'''
    eu, ev, R, cut, lune = tables[0], tables[1], tables[2], tables[3], tables[6]
    m = eu.shape[0]
    tree = _mst_boruvka(R)
    in_tree = jnp.zeros(m + 1, bool).at[R[tree[:, 0], tree[:, 1]]].set(True)[1:]
    return ~jnp.any(lune, axis=1) & (jnp.arange(1, m + 1) <= cut) & ~in_tree


def _compress(tables, max_births: int, max_pairs: int):
    '''
    The tables with the critical triangles that kill classes of H1 left out of `crit` (Lemma 10 of
    notes/correctness.pdf: they are never pivots; about 40% of the critical triangles), and the
    number of the critical triangles left. They are found by the reduction in degree 1 of the same
    matching: an edge with a lune is matched with the triangle on the smallest vertex w1 of its lune,
    lam(uv) = lam(u w1) + lam(w1 v), the births of degree 1 are the coordinates, and a critical
    triangle kills a class when lam of its boundary is nonzero after the reduction by the triangles
    before it, i.e. when its column owns a pivot. As in `flashtda.torch.h2`.
    '''
    eu, ev, R, cut, parent, root, lune, star, crit = tables
    m, n = lune.shape
    br, K1 = nonzero(_degree1_births(tables), max_births)          # ranks - 1 of the coordinates
    q = jnp.arange(max_births, dtype=i32)
    W1 = (max_births + 31) // 32
    bit = jnp.where(q < K1, jnp.uint32(1) << (q % 32).astype(jnp.uint32), jnp.uint32(0))
    lam = jnp.zeros((m + 1, W1), jnp.uint32).at[jnp.where(q < K1, br + 1, m + 1), q // 32].add(bit, mode="drop")
    has = jnp.pad(jnp.any(lune, axis=1) & (jnp.arange(1, m + 1) <= cut), (1, 0))
    w1 = jnp.pad(jnp.argmax(lune, axis=1).astype(i32), (1, 0))     # the smallest vertex of every lune
    e = jnp.pad(jnp.arange(m, dtype=i32), (1, 0))
    a, c = R[eu[e], w1], R[ev[e], w1]
    step = min(m + 1, max(1, _tuning.CHUNK // W1))

    def block(first, lam):                                         # a row needs rows of smaller rank only
        row = jnp.minimum(first + jnp.arange(step, dtype=i32), m)

        def update(state):
            lam = state[0]
            new = jnp.where(has[row, None], lam[a[row]] ^ lam[c[row]], lam[row])
            return lam.at[row].set(new), jnp.any(new != lam[row])

        return jax.lax.while_loop(lambda state: state[1], update, (lam, jnp.array(True)))[0]

    lam = jax.lax.fori_loop(0, -(-(m + 1) // step), lambda t, lam: block(t * step, lam), lam)
    flat, K = nonzero(crit, max_pairs)                             # by rank and vertex: the order of the reduction
    k = jnp.arange(max_pairs, dtype=i32)
    cr, cw = flat // n, flat % n
    vecs = lam[cr + 1] ^ lam[R[eu[cr], cw]] ^ lam[R[ev[cr], cw]]
    vecs = jnp.where((k < K)[:, None], vecs, jnp.uint32(0))
    owner = reduce(vecs, k + 1, max_births)                        # column + 1 that owns every coordinate, 0 for none
    kills = jnp.zeros(max_pairs + 1, bool).at[owner].set(True)[1:] & (k < K)
    killed = jnp.zeros(m * n, bool).at[jnp.where(kills, flat, m * n)].set(True, mode="drop").reshape(m, n)
    crit = crit & ~killed
    overflow = (K1 > max_births) | (K > max_pairs)
    return (eu, ev, R, cut, parent, root, lune, star, crit), jnp.sum(crit, dtype=i32), overflow


def h2_compress(tables, max_births: int, max_pairs: int):
    '''Between the two stages of the wrappers: the tables of `h2_tables` with the critical triangles
    that kill classes of H1 left out (`_compress`), their number, and the overflow flag.'''
    return _compress(tables, max_births, max_pairs)


def h2_critical(D):
    '''Number of critical triangles of a distance matrix D (n, n), the smallest valid `max_pairs`. int32 scalar.'''
    if D.shape[0] < 4:
        return jnp.zeros((), i32)
    return jnp.sum(_forest(jax.lax.stop_gradient(D))[8], dtype=i32)


def h2_last(D):
    '''The rank of the last edge with a critical triangle of a distance matrix D (n, n) (0: none): every class of
    degree 2 is born by then. The forests of all ranks, without the tetrahedra.'''
    crit = _forest(jax.lax.stop_gradient(D))[8]
    return jnp.max(jnp.where(jnp.any(crit, axis=1), jnp.arange(1, crit.shape[0] + 1, dtype=i32), 0))


def h2_sizes(D, limit=None):
    '''
    Smallest valid `max_pairs` and `max_generators` of `rips_h2_pairs` for a distance matrix D
    (n, n): the number of critical triangles and the number of tetrahedra that may give a
    relation. int32 scalars.
    '''
    if D.shape[0] < 4:
        return jnp.zeros((), i32), jnp.zeros((), i32)
    tables, _, count = _tetrahedra(jax.lax.stop_gradient(D), 0, None, limit)
    return jnp.sum(tables[8], dtype=i32), count


def h2_tables(D, max_generators: int, chunk: int | None = None, limit=None):
    '''First stage of `rips_h2_pairs` for the eager wrappers: forest tables, listed tetrahedra and
    the needed label rows, with the numbers of these rows, of the births of degree 1 and of the
    critical triangles (the static sizes of `h2_compress` and of the second stage).'''
    tables, tets, count = _tetrahedra(jax.lax.stop_gradient(D), max_generators, chunk, limit)
    need = _reached(tables, tets, count)
    return (tables, tets, count, need, jnp.sum(need, dtype=i32), jnp.sum(_degree1_births(tables), dtype=i32),
            jnp.sum(tables[8], dtype=i32))


def h2_pairs_from_tables(tables, tets, count, need, max_pairs: int, max_rows: int):
    '''Second stage: `rips_h2_pairs` from the result of `h2_tables`, with max_rows >= the needed rows; a fifth
    output tells whether a class has no death (the tables were formed under a limit that was too early).'''
    return _pairs(tables, tets, count, need, max_pairs, max_rows)


def rips_h2_pairs(D, max_pairs: int, max_generators: int, max_rows: int | None = None, chunk: int | None = None):
    '''
    Args:
    D: (n, n) symmetric dissimilarity matrix
    max_pairs: static bound on the number of critical triangles
    max_generators: static bound on the number of tetrahedra that may give a relation
    max_rows: static bound on the label rows the relations need (`bounds.calibrate_limits`).
    None: a row for every triangle (rank, vertex)
    chunk: entries of a block of the stage that lists the tetrahedra (`_tuning.CHUNK` by default,
    which is for one cloud; under `vmap` over a batch pass `bounds.calibrate_limits`' value)

    Returns:
    birth: (max_pairs, 2) int32 array, the longest edge of the birth triangle, ordered by birth
    death: (max_pairs, 2) int32 array, the longest edge of the death tetrahedron
    (the bar is [D[birth], D[death]])
    mask: (max_pairs,) bool array, True on the pairs of positive persistence (birth and death
    are zero elsewhere)
    overflow: bool scalar, True when a bound was too small

    The eager wrappers measure max_rows on the cloud itself (`h2_tables`,
    `h2_pairs_from_tables`); inside `jit` it is given, like the other bounds.
    '''
    D = jax.lax.stop_gradient(D)
    n = D.shape[0]
    if n < 4:
        zero = jnp.zeros((max_pairs, 2), i32)
        return zero, zero, jnp.zeros(max_pairs, bool), jnp.array(False)
    tables, tets, count = _tetrahedra(D, max_generators, chunk)
    m = tables[0].shape[0]
    # every class of H1 is born and dies by the enclosing radius, each killed by one critical triangle (Lemma 10)
    killers = jnp.sum(_degree1_births(tables), dtype=i32)
    if max_rows is None:
        return _pairs(tables, tets, count, jnp.arange((m + 1) * n) >= n, max_pairs, m * n, killers)[:4]    # every row
    return _pairs(tables, tets, count, _reached(tables, tets, count), max_pairs, min(max_rows, m * n), killers)[:4]
