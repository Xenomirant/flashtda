'''
Vietoris-Rips H1 pairs of positive persistence in JAX, jit, grad and vmap compatible.
Kernel. The algorithm is the retraction onto the relative neighbourhood graph, see
`flashtda.torch.h1` for the derivation and the layout: edges are addressed by their rank r = 1..m in
the order of lengths, tensors over triples (u, w, v) become tensors over (r, w), and the labels
are a table of packed bits (uint32 words) with one row per rank and a zero row for r = 0.

Shapes are static. The number of pairs K and the number of candidate generators depend on the
data, so the caller gives the bounds `max_pairs` and `max_generators` and receives the flag
`overflow`, which is True when one of them was too small (the result is then not valid).
Under `jax.jit` the bounds must be Python integers, for example
`jax.jit(lambda D: rips_h1_pairs(D, 64, 4096))`.

Choice of the bounds: `h1_sizes` gives the exact sizes of a cloud, see `flashtda.jax.bounds`.
'''
import jax
import jax.numpy as jnp
import numpy as np

from . import _tuning
from ._f2 import list_add, nonzero, prefix, reduce, reduce_lists, select
from .mst import _mst_boruvka

i32 = jnp.int32



def _ranks(D):
    '''
    Ends eu, ev of the edge of rank r = index + 1, the rank matrix R (0 on the diagonal), the
    rank of the last edge not longer than the enclosing radius min_v max_w D[v, w] (no pair
    has an end beyond it, Corollary 4 of notes/correctness.pdf), and the edges of the minimum
    spanning tree as a mask over the ranks 0..m. The tree is taken from the integer ranks, so
    equal distances are ordered in it as in R.
    '''
    n = D.shape[0]
    iu = np.triu_indices(n, 1)
    m = iu[0].size
    length = D[iu]
    order = jnp.argsort(length, stable=True)
    eu, ev = jnp.asarray(iu[0], i32)[order], jnp.asarray(iu[1], i32)[order]
    R = jnp.zeros((n, n), i32).at[eu, ev].set(jnp.arange(1, m + 1, dtype=i32))
    R = R + R.T
    cut = jnp.sum(length <= jnp.min(jnp.max(D, axis=1)), dtype=i32)
    mst = _mst_boruvka(R)
    tree = jnp.zeros(m + 1, bool).at[R[mst[:, 0], mst[:, 1]]].set(True)
    return eu, ev, R, cut, tree


def _last_birth(R, cut, tree, first: int):
    '''
    Rank of the last birth of rank in (first, cut], 0 if there is none. A birth is an edge of the
    relative neighbourhood graph outside the tree. An edge uv is not in that graph when one of
    the `_tuning.BIRTH_NEAR` nearest vertices of u or of v lies in its lune; the edges that pass
    are tested on all vertices, `_tuning.BIRTH_EXACT` at a time from the latest, until one is a
    birth. Without the exact test the result on a noisy sphere of 2048 points was at 97% of the
    edges instead of 1.3% (near-antipodal edges pass the nearest-neighbour test).
    O(BIRTH_NEAR n^2) work plus O(n^2) per round of exact tests, static shapes.
    '''
    n = R.shape[0]
    ar = jnp.arange(n)
    near = jax.lax.top_k(-jnp.where(jnp.eye(n, dtype=bool), jnp.iinfo(i32).max, R), min(_tuning.BIRTH_NEAR, n - 1))[1]
    outside = jnp.ones((n, n), bool)
    for j in range(near.shape[1]):
        y = near[:, j]
        inside = (R[ar, y][:, None] < R) & (R[y] < R)              # y, a near vertex of u, in the lune of uv (row u)
        outside &= ~(inside | inside.T)
    may = jnp.where(outside & (R > first) & (R <= cut) & ~tree[R] & (ar[:, None] < ar[None, :]), R, 0).reshape(-1)
    k = min(_tuning.BIRTH_EXACT, may.shape[0])

    def body(state):
        bound, _ = state
        r, flat = jax.lax.top_k(jnp.where(may <= bound, may, 0), k)       # the latest edges left, by rank
        u, v = flat // n, flat % n
        empty = ~jnp.any(jnp.maximum(R[u], R[v]) < r[:, None], axis=1)
        found = jnp.max(jnp.where(empty & (r > 0), r, 0))
        return jnp.where(found > 0, 0, jnp.min(r) - 1), found       # bound 0: stop

    def busy(state):
        bound, found = state
        return (found == 0) & (bound > 0)

    return jax.lax.while_loop(busy, body, (jnp.max(may), jnp.zeros((), may.dtype)))[1]


def _lunes(D, size: int, max_rank: int | None = None):
    '''
    Rank tables of a distance matrix D (n, n), n >= 3, for the ranks r = 1..M, M = max_rank (all
    edges for None): ends eu, ev, the rank matrix R, the minimax witness w0, the ranks a, c of
    the edges from the ends to it, whether the lune is empty (rng), the critical edges as a mask
    over 0..M (crit), the first `size` candidate generators as ranks - 1 and witnesses (gr, gw)
    with their number, the rank of the enclosing radius, and `late`: True when an edge beyond M
    is a birth (then the result for this M is not valid).

    The table X[r, w] = max(R[u, w], R[w, v]) over (edge uv, vertex) has M n entries, so it is
    formed in blocks of ranks. A candidate is a witness w in the lune of uv that is not joined
    to w0 by an edge shorter than uv. One per component of the lune graph suffices (see
    `rips_h1_pairs`), so from `_tuning.FILTER_MIN_POINTS` points on w is not listed when one of
    its H1_NEAR nearest vertices x < w is in the lune and joined to w by a shorter edge. For a
    fixed x per vertex this test is a permutation of the columns of the table, which keeps the
    shapes static and removes most of the candidates. Edges beyond the enclosing radius give
    neither births nor candidates.
    '''
    n = D.shape[0]
    m = n * (n - 1) // 2
    M = m if max_rank is None else max(1, min(int(max_rank), m))
    eu, ev, R, cut, tree = _ranks(D)
    near, x = jax.lax.top_k(-jnp.where(np.tri(n, k=-1, dtype=bool), R, m + 1), min(_tuning.H1_NEAR, n))    # R[w, x] of the nearest x < w
    tests = x.shape[1] if n >= _tuning.FILTER_MIN_POINTS else 0
    step = min(M, max(1, _tuning.CHUNK // n))
    piece = min(_tuning.LIST_PIECE, max(1, size))                  # candidates listed at a time
    slot = jnp.arange(piece, dtype=i32)

    def block(state, first):
        gr, gw, count = state
        e = jnp.minimum(first + jnp.arange(step, dtype=i32), M - 1)    # the last block repeats the last edge
        rank = (e + 1)[:, None]
        lune = jnp.maximum(R[eu[e]], R[ev[e]])
        w0 = jnp.argmin(lune, axis=1).astype(i32)
        a, c = R[eu[e], w0], R[ev[e], w0]                          # ranks of the edges u w0 and w0 v
        lune = lune < rank
        cand = lune & (R[w0] >= rank) & ((first + jnp.arange(step) < M) & (e < cut))[:, None]
        for j in range(tests):
            cand &= ~((-near[:, j] < rank) & lune[:, x[:, j]])
        # the block's candidates are listed in pieces: a binary search per listed entry, so the
        # cost follows what is found, not the size of the list (8192 points: 5.3 s with a static
        # size of the whole list per block)
        words, ones, total = prefix(cand)
        found = total[-1]
        room = jnp.clip(size - count, 0, found)                    # what fits in the list

        def write(state):
            i, gr, gw = state
            g = i + slot
            flat = select(words, ones, total, g)
            at = jnp.where(g < room, count + g, size)              # beyond the end: dropped
            return i + piece, gr.at[at].set(e[flat // n], mode="drop"), gw.at[at].set(flat % n, mode="drop")

        _, gr, gw = jax.lax.while_loop(lambda state: state[0] < room, write, (jnp.zeros((), i32), gr, gw))
        return (gr, gw, count + found), (w0, a, c)

    state = (jnp.zeros(size, i32), jnp.zeros(size, i32), jnp.zeros((), i32))
    (gr, gw, count), tables = jax.lax.scan(block, state, jnp.arange(0, M, step, dtype=i32))
    w0, a, c = (t.reshape(-1)[:M] for t in tables)
    r = jnp.arange(1, M + 1, dtype=i32)
    rng = jnp.maximum(a, c) == r                                   # empty lune
    crit = jnp.pad(rng & (r <= cut), (1, 0)) & ~tree[:M + 1]
    late = _last_birth(R, cut, tree, M) > 0 if M < m else jnp.array(False)
    return eu, ev, R, w0, a, c, rng, crit, gr, gw, count, cut, late


def h1_extent(D):
    '''
    Rank of the last birth and the rank of the enclosing radius, for a distance matrix D (n, n):
    the first `max_rank` to try is a little more than the first, and no `max_rank` above the
    second is needed. int32 scalars.
    '''
    if D.shape[0] < 3:
        return jnp.zeros((), i32), jnp.zeros((), i32)
    eu, ev, R, cut, tree = _ranks(jax.lax.stop_gradient(D))
    return _last_birth(R, cut, tree, 0), cut


def h1_sizes(D, max_rank: int | None = None):
    '''
    Numbers of pairs K and of candidate generators of a distance matrix D (n, n) among the ranks
    up to `max_rank` (all for None), int32 scalars: the smallest valid `max_pairs` and
    `max_generators` of `rips_h1_pairs` with this `max_rank`. The cost is the first step of the
    algorithm, no bounds are needed.
    '''
    if D.shape[0] < 3:
        return jnp.zeros((), i32), jnp.zeros((), i32)
    tables = _lunes(jax.lax.stop_gradient(D), 0, max_rank)
    return jnp.sum(tables[7], dtype=i32), tables[10]


def _kept(tables):
    '''
    Which listed candidates give a generator (a mask over the list). One generator per connected
    component of the lune graph suffices (two witnesses joined by an edge shorter than uv differ
    by classes of earlier triangles), and the component of w0 gives none. So w is dropped when a
    vertex x of the lune is joined to it by a shorter edge and x is adjacent to w0 or x < w: the
    smallest vertex of every other component stays. Below `_tuning.FILTER_MIN_POINTS` points all
    listed candidates are kept (the test costs more than the generators it drops).
    '''
    eu, ev, R, w0, gr, gw, count = (tables[i] for i in (0, 1, 2, 3, 8, 9, 10))
    n = R.shape[0]
    ar = jnp.arange(n, dtype=i32)
    g = jnp.arange(gr.shape[0], dtype=i32)
    if n < _tuning.FILTER_MIN_POINTS:
        return g < count

    def kept(g):
        e, w = gr[g], gw[g]
        joined = (jnp.maximum(R[eu[e]], R[ev[e]]) <= e) & (R[w] <= e) & (ar != w)       # x in the lune, adjacent to w
        return (g < count) & ~jnp.any(joined & ((R[w0[e]] <= e) | (ar < w)))

    return jax.lax.map(kept, g, batch_size=max(1, _tuning.CHUNK // n))


def _reached(tables, keep):
    '''The ranks whose labels the kept generators need (a mask over 0..M): their three edges and,
    through rho(uv) = rho(u w0) + rho(w0 v), the edges these need. Rank 0 (the zero row) is not
    included.'''
    eu, ev, R, a, c, rng, gr, gw = (tables[i] for i in (0, 1, 2, 4, 5, 6, 8, 9))
    outside, a, c = jnp.pad(~rng, (1, 0)), jnp.pad(a, (1, 0)), jnp.pad(c, (1, 0))
    need = jnp.zeros(a.shape[0], bool)
    for r in (gr + 1, R[eu[gr], gw], R[ev[gr], gw]):
        need = need.at[jnp.where(keep, r, need.shape[0])].set(True, mode="drop")

    def grow(state):
        need, _ = state
        via = need & outside
        out = need.shape[0]                                        # masked writes are dropped (one spare place is slow on a GPU)
        more = need.at[jnp.where(via, a, out)].set(True, mode="drop").at[jnp.where(via, c, out)].set(True, mode="drop")
        return more, jnp.any(more != need)

    return jax.lax.while_loop(lambda state: state[1], grow, (need, jnp.array(True)))[0].at[0].set(False)


def _pairs(tables, keep, need, max_pairs: int, max_kept: int, max_rows: int, M: int, width: int | None = None):
    '''
    Pairs from the tables of `_lunes`, the kept candidates and the reached ranks: labels for the
    first `max_rows` reached ranks, generators for the first `max_kept` kept candidates, their
    reduction. Labels and generators are packed bits, or lists of `width` coordinates
    (`_f2.list_add`). Returns birth, death, mask and overflow as `rips_h1_pairs`, and a flag set
    when a list had more coordinates than `width` (the pairs are then not valid).
    '''
    eu, ev, R, w0, a, c, rng, crit, gr, gw, count, cut, late = tables
    cr, K = nonzero(crit, max_pairs)                              # ranks of the critical edges, 0 on the padding
    k = jnp.arange(max_pairs, dtype=i32)
    mask = k < K

    # 1. retraction labels rho as a (max_rows + 1, W) table of packed bits, row 0 the zero row and
    # row i the i-th reached rank: the fixed point of rho(uv) = rho(u w0) + rho(w0 v) on the edges
    # outside RNG, a unit vector on a critical edge. The rows are updated in place in blocks of
    # increasing rank. A row needs rows of smaller rank only, so the blocks before the current
    # one are final and one pass suffices
    ranks, rows = nonzero(need, max_rows)                         # reached ranks in increasing order
    live = jnp.arange(max_rows) < rows
    row_of = jnp.zeros(M + 1, i32).at[jnp.where(live, ranks, M + 1)].set(jnp.arange(1, max_rows + 1, dtype=i32), mode="drop").at[0].set(0)
    if width is None:
        unit = jnp.where(mask & need[cr], jnp.uint32(1) << (k % 32).astype(jnp.uint32), jnp.uint32(0))
        L = jnp.zeros((max_rows + 1, (max_pairs + 31) // 32), jnp.uint32).at[row_of[cr], k // 32].add(unit)
        zero = jnp.uint32(0)

        def add(x, y):
            return x ^ y, jnp.zeros(x.shape[0], bool)
    else:
        L = jnp.full((max_rows + 1, width), -1, i32).at[jnp.where(mask & need[cr], row_of[cr], max_rows + 1), 0].set(k, mode="drop")
        zero, add = -1, list_add
    outside, a, c = jnp.pad(~rng, (1, 0)), jnp.pad(a, (1, 0)), jnp.pad(c, (1, 0))
    has = live & outside[ranks]
    src_a, src_c = row_of[a[ranks]], row_of[c[ranks]]
    step = min(max_rows, max(1, _tuning.CHUNK // L.shape[1]))

    def block(first, state):
        i = jnp.minimum(first + jnp.arange(step, dtype=i32), max_rows - 1)

        def update(inner):
            L, _, over = inner
            added, spilled = add(L[src_a[i]], L[src_c[i]])
            new = jnp.where(has[i, None], added, L[i + 1])
            return L.at[i + 1].set(new), jnp.any(new != L[i + 1]), over | jnp.any(spilled & has[i])

        L, _, over = jax.lax.while_loop(lambda inner: inner[1], update, (state[0], jnp.array(True), state[1]))
        return L, over

    L, list_overflow = jax.lax.fori_loop(0, -(-max_rows // step), lambda t, state: block(t * step, state), (L, jnp.array(False)))

    # 2. generators rho(uv) + rho(uw) + rho(wv) of the kept candidates, listed by rank, which is
    # the order of the reduction. Identical generators are zero columns after the reduction
    g, kept = nonzero(keep, max_kept)
    ok = jnp.arange(max_kept) < kept
    e, w = gr[g], gw[g]
    vecs, spilled1 = add(L[row_of[e + 1]], L[row_of[R[eu[e], w]]])
    vecs, spilled2 = add(vecs, L[row_of[R[ev[e], w]]])
    list_overflow |= jnp.any((spilled1 | spilled2) & ok)
    vecs = jnp.where(ok[:, None], vecs, zero)

    # 3. pairing: the column with pivot k is the death of the k-th critical edge. A critical
    # edge without a death (possible only on overflow) keeps its own rank.
    if width is None:
        found = reduce(vecs, e + 1, max_pairs)
    else:
        found, spilled = reduce_lists(vecs, e + 1, max_pairs)   # not `cut`: that is the rank of the enclosing radius
        list_overflow |= spilled
    dr = jnp.where(found > 0, found, cr)
    birth = jnp.where(mask[:, None], jnp.stack((eu[cr - 1], ev[cr - 1]), axis=1), 0)
    death = jnp.where(mask[:, None], jnp.stack((eu[dr - 1], ev[dr - 1]), axis=1), 0)
    open_class = jnp.any(mask & (found == 0)) & (M < cut)          # may die beyond max_rank
    overflow = (K > max_pairs) | (count > gr.shape[0]) | (kept > max_kept) | (rows > max_rows)
    return birth, death, mask, overflow | late | open_class, list_overflow


def h1_tables(D, max_generators: int, max_rank: int | None = None):
    '''
    First stage of `rips_h1_pairs` for the eager wrappers (`flashtda.jax.bounds`): the tables of
    the lunes, the kept candidates and the reached ranks, with the numbers of both, which give
    the static sizes of the second stage, `h1_pairs_from_tables`.
    '''
    D = jax.lax.stop_gradient(D)
    tables = _lunes(D, max_generators, max_rank)
    keep = _kept(tables)
    need = _reached(tables, keep)
    return tables, keep, need, jnp.sum(keep, dtype=i32), jnp.sum(need, dtype=i32)


def h1_pairs_from_tables(tables, keep, need, max_pairs: int, max_kept: int, max_rows: int, max_rank: int, width: int | None = None):
    '''Second stage: `rips_h1_pairs` from the result of `h1_tables` with the bounds max_kept >= the
    kept candidates and max_rows >= the reached ranks (overflow otherwise); labels and generators
    as packed bits or lists of `width` coordinates. Returns also the flag of lists that overflowed.'''
    return _pairs(tables, keep, need, max_pairs, max_kept, max_rows, max_rank, width)


def rips_h1_pairs(D, max_pairs: int, max_generators: int, max_rank: int | None = None,
                  max_kept: int | None = None, max_rows: int | None = None):
    '''
    Args:
    D: (n, n) symmetric distance matrix with distinct off-diagonal entries
    max_pairs: static bound on the number of pairs K (critical edges)
    max_generators: static bound on the number of candidate generators (see `_lunes`)
    max_rank: static bound on the rank of the last birth and of the last death: the tables and
    the labels cover the edges of these ranks only (early stop, Corollary 3). None: all edges
    max_kept: static bound on the candidates that pass the component rule; vectors are formed
    for these only. None: a vector for every listed candidate (max_generators of them)
    max_rows: static bound on the label rows the generators need. None: a row for every rank
    (`bounds.calibrate_limits` measures both; at 8192 Gaussian points they take the compiled
    temporaries from about 115 GB to the 6 GB of the eager wrappers)

    Returns:
    birth: (max_pairs, 2) int32 array, vertices of the birth edges. Row k is the k-th birth
    edge in the order of lengths
    death: (max_pairs, 2) int32 array, vertices of the edge at whose length the class dies
    (the bar is [D[birth], D[death]])
    mask: (max_pairs,) bool array, mask[k] = k < K (birth and death are zero on the padding)
    overflow: bool scalar, True when K > max_pairs, there are more than max_generators
    candidate generators, more than max_kept kept ones or more than max_rows needed label rows,
    or an edge beyond max_rank is a birth or a class has no death up to max_rank below the
    enclosing radius

    The eager wrappers measure max_kept and max_rows on the cloud itself (`h1_tables`,
    `h1_pairs_from_tables`); inside `jit` they are given, like the other bounds.
    '''
    D = jax.lax.stop_gradient(D)
    n = D.shape[0]
    if n < 3:
        zero = jnp.zeros((max_pairs, 2), i32)
        return zero, zero, jnp.zeros(max_pairs, bool), jnp.array(False)
    m = n * (n - 1) // 2
    M = m if max_rank is None else max(1, min(int(max_rank), m))
    tables = _lunes(D, max_generators, M)
    keep = _kept(tables)
    need = jnp.arange(M + 1) > 0 if max_rows is None else _reached(tables, keep)    # every rank: no closure to compute
    return _pairs(tables, keep, need, max_pairs, max_generators if max_kept is None else max_kept,
                  M if max_rows is None else min(max_rows, M), M)[:4]
