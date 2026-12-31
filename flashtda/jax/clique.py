'''
Persistence in degree 1 of the clique complex of a sparse weighted graph, JAX; the construction of
`flashtda.torch.clique` (edges by binary search in sorted keys, lunes from the end with fewer
neighbours and on their own vertices, labels only for the edges the generators reach and
coordinates only for the births among them).

The pairs carry no gradient, so the kernel runs in stages outside `jit`, each stage jitted with
the shapes that the stage before measured (rounded up so that close sizes share one compiled
program): lunes and births; generators; the edges they reach; labels and reduction. Bars are then
read from the values inside any differentiated function. Graphs of one batch share the shapes.
'''
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from . import _tuning
from ._bridge import room, route, to_jax, to_torch
from ._f2 import list_add, list_width, nonzero, prefix, reduce, reduce_lists, select
from .sparse import msf_edges

i32 = jnp.int32
BIG = jnp.iinfo(i32).max


def _up(x: int):
    '''x rounded up to j 2^k with j in 4..7 (at least 4): close sizes share one compiled program.'''
    x = max(int(x), 4)
    step = 1 << max(x.bit_length() - 3, 0)
    return -(-x // step) * step


def _base(edges, values, n: int):
    '''
    Ranks (1..m, -1 when absent); the present edges in both directions sorted by (source,
    destination), as their destinations and ranks (absent entries last); the degrees and the
    first entry of every vertex. Two stable sorts instead of one product key, which would
    overflow int32 from about 46k vertices.
    '''
    E = values.shape[0]
    present = jnp.isfinite(values)
    rank = jnp.zeros(E, i32).at[jnp.argsort(values, stable=True)].set(jnp.arange(1, E + 1, dtype=i32))
    rank = jnp.where(present, rank, -1)
    ok = jnp.concatenate((present, present))
    src = jnp.where(ok, jnp.concatenate((edges[:, 0], edges[:, 1])).astype(i32), n)
    dst = jnp.where(ok, jnp.concatenate((edges[:, 1], edges[:, 0])).astype(i32), n)
    by_dst = jnp.argsort(dst, stable=True)
    order = by_dst[jnp.argsort(src[by_dst], stable=True)]
    dst, dst_rank = dst[order], jnp.concatenate((rank, rank))[order]
    degree = jnp.zeros(n + 1, i32).at[src].add(1)[:n]
    return rank, dst, dst_rank, degree, jnp.cumsum(degree) - degree


def _rank_of(base, a, x, n: int):
    '''Rank of the edge a x (BIG when absent), for vertex arrays a, x of one shape (n: padding):
    a binary search among the destinations of a, a fixed number of halvings.'''
    _, dst, dst_rank, degree, start = base
    a = jnp.minimum(a, n - 1)
    lo = start[a]
    end = lo + degree[a]

    def halve(_, state):
        lo, hi = state
        mid = (lo + hi) // 2
        go = (mid < hi) & (dst[jnp.minimum(mid, dst.shape[0] - 1)] < x)
        return jnp.where(go, mid + 1, lo), jnp.where(go, hi, mid)

    # a segment has at most n - 1 entries; a loop, not unrolled, keeps the compiled program small
    lo, _ = jax.lax.fori_loop(0, max(1, int(n).bit_length()), halve, (lo, end))
    pos = jnp.minimum(lo, dst.shape[0] - 1)
    return jnp.where((lo < end) & (dst[pos] == x), dst_rank[pos], BIG)


@jax.jit
@jax.vmap
def _simple(edges, values, limit):
    '''
    The values of one graph with inf on the entries that are not edges of the complex: loops, all
    but the first entry of a vertex pair in the order (value, index) (a list with both (i, j) and
    (j, i) would count the second as a cycle of two edges), and edges above the limit of an end.
    Three stable sorts, no product key (int32).
    '''
    u, v = edges[:, 0].astype(i32), edges[:, 1].astype(i32)
    lo, hi = jnp.minimum(u, v), jnp.maximum(u, v)
    order = jnp.argsort(values, stable=True)
    order = order[jnp.argsort(hi[order], stable=True)]
    order = order[jnp.argsort(lo[order], stable=True)]             # by (pair, value, index)
    same = (lo[order][1:] == lo[order][:-1]) & (hi[order][1:] == hi[order][:-1])
    repeat = jnp.zeros(values.shape[0], bool).at[order[1:]].set(same)
    ok = (u != v) & ~repeat & (values <= jnp.minimum(limit[u], limit[v]))
    return jnp.where(ok, values, jnp.inf)


def _lunes_block(edges, values, limit, base, n: int, width: int, e):
    '''For the edges e: neighbours w of the end with fewer neighbours (width slots), ranks of u w and w v, lune mask
    (w joined to both ends earlier, and still in the filtration: its limit at least the value of the edge), rank of the edge.'''
    rank, dst, dst_rank, degree, start = base
    u, v = edges[e, 0].astype(i32), edges[e, 1].astype(i32)
    small = degree[u] <= degree[v]
    s, o = jnp.where(small, u, v), jnp.where(small, v, u)
    slot = jnp.arange(width, dtype=i32)
    real = slot < degree[s][:, None]
    at = jnp.minimum(start[s][:, None] + slot, dst.shape[0] - 1)
    w = jnp.where(real, dst[at], n)
    r_sw = jnp.where(real, dst_rank[at], BIG)
    r_wo = _rank_of(base, jnp.broadcast_to(o[:, None], w.shape), w, n)
    r = rank[e]
    lune = (r_sw < r[:, None]) & (r_wo < r[:, None]) & (r >= 1)[:, None] & (limit[jnp.minimum(w, n - 1)] >= values[e][:, None])
    r_uw, r_wv = jnp.where(small[:, None], r_sw, r_wo), jnp.where(small[:, None], r_wo, r_sw)
    return w, r_uw, r_wv, lune, r


def _blocks(E: int, per_edge: int):
    step = min(E, max(1, _tuning.CHUNK // max(1, per_edge)))
    return step, jnp.arange(0, E, step, dtype=i32)


@lru_cache(maxsize=64)
def _stage_lunes(n: int, width: int):
    '''Per graph, for the edges idx (-1: padding) whose smaller end has at most `width` neighbours: ranks a, c of u w0 and w0 v written by rank into a, c, and the lune size of every edge.'''
    def one(edges, values, limit, idx, a, c, size):
        base = _base(edges, values, n)
        step, firsts = _blocks(idx.shape[0], width)

        def block(state, first):
            a, c, size = state
            t = jnp.minimum(first + jnp.arange(step, dtype=i32), idx.shape[0] - 1)
            e = jnp.maximum(idx[t], 0)
            w, r_uw, r_wv, lune, r = _lunes_block(edges, values, limit, base, n, width, e)
            lune &= (idx[t] >= 0)[:, None]
            j = jnp.argmin(jnp.where(lune, jnp.maximum(r_uw, r_wv), BIG), axis=1)[:, None]
            empty = ~jnp.any(lune, axis=1)
            row = jnp.where((idx[t] >= 0) & (r >= 1), r, a.shape[0])   # padding writes nothing
            a = a.at[row].set(jnp.where(empty, 0, jnp.take_along_axis(r_uw, j, 1)[:, 0]), mode="drop")
            c = c.at[row].set(jnp.where(empty, 0, jnp.take_along_axis(r_wv, j, 1)[:, 0]), mode="drop")
            size = size.at[jnp.where(idx[t] >= 0, e, size.shape[0])].set(jnp.sum(lune, axis=1, dtype=i32), mode="drop")
            return (a.at[0].set(0), c.at[0].set(0), size), None

        return jax.lax.scan(block, (a, c, size), firsts)[0]
    return jax.jit(jax.vmap(one))


@lru_cache(maxsize=64)
def _stage_generators(n: int, width: int, largest: int, size: int):
    '''Per graph, for the edges idx (-1: padding) with lunes of at most `largest` vertices: generators (rank of uv, uw, wv) of one witness per lune-graph component other than that of w0, and their number.'''
    def one(edges, values, limit, idx):
        base = _base(edges, values, n)
        step, firsts = _blocks(idx.shape[0], max(width, largest * largest))
        piece = min(_tuning.LIST_PIECE, size)                      # generators listed at a time
        slots = jnp.arange(piece, dtype=i32)
        m = jnp.arange(largest)

        def block(state, first):
            gens, count = state
            t = jnp.minimum(first + jnp.arange(step, dtype=i32), idx.shape[0] - 1)
            e = jnp.maximum(idx[t], 0)
            w, r_uw, r_wv, lune, r = _lunes_block(edges, values, limit, base, n, width, e)
            lune &= ((idx[t] >= 0) & (first + jnp.arange(step) < idx.shape[0]))[:, None]
            cols = jnp.argsort(~lune, axis=1, stable=True)[:, :largest]          # the lune vertices first
            lw, lm = jnp.take_along_axis(w, cols, 1), jnp.take_along_axis(lune, cols, 1)
            luw, lwv = jnp.take_along_axis(r_uw, cols, 1), jnp.take_along_axis(r_wv, cols, 1)
            j = jnp.argmin(jnp.where(lm, jnp.maximum(luw, lwv), BIG), axis=1)
            shape = lw.shape + (largest,)
            pair = _rank_of(base, jnp.broadcast_to(lw[:, :, None], shape), jnp.broadcast_to(lw[:, None, :], shape), n)
            joined = (pair < r[:, None, None]) & lm[:, :, None] & lm[:, None, :]
            near_w0 = jnp.take_along_axis(joined, j[:, None, None], 1)[:, 0] | (m == j[:, None])
            drop = jnp.any(joined & (near_w0[:, None, :] | (lw[:, None, :] < lw[:, :, None])), axis=2)
            keep = lm & ~near_w0 & ~drop
            words, ones, total = prefix(keep)                      # listed in pieces: the cost follows what is found
            found = total[-1]
            room = jnp.clip(size - count, 0, found)

            def write(state):
                i, gens = state
                q = i + slots
                flat = select(words, ones, total, q)
                g, k = flat // largest, flat % largest
                at = jnp.where(q < room, count + q, size)
                return i + piece, gens.at[at].set(jnp.stack((r[g], luw[g, k], lwv[g, k]), axis=1), mode="drop")

            gens = jax.lax.while_loop(lambda state: state[0] < room, write, (jnp.zeros((), i32), gens))[1]
            return (gens, count + found), None

        return jax.lax.scan(block, (jnp.zeros((size, 3), i32), jnp.zeros((), i32)), firsts)[0]
    return jax.jit(jax.vmap(one))


@jax.jit
def _levels(key, mask):
    '''ceil(log2(key)) of the masked edges (-1 elsewhere) and the number of edges of every level per graph (B, 32).'''
    key = jnp.where(mask, jnp.maximum(key, 1), 0)
    level = jnp.where(mask, jnp.ceil(jnp.log2(key.astype(jnp.float32))).astype(i32), -1)
    return level, jnp.sum(level[:, :, None] == jnp.arange(32), axis=1)


@lru_cache(maxsize=64)
def _level_list(size: int):
    '''The first `size` edges of one level per graph, -1 on the padding (jitted: eager JAX costs more than the work).'''
    def one(level, lv):
        idx, count = nonzero(level == lv, size)
        return jnp.where(jnp.arange(size) < count, idx, -1)
    return jax.jit(jax.vmap(one, in_axes=(0, None)))


def _groups(key, mask):
    '''Edge indices of a batch grouped by ceil(log2(key)) over the masked edges: a list of (bound, (B, count) indices with -1 padding).'''
    level, counts = _levels(key, mask)
    counts = np.asarray(counts).max(axis=0)                        # one host read for all levels
    return [(1 << lv, _level_list(_up(int(c)))(level, jnp.int32(lv))) for lv, c in enumerate(counts) if c > 0]


@lru_cache(maxsize=16)
def _stage_base(n: int):
    '''Ranks of the edges and the degree of the smaller end of every edge, per graph.'''
    def one(edges, values):
        rank, _, _, degree, _ = _base(edges, values, n)
        return rank, jnp.minimum(degree[edges[:, 0]], degree[edges[:, 1]])
    return jax.jit(jax.vmap(one))


@lru_cache(maxsize=16)
def _stage_births(n: int):
    '''The births (empty lune, outside the spanning forest) as a mask over the ranks 0..E, and their number, per graph.
    Jitted: the spanning forest run eagerly took 428 ms where it takes 3 ms compiled (4096 tokens).'''
    def one(edges, values, rank, a):
        E = values.shape[0]
        forest = msf_edges(edges, values, n)[0]
        in_forest = jnp.zeros(E, bool).at[jnp.where(forest >= 0, forest, E)].set(True, mode="drop")
        born = (rank >= 1) & ~in_forest & (a[jnp.maximum(rank, 0)] == 0)
        born = jnp.zeros(E + 1, bool).at[jnp.where(born, rank, E + 1)].set(True, mode="drop")
        return born, jnp.sum(born, dtype=i32)
    return jax.jit(jax.vmap(one))


@jax.jit
@jax.vmap
def _assemble(rank, cr, dead, mask, essential):
    '''Edge indices of the births and deaths from their ranks.'''
    E = rank.shape[0]
    edge_of = jnp.zeros(E + 1, i32).at[jnp.where(rank >= 1, rank, E + 1)].set(jnp.arange(E, dtype=i32), mode="drop")
    return jnp.where(mask | essential, edge_of[cr], 0), jnp.where(mask, edge_of[dead], 0)


@jax.jit
@jax.vmap
def _reach(a, c, gens, count):
    '''The edges (by rank) whose labels the generators need: the closure of their three edges under (a, c).'''
    ok = jnp.arange(gens.shape[0]) < count
    need = jnp.zeros(a.shape[0], bool)
    for col in range(3):
        need = need.at[jnp.where(ok, gens[:, col], a.shape[0])].set(True, mode="drop")

    def grow(state):
        need, _ = state
        via = need & (a > 0)
        out = need.shape[0]                                        # masked writes are dropped (one spare place is slow on a GPU)
        more = need.at[jnp.where(via, a, out)].set(True, mode="drop").at[jnp.where(via, c, out)].set(True, mode="drop")
        return more, jnp.any(more != need)

    need = jax.lax.while_loop(lambda state: state[1], grow, (need, jnp.array(True)))[0]
    return need.at[0].set(False)


@lru_cache(maxsize=32)
def _stage_pairs(rows: int, coords: int, births: int, size: int, width: int | None = None):
    '''Per graph: labels of the reached edges over the reached births, the generators' vectors and
    their reduction, as packed bits or lists of `width` coordinates; the last output flags lists
    that overflowed (the pairs are then not valid).'''
    def one(a, c, born, need, gens, count):
        R1 = a.shape[0]                                            # E + 1 ranks
        rank_rows, nr = nonzero(need, rows)                        # reached ranks in increasing order
        live_row = jnp.arange(rows) < nr
        row_of = jnp.zeros(R1, i32).at[jnp.where(live_row, rank_rows, R1)].set(jnp.arange(1, rows + 1, dtype=i32), mode="drop").at[0].set(0)
        cr, K = nonzero(born, births)                              # all births, in increasing rank
        kept, Kc = nonzero(born & need, coords)                    # births with a coordinate
        q = jnp.arange(coords, dtype=i32)
        at = jnp.where(q < Kc, row_of[kept], rows + 1)
        if width is None:
            W = (coords + 31) // 32
            bit = jnp.where(q < Kc, jnp.uint32(1) << (q % 32).astype(jnp.uint32), jnp.uint32(0))
            L = jnp.zeros((rows + 1, W), jnp.uint32).at[at, q // 32].add(bit, mode="drop")
            zero = jnp.uint32(0)

            def add(x, y):
                return x ^ y, jnp.zeros(x.shape[0], bool)
        else:
            L = jnp.full((rows + 1, width), -1, i32).at[at, 0].set(q, mode="drop")
            zero, add = -1, list_add
        has = live_row & (a[rank_rows] > 0)
        src_a, src_c = row_of[a[rank_rows]], row_of[c[rank_rows]]
        step = min(rows, max(1, _tuning.CHUNK // L.shape[1]))

        def block(first, state):
            i = jnp.minimum(first + jnp.arange(step, dtype=i32), rows - 1)

            def update(inner):
                L, _, over = inner
                added, spilled = add(L[src_a[i]], L[src_c[i]])
                new = jnp.where(has[i, None], added, L[i + 1])
                return L.at[i + 1].set(new), jnp.any(new != L[i + 1]), over | jnp.any(spilled & has[i])

            L, _, over = jax.lax.while_loop(lambda inner: inner[1], update, (state[0], jnp.array(True), state[1]))
            return L, over

        L, over = jax.lax.fori_loop(0, -(-rows // step), lambda t, state: block(t * step, state), (L, jnp.array(False)))
        ok = jnp.arange(size) < count
        order = jnp.argsort(jnp.where(ok, gens[:, 0], BIG), stable=True)
        g, ok = gens[order], ok[order]
        vecs, spilled1 = add(L[row_of[g[:, 0]]], L[row_of[g[:, 1]]])
        vecs, spilled2 = add(vecs, L[row_of[g[:, 2]]])
        over |= jnp.any((spilled1 | spilled2) & ok)
        vecs = jnp.where(ok[:, None], vecs, zero)
        if width is None:
            found = reduce(vecs, jnp.where(ok, g[:, 0], 0), coords)   # rank of the death of every coordinate, 0 without
        else:
            found, spilled = reduce_lists(vecs, jnp.where(ok, g[:, 0], 0), coords)
            over |= spilled
        death_of_rank = jnp.zeros(R1, i32).at[jnp.where(q < Kc, kept, R1)].set(found, mode="drop").at[0].set(0)
        dead = death_of_rank[cr]
        live = jnp.arange(births) < K
        return cr, dead, live & (dead > 0), live & (dead == 0), over
    return jax.jit(jax.vmap(one))


def _torch_pairs(name, edges, values, n, limit):
    '''`h1_pairs` or `h2_pairs` by those of `flashtda.torch.clique` (PyTorch installed; concrete arrays).'''
    from ..torch import clique as torch_clique
    call = f"clique.{name}" + ("(kernel='torch')" if name == "h1_pairs" else "")
    values = jnp.asarray(values)
    limit = None if limit is None else to_torch(jnp.asarray(limit, values.dtype), call)
    with room():
        out = getattr(torch_clique, name)(to_torch(edges, call).long(), to_torch(values, call), n, limit)
    return tuple(to_jax(t, values) for t in out)


def _torch_h1_pairs(edges, values, n, limit):
    return _torch_pairs("h1_pairs", edges, values, n, limit)


def h2_pairs(edges, values, n: int, limit=None):
    '''Pairs in degree 2 of the clique complexes of a batch of sparse weighted graphs (`flashtda.torch.clique.h2_pairs`,
    arguments and returns as there): found by the PyTorch kernel (PyTorch installed; concrete arrays, outside `jit`).'''
    return _torch_pairs("h2_pairs", edges, values, n, limit)


def h1_pairs(edges, values, n: int, limit=None, kernel: str = "auto"):
    '''
    Pairs in degree 1 of the clique complexes of a batch of sparse weighted graphs, edges (B, E, 2),
    values (B, E) with inf for absent edges; loops and repeated entries of a vertex pair (all but
    the first in the order (value, index)) are absent. `limit`: None, or (B, n) values at which the
    vertices leave the filtration (a simplex is present while its value is at most the limits of
    its vertices), see `flashtda.torch.clique.h1_pairs`. Returns birth, death: (B, K) edge indices,
    mask: (B, K) True on the pairs, essential: (B, K) True on the births that never die. Runs
    outside `jit`. kernel: "jax", or "torch": the pairs from the PyTorch kernel, far ahead on large
    graphs (an attention head of 4,096 tokens: 0.03 to 2.3 s against 2.7 to 15.9 s; review 2026-11-20); "auto":
    "torch" whenever it can run (`_bridge.route`).
    '''
    if route(kernel, edges, values) == "torch":
        return _torch_h1_pairs(edges, values, n, limit)
    values = jax.lax.stop_gradient(jnp.asarray(values))
    values = jnp.where(jnp.isnan(values), jnp.inf, values)         # NaN is +inf: absent
    edges = jnp.asarray(edges)
    if values.shape[1] == 0:                                       # an empty list: one absent edge stands in
        edges, values = jnp.zeros((values.shape[0], 1, 2), edges.dtype), jnp.full((values.shape[0], 1), jnp.inf, values.dtype)
    B, E = values.shape
    limit = jnp.full((B, n), jnp.inf, values.dtype) if limit is None else jax.lax.stop_gradient(jnp.asarray(limit, values.dtype))
    limit = jnp.where(jnp.isnan(limit), jnp.inf, limit)
    values = _simple(edges, values, limit)
    rank, small = _stage_base(n)(edges, values)
    # lunes, the edges grouped by the degree of their smaller end
    a = jnp.zeros((B, E + 1), i32)
    c = jnp.zeros((B, E + 1), i32)
    size = jnp.zeros((B, E), i32)
    for width, idx in _groups(small, rank >= 1):
        a, c, size = _stage_lunes(n, width)(edges, values, limit, idx, a, c, size)
    born, K = _stage_births(n)(edges, values, rank, a)
    # generators of the edges with a lune, grouped by lune size; a group's buffer holds the sum of its lune sizes
    parts, counts = [], []
    for largest, idx in _groups(size, size > 0):
        width = _up(int(jnp.max(jnp.where(idx >= 0, jnp.take_along_axis(small, jnp.maximum(idx, 0), 1), 0))))
        bound = _up(int(jnp.max(jnp.sum(jnp.where(idx >= 0, jnp.take_along_axis(size, jnp.maximum(idx, 0), 1), 0), axis=1))))
        g, n_g = _stage_generators(n, width, min(largest, width), bound)(edges, values, limit, idx)    # a lune is at most the smaller end's neighbours
        parts.append((g, n_g))
    if parts:
        total = max(1, int(sum(int(jnp.max(n_g)) for _, n_g in parts)))
        size = _up(total)
        gens = jnp.zeros((B, size, 3), i32)
        count = jnp.zeros(B, i32)
        for g, n_g in parts:                                       # concatenate the groups per graph
            at = count[:, None] + jnp.arange(g.shape[1])[None, :]
            at = jnp.where(jnp.arange(g.shape[1])[None, :] < n_g[:, None], at, size)
            gens = gens.at[jnp.arange(B)[:, None], at].set(g, mode="drop")
            count = count + n_g
    else:
        size, gens, count = 4, jnp.zeros((B, 4, 3), i32), jnp.zeros(B, i32)
    need = _reach(a, c, gens, count)
    rows = _up(int(jnp.max(jnp.sum(need, axis=1))))
    coords = _up(int(jnp.max(jnp.sum(born & need, axis=1))))
    births = _up(int(jnp.max(K)))
    count_vectors = B * (rows + 1 + size)                          # vectors held at once (the stage is vmapped)
    width = list_width(coords, count_vectors)
    while True:
        cr, dead, mask, essential, spilled = _stage_pairs(rows, coords, births, size, width)(a, c, born, need, gens, count)
        if width is None or not bool(jnp.any(spilled)):
            break
        width = list_width(coords, count_vectors, 4 * width)
    return (*_assemble(rank, cr, dead, mask, essential), mask, essential)




def radius_bars(x, r: float, dim: int = 1):
    '''`flashtda.torch.clique.radius_bars` for concrete points x (n, d): the bars of the Rips filtration that end
    by r, with the pairs from the PyTorch kernels and values and gradients in JAX (`flashtda.jax.sparse_rips`).'''
    from .sparse_rips import bars_from_pairs, radius_pairs
    return bars_from_pairs(x, radius_pairs(x, r, dim))


def top_k_graph(D, k: int):
    '''
    The graph of the k smallest dissimilarities of every row of one matrix D (n, n), as an edge list
    for `h1_pairs` (vmap for batches), and its certified threshold; see
    `flashtda.torch.clique.top_k_graph`. Returns edges (n k, 2), values (n k) with inf on
    duplicates, certified (scalar). jit compatible (k static).
    '''
    n = D.shape[0]
    k = min(k, n - 1)
    D = jnp.where(jnp.isnan(D), jnp.inf, D)                        # NaN is +inf (user, 2026-12-07)
    off = D + jnp.diag(jnp.full(n, jnp.inf, D.dtype))
    near = jax.lax.top_k(-off, k)[1]                               # (n, k)
    a = jnp.repeat(jnp.arange(n, dtype=i32), k)
    b = near.reshape(-1).astype(i32)
    edges = jnp.stack((jnp.minimum(a, b), jnp.maximum(a, b)), axis=1)
    by_second = jnp.argsort(edges[:, 1], stable=True)               # sorted by (first, second) end,
    edges = edges[by_second[jnp.argsort(edges[by_second, 0], stable=True)]]    # no product key (int32)
    first = jnp.concatenate((jnp.ones(1, bool), jnp.any(edges[1:] != edges[:-1], axis=1)))
    values = jnp.where(first, D[edges[:, 0], edges[:, 1]], jnp.inf)
    kept = jnp.zeros((n, n), bool).at[edges[:, 0], edges[:, 1]].set(True)
    kept = kept | kept.T | jnp.eye(n, dtype=bool)
    return edges, values, jnp.min(jnp.where(kept, jnp.inf, D))
