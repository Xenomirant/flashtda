'''
Persistence of filtrations given by sparse graphs (JAX): graphs as padded edge lists, jit, grad
and vmap compatible. Same layout and order as `flashtda.torch.sparse`: edges (E, 2) int32
vertex pairs of one graph, values (E,) filtration values, inf for absent edges and padding;
edges are ordered by (value, index).
'''
import jax
import jax.numpy as jnp
import numpy as np

from ._bridge import room, route, to_jax, to_torch

i32 = jnp.int32


def _boruvka(edges, values, n: int):
    '''
    Boruvka's algorithm on the edge list of one graph on n vertices: ceil(log2(n)) rounds of O(E)
    work and a fixed number of pointer-jumping steps (static shapes). Returns the forest edges
    (n - 1,) in the order in which they were found (-1 beyond their number), their number, the
    final components (n,), the round in which every edge was first picked (E,; 0: never), the
    components after every round (R, n) and the picks of every round by component label
    (R + 1, n; -1: none, the last round empty).
    '''
    E = values.shape[0]
    ar = jnp.arange(n, dtype=i32)
    eidx = jnp.arange(E, dtype=i32)
    u, v = edges[:, 0].astype(i32), edges[:, 1].astype(i32)
    rounds = max(1, int(np.ceil(np.log2(max(n, 2)))))
    big = jnp.inf if jnp.issubdtype(values.dtype, jnp.floating) else jnp.iinfo(values.dtype).max

    def step(state, r):
        comp, found, count, level = state
        cu, cv = comp[u], comp[v]
        # edges inside a component do not count; they write nothing (late rounds would otherwise
        # send most edges to the few component labels, slow on a GPU)
        inner = cu == cv
        w = jnp.where(inner, big, values)
        su, sv = jnp.where(inner, n, cu), jnp.where(inner, n, cv)
        low = jnp.full(n, big, values.dtype).at[su].min(w, mode="drop").at[sv].min(w, mode="drop")
        best_u = jnp.where((w == low[cu]) & (w < big), eidx, E)
        best_v = jnp.where((w == low[cv]) & (w < big), eidx, E)
        pick = jnp.full(n, E, i32).at[su].min(best_u, mode="drop").at[sv].min(best_v, mode="drop")
        has = (pick < E) & (comp == ar)                            # component labels only
        hit = jnp.where(has, pick, E)
        level = level.at[jnp.where(has, pick, E + 1)].max(jnp.where(level[hit] == 0, r, level[hit]), mode="drop")
        e = jnp.minimum(pick, E - 1)
        a, b = comp[u[e]], comp[v[e]]
        ptr = jnp.where(has, jnp.where(a == ar, b, a), ar)
        twice = has & (ptr[ptr] == ar)                             # the edge was chosen from both sides
        keep = has & ~(twice & (ar > ptr))
        place = jnp.where(keep, count + jnp.cumsum(keep) - 1, n)            # the edges not kept are dropped
        found = found.at[place].set(pick, mode="drop")
        ptr = jnp.where(twice & (ar < ptr), ar, ptr)
        for _ in range(rounds):                                    # pointer jumping
            ptr = ptr[ptr]
        comp = ptr[comp]
        return (comp, found, count + jnp.sum(keep, dtype=i32), level), (comp, jnp.where(has, pick, -1))

    init = (ar, jnp.full(n, -1, i32), jnp.zeros((), i32), jnp.zeros(E + 1, i32))    # level: column E for no pick
    (comp, found, count, level), (comps, picks) = jax.lax.scan(step, init, jnp.arange(1, rounds + 1, dtype=i32))
    found = jnp.where(jnp.arange(n) < count, found, -1)[:n - 1]
    picks = jnp.concatenate((picks, jnp.full((1, n), -1, i32)))
    return found, count, comp, level[:E], comps, picks


def _nonempty(edges, values):
    '''The edge list, or one absent edge in place of an empty list (E = 0, a static shape): the
    kernels index their edges, and no result has a shape that depends on E. NaN values are +inf: absent edges.'''
    if values.shape[0]:
        return edges, jnp.where(jnp.isnan(values), jnp.inf, values)
    return jnp.zeros((1, 2), i32), jnp.full((1,), jnp.inf, values.dtype)


def msf_edges(edges, values, n: int):
    '''
    Minimum spanning forest of one graph on n vertices by Boruvka's algorithm on its edge list.
    Returns (n - 1,) int32 indices into the edge list, in the order in which the edges were found,
    and their number (n - number of components); the entries beyond it are -1.
    '''
    return _boruvka(*_nonempty(edges, values), n)[:2]


def _chain_minimum(values, starts):
    '''Running minimum of `values` that restarts where `starts` is True (a segmented scan, depth
    O(log E); an offset per segment, as in the PyTorch version, would overflow int32 from about
    46k vertices).'''
    def combine(x, y):
        return x[0] | y[0], jnp.where(y[0], y[1], jnp.minimum(x[1], y[1]))
    return jax.lax.associative_scan(combine, (starts, values))[1]


def _torch_h0_pairs(edges, edge_values, vertex_values):
    '''`h0_pairs` by `flashtda.torch.sparse.h0_pairs` (PyTorch installed; concrete arrays).'''
    from ..torch import sparse as torch_sparse
    call = "sparse.h0_pairs(kernel='torch')"
    edge_values = jnp.asarray(edge_values)
    with room():
        out = torch_sparse.h0_pairs(to_torch(edges, call).long()[None], to_torch(edge_values, call)[None],
                                    to_torch(vertex_values, call)[None])
    return tuple(to_jax(t[0], edge_values) for t in out)


def h0_pairs(edges, edge_values, vertex_values, kernel: str = "auto"):
    '''
    Pairs in degree 0 of the filtration of one graph, by the elder rule; see
    `flashtda.torch.sparse.h0_pairs` for the arguments, the result (here without the batch
    dimension) and the parallel construction through the Kruskal reconstruction tree.
    kernel: "jax" (jit and vmap compatible), or "torch": the pairs from the PyTorch kernel (with the
    compiled kernels on a GPU), for concrete arrays outside jit; ahead on large graphs; "auto": "torch" whenever it
    can run (`_bridge.route`).
    '''
    if route(kernel, edges, edge_values, vertex_values) == "torch":
        return _torch_h0_pairs(edges, edge_values, vertex_values)
    edges, edge_values = _nonempty(edges, edge_values)
    vertex_values = jnp.where(jnp.isnan(vertex_values), jnp.inf, vertex_values)
    E = edge_values.shape[0]
    n = vertex_values.shape[0]
    order = jnp.argsort(vertex_values, stable=True).astype(i32)
    rv = jnp.zeros(n, i32).at[order].set(jnp.arange(n, dtype=i32))     # rank of a vertex
    re = jnp.zeros(E, i32).at[jnp.argsort(edge_values, stable=True)].set(jnp.arange(E, dtype=i32))
    found, count, comp, level, comps, picks = _boruvka(edges, edge_values, n)
    R = comps.shape[0]
    u = edges[:, 0].astype(i32)
    forest = level > 0
    chain_level, chain_comp, attach = jnp.zeros(E, i32), jnp.zeros(E, i32), jnp.full(E, -1, i32)
    for l in range(R, 0, -1):                                      # the smallest l wins
        C = comps[l - 1][u]
        p = picks[l][C]
        ok = forest & (level <= l) & ((p < 0) | (re < re[jnp.maximum(p, 0)]))
        chain_level, chain_comp, attach = jnp.where(ok, l, chain_level), jnp.where(ok, C, chain_comp), jnp.where(ok, p, attach)
    # forest edges sorted by (chain, rank) with two stable sorts (no combined key that could overflow int32)
    chain = jnp.where(forest, chain_level * n + chain_comp, (R + 1) * n)
    by_rank = jnp.argsort(re, stable=True)
    sort = by_rank[jnp.argsort(chain[by_rank], stable=True)].astype(i32)
    group = jnp.where(forest, chain_level * n + chain_comp, -1)[sort]
    same = jnp.concatenate((jnp.zeros(1, bool), (group[1:] == group[:-1]) & (group[1:] >= 0)))
    top = jnp.concatenate((~same[1:], jnp.ones(1, bool)))
    top_edge = jnp.where(top & (group >= 0), sort, E)
    big = n
    leaf = jnp.where(picks[0] >= 0, picks[0], E)                    # least edge of every vertex
    smin_v = jnp.full(E + 1, big, i32).at[leaf].min(rv)
    smax_v = jnp.full(E + 1, -1, i32).at[leaf].max(rv)
    up = jnp.where(top_edge < E, attach[jnp.minimum(top_edge, E - 1)], -1)
    up = jnp.where(up >= 0, up, E)
    sub = jnp.full(E + 1, big, i32)
    smin, smax = smin_v, smax_v
    for _ in range(R + 1):                                         # chains of level t are final after step t
        tops = sub[top_edge]
        smin = smin_v.at[jnp.where(up < E, up, E + 1)].min(tops, mode="drop")         # positions without a parent write nothing
        smax = smax_v.at[jnp.where(up < E, up, E + 1)].max(jnp.where(tops < big, tops, -1), mode="drop")
        run = _chain_minimum(smin[sort], ~same)
        sub = jnp.full(E + 1, big, i32).at[sort].set(run)
    pred = jnp.full(E, -1, i32).at[jnp.where(same, sort, E)].set(jnp.concatenate((jnp.full(1, E, i32), sort[:-1])), mode="drop")
    younger = jnp.where(pred >= 0, jnp.maximum(sub[jnp.maximum(pred, 0)], smin[:E]), smax[:E])
    mask = found >= 0
    birth = jnp.where(mask, order[jnp.clip(younger[jnp.maximum(found, 0)], 0, n - 1)], 0)
    death = jnp.where(mask, found, 0)
    oldest = jnp.full(n, big, i32).at[comp].min(rv)
    essential = jnp.zeros(n, bool).at[order[oldest[comp]]].set(True)
    return birth, death, mask, essential
