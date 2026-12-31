'''
Minimum spanning trees of complete weighted graphs in JAX, jit and vmap compatible.
The MST edges are the zero-dimensional persistence pairs of the Vietoris-Rips filtration.
'''

import jax
import jax.numpy as jnp
import numpy as np

from . import _tuning


def _mst_prim(D):
    '''Prim's algorithm: n - 1 sequential steps of O(n) work.'''
    n = D.shape[0]
    big = jnp.inf if jnp.issubdtype(D.dtype, jnp.floating) else jnp.iinfo(D.dtype).max     # integer ranks stay exact

    def step(t, state):
        in_tree, best, parent, edges = state
        j = jnp.argmin(jnp.where(in_tree, big, best)).astype(jnp.int32)
        edges = edges.at[t].set(jnp.stack((parent[j], j)))
        in_tree = in_tree.at[j].set(True)
        upd = D[j] < best
        return in_tree, jnp.where(upd, D[j], best), jnp.where(upd, j, parent), edges

    init = (jnp.zeros(n, bool).at[0].set(True), D[0], jnp.zeros(n, jnp.int32), jnp.zeros((n - 1, 2), jnp.int32))
    return jax.lax.fori_loop(0, n - 1, step, init)[3]


def _mst_minimax(D):
    '''
    MST through the minimax (bottleneck) path matrix, see `mst._mst_minimax`:
    ceil(log2(n - 1)) squarings in the (min, max) semiring on the ranks of the weights.
    '''
    n = D.shape[0]
    iu = np.triu_indices(n, 1)
    order = jnp.argsort(D[iu], stable=True)
    rank = jnp.zeros(order.shape[0], jnp.int32).at[order].set(jnp.arange(1, order.shape[0] + 1, dtype=jnp.int32))
    R = jnp.zeros((n, n), jnp.int32).at[iu].set(rank)
    R = R + R.T
    M = R
    for _ in range(max(1, int(np.ceil(np.log2(max(n - 1, 2)))))):
        M = jnp.min(jnp.maximum(M[:, :, None], M[None, :, :]), axis=1)
    a, b = jnp.nonzero(jnp.triu(R == M, 1), size=n - 1)
    return jnp.stack((a, b), axis=1).astype(jnp.int32)


def _mst_boruvka(D):
    '''
    Boruvka's algorithm, see `flashtda.torch.mst._mst_boruvka`: ceil(log2(n)) rounds of O(n^2)
    parallel work (a round at least halves the number of components; rounds after the last
    merge change nothing). Edges are compared by (weight, smaller end, larger end). Weights may
    be floats or integers (the ranks of the edges, which keep equal distances in their order).
    '''
    n = D.shape[0]
    big = jnp.inf if jnp.issubdtype(D.dtype, jnp.floating) else jnp.iinfo(D.dtype).max     # no edge
    ar = jnp.arange(n, dtype=jnp.int32)
    rounds = max(1, int(np.ceil(np.log2(n))))

    def step(state, _):
        comp, edges, count = state                                 # component of a vertex: its smallest vertex
        # Infinite weights join disconnected components last. Distinguish
        # those edges from a row with no outside neighbour (v == n).
        outside = comp[:, None] != comp[None, :]
        W = jnp.where(outside, D, big)
        w = jnp.min(W, axis=1)
        v = jnp.min(jnp.where(outside & (W == w[:, None]), ar[None, :], n), axis=1)
        low = jnp.full(n, big, D.dtype).at[comp].min(w)
        # edge of a component, at its label: the least (smaller end, larger end) among its lightest
        # edges, by two minima (a product code smaller * n + larger overflows int32 from 46341 points)
        small, large = jnp.minimum(ar, v), jnp.maximum(ar, v)
        best = (w == low[comp]) & (v < n)
        a = jnp.full(n, n, jnp.int32).at[comp].min(jnp.where(best, small, n))
        b = jnp.full(n, n, jnp.int32).at[comp].min(jnp.where(best & (small == a[comp]), large, n))
        has = a < n
        a, b = jnp.minimum(a, n - 1), jnp.minimum(b, n - 1)
        ptr = jnp.where(has, jnp.where(comp[a] == ar, comp[b], comp[a]), ar)
        twice = has & (ptr[ptr] == ar)                             # the edge was chosen from both sides
        keep = has & ~(twice & (ar > ptr))
        place = jnp.where(keep, count + jnp.cumsum(keep) - 1, n)            # the edges not kept are dropped
        edges = edges.at[place].set(jnp.stack((a, b), axis=1), mode="drop")
        ptr = jnp.where(twice & (ar < ptr), ar, ptr)
        for _ in range(rounds):                                    # pointer jumping
            ptr = ptr[ptr]
        return (ptr[comp], edges, count + jnp.sum(keep, dtype=jnp.int32)), None

    init = (ar, jnp.zeros((n, 2), jnp.int32), jnp.zeros((), jnp.int32))
    return jax.lax.scan(step, init, None, length=rounds)[0][1][:n - 1]


def mst_edges(D, method: str = "auto"):
    '''
    Edges (n - 1, 2) of the minimum spanning tree of a complete graph with symmetric weights D (n, n).
    method: "minimax" (log n large parallel steps, O(n^3) work), "boruvka" (log n parallel
    steps, O(n^2) work each), "prim" (n small sequential steps, O(n^2) work) or "auto"
    (minimax up to `_tuning.MINIMAX_MAX_POINTS` points for the backend, above it Boruvka on a GPU and Prim on the CPU)
    '''
    D = jax.lax.stop_gradient(D)
    # The ranking paths sort infinity last. Boruvka handles it directly.
    if jnp.issubdtype(D.dtype, jnp.floating):
        D = jnp.where(jnp.isfinite(D), D, jnp.inf)
    if method == "auto":
        backend = "cpu" if jax.default_backend() == "cpu" else "gpu"
        method = "minimax" if D.shape[0] <= _tuning.MINIMAX_MAX_POINTS[backend] else {"cpu": "prim", "gpu": "boruvka"}[backend]
    if method == "prim":                                           # Prim takes the first of equal weights: run it on the
        n = D.shape[0]                                             # ranks, which order equal distances as everywhere else
        iu = np.triu_indices(n, 1)
        rank = jnp.zeros(iu[0].size, jnp.int32).at[jnp.argsort(D[iu], stable=True)].set(jnp.arange(1, iu[0].size + 1, dtype=jnp.int32))
        R = jnp.zeros((n, n), jnp.int32).at[iu].set(rank)
        return _mst_prim(R + R.T)
    return {"minimax": _mst_minimax, "boruvka": _mst_boruvka}[method](D)
