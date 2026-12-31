'''
Persistence of filtrations given by sparse graphs (PyTorch): graphs as padded edge lists.

Layout: a batch of B graphs on n vertices each, edges (B, E, 2) int64 tensor of vertex pairs,
values (B, E) float tensor of the filtration values of the edges; absent edges and padding
have the value inf. Edges are ordered by (value, index), a total order, so equal values are
ordered the same way everywhere.
'''
import itertools
import math

import torch

from . import _tuning


def _boruvka(edges: torch.Tensor, values: torch.Tensor, n: int, record: bool = False):
    '''
    Boruvka's algorithm on edge lists: at most ceil(log2(n)) rounds of O(E) parallel work, ended when no
    component has an edge left (one host check per round and per pointer-jumping step: with a fixed
    number of both, two graphs of 300 nodes took 1,075 kernel launches). In a round every component
    takes its least edge to another component and the joined components merge.

    Returns the forest edges (B, n - 1) in the order in which they were found (-1 beyond their
    number), their number (B,), the final components (B, n), and with `record` the round in which
    every edge was first picked (B, E; 0: never), the components after every round (R, B, n) and
    the picks of every round by component label (R + 1, B, n; -1: none, the last round empty).
    '''
    B, E = values.shape
    dev = values.device
    ar = torch.arange(n, device=dev)
    eidx = torch.arange(E, device=dev).expand(B, E)
    comp = ar.repeat(B, 1)                                         # component of a vertex: its smallest vertex
    inf, none = float("inf"), E
    rounds = max(1, math.ceil(math.log2(max(n, 2))))
    found = torch.full((B, n), -1, dtype=torch.long, device=dev)   # slot n - 1 takes the edges not kept
    count = torch.zeros((B, 1), dtype=torch.long, device=dev)
    level = torch.zeros((B, E + 1), dtype=torch.long, device=dev)  # column E takes the components without a pick
    comps, picks = [], []
    u, v = edges[..., 0], edges[..., 1]
    for r in range(1, rounds + 1):
        cu, cv = comp.gather(1, u), comp.gather(1, v)
        inner = cu == cv
        w = values.masked_fill(inner, inf)                         # edges inside a component do not count
        # Entries that do not count write the neutral value at their own vertex instead of their
        # component: atomic minima of most edges on the few labels of late rounds are slow on a
        # GPU (8.4M updates, 97% on one place: 17 ms against 1.5 ms spread)
        su, sv = torch.where(inner, u, cu), torch.where(inner, v, cv)
        low = torch.full((B, n), inf, dtype=values.dtype, device=dev)
        low = low.scatter_reduce(1, su, w, "amin").scatter_reduce(1, sv, w, "amin")
        # the least edge of every component: least value, then least index
        best_u = torch.where((w == low.gather(1, cu)) & (w < inf), eidx, none)
        best_v = torch.where((w == low.gather(1, cv)) & (w < inf), eidx, none)
        pick = torch.full((B, n), none, dtype=torch.long, device=dev)
        pick = pick.scatter_reduce(1, torch.where(best_u < none, cu, u), best_u, "amin")
        pick = pick.scatter_reduce(1, torch.where(best_v < none, cv, v), best_v, "amin")
        has = (pick < none) & (comp == ar)                         # component labels only
        if not bool(has.any()):                                    # no component has an edge to another: the forest is complete.
            break                                                  # Random graphs take 3 to 5 of the ceil(log2(n)) rounds
        if record:
            picks.append(torch.where(has, pick, -1))
            hit = torch.where(has, pick, E)
            first = torch.where(level.gather(1, hit) == 0, r, level.gather(1, hit))
            level.scatter_reduce_(1, torch.where(has, pick, ar % (E + 1)), torch.where(has, first, 0), "amax")     # 0: neutral, spread
        e = pick.clamp(max=E - 1)
        a, b = comp.gather(1, u.gather(1, e)), comp.gather(1, v.gather(1, e))
        ptr = torch.where(has, torch.where(a == ar, b, a), ar)
        twice = has & (ptr.gather(1, ptr) == ar)                   # the edge was chosen from both sides
        keep = has & ~(twice & (ar > ptr))
        place = torch.where(keep, count + _row_cumsum(keep) - 1, n - 1)
        found.scatter_(1, place, torch.where(keep, pick, -1))
        count = count + keep.sum(dim=1, keepdim=True)
        ptr = torch.where(twice & (ar < ptr), ar, ptr)
        while True:                                                # pointer jumping, at most ceil(log2(n)) steps
            step = ptr.gather(1, ptr)
            if torch.equal(step, ptr):
                break
            ptr = step
        comp = ptr.gather(1, comp)
        if record:
            comps.append(comp)
    count = count[:, 0]
    found = torch.where(ar < count[:, None], found, -1)[:, :n - 1]
    if not record:
        return found, count, comp
    picks.append(torch.full((B, n), -1, dtype=torch.long, device=dev))
    comps = torch.stack(comps) if comps else comp.new_zeros((0, B, n))
    return found, count, comp, level[:, :E], comps, torch.stack(picks)


def _nonempty(edges: torch.Tensor, values: torch.Tensor):
    '''The edge list, or one absent edge in place of an empty list (E = 0): the kernels index their
    edges, and no result has a shape that depends on E. NaN values are +inf: absent edges.'''
    if values.shape[1]:
        return edges, torch.where(values.isnan(), float("inf"), values)
    return edges.new_zeros((values.shape[0], 1, 2)), values.new_full((values.shape[0], 1), float("inf"))


def _row_cumsum(x: torch.Tensor):
    '''Cumulative sums along dim 1 as int64, by one scan of the flattened tensor minus the totals of
    the rows before: PyTorch scans along dim 1 in parallel over rows only (2 rows of 1M entries:
    3.97 ms, flattened 0.16 ms on an H100).'''
    c = torch.cumsum(x.reshape(-1).long(), 0).view(x.shape)
    return c - torch.nn.functional.pad(c[:-1, -1:], (0, 0, 1, 0))


def _prefix_min(x: torch.Tensor):
    '''Running minimum along dim 1 by doubling: ceil(log2 E) elementwise passes. torch.cummin
    (a scan that also returns indices) took 12.6 ms for 2 x 4M entries on an H100, 68% of the
    degree-0 persistence of two 1024 x 1024 images.'''
    x, y = x.clone(), torch.empty_like(x)                          # two buffers: no allocation per pass
    k = 1
    while k < x.shape[1]:
        y[:, :k] = x[:, :k]
        torch.minimum(x[:, k:], x[:, :-k], out=y[:, k:])
        x, y = y, x
        k *= 2
    return x


def msf_edges(edges: torch.Tensor, values: torch.Tensor, n: int):
    '''
    Minimum spanning forest of a batch of graphs by Boruvka's algorithm on edge lists. Returns
    (B, n - 1) int64 indices into the edge lists of the forest edges, in the order in which they
    were found, and (B,) their number (n - number of components); the rows beyond that number
    are -1.
    '''
    return _boruvka(*_nonempty(edges, values), n)[:2]


def h0_pairs(edges: torch.Tensor, edge_values: torch.Tensor, vertex_values: torch.Tensor):
    '''
    Pairs in degree 0 of the filtrations of a batch of graphs in which vertex v enters at
    vertex_values[b, v] and edge e at edge_values[b, e] >= the values of its ends (a vertex
    filtration has the larger end value; images use this with grid edges). The elder rule:
    when an edge joins two components, the one whose oldest vertex is younger dies.

    Args:
    edges: (B, E, 2) vertex pairs; edge_values: (B, E), inf for absent edges and padding;
    vertex_values: (B, n). Vertices are ordered by (value, index), edges by (value, index).

    Returns:
    birth: (B, n - 1) vertex of every pair (the oldest vertex of the component that dies)
    death: (B, n - 1) edge of every pair (index into the edge list)
    mask: (B, n - 1) True on the pairs (one per edge of the minimum spanning forest)
    essential: (B, n) True on the oldest vertex of every component, a class that never dies
    The bar of a pair is [vertex_values[birth], edge_values[death]]; pairs of length zero are
    included.

    Parallel form (depth O(log^2 n), every loop of fixed length): the Kruskal reconstruction tree
    (KRT) is read off the recorded Boruvka rounds. Every forest edge e belongs to a chain: the
    first round l from its own on whose component C picks, in round l + 1, an edge heavier than
    e (or nothing); the edges of one chain (l, C) are a path of the KRT in increasing order, and
    the heaviest one hangs below the edge that C picks next. (This construction follows PANDORA,
    Sao et al. 2024, with its contraction levels taken as Boruvka rounds; checked against
    sequential Kruskal in tests.) The oldest vertex below every KRT node is then a minimum
    along chains, level by level, and at every edge the child cluster with the younger oldest
    vertex dies.
    '''
    edges, edge_values = _nonempty(edges, edge_values)
    vertex_values = torch.where(vertex_values.isnan(), float("inf"), vertex_values)
    B, E = edge_values.shape
    n = vertex_values.shape[1]
    dev = edge_values.device
    order = torch.argsort(vertex_values, dim=1, stable=True)
    rv = torch.empty_like(order).scatter_(1, order, torch.arange(n, device=dev).expand(B, n))     # rank of a vertex
    re = torch.empty((B, E), dtype=torch.long, device=dev)
    re.scatter_(1, torch.argsort(edge_values, dim=1, stable=True), torch.arange(E, device=dev).expand(B, E))
    found, count, comp, level, comps, picks = _boruvka(edges, edge_values, n, record=True)
    R = comps.shape[0]
    u = edges[..., 0]
    forest = level > 0
    # chain of every forest edge: the first round l >= level whose component picks nothing heavier next
    chain_level = torch.zeros((B, E), dtype=torch.long, device=dev)
    chain_comp = torch.zeros((B, E), dtype=torch.long, device=dev)
    attach = torch.full((B, E), -1, dtype=torch.long, device=dev)
    for l in range(R, 0, -1):                                      # the smallest l wins
        C = comps[l - 1].gather(1, u)
        p = picks[l].gather(1, C)
        ok = forest & (level <= l) & ((p < 0) | (re < re.gather(1, p.clamp(min=0))))
        chain_level = torch.where(ok, l, chain_level)
        chain_comp = torch.where(ok, C, chain_comp)
        attach = torch.where(ok, p, attach)
    # the KRT: forest edges sorted by (chain, rank); the next edge of the same chain is the parent
    key = torch.where(forest, (chain_level * n + chain_comp) * E + re, (R + 1) * n * E)
    sort = torch.argsort(key, dim=1)
    group = torch.gather((chain_level * n + chain_comp).masked_fill(~forest, -1), 1, sort)
    same = torch.zeros((B, E), dtype=torch.bool, device=dev)       # sorted position i continues the chain of i - 1
    same[:, 1:] = (group[:, 1:] == group[:, :-1]) & (group[:, 1:] >= 0)
    top = torch.ones((B, E), dtype=torch.bool, device=dev)         # sorted position i is the heaviest edge of its chain
    top[:, :-1] = ~same[:, 1:]
    top_edge = torch.where(top & (group >= 0), sort, E)             # in edge indices
    # children outside the chain: the vertices whose least edge it is (their KRT parent), and the
    # tops of chains attached to it
    big = n
    first = picks[0]                                               # least edge of every vertex, -1 when isolated
    leaf = torch.where(first >= 0, first, E)
    smin_v = torch.full((B, E + 1), big, dtype=torch.long, device=dev).scatter_reduce(1, leaf, rv, "amin")
    smax_v = torch.full((B, E + 1), -1, dtype=torch.long, device=dev).scatter_reduce(1, leaf, rv, "amax")
    sub = torch.full((B, E + 1), big, dtype=torch.long, device=dev)        # oldest vertex below every edge
    up = torch.where(top_edge < E, attach.gather(1, top_edge.clamp(max=E - 1)), -1)
    up = torch.where(up >= 0, up, E)                               # the edge a chain top hangs below
    segments = _row_cumsum(~same)                                  # chain number along the sorted order
    offset = (segments.amax(dim=1, keepdim=True) - segments) * big  # earlier chains never win the running minimum
    spread = torch.where(up < E, up, torch.arange(E, device=dev))  # positions without a parent write neutral values at their own place
    for _ in range(R + 1):                                         # chains of level t are final after step t
        tops = sub.gather(1, top_edge)
        smin = smin_v.scatter_reduce(1, spread, torch.where(up < E, tops, big), "amin")
        smax = smax_v.scatter_reduce(1, spread, torch.where((up < E) & (tops < big), tops, -1), "amax")
        run = _prefix_min(smin.gather(1, sort) + offset) - offset
        sub = torch.full_like(sub, big).scatter_(1, sort, run)
    # the younger of the two child clusters dies at every forest edge
    pred = torch.full((B, E + 1), -1, dtype=torch.long, device=dev)
    pred.scatter_(1, torch.where(same, sort, E), torch.cat((torch.full((B, 1), E, device=dev), sort[:, :-1]), dim=1))
    pred = pred[:, :E]
    has_pred = pred >= 0
    younger = torch.where(has_pred, torch.maximum(sub.gather(1, pred.clamp(min=0)), smin[:, :E]), smax[:, :E])
    birth_rank = younger.gather(1, found.clamp(min=0))
    mask = found >= 0
    birth = torch.where(mask, order.gather(1, birth_rank.clamp(0, n - 1)), 0)
    death = torch.where(mask, found, 0)
    oldest = torch.full((B, n), big, dtype=torch.long, device=dev).scatter_reduce(1, comp, rv, "amin")
    essential = torch.zeros((B, n), dtype=torch.bool, device=dev)
    essential.scatter_(1, order.gather(1, oldest.gather(1, comp)), True)
    return birth, death, mask, essential


def radius_graph(x: torch.Tensor, r: float):
    '''
    The edges of one cloud x (n, d) of length at most r, as (E, 2) long vertex pairs u < v and their
    lengths (E,), from differences of coordinates (the same values as `distances.pair_distances`):
    the input of `h0_pairs` and `clique.h1_pairs` for persistence with a distance cutoff, without the
    n x n matrix. Up to RADIUS_GRID_MAX_DIM dimensions through a grid of cells (`_radius_graph_grid`)
    when the cells predict less work; above, over that many principal coordinates only with
    RADIUS_PRINCIPAL (off: its guard does not yet price candidates by the dimension). Otherwise rows in blocks, sorted along the coordinate of largest spread so
    that a block meets only the rows within r along it: squared distances from one matrix product
    per block select the candidates, with a margin above the rounding error of float32 products,
    and the candidates are measured exactly. With torch.cdist in exact mode the same graph of
    100,000 points in 10 dimensions took 14 s on an H100.
    '''
    n = x.shape[0]
    x = x.detach()
    low = x.shape[1] <= _tuning.RADIUS_GRID_MAX_DIM
    if n >= _tuning.RADIUS_GRID_MIN_POINTS and (low or _tuning.RADIUS_PRINCIPAL):
        out = _radius_graph_grid(x, r, x.double() if low else _principal(x, _tuning.RADIUS_GRID_MAX_DIM))
        if out is not None:
            return out
    # candidate test |a|^2 + |b|^2 - 2 a.b <= r^2 + rel (|a|^2 + |b|^2) + 1e-6, as one product of
    # (a, h_a, 1) and (-b, 1, h_b) with h = (1 - rel) |.|^2 / 2 (an addmm with the bias h_a + h_b
    # took 4 times as long). The margin covers the rounding of the product in the precision PyTorch
    # uses: TF32 is often forced (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 in NVIDIA containers: errors of
    # 0.012 at |x|^2 = 10, where a full float32 margin lost 0.06% of the edges)
    tf32 = torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() == "high"
    rel = 2e-2 if torch.get_float32_matmul_precision() == "medium" else (4e-3 if tf32 else 1e-4)
    k = int(x.var(dim=0).argmax()) if n > 1 else 0
    order = torch.argsort(x[:, k])
    y = x[order]
    h = 0.5 * (1 - rel) * (y * y).sum(dim=1, keepdim=True)
    one = torch.ones_like(h)
    rows, cols = torch.cat((y, h, one), dim=1), torch.cat((-y, one, h), dim=1)
    c = 0.5 * (r * r + 1e-6)
    step = max(1, _tuning.RADIUS_BLOCK // max(1, n))
    starts = list(range(0, n, step))
    key = y[:, k].contiguous()
    last = key[torch.tensor([min(i + step, n) - 1 for i in starts], device=x.device)]
    stops = torch.searchsorted(key, last + r * (1 + 1e-5) + 1e-6, right=True).tolist()    # |a_k - b_k| <= |a - b|
    edges, values = [], []
    for i, stop in zip(starts, stops):
        t = rows[i:i + step] @ cols[i:stop].T
        u, v = torch.nonzero(t <= c, as_tuple=True)
        del t
        keep = v > u                                               # v indexes y[i:], u the block: upper triangle
        u, v = u[keep] + i, v[keep] + i
        length = _lengths(y, u, v)
        ok = length <= r
        u, v = order[u[ok]], order[v[ok]]
        edges.append(torch.stack((torch.minimum(u, v), torch.maximum(u, v)), dim=1))
        values.append(length[ok])
    return torch.cat(edges), torch.cat(values)


def _lengths(x: torch.Tensor, u: torch.Tensor, v: torch.Tensor):
    '''Lengths |x[u] - x[v]| as `distances.pair_distances` computes them, in pieces of `CHUNK`
    coordinates (a block of candidates of wide points: 35 GB at once for 4096 coordinates).'''
    step = max(1, _tuning.CHUNK // x.shape[1])
    return torch.cat([(x[u[i:i + step]] - x[v[i:i + step]]).square().sum(dim=1).sqrt() for i in range(0, u.shape[0], step)]
                     or [x.new_zeros(0)])


def _principal(x: torch.Tensor, k: int):
    '''
    Coordinates of x (n, d) along k orthonormal directions of largest spread, in float64: an
    orthogonal projection, so points within r stay within r and a grid over them still finds every
    edge whatever the directions are. The directions come from `RADIUS_PCA_SAMPLE` points by four
    steps of subspace iteration with a generator of its own (the global random state is untouched),
    and the points are projected in pieces: no float64 copy of x and no d x d matrix, which matters
    for wide inputs (1M embeddings of 4096 coordinates are 32 GB in float64).
    '''
    n, d = x.shape
    g = torch.Generator(device=x.device).manual_seed(0)
    sample = x[torch.randperm(n, device=x.device, generator=g)[:_tuning.RADIUS_PCA_SAMPLE]].double()
    mean = sample.mean(dim=0)
    S = sample - mean
    Q = torch.linalg.qr(torch.randn(d, min(d, k + 5), dtype=torch.float64, device=x.device, generator=g)).Q
    for _ in range(4):
        Q = torch.linalg.qr(S.T @ (S @ Q)).Q
    V = Q @ torch.linalg.eigh((S @ Q).T @ (S @ Q))[1][:, -k:]      # orthonormal columns, largest spread last
    step = max(1, _tuning.CHUNK // d)
    return torch.cat([(x[i:i + step].double() - mean) @ V for i in range(0, n, step)])


def _radius_graph_grid(x: torch.Tensor, r: float, y: torch.Tensor):
    '''
    `radius_graph` through a grid of cells of side r over the float64 coordinates y (n, k), x itself
    or a projection of it that does not increase distances: a point is compared with the points of
    its own cell and of the 3^k - 1 cells around it (half of them, so that every pair is seen once),
    then measured exactly on x. Axes on which all points share one cell are left out. The work
    follows the local density, not n^2 (1M Gaussian points in 4 dimensions: 35 ms against 7.8 s for
    the blocks). None when the blocks do less work: a radius large against the cloud (few, full
    cells) or a grid with more cells than int64 keys.
    '''
    n = x.shape[0]
    if r <= 0 or not math.isfinite(r):
        return None
    grid = _grid(y, r * (1 + 1e-5) + 1e-12)                       # the ends of an edge in the same or adjacent cells despite rounding
    if grid is None:
        return None
    order, key_sorted, cells, counts, starts, stride = grid
    d = stride.shape[0]
    if 3 ** d * float(counts.double().square().sum()) > 0.25 * n * n:     # candidates against the pairs of the blocks
        return None
    x_sorted = x[order]
    edges, values = [], []
    offsets = [o for o in itertools.product((-1, 0, 1), repeat=d) if o > (0,) * d or o == (0,) * d]    # lexicographic half
    chunk = max(1, (1 << 25) // max(1, int(counts.max())))
    for o in offsets:
        shift = (torch.tensor(o, device=x.device) * stride).sum()
        for i in range(0, n, chunk):
            a, b = _members(key_sorted[i:i + chunk] + shift, cells, counts, starts)    # every point of the neighbouring cell
            a = a + i
            if o == (0,) * d:
                keep = b > a                                       # the same cell: each pair once
                a, b = a[keep], b[keep]
            length = _lengths(x_sorted, a, b)
            ok = length <= r
            u, v = order[a[ok]], order[b[ok]]
            edges.append(torch.stack((torch.minimum(u, v), torch.maximum(u, v)), dim=1))
            values.append(length[ok])
    return torch.cat(edges), torch.cat(values)


def _grid(y: torch.Tensor, side: float):
    '''
    The points of y (n, k) float64 in cells of the given side, for `_radius_graph_grid` and
    `sparse_rips.sparse_rips_graph`: (order, key, cells, counts, starts, stride), the points sorted by
    cell (order), the cell key of each in that order, the distinct keys with the count and the first
    place of their points, and the strides by which an offset in cells moves a key (one per axis
    kept). Axes on which all points share one cell are left out. None when the keys would not fit
    int64 or float64 rounding.
    '''
    # cell coordinates in float64: in float32, x - min rounds by an ulp of |x - min| (0.002 at 2e4),
    # far above the slack of side, and the two ends of an edge of length r fell two cells apart
    cell = torch.floor((y - y.amin(dim=0)) / side).long()        # (n, k) cell coordinates, >= 0
    spread = cell.amax(dim=0) > 0
    cell = cell[:, spread] if bool(spread.any()) else cell[:, :1]  # an axis of one cell finds nothing new
    extent = cell.amax(dim=0) + 3                                  # room for the offsets -1..1 without wrapping
    if int(extent.max()) >= 1 << 40 or math.prod(extent.tolist()) >= 1 << 62:    # float64 rounding below 1e-5 of a cell
        return None
    stride = torch.cumprod(torch.cat((torch.ones(1, dtype=torch.long, device=y.device), extent[:-1])), 0)
    key = ((cell + 1) * stride).sum(dim=1)
    order = torch.argsort(key)
    key = key[order]
    cells, counts = torch.unique_consecutive(key, return_counts=True)
    return order, key, cells, counts, torch.cumsum(counts, 0) - counts, stride


def _members(keys: torch.Tensor, cells: torch.Tensor, counts: torch.Tensor, starts: torch.Tensor):
    '''The pairs (i, p) of the cells keys (m,) of a `_grid`: i indexes keys, p every place (in the order
    of the grid) of a point in the cell keys[i]; none for a key of no point.'''
    at = torch.searchsorted(cells, keys).clamp(max=cells.shape[0] - 1)
    found = torch.nonzero(cells[at] == keys)[:, 0]
    cnt = counts[at[found]]
    i = found.repeat_interleave(cnt)
    p = starts[at[found]].repeat_interleave(cnt) + torch.arange(i.shape[0], device=keys.device) - (torch.cumsum(cnt, 0) - cnt).repeat_interleave(cnt)
    return i, p
