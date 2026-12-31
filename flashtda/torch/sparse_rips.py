'''
Sparse Vietoris-Rips filtrations (PyTorch): persistence of one large cloud at every scale, with a
multiplicative guarantee, on a graph with O(n) edges when the cloud has low intrinsic dimension.

Why. The exact kernels pay for the scale they reach: the edges up to a scale r are n times the
number of points within r, so features much larger than the spacing of the points need the n x n
matrix (`h1`), and a cutoff graph (`sparse.radius_graph`, `clique`) only sees small features. A
large feature does not need all the points: at scale a, points closer than eps * a are
interchangeable. The sparse filtration of Sheehy (2013) in the form of Cavanna, Jahanseir and Sheehy
(2015) uses this: every point p has a radius lam(p) (below), its ball grows as in the Rips
filtration until the scale 2 lam(p) / eps, keeps that size, and the point leaves the filtration at
the scale 2 lam(p) / (eps (1 - eps)). The parametrisation is the one of Gudhi's sparse Rips complex.

What is computed. A weighted graph and a limit per vertex:
- lam: the first point has lam = inf; the points are added in rounds, each round a set of points
  farther than m / ratio from the points added before and from each other, m being the largest
  distance of a point to those added before (their covering radius); these get lam = m.
- edge uv, d its length, lam(v) <= lam(u): value d if d eps <= 2 lam(v); otherwise
  2 (d - lam(v) / eps) if d eps <= lam(u) + lam(v) and this value is at most the limit of v; otherwise absent.
- limit(v) = 2 lam(v) / (eps (1 - eps)). A simplex is in the complex while the largest value of its
  edges is at most the limits of its vertices (`clique.h1_pairs(..., limit)`).

Guarantee. The persistence module of this filtration is (1, 1 / (1 - eps))-interleaved with that of
the Rips filtration: after taking logarithms, the bars are within log(1 / (1 - eps)) of the Rips
bars in the bottleneck distance, in every degree. The proof of Cavanna, Jahanseir and Sheehy is
written for the radii of a farthest-point order; it uses that order only through the covering
property "for every s, the points with lam >= s are within s of every point", which the rounds
above have by construction (for s in (m', m], m' the covering radius after the round of m, those
points are the ones added so far). So the rounds can add many points at once, which a GPU needs,
at the price of radii up to `ratio` times those of the farthest-point order: about ratio^d times
more edges in intrinsic dimension d. `tests/test_sparse_rips_torch.py` checks the bound against Ripser.

Size. Every point has at most (c / eps)^O(d) neighbours of larger radius, d the doubling dimension
of the cloud: about 25 edges per point at eps = 0.5 on surfaces, 100 on 3-dimensional sets, 300 in
4 dimensions, and no saving at all on high-dimensional noise (Gaussian points in 16 dimensions and
token embeddings of BERT and Qwen2.5 keep the complete graph), where the dense kernels or subsets
(`subsample`) remain the tools.
'''
import bisect
import itertools

import torch

from . import _tuning
from .clique import h1_pairs, h2_pairs
from .distances import _working
from .sparse import _grid, _lengths, _members, h0_pairs
from .._checks import require


class NotSparse(RuntimeError):
    '''The sparse filtration of the cloud has more edges than the cap (`max_edges_per_point`): the cloud
    is not of low intrinsic dimension at this eps.'''


def _cross(a: torch.Tensor, b: torch.Tensor):
    '''Distances (rows, columns) between the points a and b from differences of coordinates.'''
    if a.shape[1] <= _tuning.DIFFERENCES_MAX_COORDINATES:
        return (a[:, None] - b[None]).square().sum(dim=2).sqrt()
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


def _matrix_lengths(D: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    '''The distances of the pairs (a, b) in a distance matrix D: read from the upper triangle (a matrix
    computed in floating point may differ from its transpose in the last bit), and zero from a point
    to itself whatever the diagonal holds (`torch.cdist` leaves about 1e-8 there).'''
    d = D[torch.minimum(a, b), torch.maximum(a, b)]
    return torch.where(a == b, torch.zeros_like(d), d)


def _separated(L: torch.Tensor, s: float):
    '''
    Which of k points with the distances L (k, k), taken in their order, form the greedy set of
    points farther than s from the points taken before (a mask): a point is taken when no earlier
    point within s is taken. Evaluated in rounds on the k x k matrix: the points with no undecided
    earlier neighbour are taken, their neighbours are dropped.
    '''
    k = L.shape[0]
    close = L <= s
    close.fill_diagonal_(False)
    earlier = close.tril(-1)                                       # [i, j]: j < i within s of i
    taken = torch.zeros(k, dtype=torch.bool, device=L.device)
    free = torch.ones(k, dtype=torch.bool, device=L.device)
    while bool(free.any()):
        new = free & ~(earlier & free).any(dim=1)
        taken |= new
        free &= ~new & ~(close & new).any(dim=1)
    return taken


def sparse_rips_graph(x: torch.Tensor, eps: float = 0.5, ratio: float | None = None, max_edges_per_point: float = 512,
                      rounds: torch.Tensor | None = None, dist: bool = False):
    '''
    The sparse Rips filtration of one cloud x (n, d), see the module docstring.

    Args:
    dist: x is the (n, n) matrix of the distances of a metric space (symmetric, with the triangle
    inequality: the guarantee is that of the metric; the values are read from the upper triangle
    and the diagonal is not read). For spaces without coordinates (shortest paths in a graph, a
    pseudo-metric of losses) and points that do not fit as coordinates. Every distance is read
    from the matrix, so the cost is that of the n^2 entries and only the reduction is saved: it
    pays where the exact kernels are slow, which they are not on the path of a training run
    (20,000 iterates: exact H1 0.9 s)
    eps: in (0, 1); the bars are within the factor 1 / (1 - eps) of the Rips bars
    ratio: > 1, how much farther than the farthest point the points of one round may be from each
    other (`_tuning.SPARSE_RATIO` by default). Smaller: fewer edges, more rounds
    max_edges_per_point: a cap on the edges, as an average over all n points. Beyond it `NotSparse`
    is raised as soon as it is known: the filtration is then no cheaper than what it replaces (on
    high-dimensional noise and on token embeddings it is the complete graph), and its memory would
    grow as n^2. Clouds of up to 1025 points never reach the default; surfaces have about 25 edges
    per point at eps = 0.5, 3-dimensional sets 100 to 140, 4-dimensional sets 300 (more for a
    smaller eps: raise the cap, or pass inf, where that is intended). `edges_per_point` estimates the
    number on a subset beforehand
    rounds: None, or the `limit` of an earlier call on the same points (moved): the points are added
    in the rounds of that call (equal limits: one round) and only the radii are computed anew, as the
    covering radii of the points of the rounds before. The covering property, hence the guarantee,
    holds for any rounds. What this buys: the bars then move continuously with the points as far as
    measured (a noisy circle moved by the size of its noise: largest step of the longest bar 0.0003
    with the rounds kept, 0.135 with rounds chosen anew at every step, 0.0006 for the exact bars),
    since the jumps of a sparse filtration come from choosing the points anew. What it costs: the
    points of a round drift together, so the edges grow (2.5 times on that path); choose the rounds
    anew every so many steps, where a jump is then possible

    Returns:
    edges: (E, 2) long, u < v
    values: (E,) the filtration values of the edges
    limit: (n,) the value at which every vertex leaves the filtration (inf for the first point)
    scale: (E,) 1 or 2, and anchors: (E, 2) long, with values = scale * |x[u] - x[v]| - (2 / eps) *
    |x[p] - x[q]| for the pair pq of an edge: the farthest point of the round of the edge's later end
    and the nearest point added before it, whose distance is the radius lam of that round, or a
    pair (v, v) of length zero for an edge of two growing balls. For differentiable values
    (`edge_values`)
    '''
    require(0 < eps < 1, "eps must be in (0, 1)")
    ratio = _tuning.SPARSE_RATIO if ratio is None else ratio
    require(ratio > 1, 'ratio must be above 1')
    x = _working(x.detach())
    n = x.shape[0]
    if n == 0:
        none = torch.zeros((0, 2), dtype=torch.long, device=x.device)
        return none, x.new_zeros(0), x.new_zeros(0), x.new_zeros(0), none
    bad = ~x.isfinite()
    if dist:                                                       # a point whose distances are NaN or infinite, as from such a coordinate
        bad.fill_diagonal_(False)
        out = bad.any(dim=1) & (bad | torch.eye(n, dtype=torch.bool, device=x.device)).all(dim=1)
        if bool((bad & ~out[:, None] & ~out[None, :]).any()):
            raise ValueError("a NaN or infinite distance between two points whose other distances are finite: not a metric with finite "
                             "distances (the covering radius would be infinite; take the finite components one by one)")
    else:
        out = bad.any(dim=1)
    if bool(out.any()):
        # a point with a NaN or infinite coordinate (NaN or infinite distances) is left out, as NaN is +inf (user, 2026-12-07):
        # no edges, limit 0 as the copies of added points. (Its distance NaN was taken as the farthest one, and an
        # infinite one gave an infinite covering radius that never fell: endless loops before)
        keep = torch.nonzero(~out)[:, 0]
        edges, values, part, scale, anchors = sparse_rips_graph(x[keep][:, keep] if dist else x[keep], eps, ratio, max_edges_per_point,
                                                                None if rounds is None else rounds[keep], dist)
        limit = torch.zeros(n, dtype=part.dtype, device=x.device)
        limit[keep] = part
        return keep[edges], values, limit, scale, keep[anchors]
    dev = x.device
    kappa = (2 - eps) / (eps * (1 - eps))                          # an edge is at most kappa times the smaller lam
    if dist:                                                       # every block of new points meets all points
        order, y, key, width = torch.arange(n, device=dev), x, torch.zeros(n, dtype=x.dtype, device=dev), 1

        def cross(rows, cols):
            return y[rows][:, cols]

        def lengths(a, b):
            return _matrix_lengths(y, a, b)
    else:
        # Rows sorted along the coordinate of largest spread: a block of new points then meets only the
        # points within the reach of its edges along that coordinate (as `sparse.radius_graph`)
        order = torch.argsort(x[:, int(x.var(dim=0).argmax()) if n > 1 else 0])
        y = x[order]
        key = y[:, int(x.var(dim=0).argmax()) if n > 1 else 0].contiguous()
        width = max(1, min(x.shape[1], _tuning.DIFFERENCES_MAX_COORDINATES))

        def cross(rows, cols):
            return _cross(y[rows], y[cols])

        def lengths(a, b):
            return _lengths(y, a, b)
    # Up to RADIUS_GRID_MAX_DIM coordinates and from RADIUS_GRID_MIN_POINTS points, the points in reach come from
    # a grid of cells of side the reach (float64 coordinates, as `sparse.radius_graph`): the 3^k cells around a
    # new point instead of the whole slab along one coordinate, which on surfaces and volumes held thousands of
    # points for each edge kept (a torus of 1M points: 124e9 distances for 27M edges, 4.4e9 pairs by the grid).
    # The grid is built anew in every round, at the reach of the round: cheaper than cells up to twice the reach
    # (rebuilt when it had halved: 2.4 against 1.9 s on that torus, shared GPU). Fewer points: the slabs, which
    # pay fewer launches and host syncs (20,000 points: 85 against 115 ms, the grid with 3 to 27 times less work)
    gridded = not dist and x.shape[1] <= _tuning.RADIUS_GRID_MAX_DIM and n >= _tuning.RADIUS_GRID_MIN_POINTS
    yd = y.double() if gridded else None
    first, turn = 0, 1                                             # the first point; the round at hand (with `rounds`)
    if rounds is not None:
        levels, level = torch.unique(rounds.detach(), return_inverse=True)     # increasing: the first point (inf) last
        require(rounds.shape[0] == n and int((level == levels.shape[0] - 1).sum()) == 1, "rounds: the limit of an earlier call on these points")
        by_round = torch.argsort((levels.shape[0] - 1 - level)[order], stable=True)   # places in y, round after round
        sizes = torch.bincount(levels.shape[0] - 1 - level).tolist()
        first, start = int(by_round[0]), 1
    lam = torch.zeros(n, dtype=x.dtype, device=dev)
    lam[first] = float("inf")
    added = torch.zeros(n, dtype=torch.bool, device=dev)
    added[first] = True
    gap = cross(slice(None), slice(first, first + 1))[:, 0].clone()    # distance to the nearest point added so far (a copy: of a matrix it is a view)
    anchor = torch.full((n,), first, dtype=torch.long, device=dev)  # that point
    eu, ev, el, es, ep, eq = [], [], [], [], [], []
    count, done = 0, 1                                             # edges so far, points added so far
    while rounds is None or turn < len(sizes):
        if rounds is None:
            top = torch.topk(gap, min(_tuning.SPARSE_BATCH, n))    # the farthest points, in decreasing order
            far = top.indices[:1]
        else:
            far = torch.argmax(gap)[None]
        # the covering radius as the length of one pair, by the formula of `edge_values`: the values
        # below are then functions of the coordinates, with their gradient
        base = anchor[far]
        radius = lengths(far, base)[0]
        m = float(radius)
        if m <= 0:
            break
        if rounds is None:
            cand = top.indices[top.values > m / ratio]
            new = torch.sort(cand[_separated(cross(cand, cand), m / ratio)]).values
        else:
            new = torch.sort(by_round[start:start + sizes[turn]]).values
            start, turn = start + sizes[turn], turn + 1
        lam[new] = m
        added[new] = True
        fresh = torch.zeros(n, dtype=torch.bool, device=dev)
        fresh[new] = True
        reach = kappa * m * (1 + 1e-5)
        shift = (2 / eps) * radius

        def take(a, b, d, reached):
            '''The edges of the new points a to the added points b at the distances d (pairs in reach).'''
            nonlocal count
            near = d * eps <= 2 * m
            value = torch.where(near, d, 2 * d - shift)            # the same expression as `edge_values`
            keep = near | ((d * eps <= lam[b] + m) & (value <= 2 * lam[new[0]] / (eps * (1 - eps))))    # as `limit` below
            eu.append(a[keep]), ev.append(b[keep]), el.append(value[keep])
            es.append(torch.where(near[keep], 1.0, 2.0).to(x.dtype))
            ep.append(torch.where(near[keep], a[keep], far)), eq.append(torch.where(near[keep], a[keep], base))
            count += eu[-1].shape[0]
            if count > max_edges_per_point * n:
                raise NotSparse(f"the sparse Rips filtration of {n} points at eps = {eps} has more than {max_edges_per_point:g} edges per point "
                                f"(reached after {done + reached} points, {count / (done + reached):.0f} edges for each of them): the cloud is not of low "
                                "intrinsic dimension at this eps. Use the dense kernels (`bars.cloud_bars`, up to about 10^4 points), subsets "
                                "(`subsample`), or a cutoff (`sparse.radius_graph` with `clique.h1_pairs`); `sparse_rips.edges_per_point` "
                                "estimates the size on a subset, and `max_edges_per_point` raises the cap.")
        grid = _grid(yd, reach * (1 + 1e-5) + 1e-12) if gridded else None    # the ends of an edge in reach in the same or adjacent cells
        gridded = grid is not None                                 # more cells than int64 keys: the slabs from here on (the reach only falls)
        if gridded:
            gorder, gkey, cells, counts, starts, stride = grid
            place = torch.empty(n, dtype=torch.long, device=dev)
            place[gorder] = torch.arange(n, device=dev)
            offsets = (torch.tensor(list(itertools.product((-1, 0, 1), repeat=stride.shape[0])), device=dev) * stride).sum(dim=1)
            # the points of the 3^k cells around each new point, in blocks of new points of at most SPARSE_BLOCK numbers
            # (the coordinates of a difference and about 8 indices for each pair)
            keys = (gkey[place[new]][:, None] + offsets).reshape(-1)
            at = torch.searchsorted(cells, keys).clamp(max=cells.shape[0] - 1)
            ends = torch.cumsum(torch.where(cells[at] == keys, counts[at], 0).view(new.shape[0], -1).sum(dim=1), 0).tolist()
            budget, k, i = max(1, _tuning.SPARSE_BLOCK // (width + 8)), offsets.shape[0], 0
            while i < len(ends):
                j = max(i + 1, bisect.bisect_right(ends, (ends[i - 1] if i else 0) + budget, lo=i))
                row, p = _members(keys[i * k:j * k], cells, counts, starts)
                a, b = new[i + torch.div(row, k, rounding_mode="floor")], gorder[p]
                L = lengths(a, b)
                pair = (L <= reach) & added[b] & (~fresh[b] | (b > a))
                take(a[pair], b[pair], L[pair], done + j)
                # the nearest added point of every point around: least distance, ties to the first new point (as the slabs)
                closer = L < gap[b]
                a, b, L = a[closer], b[closer], L[closer]
                best = gap.clone().scatter_reduce_(0, b, L, "amin")
                tie = L == best[b]
                arg = torch.full((n,), n, dtype=torch.long, device=dev).scatter_reduce_(0, b[tie], a[tie], "amin")
                better = best < gap
                gap = torch.where(better, best, gap)
                anchor = torch.where(better, arg, anchor)
                i = j
        else:
            lo = torch.searchsorted(key, key[new] - reach).tolist()
            hi = torch.searchsorted(key, key[new] + reach, right=True).tolist()
            i = 0
            while i < len(lo):                                     # blocks of new points with at most SPARSE_BLOCK distances
                j = i + 1
                while j < len(lo) and (j + 1 - i) * (hi[j] - lo[i]) * width <= _tuning.SPARSE_BLOCK:
                    j += 1
                rows, cols = new[i:j], slice(lo[i], hi[j - 1])
                L = cross(rows, cols)
                # edges to the points added so far (this round included, each pair of it once)
                c = torch.arange(cols.start, cols.stop, device=dev)
                a, b = torch.nonzero((L <= reach) & added[c] & (~fresh[c] | (c > rows[:, None])), as_tuple=True)
                a, b = rows[a], c[b]
                take(a, b, lengths(a, b), done + j)
                # the nearest added point of every point in reach
                best, arg = L.min(dim=0)
                better = best < gap[cols]
                gap[cols] = torch.where(better, best, gap[cols])
                anchor[cols] = torch.where(better, rows[arg], anchor[cols])
                i = j
        gap[new] = 0                                               # an added point: not left to the diagonal of a matrix
        done += new.shape[0]
    rest = torch.nonzero(~added)[:, 0]                             # copies of added points: a pendant edge of length 0
    eu.append(rest), ev.append(anchor[rest]), el.append(torch.zeros(rest.shape[0], dtype=x.dtype, device=dev))
    es.append(torch.ones(rest.shape[0], dtype=x.dtype, device=dev)), ep.append(rest), eq.append(rest)
    u, v = order[torch.cat(eu)], order[torch.cat(ev)]
    limit = torch.empty(n, dtype=x.dtype, device=dev)
    limit[order] = 2 * lam / (eps * (1 - eps))
    return (torch.stack((torch.minimum(u, v), torch.maximum(u, v)), dim=1), torch.cat(el), limit, torch.cat(es),
            torch.stack((order[torch.cat(ep)], order[torch.cat(eq)]), dim=1))


def edges_per_point(x: torch.Tensor, eps: float = 0.5, ratio: float | None = None, sample: int = 4096, generator: torch.Generator | None = None,
                    dist: bool = False):
    '''
    How sparse the sparse Rips filtration of the cloud x (n, d), or of the metric space with the
    distance matrix x (n, n) if dist = True, is, measured on a random subset of
    `sample` points (all points when n is smaller): the edges per point of the subset's filtration,
    and the edges per point of the complete graph on the subset, (m - 1) / 2. Far below the second
    number the route pays, and the number is then within about a factor of two of that of the whole
    cloud (subsets of 4096 of 100,000 points: a torus 35 for 30, uniform points in 3-D 121 for 137,
    2-dimensional patches at 64 centres in 16-D 14 for 25); close to it the cloud has no
    low-dimensional structure at this eps and this number of points (Gaussian points in 16-D: 2047.5
    of 2048), and the whole cloud will reach the cap of `sparse_rips_graph`. Without a `generator`
    the subset is drawn with a generator of its own (the global random state is untouched).
    '''
    n = x.shape[0]
    m = min(n, sample)
    if generator is None:
        generator = torch.Generator(device=x.device).manual_seed(0)
    if m < n:
        idx = torch.randperm(n, device=x.device, generator=generator)[:m]
        x = x[idx][:, idx] if dist else x[idx]
    edges = sparse_rips_graph(x, eps, ratio, float("inf"), dist=dist)[0]
    return edges.shape[0] / max(m, 1), (m - 1) / 2


def _pair_lengths(x: torch.Tensor, pairs: torch.Tensor):
    sq = (x[pairs[..., 0]] - x[pairs[..., 1]]).square().sum(dim=-1)
    pos = sq > 0
    return torch.where(pos, torch.where(pos, sq, torch.ones_like(sq)).sqrt(), torch.zeros_like(sq))


def edge_values(x: torch.Tensor, edges: torch.Tensor, scale: torch.Tensor, anchors: torch.Tensor, eps: float, dist: bool = False):
    '''
    The filtration values of the edges (..., 2) of `sparse_rips_graph(x, eps)`, differentiable with
    respect to x (n, d), or to the distance matrix x (n, n) if dist = True: scale * (length of the
    edge) - (2 / eps) * (length of its pair). This is the whole dependence of a value on the
    coordinates while the choices of the construction (rounds, nearest points, which rule an edge
    falls under) stay as they are.
    '''
    x = _working(x)
    if dist:
        return scale * _matrix_lengths(x, edges[..., 0], edges[..., 1]) - (2 / eps) * _matrix_lengths(x, anchors[..., 0], anchors[..., 1])
    return scale * _pair_lengths(x, edges) - (2 / eps) * _pair_lengths(x, anchors)


def sparse_rips_bars(x: torch.Tensor, dim: int = 1, eps: float = 0.5, ratio: float | None = None, max_edges_per_point: float = 512,
                     rounds: torch.Tensor | None = None, dist: bool = False):
    '''
    Bars of the sparse Rips filtration of one cloud x (n, d), or of the metric space with the
    distance matrix x (n, n) if dist = True, in dimension 0, 1 or 2, differentiable with
    respect to x: every bar is within the factor 1 / (1 - eps) of a bar of the Rips filtration, in birth
    and in death (bars shorter than that factor may be missing or extra), see the module docstring.

    Returns bars (P, 2) of [birth, death]. In dimension 0 the n - 1 bars [0, death] (the class that
    never dies is omitted); in dimensions 1 and 2 the bars of positive length. Raises `NotSparse` when the
    filtration has more than `max_edges_per_point` edges per point (see `sparse_rips_graph`).
    A value is the length of an edge or, for an edge to a point that has stopped growing, twice the
    length minus 2 / eps times the radius of that point, itself the length of a pair of points; the
    gradient is that of these lengths, the pairing and the choices of the construction held fixed,
    as in `bars`.

    Unlike the Rips bars, these bars are not continuous in x: which points stop and leave is a
    choice, and when it changes the bars jump, within the guarantee (two clouds that are close have
    bars within twice log(1 / (1 - eps)) of each other on the logarithmic scale; on a moving noisy
    circle the longest bar jumps by about 0.135, `tests/test_sparse_rips_torch.py`). In a training loop pass `rounds`, the
    `limit` of `sparse_rips_graph` at an earlier step, to keep that choice between the steps at which
    it is made anew (see `sparse_rips_graph`): the jumps are then confined to those steps.
    '''
    require(dim in (0, 1, 2), "Only dimensions 0, 1 and 2 are implemented for sparse filtrations")
    n = x.shape[0]
    with torch.no_grad():
        edges, values, limit, scale, anchors = sparse_rips_graph(x, eps, ratio, max_edges_per_point, rounds, dist)
        if dim == 0:
            _, death, mask, _ = h0_pairs(edges[None], values[None], torch.zeros((1, n), dtype=values.dtype, device=x.device))
            death = death[0][mask[0]]
        else:
            birth, death, mask, _ = (h1_pairs if dim == 1 else h2_pairs)(edges[None], values[None], n, limit[None])
            birth, death = birth[0][mask[0]], death[0][mask[0]]
            keep = values[death] > values[birth]
            birth, death = birth[keep], death[keep]
    end = edge_values(x, edges[death], scale[death], anchors[death], eps, dist)
    start = torch.zeros_like(end) if dim == 0 else edge_values(x, edges[birth], scale[birth], anchors[birth], eps, dist)
    return torch.stack((start, end), dim=1)
