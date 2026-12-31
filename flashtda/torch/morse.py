'''
The middle degree of volumes (degree 1 of the cubical V-complex) through a discrete gradient, PyTorch.

Voxels are ordered by (value, index). The lower star of a voxel is the set of cells around it (6 edges, 12 squares,
8 cubes) whose other voxels are all earlier; its cells enter the filtration together, so they may be matched among
themselves: `flashtda/lower_stars.npz` (`scripts/make_lower_stars.py`) has for each of the 15,935 possible lower stars
the matching of ProcessLowerStars (Robins, Wood and Sheppard 2011). The unmatched cells are critical, and the
persistence of the volume is that of the Morse complex on them, whose boundary counts gradient paths modulo 2
(Robins et al., Theorems 6 and 11). A smooth volume has few critical cells: 297 / 671 / 452 / 77 in degrees 0 to 3
for 64^3 voxels of noise smoothed over 3 voxels, and 16,108 / 36,056 / 23,607 / 3,658 for 48^3 voxels of noise.

Steps (`h1_pairs`):
1. The gradient: 26 comparisons of ranks and one table gather per voxel.
2. Paths from voxels to minima and from cubes to maxima are pointers (a matched voxel has one edge, a matched cube one
   square): pointer jumping.
3. The two filters of the Discrete Morse Sandwich (Guillou, Vidal and Tierny 2023): a critical edge joins the minima
   of its ends, and those in the minimum spanning forest of that graph die in degree 0; a critical square joins the
   maxima on its two sides (or the outside), and those in the spanning forest taken from the top down are born in
   degree 2. The other critical edges are the rows and the other critical squares the columns of the matrix.
4. The boundary of a column: from the four edges of the square, an edge matched with a square goes on to the three
   other edges of that square, an edge matched with its voxel stops, a critical edge is an entry. All columns advance
   together as a list of (column, edge) pairs, pairs met twice cancel; the number of steps is the longest path (40 to
   70 on smooth 64^3 to 96^3 volumes), the work in total about one pair per voxel. These paths split and merge, so
   there is no pointer jumping; skipping the edges with a single continuation (70% of those visited) would only take
   the steps from 65 to 49 (measured on the smooth 64^3 volume), so the continuations of every edge are tabulated once
   and a step is two gathers and a sort.
5. `_f2.reduce` on the matrix (375 x 375 with 850 entries for the smooth 64^3 volume).

Checked against cripser and Gudhi in tests/test_cubical_torch.py.
'''
import itertools
import os

import numpy as np
import torch

from . import _compiled, _f2
from .sparse import msf_edges
from .._checks import require

DELTAS = [d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]              # the 26 cells of a star, as in the table
SLOT = {d: i for i, d in enumerate(DELTAS)}
VERTEX = 26
_DIM = [sum(map(abs, d)) for d in DELTAS]
_EDGES, _SQUARES, _CUBES = ([i for i, k in enumerate(_DIM) if k == dim] for dim in (1, 2, 3))
_AXIS = {(1, 0, 0): 0, (-1, 0, 0): 1, (0, 1, 0): 2, (0, -1, 0): 3, (0, 0, 1): 4, (0, 0, -1): 5}   # the six neighbours along the axes


def _along(d, i, x):
    return tuple(x if j == i else y for j, y in enumerate(d))


def _static():
    '''Small tables on the slots: see their use in `h1_pairs`.'''
    faces = [[SLOT[_along(d, i, 0)] for i in range(3) if d[i] and _DIM[s] > 1] for s, d in enumerate(DELTAS)]
    across = np.zeros((27, 27, 2), np.int64)                       # cube slot, its square slot -> the cube slot on the other side, the neighbour that must exist
    for c in _CUBES:
        d = DELTAS[c]
        for i in range(3):
            across[c, SLOT[_along(d, i, 0)]] = SLOT[_along(d, i, -d[i])], _AXIS[_along((0, 0, 0), i, -d[i])]
    sides = np.zeros((27, 2, 2), np.int64)                         # square slot -> its two cube slots, each with the neighbour that must exist
    corner = np.zeros((27, 4, 3), np.int64)                        # square slot -> per edge: offsets (as slots, 26: none) of its two ends, and the slot of the edge seen from the first end
    for s in _SQUARES:
        d = DELTAS[s]
        i = d.index(0)
        sides[s] = [[SLOT[_along(d, i, x)], _AXIS[_along((0, 0, 0), i, x)]] for x in (1, -1)]
        a, b = [j for j in range(3) if d[j]]
        ea, eb = _along((0, 0, 0), a, d[a]), _along((0, 0, 0), b, d[b])
        corner[s] = [[VERTEX, SLOT[ea], SLOT[ea]], [VERTEX, SLOT[eb], SLOT[eb]],          # the two edges at the voxel
                     [SLOT[ea], SLOT[d], SLOT[eb]], [SLOT[eb], SLOT[d], SLOT[ea]]]        # the two far edges
    opposite = [SLOT[tuple(-x for x in d)] for d in DELTAS]
    edge_axis = [[abs(x) for x in d].index(1) if _DIM[s] == 1 else 0 for s, d in enumerate(DELTAS)]
    return faces, across, sides, corner, opposite, edge_axis


_FACES, _ACROSS, _SIDES, _CORNER, _OPPOSITE, _EDGE_AXIS = _static()
_cache = {}


def _tables(device):
    if device not in _cache:
        data = np.load(os.path.join(os.path.dirname(__file__), "..", "lower_stars.npz"))
        t = lambda x: torch.as_tensor(x, device=device)
        _cache[device] = dict(keys=t(data["keys"]), partner=t(data["partner"]), across=t(_ACROSS), sides=t(_SIDES), corner=t(_CORNER),
                              axis=t(_EDGE_AXIS), back=t(_OPPOSITE))
    return _cache[device]


def _jump(pointer):
    '''The end of every chain of pointers; ceil(log2(longest chain)) steps.'''
    while True:
        step = pointer[pointer]
        if torch.equal(step, pointer):
            return pointer
        pointer = step


def _odd(key):
    '''The keys that occur an odd number of times.'''
    key, count = torch.unique(key, return_counts=True)
    return key[count % 2 == 1]


def walk(front: torch.Tensor, nxt: torch.Tensor, critical: torch.Tensor, span: int):
    '''The keys column * span + critical edge reached from the entries `front` by an odd number of paths, each edge
    going on to its next edges `nxt` (edges, 3; -1: none): `_compiled.paths` where the kernels load, else a loop.'''
    if _compiled.available(front.device):
        return _compiled.paths(front, nxt, critical, span)
    hits = []
    while front.shape[0]:
        column, edge = torch.div(front, span, rounding_mode="floor"), front % span
        hits.append(front[critical[edge]])
        step = nxt[edge].long()
        front = _odd((column[:, None] * span + step)[step >= 0])
    return _odd(torch.cat(hits))


def gradient(values: torch.Tensor, shape):
    '''
    The lower-star matching of the flat volumes values (B, n) of the given shape.

    Returns partner (B, n, 27) int8: for the 26 cells of the star of every voxel (`DELTAS`) and the voxel itself (slot
    26) the slot of the cell it is matched with, -1 when it is critical, -2 when the cell belongs to another voxel;
    rank (B, n): the place of every voxel in the order (value, index); exists (6, n): whether a voxel has its
    neighbour along each axis (`_AXIS`); offset (27,): the flat index of the voxel at every slot minus that of the
    voxel (slot 26: 0).
    '''
    B, n = values.shape
    dev = values.device
    T = _tables(dev)
    rank = torch.empty((B, n), dtype=torch.long, device=dev)
    rank.scatter_(1, torch.argsort(values, dim=1, stable=True), torch.arange(n, device=dev).expand(B, n))
    cube = rank.view(B, *shape)
    padded = torch.nn.functional.pad(cube, (1, 1) * 3, value=n)    # outside: never earlier
    present = [None] * 26
    for dim in (1, 2, 3):
        for s, d in enumerate(DELTAS):
            if _DIM[s] == dim:
                lower = padded[(slice(None),) + tuple(slice(1 + x, 1 + x + k) for x, k in zip(d, shape))] < cube
                for f in _FACES[s]:
                    lower = lower & present[f]
                present[s] = lower
    key = torch.zeros((B, n), dtype=torch.int32, device=dev)
    for s in range(26):
        key |= present[s].view(B, n).int() << s
    partner = T["partner"][torch.searchsorted(T["keys"], key.view(-1))].view(B, n, 27)
    where = torch.stack(torch.meshgrid(*[torch.arange(k, device=dev) for k in shape], indexing="ij"), dim=-1).view(n, 3)
    limit = torch.tensor(shape, device=dev) - 1
    exists = torch.stack([(where[:, i // 2] < limit[i // 2]) if i % 2 == 0 else (where[:, i // 2] > 0) for i in range(6)])
    stride = torch.tensor([shape[1] * shape[2], shape[2], 1], device=dev)
    offset = torch.cat(((torch.tensor(DELTAS, device=dev) * stride).sum(dim=1), torch.zeros(1, dtype=torch.long, device=dev)))
    return partner, rank, exists, offset


def h1_pairs(values: torch.Tensor, shape):
    '''
    Pairs in degree 1 of the V-construction of the flat volumes values (B, n) of the given 3-D shape.

    Returns birth, death (B, P): the voxel with which the edge that starts a class and the square that ends it enter;
    mask (B, P). Pairs of length zero are included; classes that never die (around a region at +inf) are not.
    '''
    B, n = values.shape
    require(3 * B * n < 2 ** 31, f"degree 1 numbers the edges of all volumes of a call in int32: at most {(2 ** 31 - 1) // 3:,} "
            f"voxels per call, here {B * n:,} (pass fewer volumes at a time)")
    dev = values.device
    T = _tables(dev)
    partner, rank, exists, offset = gradient(values, shape)
    N = B * n
    voxel = torch.arange(N, device=dev)
    flat = partner.view(N, 27)
    place = (rank + n * torch.arange(B, device=dev)[:, None]).view(N)             # the order of the voxels, volume after volume
    del rank
    here = exists.repeat(1, B)                                                    # (6, N)
    low = torch.tensor([sum(min(x, 0) * k for x, k in zip(d, (shape[1] * shape[2], shape[2], 1))) for d in DELTAS], device=dev)

    # voxels to minima
    to = flat[:, VERTEX].long()
    minimum = _jump(torch.where(to >= 0, voxel + offset[to.clamp(min=0)], voxel))
    # cubes to maxima; a cube is named by its corner of smallest index, N + b is the outside of volume b (one each: the
    # volumes stay separate graphs)
    pointer = torch.arange(N + B, device=dev)
    top = torch.zeros(N + B, dtype=torch.bool, device=dev)                        # the critical cubes and the outsides
    top[N:] = True
    outside = N + torch.div(voxel, n, rounding_mode="floor")
    for c in _CUBES:                                                              # every cube is in the star of one voxel
        v = torch.nonzero(flat[:, c] > -2)[:, 0]
        match = flat[v, c].long()
        name = v + low[c]
        other = T["across"][c][match.clamp(min=0)]                                # (k, 2)
        pointer[name] = torch.where(match == -1, name, torch.where(here[other[:, 1], v], v + low[other[:, 0]], outside[v]))
        top[name[match == -1]] = True
    maximum = _jump(pointer)

    def critical(slots):
        '''The critical cells at the given slots in the order of the filtration: voxel, slot.'''
        v, s = torch.nonzero(flat[:, slots] == -1, as_tuple=True)
        s = slots[s]
        order = torch.argsort(place[v] * 27 + s)
        return v[order], s[order]

    def forest(ends, volume, count, descending):
        '''Whether each arc (in the order of the filtration, or against it) is in the spanning forest of the graph on
        `count` nodes; `volume`: the volume of every arc (the arcs of a volume are in a row).'''
        E = ends.shape[0]
        arcs = torch.bincount(volume, minlength=B)
        if E and _compiled.available(dev):
            order = torch.arange(E, device=dev).flip(0) if descending else torch.arange(E, device=dev)
            start = torch.nn.functional.pad(torch.cumsum(arcs.flip(0) if descending else arcs, 0), (1, 0))
            pair = _compiled.kruskal if _compiled.available(dev, int(arcs.max())) else _compiled.elder
            dies = pair(start, ends[order, 0], ends[order, 1], torch.arange(count, device=dev), 0)
            return torch.zeros(E, dtype=torch.bool, device=dev).index_put_((order,), dies >= 0)
        weight = torch.arange(E, dtype=torch.float64, device=dev)
        found = msf_edges(ends[None], (-weight if descending else weight)[None], count)[0][0]
        inside = torch.zeros(E + 1, dtype=torch.bool, device=dev)
        inside[torch.where(found >= 0, found, E)] = True
        return inside[:E]

    def number(flag):
        '''Consecutive numbers for the flagged entries.'''
        return torch.cumsum(flag, 0) - 1, int(flag.sum())

    # rows: the critical edges that do not join two components
    ev, es = critical(torch.tensor(_EDGES, device=dev))
    node, count = number(flat[:, VERTEX] == -1)
    rows = ~forest(torch.stack((node[minimum[ev]], node[minimum[ev + offset[es]]]), dim=1), torch.div(ev, n, rounding_mode="floor"), count, False)
    ev, es = ev[rows], es[rows]
    # columns: the critical squares that do not close a cavity
    sv, ss = critical(torch.tensor(_SQUARES, device=dev))
    node, count = number(top)
    side = T["sides"][ss]                                                         # (C, 2, 2)
    ends = torch.where(here[side[..., 1], sv[:, None]], sv[:, None] + low[side[..., 0]], outside[sv][:, None])
    columns = ~forest(node[maximum[ends]], torch.div(sv, n, rounding_mode="floor"), count, True)
    sv, ss = sv[columns], ss[columns]
    # the tables of the forests go before the edge table is built (it was the peak with them alive: 243 B/voxel, rough 256^3)
    del minimum, maximum, pointer, top, node, outside, ends, side, columns, rows, to
    G, R = sv.shape[0], ev.shape[0]
    batch_of = lambda v: torch.div(v, n, rounding_mode="floor")
    if G == 0 or R == 0:
        empty = torch.zeros((B, 0), dtype=torch.long, device=dev)
        return empty, empty, empty.bool()

    # the boundary of every column on the critical edges, modulo 2. An edge is 3 * (its voxel of smaller index) + its axis.
    # For every edge once: whether it is critical, and the edges a path goes on to (the other edges of the square it is
    # matched with that are critical or matched with a square themselves; -1: none). A step of the loop is then two gathers.
    axis, back = T["axis"], T["back"]
    corner = T["corner"]
    least = torch.minimum(offset[corner[..., 0]], offset[corner[..., 1]])           # (27, 4): the end of smaller index of the edges of a square, from its voxel
    edges_of = lambda v, s: 3 * (v[:, None] + least[s]) + axis[corner[..., 2]][s]   # the four edges of the squares (voxel v, slot s)
    others = torch.zeros((27, 27, 3), dtype=torch.int32, device=dev)                # square slot, slot of one of its edges at the voxel -> its three other edges, as in `edges_of`
    for s_ in _SQUARES:
        for k in (0, 1):
            others[s_, int(corner[s_, k, 2])] = (3 * least[s_] + axis[corner[s_, :, 2]])[[j for j in range(4) if j != k]]
    forward = torch.tensor([SLOT[_along((0, 0, 0), i, 1)] for i in range(3)], device=dev)
    nxt = torch.empty((N, 3, 3), dtype=torch.int32, device=dev)
    is_critical = torch.empty((N, 3), dtype=torch.bool, device=dev)
    onward = torch.empty((N, 3), dtype=torch.bool, device=dev)
    # per voxel in int32 from here (3 N < 2^31; int64 temporaries of the loop were 33 of 182 bytes per voxel at its peak)
    voxel, place, step = torch.arange(N, dtype=torch.int32, device=dev), place.int(), offset.int()
    for i in range(3):                                                            # the edge of every voxel along axis i
        far = (voxel + step[forward[i]]).clamp(max=N - 1)
        later = place[far] > place                                                # it belongs to the star of its far end
        own, slot = torch.where(later, far, voxel), torch.where(later, back[forward[i]].int(), forward[i].int())
        to = torch.where(here[2 * i], flat[own, slot].int(), VERTEX)              # an edge that is not there goes nowhere
        is_critical[:, i] = to == -1
        onward[:, i] = (to >= 0) & (to != VERTEX)
        nxt[:, i] = others.view(-1, 3).index_select(0, to.clamp(min=0) * 27 + slot)   # one int32 index (two indices were
        nxt[:, i] += 3 * own[:, None]                                             # widened: 37 B/voxel of temporaries)
    is_critical, onward, nxt = is_critical.view(-1), onward.view(-1), nxt.view(-1, 3)
    live = is_critical | onward
    # from here on only nxt, is_critical, onward and live: the per-voxel tables go (about 140 bytes per voxel, 2026-12-09)
    del partner, flat, place, voxel, here, exists, far, own, slot, to, later, step
    for i in range(3):                                                            # an axis at a time: the gather takes int64 indices
        column = nxt[:, i]
        column.masked_fill_(~(onward & live[column.clamp(min=0)]), -1)
    del onward
    span = 3 * N
    first = edges_of(sv, ss)
    front = (torch.arange(G, device=dev)[:, None] * span + first)[live[first]]
    hits = walk(front, nxt, is_critical, span)
    del nxt, is_critical, live, front                                             # the walk is done
    column, edge = torch.div(hits, span, rounding_mode="floor"), hits % span
    row_edge = 3 * torch.minimum(ev, ev + offset[es]) + axis[es]                  # in the order of the filtration; find the row of an edge
    by_edge = torch.argsort(row_edge)
    at = torch.searchsorted(row_edge[by_edge], edge).clamp(max=R - 1)
    is_row = row_edge[by_edge][at] == edge
    column, row = column[is_row], by_edge[at[is_row]]

    # reduction, the volumes side by side: coordinates are the rows of a volume
    row_batch, column_batch = batch_of(ev), batch_of(sv)
    row_start = torch.searchsorted(row_batch, torch.arange(B, device=dev))
    K = int(torch.bincount(row_batch, minlength=B).max())
    owner = _f2.reduce_entries(column, row - row_start[row_batch[row]], column_batch, B, K).view(B, K)   # the column whose pivot is each row
    mask = owner < G
    P = int(mask.sum(dim=1).max())
    keep = torch.argsort(mask.int(), dim=1, descending=True, stable=True)[:, :P]
    mask = mask.gather(1, keep)
    local = lambda v: v - n * batch_of(v)
    birth = torch.where(mask, local(ev[(row_start[:, None] + keep).clamp(max=R - 1)]), 0)
    death = torch.where(mask, local(sv[owner.gather(1, keep).clamp(max=G - 1)]), 0)
    return birth, death, mask
