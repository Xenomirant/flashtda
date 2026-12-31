'''
Betti matching loss of 2-D and 3-D segmentations in PyTorch (Stucki, Paetzold, Shit, Menze, Bauer, "Topologically faithful
image segmentation via induced matching of persistence barcodes", ICML 2023), as its official code computes it.

Three images take part: the prediction I, the label J and their comparison image C (the union: the pointwise maximum
for superlevel sets). In degrees 0 and 1 the barcodes of I, J and C and the image barcodes of I and J in C are all
elder-rule runs (`_compiled.elder`, `sparse.h0_pairs`): degree 0 on the pixel grid (edges in the order of C for the image barcodes, the
ages of the pixels from I or J), degree 1 on its dual (the squares and the outside, edges in reverse order, the ages of
the squares from C for the image barcodes; an image barcode runs on the merging edges of the order alone, `_pairs`);
in 2-D no matrix reduction is needed (Stucki et al. 2024). A pair of I and a pair of J are matched when their image
pairs lead to the same pair of C (the induced matching of Bauer and Lesnick).
The loss is the sum of 2 ((b_I - b_J)^2 + (d_I - d_J)^2) over the matched pairs and of (b - d)^2 over the others, the
essential class of degree 0 included (its death counts as 0 for superlevel sets, 1 for sublevel sets).

Cells are in the order of the official code (V-construction: by value, ties by the reverse of the order in which the
pixels, row by row, claim their cubes), so the pairs, the matching and the loss are those of the official code, ties
and binary labels included (tests); the gradient reaches the pixel whose value a cell takes, as there.

Volumes (B, D, H, W) follow the official 3-D code (Stucki, Buergin, Paetzold, Bauer, "Efficient Betti matching enables
topology-aware 3D segmentation via persistent homology", 2024): cubes of one dimension in the order (value, cube index)
for sublevel sets, the comparison the minimum; degrees 0 and 2 by the elder rule as above (degree 2 on the dual graph
of the cubes and the outside), degree 1 by reducing the boundary matrix of the squares with the columns in C's order and
the rows in the order of I (J) for the image barcodes, of the image itself for its barcode (`_middle`: the squares
whose columns reduce to zero and the edges that cannot be pivots leave first, the pairs apparent in both orders leave
with a walk along them, `_f2.reduce_entries` reduces the rest; the columns of the image barcodes go in the order of
the rows inside every run between the columns whose pivot the matching reads, `_image_order`). Cubes are numbered in
int32 and every degree is matched before the next begins (`_volume_pairs`: about 900 to 1,080 bytes per voxel at the peak
outside the reduction, at most 178 M voxels per call). The pairs and the loss are those of tests/_reference.py's
`ref_betti_matching_3d`, which follows that code; the class of degree 0 that never dies is in the loss as for images
(the official 3-D code leaves it out), as is the frame with `relative`.
'''

import torch

from . import _compiled
from .sparse import h0_pairs
from .._checks import require


def _grid(m: int, n: int, device):
    '''Edges (E, 2) of the m x n pixel grid (the horizontal ones, then the vertical ones) and, for every edge, the two dual
    nodes it separates: squares numbered r (n - 1) + s and the outside S = (m - 1)(n - 1).'''
    idx = torch.arange(m * n, device=device).view(m, n)
    h = torch.stack((idx[:, :-1].reshape(-1), idx[:, 1:].reshape(-1)), 1)
    v = torch.stack((idx[:-1, :].reshape(-1), idx[1:, :].reshape(-1)), 1)
    S = (m - 1) * (n - 1)
    sq = torch.full((m + 1, n + 1), S, device=device, dtype=torch.long)   # the squares in a ring of outside
    sq[1:m, 1:n] = torch.arange(S, device=device).view(m - 1, n - 1)
    # horizontal edge (i, j)-(i, j+1): squares (i-1, j) and (i, j); vertical edge (i, j)-(i+1, j): squares (i, j-1) and (i, j)
    hd = torch.stack((sq[0:m, 1:n].reshape(-1), sq[1:m + 1, 1:n].reshape(-1)), 1)
    vd = torch.stack((sq[1:m, 0:n].reshape(-1), sq[1:m, 1:n + 1].reshape(-1)), 1)
    return torch.cat((h, v)), torch.cat((hd, vd)), S


def _ranks(key: torch.Tensor):
    return torch.empty_like(key).scatter_(1, key.argsort(1), torch.arange(key.shape[1], device=key.device).expand_as(key))


def _orders(P: torch.Tensor, m: int, n: int):
    '''The order of the official code on the flat images P (B, m n), for sublevel sets: by value; among equal values the
    official code hands out positions from the top, pixel by pixel in row-major order, each pixel claiming first the
    squares, then the edges around it that no pixel has claimed (in a fixed order of directions), so the cubes of a pixel
    come in the reverse of that order. Returns the ranks of the pixels (B, N), the edges in their order (B, E), the ranks
    of the squares (B, S), and the pixel that every edge and square takes its value from.'''
    B, N = P.shape
    dev = P.device
    srt, order = torch.sort(P, dim=1, stable=True)
    dense = torch.zeros_like(order)
    dense[:, 1:] = (srt[:, 1:] != srt[:, :-1]).cumsum(1)
    level = torch.empty_like(order).scatter_(1, order, dense)         # equal values, equal level
    idx = torch.arange(N, device=dev)
    g, i = P.view(B, m, n), idx.view(m, n)
    # an edge takes the end with the larger value, the earlier pixel on ties; directions up 0, left 1, down 2, right 3
    first = g[:, :, :-1].reshape(B, -1) >= g[:, :, 1:].reshape(B, -1)                       # horizontal edges
    hc, hq = torch.where(first, i[:, :-1].reshape(-1), i[:, 1:].reshape(-1)), torch.where(first, 3, 1)
    first = g[:, :-1, :].reshape(B, -1) >= g[:, 1:, :].reshape(B, -1)                       # vertical edges
    vc, vq = torch.where(first, i[:-1, :].reshape(-1), i[1:, :].reshape(-1)), torch.where(first, 2, 0)
    ec, eq = torch.cat((hc, vc), 1), torch.cat((hq, vq), 1)
    # a square takes the first of its largest corners (row-major), which sees it down-right 3, down-left 2, up-right 1, up-left 0
    corners = torch.stack((i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]), -1).reshape(-1, 4)
    k = P[:, corners].argmax(-1)
    sc = corners[None].expand(B, -1, -1).gather(2, k[..., None])[..., 0]
    position = lambda c, q: level.gather(1, c) * (4 * N) + (4 * N - 1 - (c * 4 + q))
    return _ranks(level * N + (N - 1 - idx)), position(ec, eq).argsort(1), _ranks(position(sc, 3 - k)), ec, sc


def _pairs(edges: torch.Tensor, order: torch.Tensor, age: torch.Tensor):
    '''The elder rule on B connected graphs with node ages (B, nodes) (places in the order of entry: the smaller, the
    older) and their edges in the order of the filtration, order (B, M) (ids into edges (E, 2)): all the edges, or the
    merging ones alone (which edges merge follows from their order, whatever the ages). Returns (B, nodes - 1) int64
    each: the node every merging edge retires, that edge, and the merging edges in the order of the filtration. By the
    compiled kernels where they load (`kruskal` on graphs of few edges, `elder` on large ones; the pairs come in the
    order of the edges), else `sparse.h0_pairs` (in its own order); the orders are strict, so both give the same pairs.'''
    B, M = order.shape
    dev = order.device
    if _compiled.available(dev):
        end = lambda k: edges[:, k][order].reshape(-1).long()          # (no name: the kernel alone holds them)
        pair = _compiled.kruskal if _compiled.available(dev, edges.shape[0]) else _compiled.elder
        dies = pair(torch.arange(B + 1, device=dev) * M, end(0), end(1), age.reshape(-1).long(), age.shape[1]).view(B, M)
        # more edges than a spanning tree: keep the merging ones, nodes - 1 a graph, by a stable sort of the mask (boolean
        # indexing would wait for the count on the host)
        if M >= age.shape[1]:
            merging = torch.sort((dies < 0).to(torch.int8), dim=1, stable=True).indices[:, :age.shape[1] - 1]
            dies, order = dies.gather(1, merging), order.gather(1, merging)
        order = order.long()
        return dies, order, order
    order = order.long()
    birth, place, _, _ = h0_pairs(edges[order].long(), torch.arange(M, device=dev).expand(B, -1).double(), age.double())
    return birth, order.gather(1, place), order.gather(1, place.sort(1).values)


def _induced(birth, ok, image_birth, image_death, death_C, ok_C, cells: int):
    '''For every pair of C, the pair of I (births birth, kept where ok) that the image pairs (image_birth in the cells of I,
    -1 for none, image_death in those of C) lead to it, -1 if none. Births and deaths of pairs are distinct cells, so this
    is a join.'''
    B, K = birth.shape
    dev = birth.device
    def by_cell(cell, keep, count):
        out = torch.full((B, count + 1), -1, device=dev, dtype=torch.long)
        return out.scatter_(1, torch.where(keep, cell, count), torch.arange(cell.shape[1], device=dev).expand_as(cell))[:, :count]
    nb, nd = cells
    pI = by_cell(birth, ok, nb).gather(1, image_birth.clamp(0, nb - 1))
    pC = by_cell(death_C, ok_C, nd).gather(1, image_death.clamp(max=nd - 1))
    hit = (image_birth >= 0) & (pI >= 0) & (pC >= 0)
    KC = death_C.shape[1]
    out = torch.full((B, KC + 1), -1, device=dev, dtype=torch.long)
    return out.scatter_(1, torch.where(hit, pC, KC), torch.where(hit, pI, -1))[:, :KC]


_CELLS = {}


def _cells(shape, device):
    '''The cubes of the V-complex of a volume of the given shape (X, Y, Z), each dimension in the order of the official
    cube index (x, y, z, type), voxel v = (x Y + y) Z + z, in int32: for edges, squares and cubes their corners (largest
    index first), the ends of the edges, the faces of the squares (positions among the edges), the two sides of every
    square (positions among the cubes; Q, their number, is the outside) and the cofaces of the edges (positions among the
    squares, S, their number, for none). Only the last shape of a device is kept (245 bytes per voxel; kept for every
    shape, 12 crop shapes held 5.3 GB in int64), so shapes that alternate are built at every call (41 ms at 128^3, where
    a call takes 300 to 830; 2026-12-13).'''
    key = (tuple(shape), str(device))
    if key not in _CELLS:
        for other in [k for k in _CELLS if k[1] == key[1]]:
            del _CELLS[other]
        X, Y, Z = shape
        n = X * Y * Z
        new = dict(dtype=torch.int32, device=device)
        stride, limit = torch.tensor([Y * Z, Z, 1], **new), torch.tensor(shape, **new) - 1
        v = torch.arange(n, **new)
        at = torch.stack((v // (Y * Z), v // Z % Y, v % Z), 1)         # (n, 3)
        room = at < limit
        def listed(spans):
            '''Voxel and type of the cubes spanning the axes spans[t] for type t, in the order (voxel, type).'''
            w, t = torch.nonzero(torch.stack([room[:, axes].all(-1) for axes in spans], 1), as_tuple=True)   # row-major: by voxel, then type
            return w.int(), t.int()
        ev, et = listed([[0], [1], [2]])                               # edges along axis t
        sv, st = listed([[1, 2], [0, 2], [0, 1]])                      # squares across axis t
        E, S = ev.shape[0], sv.shape[0]
        ecorner = torch.stack((ev + stride[et], ev), 1)
        a, b = (st + 1) % 3, (st + 2) % 3
        a, b = torch.minimum(a, b), torch.maximum(a, b)
        scorner = torch.stack((sv + stride[a] + stride[b], sv + stride[a], sv + stride[b], sv), 1)
        scorner = scorner.sort(1, descending=True).values
        cv = v[room.all(-1)]
        Q = cv.shape[0]
        ccorner = cv[:, None] + (torch.stack(torch.meshgrid(*[torch.arange(2, **new)] * 3, indexing="ij"), -1).view(8, 3) * stride).sum(1).int()
        ccorner = ccorner.sort(1, descending=True).values
        edge_at = torch.full((3 * n,), -1, **new)
        edge_at[3 * ev + et] = torch.arange(E, **new)
        faces = torch.stack((edge_at[3 * sv + a], edge_at[3 * sv + b], edge_at[3 * (sv + stride[b]) + a], edge_at[3 * (sv + stride[a]) + b]), 1)
        cube_at = torch.full((n,), Q, **new)
        cube_at[cv] = torch.arange(Q, **new)
        pos = at.view(-1)[3 * sv + st]
        below = torch.where(pos >= 1, cube_at[(sv - stride[st]).clamp(min=0)], Q)
        above = torch.where(pos < limit[st], cube_at[sv], Q)
        sides = torch.stack((below, above), 1)
        del edge_at, cube_at, pos, below, above
        # the edge along t at voxel v lies in the squares across each other axis a, at v and one step back along the third axis
        square_at = torch.full((3 * n,), S, **new)
        square_at[3 * sv + st] = torch.arange(S, **new)
        a, b = (et + 1) % 3, (et + 2) % 3
        back = lambda across, along: torch.where(at.view(-1)[3 * ev + along] >= 1, square_at[3 * (ev - stride[along]).clamp(min=0) + across], S)
        cofaces = torch.stack((square_at[3 * ev + a], back(a, b), square_at[3 * ev + b], back(b, a)), 1).sort(1).values
        _CELLS[key] = dict(ends=ecorner.flip(1), corners=(ecorner, scorner, ccorner), faces=faces, sides=sides,
                           cofaces=cofaces, sizes=(n, E, S, Q))
    return _CELLS[key]


def _rank(values: torch.Tensor):
    '''The entries of every row in the order (value, position) and the place of every entry in that order, int32.'''
    order = torch.sort(values, dim=1, stable=True).indices
    place = torch.arange(values.shape[1], dtype=torch.int32, device=values.device).expand_as(order)
    return order.int(), torch.empty_like(place).scatter_(1, order, place)


def _middle(row_rank, col_rank, row_out, col_out, faces, cofaces):
    '''
    Degree 1 of volumes by reducing the boundary matrix of the squares (B problems): the columns in the order col_rank
    (B, S), the rows in the order row_rank (B, E) (one order for a barcode, `_image_order` and that of I for an image
    barcode); ranks and tables (`_cells`) in int32.
    row_out (B, E): edges that are no pivot (the deaths of degree 0 in the order of the rows: a reduced column is a cycle,
    whose last edge closes it); col_out (B, S): squares whose column reduces to zero (the births of degree 2 in the order
    of the columns). Returns for every square the edge its column ends at, -1 for none (int32).

    A square s whose last face e (in the order of the rows) has s as its first coface (in the order of the columns,
    among those not out) is a pair at once, and both leave the matrix (an apparent pair of the two orders; Morse
    theory): every later column with e gets s added, so the boundary of the other squares runs on along these pairs to
    the remaining edges (`morse.walk`), earlier edges at every step. The rest is reduced by `_f2.reduce_entries`.
    Arrays leave after their last use (`del`): the peak of a volume is here or in the elder rule (`_volume_pairs`).
    '''
    B, S = col_rank.shape
    E = row_rank.shape[1]
    dev = col_rank.device
    if S == 0:
        return torch.full((B, 0), -1, dtype=torch.int32, device=dev)
    count = lambda k: torch.arange(k, dtype=torch.int32, device=dev)
    squares, edges, rowS, rowE = count(S), count(E), S * count(B)[:, None], E * count(B)[:, None]
    # the last face of every square in the order of the rows, and its place among the faces: a running maximum
    best, pos = row_rank[:, faces[:, 0]], torch.zeros((B, S), dtype=torch.uint8, device=dev)
    for j in range(1, 4):
        r = row_rank[:, faces[:, j]]
        pos.masked_fill_(r > best, j)
        best = torch.maximum(best, r)
    last = faces.view(-1)[4 * squares + pos]                             # (B, S)
    # the first coface of every edge in the order of the columns, among those not out: a running minimum
    rank = torch.cat((torch.where(col_out, S, col_rank), torch.full((B, 1), S, dtype=torch.int32, device=dev)), 1)
    best, first = rank[:, cofaces[:, 0]], cofaces[:, 0].expand(B, -1)
    for c in cofaces.T[1:]:
        r = rank[:, c]
        first = torch.where(r < best, c, first)
        best = torch.minimum(best, r)
    first = torch.where(best < S, first, -1)                             # (B, E)
    del best, r, rank
    square = first.clamp(min=0)
    paired = ~col_out & (first.view(-1)[last + rowE] == squares)         # squares
    paired_edge = (first >= 0) & (last.view(-1)[square + rowS] == edges)
    pivot = torch.where(paired, last, -1)
    columns = ~col_out & ~paired
    rows = ~row_out & ~paired_edge
    del first, last, paired, squares, edges
    if not bool(columns.any()):
        return pivot
    from ._f2 import reduce_entries
    from .morse import walk
    span = B * E
    live = (rows | paired_edge).view(-1)
    # the next edges of a paired edge: the three other faces of its square (face k, from the edge's own place on k + 1)
    pos = pos.view(-1)[square + rowS]
    nxt = torch.empty((span, 3), dtype=torch.int32, device=dev)
    for k in range(3):
        g = faces.view(-1)[4 * square + k + (pos <= k)] + rowE
        nxt[:, k] = torch.where(paired_edge & live[g], g, -1).view(-1)
    del pos, square, g, paired_edge
    # the critical columns, in the order of the columns of every problem
    cb, cs = torch.nonzero(columns, as_tuple=True)
    order = torch.argsort(cb * S + col_rank[cb, cs])
    cb, cs = cb[order], cs[order]
    G = cb.shape[0]
    start = (torch.arange(G, device=dev)[:, None] * span + cb[:, None] * E + faces[cs]).view(-1)
    hits = walk(start[live[start % span]], nxt, rows.view(-1), span)
    del nxt, start, live
    # the rows of a problem in its order of rows: their coordinates (every hit is at a row)
    rb, re = torch.nonzero(rows, as_tuple=True)
    order = torch.argsort(rb * E + row_rank[rb, re])
    rb, re = rb[order], re[order]
    held = torch.bincount(rb, minlength=B)
    K, base = int(held.max()), torch.cumsum(held, 0) - held
    coord = torch.empty(span, dtype=torch.int32, device=dev)
    coord[rb * E + re] = (torch.arange(rb.shape[0], device=dev) - base[rb]).int()
    column, coordinate = torch.div(hits, span, rounding_mode="floor"), coord[hits % span].long()
    del hits, coord
    owner = reduce_entries(column, coordinate, cb, B, K, race=True).view(B, K)   # (levels of equal values: `reduce_sparse`)
    pb, pk = torch.nonzero(owner < G, as_tuple=True)
    pivot[pb, cs[owner[pb, pk]]] = re[base[pb] + pk].int()               # the edge at every coordinate
    return pivot


def _framed(x: torch.Tensor, sign: float, relative: bool):
    '''The images or volumes x (B, *S), with `relative` in a frame of one pixel at the maximum (superlevel, sign -1) or
    minimum of each, as the official code's relative = True; flat.'''
    if relative:
        d = x.dim() - 1
        top = (x.flatten(1).amax(1) if sign < 0 else x.flatten(1).amin(1)).view(-1, *([1] * d))
        inner = torch.zeros([k + 2 for k in x.shape[1:]], dtype=torch.bool, device=x.device)
        inner[(slice(1, -1),) * d] = True
        x = torch.where(inner, torch.nn.functional.pad(x, (1, 1) * d), top)
    return x.flatten(1)


def _compact(idx: torch.Tensor, keep: torch.Tensor):
    '''The rows of idx (B, K, c) where keep (B, K), first, the others -1; cut to the largest count (only these rows are
    gathered: a slice of all K would hold them all).'''
    order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :int(keep.sum(1).max()) if keep.numel() else 0]
    return torch.where(keep.gather(1, order)[..., None], idx.gather(1, order[..., None].expand(-1, -1, idx.shape[2])), -1)


def _checked(prediction: torch.Tensor, label: torch.Tensor, filtration: str):
    require(filtration in ("superlevel", "sublevel"), "filtration must be 'superlevel' or 'sublevel'")
    require(prediction.dim() in (3, 4) and prediction.shape == label.shape,
            "prediction and label: (B, H, W) or (B, D, H, W), of the same shape")
    require(min(prediction.shape[1:]) > 0, "the images must have at least one pixel")
    require(bool(torch.isfinite(prediction).all()) and bool(torch.isfinite(label).all()), "the images must be finite")
    if prediction.dtype in (torch.bfloat16, torch.float16):          # computed in float32 (exact; the gradient returns in the input's dtype)
        prediction = prediction.float()
    return prediction, label.to(prediction.dtype), -1.0 if filtration == "superlevel" else 1.0


def betti_matching_pairs(prediction: torch.Tensor, label: torch.Tensor, filtration: str = "superlevel", relative: bool = True):
    '''
    The pixels whose values make up the Betti matching loss of every image or volume (see `betti_matching_loss`), as
    indices into the flat images, framed ((H + 2) (W + 2) pixels, (D + 2) (H + 2) (W + 2) voxels) with `relative`; no
    gradient. Unused rows are -1.

    Returns:
    matched: (B, K, 4) for every matched pair: the birth of the prediction's pair, the birth of the label's, then their deaths
    unmatched_prediction, unmatched_label: (B, U, 2), (B, V, 2) birth and death of every pair matched to none
    essential: (B, 2) where the class of degree 0 that never dies starts, in the prediction and in the label
    '''
    prediction, label, sign = _checked(prediction, label, filtration)
    if prediction.shape[0] == 0:                                       # no image: no pairs
        empty = lambda *shape: torch.zeros(shape, dtype=torch.long, device=prediction.device)
        return empty(0, 0, 4), empty(0, 0, 2), empty(0, 0, 2), empty(0, 2)
    I, J = _framed(prediction.detach(), sign, relative), _framed(label, sign, relative)
    if prediction.dim() == 4:
        return _volume_pairs(I, J, sign, [k + 2 * relative for k in prediction.shape[1:]])
    B = I.shape[0]
    m, n = (prediction.shape[1] + 2, prediction.shape[2] + 2) if relative else prediction.shape[1:]
    dev = I.device
    X = torch.cat((I, J, torch.maximum(I, J) if sign < 0 else torch.minimum(I, J)))   # I, J, C
    P = sign * X                                                       # their order, for sublevel sets
    N = m * n
    edges, dual, S = _grid(m, n, dev)
    E = edges.shape[0]
    vr, order, sr, ec, sc = _orders(P, m, n)
    dual_age = torch.cat((S - sr, torch.zeros((3 * B, 1), device=dev, dtype=torch.long)), 1)  # later squares older, the outside oldest (it never dies)
    IJ, CC = slice(0, 2 * B), lambda t: t[2 * B:].repeat(2, 1)
    # degree 0: births pixels, deaths edges; the image barcodes of I and J in C with the merging edges of C in C's order
    # and the pixels' ages from I, J
    b0, d0, tree = _pairs(edges, order, vr)
    ib0, id0, _ = _pairs(edges, CC(tree), vr[IJ])
    dpix = ec.gather(1, d0)
    parts = [_match(b0, d0, P.gather(1, b0) < P.gather(1, dpix), ib0, id0, (N, E), b0, dpix, B)]   # bars of positive length only, as the official code
    if S:                                                              # degree 1: births edges, deaths squares (an image one pixel wide has none);
        d1, b1, tree = _pairs(dual, order.flip(1), dual_age)           # the image barcodes with the merging edges of I, J in their reverse
        id1, ib1, _ = _pairs(dual, tree[IJ], CC(dual_age))             # order and the squares' ages from C
        bpix, dpix = ec.gather(1, b1), sc.gather(1, d1)
        parts.append(_match(b1, d1, P.gather(1, bpix) < P.gather(1, dpix), ib1, id1, (E, S), bpix, dpix, B))
    first = vr.argmin(1)
    return (*(torch.cat(part, 1) for part in zip(*parts)), torch.stack((first[:B], first[B:2 * B]), 1))


def _match(b, d, ok, ib, idd, cells, bpix, dpix, B: int):
    '''The matched and unmatched pairs of one degree as pixels, from its births, deaths, ok of I, J, C (3B, K); image
    births (-1: none) and deaths of I and J in C (2B, L); the numbers of birth and death cells; the pixels of the births
    and deaths.'''
    dev = b.device
    IJ, CC = slice(0, 2 * B), lambda t: t[2 * B:].repeat(2, 1)
    induced = _induced(b[IJ], ok[IJ], ib, idd, CC(d), CC(ok), cells)
    mI, mJ = induced[:B], induced[B:]
    both = (mI >= 0) & (mJ >= 0)
    at = lambda t, k: t.gather(1, k.clamp(min=0))
    rows = torch.stack((at(bpix[:B], mI), at(bpix[B:2 * B], mJ), at(dpix[:B], mI), at(dpix[B:2 * B], mJ)), -1)
    out = [_compact(rows, both)]
    for which, keep, part in ((mI, ok[:B], slice(0, B)), (mJ, ok[B:2 * B], slice(B, 2 * B))):
        K = keep.shape[1]
        hit = torch.zeros((B, K + 1), dtype=torch.bool, device=dev).scatter_(1, torch.where(both, which, K), True)[:, :K]
        out.append(_compact(torch.stack((bpix[part], dpix[part]), -1), keep & ~hit))
    return out


def _image_order(c_rank: torch.Tensor, used: torch.Tensor, own_rank: torch.Tensor):
    '''
    The order of the columns for the degree-1 image barcode of I (J) in C, as the squares in that order and their ranks
    (2B, S) (`_rank`): the squares that end a bar of positive length of C (`used` (2B, S)) keep their places in C's order
    c_rank; the others go, inside every maximal run of them in C's order (before the first used one, between two, after
    the last), in the order own_rank of I (J).

    The matching reads an image pair only at a used square (`_induced`), and the pivot of a column depends on the
    columns before it through their span alone, which a new order inside the runs leaves as it is; the order of the
    rows' own image makes rows and columns agree there. In C's order a fresh prediction against a binary label left
    the reduction nearly everything: the label's background is one level of C, the run before the first used square,
    in the order of the cube index against rows in the order of noise (192 x 192 x 96 voxels: 240 s and 56 GB,
    2026-12-13; the same loss with the runs).
    '''
    S = c_rank.shape[1]
    c = c_rank.long()
    along = torch.empty_like(used).scatter_(1, c, used)                # used, along C's order
    before = (torch.cumsum(along, 1, dtype=torch.int32) - along.int()).gather(1, c)   # used columns before every square
    del c, along
    return _rank((2 * before.long() + used) * S + torch.where(used, 0, own_rank))


def _volume_pairs(I: torch.Tensor, J: torch.Tensor, sign: float, shape):
    '''`betti_matching_pairs` of the flat volumes I, J (B, n) of the given shape, as the official 3-D code (Stucki,
    Buergin, Paetzold, Bauer 2024): cubes of one dimension in the order (value, cube index) for sublevel sets, a cube
    taking the value of its largest voxel (the voxel of largest index among equal ones); degrees 0 and 2 by the elder
    rule (degree 2 on the dual graph of the cubes and the outside, as the 2-D degree 1), degree 1 by `_middle`.
    Cubes, ranks and pivots are int32 (int64 where a kernel, a gather or a scatter asks for it) and every degree is
    matched before the next begins, its arrays leaving after (`del`): 900 bytes per voxel at the peak (1,080 in the
    default setting, superlevel sets in the frame) where `_middle` leaves the reduction little, 3,240 (3,420) with
    everything in int64 until one matching at the end (128^3, 2026-12-13); the reduction's own arrays come on top.'''
    B, n = I.shape
    dev = I.device
    require(12 * B * n < 2 ** 31, f"volumes number the cubes of a call in int32: at most {(2 ** 31 - 1) // 12:,} voxels per call "
            f"(the frame included), here {B * n:,} (pass fewer volumes at a time)")
    T = _cells(shape, dev)
    _, E, S, Q = T["sizes"]
    P = sign * torch.cat((I, J, torch.maximum(I, J) if sign < 0 else torch.minimum(I, J)))   # I, J, C: their order, for sublevel sets
    def ordered(corner):
        '''The voxel every cube takes its value from, the cubes in their order and their ranks.'''
        best, pixel = P[:, corner[:, 0]], corner[:, 0].expand(3 * B, -1)
        for c in corner.T[1:]:                                         # the first of the largest corners: the largest index
            value = P[:, c]
            pixel = torch.where(value > best, c, pixel)
            best = torch.maximum(best, value)
        return (pixel, *_rank(best))
    IJ, CC = slice(0, 2 * B), lambda t: t[2 * B:].repeat(2, 1)
    at = lambda t, k: t.gather(1, k.long())
    order, vr = _rank(P)
    essential = torch.stack((order[:B, 0], order[B:2 * B, 0]), 1).long()
    # degree 0: births voxels, deaths edges; the image barcodes of I and J in C with the merging edges of C in C's order
    # and the voxels' ages from I, J
    ep, order, er = ordered(T["corners"][0])
    b0, d0, tree = _pairs(T["ends"], order, vr)
    ib0, id0, _ = _pairs(T["ends"], CC(tree), vr[IJ])
    dead = torch.zeros((3 * B, E), dtype=torch.bool, device=dev).scatter_(1, d0, True)
    dpix = at(ep, d0).long()
    parts = [_match(b0, d0, P.gather(1, b0) < P.gather(1, dpix), ib0, id0, (n, E), b0, dpix, B)]   # bars of positive length only, as the official code
    del order, vr, b0, d0, tree, ib0, id0, dpix
    # degree 2: births squares, deaths cubes; the image barcodes with the merging squares of I, J in their reverse order
    # and the cubes' ages from C
    sp, order, sr = ordered(T["corners"][1])
    born = torch.zeros((3 * B, S), dtype=torch.bool, device=dev)
    if Q:                                                              # (a volume one voxel thick has none)
        cp, _, age = ordered(T["corners"][2])
        age = torch.cat((Q - age, torch.zeros((3 * B, 1), dtype=torch.int32, device=dev)), 1)  # later cubes older, the outside oldest (it never dies)
        order = order.flip(1)
        d2, b2, tree = _pairs(T["sides"], order, age)
        id2, ib2, _ = _pairs(T["sides"], tree[IJ], CC(age))
        born.scatter_(1, b2, True)
        bpix, dpix = at(sp, b2).long(), at(cp, d2).long()
        last = _match(b2, d2, P.gather(1, bpix) < P.gather(1, dpix), ib2, id2, (S, Q), bpix, dpix, B)
        del cp, d2, b2, tree, id2, ib2, bpix, dpix
    del order
    # degree 1: the columns that reduce to zero merge in degree 2, the edges that are no pivot in degree 0
    b1 = _middle(er, sr, dead, born, T["faces"], T["cofaces"])
    bpix = at(ep, b1.clamp(min=0))
    del ep
    ok1 = (b1 >= 0) & (at(P, bpix) < at(P, sp))
    # the image barcodes: the columns in `_image_order`; those that reduce to zero in that order merge on the dual graph
    # taken in its reverse (which squares merge follows from the order alone, whatever the ages)
    image_order, image_rank = _image_order(CC(sr), CC(ok1), sr[IJ])
    del sr
    zero = torch.zeros((2 * B, S), dtype=torch.bool, device=dev)
    if Q:
        zero.scatter_(1, _pairs(T["sides"], image_order.flip(1), CC(age))[1], True)
        del age
    del image_order
    ib1 = _middle(er[IJ], image_rank, dead[IJ], zero, T["faces"], T["cofaces"])
    del er, image_rank, dead, born, zero
    b1, ib1, bpix, sp, d1 = b1.long(), ib1.long(), bpix.long(), sp.long(), torch.arange(S, device=dev).expand(3 * B, -1)
    parts.append(_match(b1, d1, ok1, ib1, d1[IJ], (E, S), bpix, sp, B))
    if Q:
        parts.append(last)
    return (*(torch.cat(part, 1) for part in zip(*parts)), essential)


def betti_matching_loss(prediction: torch.Tensor, label: torch.Tensor, filtration: str = "superlevel", relative: bool = True,
                        pairs=None):
    '''
    Betti matching loss of a batch of 2-D images or 3-D volumes, as the official code of Stucki et al. computes it
    (union comparison, V-construction, degrees 0 and 1 of images, 0 to 2 of volumes).

    Args:
    prediction: (B, H, W) or (B, D, H, W) values (for segmentation the likelihood of the foreground), finite; the
        gradient flows to it. bf16 and fp16 are computed in float32 (their ties stay ties)
    label: of the same shape, the target (binary or not); no gradient
    filtration: "superlevel" (foreground at high values, the official default for segmentation) or "sublevel"
    relative: a frame of one pixel at the maximum (superlevel) or minimum of each image around it, as the official
        code's relative = True (TopoMortar's setting); False: the image alone
    pairs: the result of `betti_matching_pairs` for these images, if found already

    Returns (B,) the loss of every image.
    '''
    if pairs is None:
        pairs = betti_matching_pairs(prediction, label, filtration, relative)
    prediction, label, sign = _checked(prediction, label, filtration)
    I, J = _framed(prediction, sign, relative), _framed(label, sign, relative)
    matched, alone_I, alone_J, essential = pairs
    at = lambda X, k: X.gather(1, k.clamp(min=0))
    loss = 2 * (at(I, essential[:, :1]) - at(J, essential[:, 1:]))[:, 0] ** 2
    terms = (at(I, matched[..., 0]) - at(J, matched[..., 1])) ** 2 + (at(I, matched[..., 2]) - at(J, matched[..., 3])) ** 2
    loss = loss + torch.where(matched[..., 0] >= 0, 2 * terms, 0).sum(1)
    for X, alone in ((I, alone_I), (J, alone_J)):
        loss = loss + torch.where(alone[..., 0] >= 0, (at(X, alone[..., 0]) - at(X, alone[..., 1])) ** 2, 0).sum(1)
    return loss
