'''
Persistence of images and volumes (cubical complexes) for batches, PyTorch.

A batch of B images of shape S (2-D or 3-D) filtered by the sublevel sets of their values (negate
the images for superlevel sets). Two constructions, as in Gudhi:
- "T": pixels are the top cells (`gudhi.CubicalComplex(top_dimensional_cells=...)`), pixels that
  touch at a corner are adjacent: 8 neighbours in 2-D, 26 in 3-D;
- "V": pixels are the vertices (`gudhi.CubicalComplex(vertices=...)`): 4 neighbours in 2-D, 6 in 3-D.

Degree 0 is the elder rule on the pixel graph (`sparse.h0_pairs`). The top degree (H1 of an image,
H2 of a volume) is degree 0 of the negated image padded with a low border, with the other
adjacency, and a bar [p, q) becomes [-q, -p) (duality, Bleile et al. 2022, Theorems 6.1-6.2).
The middle degree of a volume (H1 in 3-D) is computed on the critical cells of a discrete gradient
(`morse.h1_pairs`, V-construction; its cost follows the number of critical points, few on smooth
volumes). The T-construction follows by the same duality as the top degree (degree 1 is dual to
degree 1).

A pair is two pixels (flat indices): its bar is [image[birth], image[death]], so values and
gradients are two reads of the image. Equal values may pair other pixels than Gudhi does; the
bars are the same. Pixels at -inf enter first, those at +inf last; NaN is taken as +inf.
'''
import itertools

import torch

from . import _compiled
from .morse import h1_pairs
from .sparse import _row_cumsum, h0_pairs
from .._checks import require


def grid_edges(shape, corners: bool, device=None):
    '''Edges (E, 2) between adjacent pixels of a grid of the given shape, with or without corner adjacency.'''
    idx = torch.arange(int(torch.tensor(shape).prod()), device=device).reshape(shape)
    out = []
    for step in itertools.product((-1, 0, 1), repeat=len(shape)):
        if not any(step) or next(s for s in step if s) < 0 or (not corners and sum(map(abs, step)) > 1):
            continue                                               # one direction of every pair
        a = idx[tuple(slice(max(0, -s), n - max(0, s)) for s, n in zip(step, shape))]
        b = idx[tuple(slice(max(0, s), n - max(0, -s)) for s, n in zip(step, shape))]
        out.append(torch.stack((a.reshape(-1), b.reshape(-1)), dim=1))
    return torch.cat(out)


def _h0(values, shape, corners):
    '''
    Degree 0 of the flat images values (B, n): birth pixel, death pixel (the larger end of the death edge), mask, essential.

    Through descent basins: every pixel points to its lowest neighbour in the order (value, index), itself when it is a
    local minimum, and pointer jumping gives the minimum it descends to. A descent path only goes down and stays in its
    basin, so the part of a basin below any level is connected, and the pairs are those of the graph of basins: one vertex
    per minimum, the grid edges between two basins. A smooth image has few minima (297 for 64^3 voxels of a field
    smoothed over 3 voxels), a rough one about 1 per 7 pixels; pixels that are not minima only have bars of length zero.
    '''
    B, n = values.shape
    dev = values.device
    d = len(shape)
    order = torch.argsort(values, dim=1, stable=True)
    rank = torch.empty_like(order).scatter_(1, order, torch.arange(n, device=dev).expand(B, n))
    compiled = _compiled.available(dev)                            # one thread per pixel instead of the views below
    if compiled:
        del order                                                  # 8 bytes per voxel: only the tensor kernels need it below
        label = _compiled.basins(rank, shape, corners)
    else:
        # every pair of adjacent pixels once, as two views of the grid shifted against each other: no table of edges, whose
        # 13 index pairs per voxel set the memory of large volumes
        views = []
        for step in itertools.product((-1, 0, 1), repeat=d):
            if any(step) and next(x for x in step if x) > 0 and (corners or sum(map(abs, step)) == 1):
                views.append(tuple((slice(None),) + tuple(slice(max(0, sign * x), k - max(0, -sign * x)) for x, k in zip(step, shape)) for sign in (-1, 1)))
        grid = rank.view(B, *shape)
        low = grid.clone()                                         # the lowest rank among a pixel and its neighbours
        for near, far in views:
            low[near] = torch.minimum(low[near], grid[far])
            low[far] = torch.minimum(low[far], grid[near])
        label = order.gather(1, low.view(B, n))
        while True:                                                # at most ceil(log2(longest path)) steps
            step = label.gather(1, label)
            if torch.equal(step, label):
                break
            label = step
    root = label == torch.arange(n, device=dev)
    basin = (_row_cumsum(root) - 1).gather(1, label)               # basins numbered along the pixels
    del label
    count = root.sum(dim=1)
    M = int(count.max())
    where, pixel = torch.nonzero(root, as_tuple=True)
    minimum = torch.zeros((B, M), dtype=torch.long, device=dev)    # the pixel of every basin
    minimum[where, basin[where, pixel]] = pixel
    present = torch.arange(M, device=dev) < count[:, None]
    # the edges between two basins: volume, the two pixels. Of the edges between the same two basins only the lowest can
    # join them (a smooth 256^3 volume has 19,000 basins and millions of such edges), so that one is kept, per view
    # and then over all views.
    index = torch.arange(n, device=dev).view(1, *shape)
    basins, image = basin.view(B, *shape), values.view(B, *shape)

    def lowest(where, a, b):
        # One edge per pair of basins, the same whatever the route to it: an edge is (its later pixel, its earlier pixel)
        # in the order of the ranks, and the first in that order is kept. With equal values the tensor kernels and the
        # compiled ones then give the same pixels, not only the same bars.
        later = rank[where, a] > rank[where, b]
        a, b = torch.where(later, a, b), torch.where(later, b, a)
        x, y = basin[where, a], basin[where, b]
        key = (where * M + torch.minimum(x, y)) * M + torch.maximum(x, y)
        by_time = torch.argsort(rank[where, a] * n + rank[where, b])
        by_key = by_time[torch.argsort(key[by_time], stable=True)]
        key = key[by_key]
        first = torch.ones_like(key, dtype=torch.bool)
        first[1:] = key[1:] != key[:-1]
        by_key = by_key[first]
        return where[by_key], a[by_key], b[by_key]

    if compiled:
        found = []
        for where, a, b in _compiled.between(rank, basin, shape, corners):    # in pieces, thinned as they come
            finite = values[where, a] < float("inf")               # a is the later pixel of an edge
            found.append(lowest(where[finite], a[finite], b[finite]))
        where, a, b = found[0] if len(found) == 1 else lowest(*(torch.cat(x) for x in zip(*found)))
    else:
        found = []
        for near, far in views:
            cross = (basins[near] != basins[far]) & (torch.maximum(image[near], image[far]) < float("inf"))
            where, at = torch.nonzero(cross.flatten(1), as_tuple=True)
            found.append(lowest(where, index[near].reshape(-1)[at], index[far].reshape(-1)[at]))
        where, a, b = lowest(*(torch.cat(x) for x in zip(*found)))     # sorted by volume
    # the edges of every volume in the order of the filtration: an edge enters with its later pixel a
    by_time = torch.argsort(rank[where, a] * n + rank[where, b])
    by_time = by_time[torch.argsort(where[by_time], stable=True)]
    where, a, b = where[by_time], a[by_time], b[by_time]
    kept = torch.bincount(where, minlength=B)
    essential = torch.zeros((B, n), dtype=torch.bool, device=dev)
    age = torch.where(present, rank.gather(1, minimum), n)         # of a basin: the rank of its minimum
    if compiled:                                                   # the elder rule on the graphs of basins by compiled kernels
        start = torch.nn.functional.pad(torch.cumsum(kept, 0), (1, 0))
        pair = _compiled.kruskal if _compiled.available(dev, int(kept.max())) else _compiled.elder
        dies = pair(start, basin[where, a], basin[where, b], age.reshape(-1), M)
        joins = dies >= 0
        where, a, dies = where[joins], a[joins], dies[joins]
        pairs = torch.bincount(where, minlength=B)
        P = int(pairs.max()) if B else 0
        slot = torch.arange(where.shape[0], device=dev) - (torch.cumsum(pairs, 0) - pairs)[where]
        birth = torch.zeros((B, P), dtype=torch.long, device=dev)
        death = torch.zeros((B, P), dtype=torch.long, device=dev)
        mask = torch.zeros((B, P), dtype=torch.bool, device=dev)
        birth[where, slot], death[where, slot], mask[where, slot] = minimum[where, dies], a, True
        alive = present.clone()
        alive[where, dies] = False
        where, which = torch.nonzero(alive, as_tuple=True)
        essential[where, minimum[where, which]] = True
        return birth, death, mask, essential
    # the same by the tensor kernel: values are the ranks (exact as float64), equal ones do not occur among the basins and
    # are taken in the order above among the edges
    E = max(int(kept.max()), 1)
    slot = torch.arange(where.shape[0], device=dev) - (torch.cumsum(kept, 0) - kept)[where]
    between = torch.zeros((B, E, 2), dtype=torch.long, device=dev)
    between[where, slot, 0], between[where, slot, 1] = basin[where, a], basin[where, b]
    height = torch.full((B, E), float("inf"), dtype=torch.float64, device=dev)
    height[where, slot] = rank[where, a].double()
    later = torch.zeros((B, E), dtype=torch.long, device=dev)      # the pixel with which every edge between basins enters
    later[where, slot] = a
    birth, death, mask, oldest = h0_pairs(between, height, torch.where(present, age.double(), float("inf")))
    where, which = torch.nonzero(oldest & present, as_tuple=True)
    essential[where, minimum[where, which]] = True
    return minimum.gather(1, birth), later.gather(1, death), mask, essential


def _no_nan(images: torch.Tensor):
    '''NaN taken as +inf (user, 2026-12-07): such pixels enter last, as those outside a region or overflowed in fp16.'''
    return torch.where(images.isnan(), float("inf"), images)


def _below_inf(images: torch.Tensor):
    '''
    +inf pixels enter last (`docs/contract.md`): for the pairs, which follow the order of the values only, they take a
    finite value above every other of their image (float64, the next number after its largest finite value), so that the
    border of the dual degrees stays below every value and degree 0 joins the components at them: a class that dies when
    they enter has the bar [b, +inf), as in Gudhi. Before (2026-12-08) degree 0 left their edges out (such classes came
    back as extra essential pixels) and the border of the dual was -inf, tied with them (classes of the middle degree of T
    were lost). The order of all pixels, equal values included, is unchanged.
    '''
    top = torch.isposinf(images)
    if not bool(top.any()):
        return images
    x = images.double()
    largest = torch.where(top, -float("inf"), x).flatten(1).amax(dim=1)
    above = torch.nextafter(largest, torch.full_like(largest, float("inf"))).clamp(max=torch.finfo(torch.float64).max)
    return torch.where(top, above.view(-1, *([1] * (images.dim() - 1))), x)


def cubical_pairs(images: torch.Tensor, dim: int, construction: str = "T"):
    '''
    Pairs of a batch (B, *S) of images or volumes in degree `dim`: 0, the top degree len(S) - 1, or
    the middle degree 1 of a volume.

    Returns birth, death: (B, P) flat pixel indices; mask: (B, P) True on the bars of positive
    length; essential: (B, n) True on the pixel that starts the one class that never dies (degree
    0; all False in the top degree, which has none on a box).
    '''
    require(construction in ("T", "V"), "construction must be 'T' or 'V'")
    images = _below_inf(_no_nan(images))
    shape = images.shape[1:]
    d = len(shape)
    require(d in (2, 3) and 0 <= dim < d, "degrees 0 to d - 1 of 2-D and 3-D images")
    flat = images.reshape(images.shape[0], -1)
    if dim == 0:
        birth, death, mask, essential = _h0(flat, shape, construction == "T")
        return birth, death, mask & (flat.gather(1, death) > flat.gather(1, birth)), essential
    if dim == 1 and d == 3 and construction == "V":
        birth, death, mask = h1_pairs(flat, shape)
        return birth, death, mask & (flat.gather(1, death) > flat.gather(1, birth)), torch.zeros_like(flat, dtype=torch.bool)
    padded = torch.nn.functional.pad(-images, (1, 1) * d, value=0.0)
    border = torch.ones_like(padded, dtype=torch.bool)
    border[(slice(None),) + (slice(1, -1),) * d] = False
    padded = torch.where(border, -(flat.amax(dim=1) + 1).view(-1, *([1] * d)), padded)    # below every value of -image
    if dim == d - 1:
        birth, death, mask, _ = _h0(padded.reshape(images.shape[0], -1), padded.shape[1:], construction == "V")
    else:                                                          # the middle degree of the T-construction: dual to degree 1 of V
        birth, death, mask = h1_pairs(padded.reshape(images.shape[0], -1), padded.shape[1:])
    # back to the pixels of the image: the dual bar [-q, -p) is born at the death pixel
    inner = torch.stack(torch.meshgrid(*[torch.arange(n + 2, device=images.device) for n in shape], indexing="ij"), dim=-1).reshape(-1, d) - 1
    def unpad(i):
        c = inner[i]
        ok = ((c >= 0) & (c < torch.tensor(shape, device=images.device))).all(dim=-1)
        flat_index = torch.zeros_like(i)
        for k in range(d):
            flat_index = flat_index * shape[k] + c[..., k].clamp(0, shape[k] - 1)
        return flat_index, ok
    b, ok_b = unpad(death)
    e, ok_e = unpad(birth)
    mask = mask & ok_b & ok_e
    mask = mask & (flat.gather(1, e) > flat.gather(1, b))
    return b, e, mask, torch.zeros_like(flat, dtype=torch.bool)


def cubical_bars(images: torch.Tensor, dim: int, construction: str = "T"):
    '''Bars (B, P, 2), differentiable with respect to the images, and mask (B, P), of `cubical_pairs`.'''
    images = _no_nan(images)
    birth, death, mask, _ = cubical_pairs(images.detach(), dim, construction)
    flat = images.reshape(images.shape[0], -1)
    bars = torch.stack((flat.gather(1, birth), flat.gather(1, death)), dim=-1)
    return torch.where(mask[..., None], bars, torch.zeros_like(bars)), mask
