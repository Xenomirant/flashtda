'''
Persistence of images and volumes (cubical complexes), JAX; jit, grad and vmap compatible. One
image per call (vmap for batches); see `flashtda.torch.cubical` for the constructions ("T": 8 / 26
neighbours, Gudhi's top-dimensional cells; "V": 4 / 6 neighbours, Gudhi's vertices), the duality
that gives the top degree, and the result. The middle degree of a volume is degree 1 of the clique
complex of the 26-neighbour voxel graph (`clique.h1_pairs`), for a concrete volume outside `jit`.
NaN is taken as +inf.
'''
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from ._bridge import room, route, to_jax, to_torch
from .sparse import h0_pairs
from .._checks import require


def grid_edges(shape, corners: bool):
    '''Edges (E, 2) between adjacent pixels of a grid of the given shape (a NumPy array: shapes are static).'''
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    out = []
    for step in itertools.product((-1, 0, 1), repeat=len(shape)):
        if not any(step) or next(s for s in step if s) < 0 or (not corners and sum(map(abs, step)) > 1):
            continue
        a = idx[tuple(slice(max(0, -s), n - max(0, s)) for s, n in zip(step, shape))]
        b = idx[tuple(slice(max(0, s), n - max(0, -s)) for s, n in zip(step, shape))]
        out.append(np.stack((a.reshape(-1), b.reshape(-1)), axis=1))
    return np.concatenate(out).astype(np.int32)


def _box(shape, start, size):
    '''Flat indices in a grid of `shape` of the box of `size` from `start`, in row-major order, computed in the
    program from iota. Index tables of a grid are made this way, not as NumPy constants: a constant of the
    size of the grid makes the program grow with the image, and XLA evaluates at compile time whatever is
    computed from constants alone (seconds per instruction on volumes of 32^3 and 64^3, 2026-11-22).'''
    idx = jnp.arange(int(np.prod(size)), dtype=jnp.int32)
    out = jnp.zeros_like(idx)
    for k in range(len(shape)):
        within = int(np.prod(size[k + 1:]))
        out = out + (idx // within % size[k] + start[k]) * int(np.prod(shape[k + 1:]))
    return out


# jitted with the shape static: inside a caller's jit the tables are inlined (computed in the program), outside it they
# are one compiled call per shape instead of a few hundred eager operations per image (the eager middle degree of 64
# CT volumes took 1.7 times as long, 2026-11-22)
@functools.partial(jax.jit, static_argnums=(0, 1))
def _edges(shape, corners: bool):
    '''`grid_edges` computed in the program (`_box`), in the same order.'''
    out = []
    for step in itertools.product((-1, 0, 1), repeat=len(shape)):
        if not any(step) or next(s for s in step if s) < 0 or (not corners and sum(map(abs, step)) > 1):
            continue
        size = [n - abs(s) for s, n in zip(step, shape)]
        out.append(jnp.stack((_box(shape, [max(0, -s) for s in step], size), _box(shape, [max(0, s) for s in step], size)), axis=1))
    return jnp.concatenate(out)


@functools.partial(jax.jit, static_argnums=0)
def _inner(shape):
    '''Of every pixel of the grid padded by 1 (shape + 2): the flat index of the pixel of `shape` it covers
    (0 on the border) and whether it covers one; computed in the program.'''
    padded = [n + 2 for n in shape]
    idx = jnp.arange(int(np.prod(padded)), dtype=jnp.int32)
    flat, inside = jnp.zeros_like(idx), jnp.ones(idx.shape, bool)
    for k in range(len(shape)):
        c = idx // int(np.prod(padded[k + 1:])) % padded[k] - 1
        inside = inside & (c >= 0) & (c < shape[k])
        flat = flat + jnp.clip(c, 0, shape[k] - 1) * int(np.prod(shape[k + 1:]))
    return jnp.where(inside, flat, 0), inside


def _h0(values, shape, corners):
    edges = _edges(tuple(shape), corners)
    end = values[edges]                                            # (E, 2)
    birth, death, mask, essential = h0_pairs(edges, end.max(axis=1), values)
    larger = jnp.where(end[death, 1] > end[death, 0], edges[:, 1][death], edges[:, 0][death])
    return birth, larger, mask, essential


_OFFSETS = [o for o in itertools.product((-1, 0, 1), repeat=3) if any(o)]            # the 26 neighbours of a voxel; the opposite of offset j is 25 - j
_TOUCH = [[k for k, b in enumerate(_OFFSETS) if b != a and max(abs(x - y) for x, y in zip(a, b)) <= 1] for a in _OFFSETS]
_TOUCH = np.array([row + [26] * (16 - len(row)) for row in _TOUCH])                  # (26, 16): the neighbours that touch each other; 26: none


_TOUCH_AT = np.minimum(_TOUCH, 25)
# for the neighbour j and its touching neighbour _TOUCH[j, k]: the offset from the first to the second as a neighbour index
_REL = np.array([[_OFFSETS.index(tuple(x - y for x, y in zip(_OFFSETS[t], _OFFSETS[j]))) if t < 26 else 0 for t in row] for j, row in enumerate(_TOUCH)])
# whether the touching neighbours k and x of the neighbour j touch each other
_TOUCH3 = np.array([[[a < 26 and b < 26 and b in _TOUCH[a] for b in row] for a in row] for row in _TOUCH])
BIG = np.iinfo(np.int32).max


def _lower_links(values, nb):
    '''Rank of every voxel, its lower link among its 26 neighbours (n, 26), and the step at which every lower
    neighbour took its label when the smallest label spread through the lower link (26 steps, static shapes).'''
    n = values.shape[0]
    rank = jnp.zeros(n, jnp.int32).at[jnp.argsort(values, stable=True)].set(jnp.arange(n, dtype=jnp.int32))
    lower = (nb >= 0) & (rank[jnp.maximum(nb, 0)] < rank[:, None])
    label = jnp.where(lower, jnp.arange(26, dtype=jnp.int8), 26).astype(jnp.int8)

    def spread(state, step):
        label, when = state
        best = jnp.min(jnp.pad(label, ((0, 0), (0, 1)), constant_values=26)[:, _TOUCH], axis=2)
        better = lower & (best < label)
        return (jnp.where(better, best, label), jnp.where(better, step, when)), None

    (label, when), _ = jax.lax.scan(spread, (label, jnp.zeros_like(label)), jnp.arange(1, 27, dtype=jnp.int8))
    return rank, lower, when


def _star_order(values, nb, v, j):
    '''
    The edges (v, nb[v, j]) of the 26-neighbour graph in an order made for the clique kernel. A voxel enters with all
    the edges to its lower link (its neighbours that are earlier in the order of the values), so these edges are equal
    in the filtration and may be taken in any order. Here an edge v a comes after an edge v w whenever a took its label
    from w when the smallest label spread through the lower link of v. Then every edge but one per component of the
    lower link has a witness w (the triangle v a w with both other edges earlier), and the kernel's births are one edge
    per component: without this order it found 5 to 15 times more births than there are bars, all but those dying at
    the value they were born at. The order: by the rank of the voxel an edge enters with, then the step of the other
    end in its lower link, then its place among the 26.

    Returns the places of the edges in that order (E,), the entering voxels, and the lower links.
    '''
    rank, lower, when = _lower_links(values, nb)
    u = nb[v, j]
    first = lower[v, j]
    top = jnp.where(first, v, u)
    step = jnp.where(first, when[v, j], when[u, 25 - j]).astype(jnp.int32)
    order = jnp.lexsort((jnp.where(first, j, 25 - j), step, rank[top]))
    place = jnp.zeros(order.shape[0], jnp.int32).at[order].set(jnp.arange(order.shape[0], dtype=jnp.int32))
    return place, top, lower, when


_star_order_jit = jax.jit(_star_order)


def _h1(values, shape):
    '''Degree 1 of the T-construction of the flat volume values (n,): birth pixel, death pixel, mask. The
    clique complex of the 26-neighbour graph (the nerve of the closed voxels; the PyTorch backend uses a discrete gradient instead, `flashtda.torch.morse`)
    with the edges of every voxel in the order of its lower link, by `clique.h1_pairs`: for a concrete
    volume, outside `jit`.'''
    from .clique import h1_pairs
    nb, v, j, edges, _ = _grid(tuple(shape))
    place, top, _, _ = _star_order_jit(values, nb, v, j)
    birth, death, mask, _ = h1_pairs(edges[None], place.astype(jnp.float32)[None], values.shape[0])
    return top[birth[0]], top[death[0]], mask[0]


@functools.partial(jax.jit, static_argnums=0)
def _grid(shape):
    '''Of a volume of this shape: the 26 neighbours of every voxel (n, 26), -1 outside; every pair of touching
    voxels once, as voxel v and offset j (the 13 offsets after the middle) and as edges (E, 2), voxel by voxel;
    and the index of the edge of every (voxel, offset after the middle), -1 outside (n, 13). Computed in the
    program (see `_box`).'''
    n = int(np.prod(shape))
    idx = jnp.arange(n, dtype=jnp.int32)
    coords = [idx // int(np.prod(shape[k + 1:])) % shape[k] for k in range(3)]
    nb = []
    for o in _OFFSETS:
        c = [x + d for x, d in zip(coords, o)]
        inside = functools.reduce(jnp.logical_and, [(x >= 0) & (x < s) for x, s in zip(c, shape)])
        nb.append(jnp.where(inside, sum(x * int(np.prod(shape[k + 1:])) for k, x in enumerate(c)), -1))
    nb = jnp.stack(nb, axis=1).astype(jnp.int32)
    E = sum(int(np.prod([s - abs(d) for s, d in zip(shape, o)])) for o in _OFFSETS[13:])
    present = (nb[:, 13:] >= 0).reshape(-1)
    eid = jnp.where(present, jnp.cumsum(present, dtype=jnp.int32) - 1, -1)
    slot = jnp.where(present, eid, E)
    cell = jnp.arange(n * 13, dtype=jnp.int32)
    v = jnp.zeros(E, jnp.int32).at[slot].set(cell // 13, mode="drop")
    j = jnp.zeros(E, jnp.int32).at[slot].set(cell % 13, mode="drop") + 13
    return nb, v, j, jnp.stack((v, nb[v, j]), axis=1), eid.reshape(n, 13)


def _front(values, shape, max_generators: int):
    '''
    The tables of the clique kernel for the 26-neighbour graph of the flat volume values (n,), read
    off the lower link of every voxel with no search (static shapes): the lune of an edge v a is the
    lower neighbours of v that touch a and come before it, and they are joined exactly when they
    touch (26 neighbours, 16 of which touch a given one). Returns the entering voxels, the ranks of
    the edges, a and c by rank, the births by rank and their number, the first `max_generators`
    generators and their number, and the label rows the generators need.
    '''
    from . import clique
    from ._f2 import nonzero
    nb, v, j, edges, eid = _grid(tuple(shape))
    n, E = values.shape[0], edges.shape[0]
    place, top, lower, when = _star_order(values, nb, v, j)
    erank = place + 1                                              # ranks from 1, as in `clique`
    k = np.arange(26)
    slot_edge = jnp.where(k >= 13, eid[:, np.clip(k - 13, 0, 12)], eid[jnp.maximum(nb, 0), np.clip(12 - k, 0, 12)])
    slot_rank = jnp.where(lower, erank[jnp.maximum(slot_edge, 0)], 0)          # (n, 26): rank of the edge to every lower neighbour
    key = jnp.where(lower, when.astype(jnp.int32) * 32 + k, BIG)
    lower_p, key_p = jnp.pad(lower, ((0, 0), (0, 1))), jnp.pad(key, ((0, 0), (0, 1)), constant_values=BIG)
    rank_t, key_t = slot_rank[:, _TOUCH_AT], key_p[:, _TOUCH]                  # (n, 26, 16): of the neighbours that touch neighbour j
    lune = lower[:, :, None] & lower_p[:, _TOUCH] & (key_t < key[:, :, None])
    # the edge between the neighbour j and a neighbour that touches it: stored at the one from which the offset is after the middle
    p, q = jnp.maximum(nb, 0)[:, :, None], jnp.maximum(nb, 0)[:, _TOUCH_AT]
    pair_rank = erank[jnp.maximum(jnp.where(_REL >= 13, eid[p, np.clip(_REL - 13, 0, 12)], eid[q, np.clip(12 - _REL, 0, 12)]), 0)]
    first = jnp.argmin(jnp.where(lune, key_t, BIG), axis=2)                    # the first witness w0
    has = jnp.any(lune, axis=2)
    row = jnp.where(has, slot_rank, E + 1)
    pick = lambda t: jnp.take_along_axis(t, first[:, :, None], 2)[:, :, 0]
    a = jnp.zeros(E + 1, jnp.int32).at[row].set(pick(pair_rank), mode="drop")
    c = jnp.zeros(E + 1, jnp.int32).at[row].set(pick(rank_t), mode="drop")
    # one generator per vertex of the lune that is not joined to w0, nor to a vertex joined to w0, nor to a smaller vertex
    near = lune & (jnp.asarray(_TOUCH3)[k[None, :], first] | (np.arange(16) == first[:, :, None]))
    vertex = jnp.where(lune, q, n)
    drop = jnp.any(_TOUCH3[None] & lune[:, :, None, :] & (near[:, :, None, :] | (vertex[:, :, None, :] < vertex[:, :, :, None])), axis=3)
    flat, count = nonzero(lune & ~near & ~drop, max_generators)
    t, jj, kk = flat // 416, flat // 16 % 26, flat % 16
    gens = jnp.stack((slot_rank[t, jj], rank_t[t, jj, kk], pair_rank[t, jj, kk]), axis=1)
    keys = place.astype(jnp.float32)
    born, K = clique._stage_births(n)(edges[None], keys[None], erank[None], a[None])
    need = clique._reach(a[None], c[None], gens[None], count[None])
    return top, erank, a, c, born, K[0], gens, count, need


def _static_h1(values, shape, max_pairs: int, max_generators: int, max_rows: int):
    '''
    Degree 1 of the T-construction of the flat volume values (n,) as one program of static shapes
    (jit and vmap compatible): birth pixel, death pixel, mask (max_pairs,), and overflow, True when a
    bound was too small. `_front`, then the labels and the pairing of `clique` with the given bounds.
    '''
    from . import clique
    top, erank, a, c, born, K, gens, count, need = _front(values, shape, max_generators)
    cr, dead, mask, essential, spilled = clique._stage_pairs(max_rows, max_pairs, max_pairs, max_generators, None)(a[None], c[None], born, need, gens[None], count[None])
    birth, death = clique._assemble(erank[None], cr, dead, mask, essential)
    overflow = (count > max_generators) | (K > max_pairs) | (jnp.sum(need) > max_rows) | spilled[0]
    return top[birth[0]], top[death[0]], mask[0], overflow


def _dual(image):
    '''The volume whose T-construction is dual to the V-construction of `image` (negated, with a border below
    every value), and for its voxels the voxel of `image` and whether there is one.'''
    shape = image.shape
    padded = jnp.pad(-image, 1, constant_values=-(image.max() + 1))
    return (padded, *_inner(tuple(shape)))


def _no_nan(image):
    '''NaN taken as +inf (user, 2026-12-07), as in `flashtda.torch.cubical`.'''
    return jnp.where(jnp.isnan(image), jnp.inf, image)


def _below_inf(image):
    '''
    For the pairs, +inf pixels take the next value above the largest finite one of the image (half precision in float32),
    as in `flashtda.torch.cubical._below_inf`: they still enter last, the border of the dual degrees stays below every
    value, and degree 0 joins the components at them (a class that dies there has the bar [b, +inf), as in Gudhi).
    The order of all pixels is unchanged. Without a data-dependent branch, for `jit`.
    '''
    x = image.astype(jnp.float32) if image.dtype in (jnp.bfloat16, jnp.float16) else image
    top = jnp.isposinf(x)
    return jnp.where(top, jnp.nextafter(jnp.max(jnp.where(top, -jnp.inf, x)), jnp.inf).astype(x.dtype), x)


def static_h1_pairs(volume, max_pairs: int, max_generators: int, max_rows: int, construction: str = "T"):
    '''
    The middle degree of one volume (S,) with static bounds, jit, grad and vmap compatible:
    birth, death (max_pairs,) flat voxel indices, mask, and overflow (True when a bound was too
    small; the pairs are then not valid). Bounds: `bounds.calibrate_volumes`.
    '''
    require(construction in ("T", "V") and volume.ndim == 3, "construction must be 'T' or 'V' and the volume 3-D")
    volume = _below_inf(_no_nan(jax.lax.stop_gradient(volume)))
    flat = volume.reshape(-1)
    if construction == "T":
        birth, death, mask, overflow = _static_h1(flat, volume.shape, max_pairs, max_generators, max_rows)
        return birth, death, mask & (flat[death] > flat[birth]), overflow
    padded, original, inside = _dual(volume)
    birth, death, mask, overflow = _static_h1(padded.reshape(-1), padded.shape, max_pairs, max_generators, max_rows)
    b, e = original[death], original[birth]                        # the dual bar [-q, -p) is born at the death voxel
    return b, e, mask & inside[death] & inside[birth] & (flat[e] > flat[b]), overflow


def volume_sizes(volumes, construction: str = "T"):
    '''The smallest valid bounds of `static_h1_pairs` for every volume of a concrete batch (N, *S): three (N,) arrays,
    max_pairs, max_generators, max_rows. Two compiled passes: the generators are counted first, since the
    rows are those the listed generators need.'''
    from .clique import _up
    volumes = jax.vmap(_below_inf)(_no_nan(volumes))
    if construction == "V":
        volumes = jax.vmap(lambda v: _dual(v)[0])(volumes)
    shape = tuple(volumes.shape[1:])
    values = volumes.reshape(volumes.shape[0], -1)
    count = np.asarray(_sizes(shape, 4)(values)[1])
    K, _, rows = _sizes(shape, _up(int(count.max())))(values)
    return np.asarray(K), count, np.asarray(rows)


@functools.lru_cache(maxsize=16)
def _sizes(shape, max_generators):
    def sizes(values):
        out = _front(values, shape, max_generators)
        return out[5], out[7], jnp.sum(out[8], dtype=jnp.int32)
    return jax.jit(lambda batch: jax.lax.map(sizes, batch))


def _torch_pairs(image, dim, construction):
    '''The pairs of `cubical_pairs` found by `flashtda.torch.cubical` (PyTorch installed; a concrete image).'''
    from ..torch import cubical as torch_cubical
    image = jnp.asarray(image)
    with room():
        out = torch_cubical.cubical_pairs(to_torch(image, "cubical_pairs(kernel='torch')")[None], dim, construction)
    return tuple(to_jax(t[0], image) for t in out)


def cubical_pairs(image, dim: int, construction: str = "T", kernel: str = "auto"):
    '''
    Pairs of one image or volume (shape S) in degree `dim`: 0, the top degree len(S) - 1, or the
    middle degree 1 of a volume (that one for a concrete volume, outside `jit` and `vmap`).
    Returns birth, death: (P,) flat pixel indices; mask: (P,) True on the bars of positive length;
    essential: (n,) True on the pixel that starts the one class that never dies (degree 0 only).
    kernel: "jax", "torch" (the pairs from `flashtda.torch.cubical`, outside `jit`), or "auto" ("torch" whenever it
    can run, `_bridge.route`). For a batch through one hand-over: `cubical_pairs_batch`.
    '''
    require(construction in ("T", "V"), "construction must be 'T' or 'V'")
    kernel = route(kernel, image)
    image = _no_nan(jax.lax.stop_gradient(image))
    if kernel == "torch":
        return _torch_pairs(image, dim, construction)
    image = _below_inf(image)
    shape = image.shape
    d = len(shape)
    require(d in (2, 3) and 0 <= dim < d, "degrees 0 to d - 1 of 2-D and 3-D images")
    flat = image.reshape(-1)
    if dim == 0:
        birth, death, mask, essential = _h0(flat, shape, construction == "T")
        return birth, death, mask & (flat[death] > flat[birth]), essential
    if dim == 1 and d == 3 and construction == "T":
        birth, death, mask = _h1(flat, shape)
        return birth, death, mask & (flat[death] > flat[birth]), jnp.zeros(flat.shape, bool)
    padded = jnp.pad(-image, 1, constant_values=-(flat.max() + 1))     # a border below every value of -image
    if dim == d - 1:
        birth, death, mask, _ = _h0(padded.reshape(-1), padded.shape, construction == "V")
    else:                                                          # the middle degree of the V-construction: dual to degree 1 of T
        birth, death, mask = _h1(padded.reshape(-1), padded.shape)
    original, inside = _inner(tuple(shape))
    b, e = original[death], original[birth]                        # the dual bar [-q, -p) is born at the death pixel
    mask = mask & inside[death] & inside[birth] & (flat[e] > flat[b])
    return b, e, mask, jnp.zeros(flat.shape, bool)


def cubical_bars(image, dim: int, construction: str = "T", kernel: str = "auto"):
    '''Bars (P, 2), differentiable with respect to the image, and mask (P,), of `cubical_pairs`. kernel="torch":
    the pairs from the PyTorch kernel (for the middle degree of large volumes, where it is ahead), values and
    gradients here.'''
    image = _no_nan(image)
    birth, death, mask, _ = cubical_pairs(image, dim, construction, kernel)
    flat = image.reshape(-1)
    bars = jnp.stack((flat[birth], flat[death]), axis=-1)
    return jnp.where(mask[:, None], bars, 0.0), mask


def cubical_pairs_batch(images, dim: int, construction: str = "T"):
    '''
    The pairs of a batch (B, *S) of images or volumes by the PyTorch kernels in one hand-over (PyTorch installed;
    concrete images, outside `jit`): birth, death, mask (B, P) and essential (B, n), as `flashtda.torch.cubical`
    returns them. Inside `jit`, `jax.vmap` of `cubical_pairs` (degree 0 and the top degree).
    '''
    require(construction in ("T", "V"), "construction must be 'T' or 'V'")
    from ..torch import cubical as torch_cubical
    images = _no_nan(jnp.asarray(jax.lax.stop_gradient(images)))
    with room():
        out = torch_cubical.cubical_pairs(to_torch(images, "cubical_pairs_batch"), dim, construction)
    return tuple(to_jax(t, images) for t in out)


def cubical_bars_batch(images, dim: int, construction: str = "T"):
    '''Bars (B, P, 2), differentiable with respect to the images, and mask (B, P), of `cubical_pairs_batch`.'''
    images = _no_nan(images)
    birth, death, mask, _ = cubical_pairs_batch(images, dim, construction)
    flat = images.reshape(images.shape[0], -1)
    bars = jnp.stack((jnp.take_along_axis(flat, birth, 1), jnp.take_along_axis(flat, death, 1)), axis=-1)
    return jnp.where(mask[..., None], bars, 0.0), mask
