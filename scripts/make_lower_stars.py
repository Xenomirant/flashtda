'''
The table of lower-star matchings of the cubical V-complex of a volume, `flashtda/lower_stars.npz`.

The lower star of a voxel is the set of cells (6 edges, 12 squares, 8 cubes around it) whose other voxels all come
earlier in the order of the values; there are 15,935 possible sets. For each, ProcessLowerStars (Robins, Wood and
Sheppard 2011, Algorithm 1) gives a matching of its cells with the fewest unmatched (critical) ones; the neighbours are
taken in the order of their offsets, since any matching that is acyclic inside each lower star keeps the persistence
(Wagner 2023, Section 5; notes/reading/smooth-volumes-summary.md).

keys: (K,) int32, sorted: bit i is set when cell i of `DELTAS` is in the lower star.
partner: (K, 27) int8: for the 26 cells and the voxel itself (slot 26) the slot of its partner, -1 when it is
critical, -2 when the cell is not in the lower star.

    python scripts/make_lower_stars.py        # rewrites the file; tests/test_cubical_torch.py checks it against cripser
'''
import itertools
import os

import numpy as np

DELTAS = [d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
SLOT = {d: i for i, d in enumerate(DELTAS)}
VERTEX = 26


def _dim(d):
    return sum(map(abs, d))


def _subs(d):
    '''The other voxels of the cell d: offsets with every coordinate 0 or that of d, not all 0.'''
    return [s for s in itertools.product(*[(0, x) if x else (0,) for x in d]) if any(s)]


def _faces(d):
    return [tuple(0 if j == i else x for j, x in enumerate(d)) for i in range(3) if d[i]]


def match(present):
    '''ProcessLowerStars on the set of cells `present`: {cell or (0, 0, 0): its partner, None when critical}.'''
    zero = (0, 0, 0)
    G = {d: tuple(sorted((SLOT[s] for s in _subs(d)), reverse=True)) for d in present}
    edges = sorted((d for d in present if _dim(d) == 1), key=G.get)
    if not edges:
        return {zero: None}
    out = {zero: edges[0], edges[0]: zero}
    unpaired = lambda a: [f for f in _faces(a) if f not in out]
    cofaces = lambda c: [a for a in present if a not in out and c in _faces(a)]
    zero_faces = set(edges[1:])                                    # cells with no unpaired face: critical when their turn comes
    one_face = {a for a in cofaces(edges[0]) if len(unpaired(a)) == 1}
    while zero_faces or one_face:
        while one_face:
            a = min(one_face, key=G.get)
            one_face.discard(a)
            if a in out:
                continue
            u = unpaired(a)
            if not u:
                zero_faces.add(a)
                continue
            out[u[0]], out[a] = a, u[0]
            one_face |= {b for c in (a, u[0]) for b in cofaces(c) if len(unpaired(b)) == 1}
        zero_faces -= set(out)
        if zero_faces:
            g = min(zero_faces, key=G.get)
            zero_faces.discard(g)
            out[g] = None
            one_face |= {b for b in cofaces(g) if len(unpaired(b)) == 1}
    assert set(out) == present | {zero}
    return out


def lower_stars():
    '''Every possible lower star: a cell can be there only when its faces are.'''
    by_dim = [[d for d in DELTAS if _dim(d) == k] for k in (1, 2, 3)]
    def subsets(xs):
        return itertools.chain.from_iterable(itertools.combinations(xs, k) for k in range(len(xs) + 1))
    for edges in subsets(by_dim[0]):
        for squares in subsets([d for d in by_dim[1] if all(f in edges for f in _faces(d))]):
            for cubes in subsets([d for d in by_dim[2] if all(f in squares for f in _faces(d))]):
                yield set(edges + squares + cubes)


if __name__ == "__main__":
    rows = {}
    for present in lower_stars():
        key = sum(1 << SLOT[d] for d in present)
        row = np.full(27, -2, np.int8)
        for d, p in match(present).items():
            row[SLOT.get(d, VERTEX)] = -1 if p is None else SLOT.get(p, VERTEX)
        rows[key] = row
    keys = np.array(sorted(rows), np.int32)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "flashtda", "lower_stars.npz")
    np.savez_compressed(path, keys=keys, partner=np.stack([rows[k] for k in keys]))
    print(len(keys), "lower stars ->", os.path.normpath(path), os.path.getsize(path), "bytes")
