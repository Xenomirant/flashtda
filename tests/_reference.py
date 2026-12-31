'''NumPy reference implementations of the published formulas.'''
import numpy as np


def ref_mst_weight(D):
    """Total MST weight with a plain O(n^2) Prim in NumPy."""
    n = len(D)
    best = D[0].copy()
    in_tree = np.zeros(n, bool)
    in_tree[0] = True
    total = 0.0
    for _ in range(n - 1):
        j = np.argmin(np.where(in_tree, np.inf, best))
        total += best[j]
        in_tree[j] = True
        best = np.minimum(best, D[j])
    return total


def ref_dist(x):
    return np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))


def ref_lite_scores(x, y, q=0.9, pairs_only=False, dist=False):
    r1, r2 = (x, y) if dist else (ref_dist(x), ref_dist(y))
    if q is not None:
        def scale(r):
            if pairs_only:
                v = r[np.triu_indices(len(r), 1)]
                return np.quantile(v[v > 0], q)
            return np.quantile(r, q)
        r1, r2 = r1 / scale(r1), r2 / scale(r2)
    w1, w2 = ref_mst_weight(r1), ref_mst_weight(r2)
    wmin, wmax = ref_mst_weight(np.minimum(r1, r2)), ref_mst_weight(np.maximum(r1, r2))
    return {"rtd_lite": 0.5 * (w1 + w2) - wmin, "rtd_lite_12": w1 - wmin, "rtd_lite_21": w2 - wmin,
            "srtd_lite": wmax - wmin, "max_rtd_lite": wmax - 0.5 * (w1 + w2)}


def paired_clouds(seed, n=50, d1=7, d2=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d1))
    y = 0.5 * x[:, :d2] + rng.normal(size=(n, d2))
    return x, y


RTD_CONFIGS = [dict(), dict(pairs_only=True), dict(q=None), dict(q=0.5)]


def ref_landscapes(bars, grid, levels):
    """Landscape levels (levels, T) of an array of bars (P, 2) by sorting the tent functions."""
    tents = np.maximum(np.minimum(grid[None, :] - bars[:, 0:1], bars[:, 1:2] - grid[None, :]), 0)
    tents = np.concatenate((tents, np.zeros((levels, len(grid)))))
    return -np.sort(-tents, axis=0)[:levels]


def _blocks(off, low):
    return np.block([[np.zeros_like(off), off.T], [off, low]])


def ref_rtd(x, y, card=50, dim=1, mode="minimum", sym=True, p=1.0, transfer=True):
    """RTD as the RTD-AE reference code (src/rtd.py of github.com/danchern97/RTD_AE) computes it, with Gudhi's pairs for
    Ripser++'s: each end the longest edge of its simplex (argmax), bars of positive length, the `card` longest. A cross edge
    tied with the low edge of its pair is read as stated in `flashtda.torch.rtd.rtd`: as the one that holds y."""
    import gudhi
    r1, r2 = ref_dist(x), ref_dist(y)
    n = len(r1)

    def tied(M, e, to_low):
        lo, hi = min(e), max(e)
        if to_low and lo < n <= hi:
            t = (hi, lo + n)
        elif not to_low and lo >= n and lo != hi:
            t = (hi, lo - n)
        else:
            return e
        return t if M[t] == M[e] else e

    def one(a, b, forward):
        if mode == "minimum":
            M, V = _blocks(a, np.minimum(a, b)), _blocks(a, b if forward else a)
        else:
            M, V = _blocks(np.maximum(a, b), b), _blocks(b if forward else a, b)
        if not transfer:
            V = M
        st = gudhi.RipsComplex(distance_matrix=M).create_simplex_tree(max_dimension=dim + 1)
        st.compute_persistence(homology_coeff_field=2, min_persistence=-1)
        total = 0.0
        for k in range(1, dim + 1):
            bars = []
            for s1, s2 in st.persistence_pairs():
                if len(s1) != k + 1 or not s2:
                    continue
                ends = []
                for s in (s1, s2):
                    i, j = np.unravel_index(np.argmax(M[np.ix_(s, s)]), (len(s), len(s)))
                    ends.append((s[i], s[j]))
                (bi, bj), (di, dj) = ends
                if M[di, dj] <= M[bi, bj]:
                    continue
                if transfer and mode == "minimum" and forward:
                    di, dj = tied(M, (di, dj), True)
                if transfer and mode == "maximum" and not forward:
                    bi, bj = tied(M, (bi, bj), False)
                births, deaths = (M, V) if mode == "minimum" else (V, M)
                bars.append((M[di, dj] - M[bi, bj], abs(deaths[di, dj] - births[bi, bj]) ** p))
            bars.sort(key=lambda t: -t[0])
            total += sum(v for _, v in bars[:card])
        return total

    xy = one(r1, r2, True)
    yx = one(r2, r1, False) if sym else 0.0
    return xy, yx, (xy + yx) / 2


RTD_PROPER_CONFIGS = [dict(), dict(mode="maximum"), dict(card=None), dict(card=5, mode="maximum"), dict(dim=2, card=None),
                      dict(dim=2, mode="maximum"), dict(transfer=False), dict(transfer=False, mode="maximum", card=None),
                      dict(sym=False, p=2.0), dict(sym=False, mode="maximum")]


def ref_betti_matching(pred, label, filtration="superlevel", relative=True):
    """Betti matching loss of two 2-D images (Stucki et al. 2023, union, V-construction) by sequential union-find, in the
    refined order of the official code: cubes listed from the top value down, every pixel of a value (row-major) taking
    its unclaimed squares, then edges, then itself; the order of the filtration is the reverse of that list."""
    s = -1.0 if filtration == "superlevel" else 1.0
    def framed(x):
        x = np.asarray(x, float)
        if not relative:
            return x
        out = np.full((x.shape[0] + 2, x.shape[1] + 2), x.max() if s < 0 else x.min())
        out[1:-1, 1:-1] = x
        return out
    I, J = framed(pred), framed(label)
    C = np.maximum(I, J) if s < 0 else np.minimum(I, J)
    m, n = I.shape

    def cells(X):
        """Position of every cube (key: ('v', i, j), ('e', i, j, i2, j2), ('s', i, j)) in the filtration, and the pixel it takes its value from."""
        P = s * X
        listed, claim = [], {}
        for value in sorted(set(P.ravel()), reverse=True):
            pix = [(i, j) for i in range(m) for j in range(n) if P[i, j] == value]
            for i, j in pix:
                for di, dj in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
                    k = ("s", i + di, j + dj)
                    if 0 <= i + di < m - 1 and 0 <= j + dj < n - 1 and k not in claim:
                        claim[k] = (i, j); listed.append(k)
            for i, j in pix:
                for a, b in (((i - 1, j), (i, j)), ((i, j - 1), (i, j)), ((i, j), (i + 1, j)), ((i, j), (i, j + 1))):
                    k = ("e",) + a + b
                    if min(a + b) >= 0 and max(a[0], b[0]) < m and max(a[1], b[1]) < n and k not in claim:
                        claim[k] = (i, j); listed.append(k)
            for i, j in pix:
                claim[("v", i, j)] = (i, j); listed.append(("v", i, j))
        return {k: len(listed) - 1 - t for t, k in enumerate(listed)}, claim

    pos = {id(X): cells(X) for X in (I, J, C)}
    edges = [("e", i, j, i, j + 1) for i in range(m) for j in range(n - 1)] + [("e", i, j, i + 1, j) for i in range(m - 1) for j in range(n)]
    def sides(e):                                                   # the dual nodes an edge separates; None: the outside
        _, i, j, i2, j2 = e
        two = [("s", i - 1, j), ("s", i, j)] if i == i2 else [("s", i, j - 1), ("s", i, j)]
        return [k if 0 <= k[1] < m - 1 and 0 <= k[2] < n - 1 else None for k in two]

    def elder(nodes_of, edge_list, age):
        """Edges in the given order; returns {edge: retired node} with the elder rule (age: smaller older)."""
        parent, oldest, out = {}, {}, {}
        def find(x):
            while parent.setdefault(x, x) != x:
                x = parent[x]
            return x
        for e in edge_list:
            a, b = (find(x) for x in nodes_of(e))
            if a == b:
                continue
            oa, ob = oldest.get(a, a), oldest.get(b, b)
            young, old = (a, b) if age(oa) > age(ob) else (b, a)
            out[e] = oldest.get(young, young)                       # the younger component dies at its oldest node
            parent[young] = old                                     # the merged one keeps the older root and its oldest node
        return out

    def barcode(X, Y=None):
        """Degree 0 and 1 pairs of X as (birth cell, death cell); with Y, the image pairs of X in Y (cells of X, cells of Y)."""
        px, py = pos[id(X)][0], pos[id(Y if Y is not None else X)][0]
        vertex = lambda e: [("v",) + e[1:3], ("v",) + e[3:5]]
        d0 = elder(vertex, sorted(edges, key=lambda e: py[e]), lambda v: px[v])
        sq = lambda k: -py[k] if k is not None else -np.inf         # later squares older, the outside oldest
        d1 = elder(sides, sorted(edges, key=lambda e: -px[e]), sq)
        return [(v, e) for e, v in d0.items()], [(e, k) for e, k in d1.items()]

    def value(X, k):
        return X[pos[id(X)][1][k]]
    def positive(X, pairs):
        return [(b, d) for b, d in pairs if s * value(X, b) < s * value(X, d)]
    bars = {id(X): [positive(X, p) for p in barcode(X)] for X in (I, J, C)}
    loss = 2 * (value(I, min(pos[id(I)][0], key=lambda k: pos[id(I)][0][k] if k[0] == "v" else np.inf))
                - value(J, min(pos[id(J)][0], key=lambda k: pos[id(J)][0][k] if k[0] == "v" else np.inf))) ** 2
    for dim in (0, 1):
        def induced(X):
            image = barcode(X, C)[dim]
            by_birth = {b: (b, d) for b, d in bars[id(X)][dim]}
            by_death = {d: (b, d) for b, d in bars[id(C)][dim]}
            return {by_death[d]: by_birth[b] for b, d in image if b in by_birth and d in by_death}
        mI, mJ = induced(I), induced(J)
        done_I, done_J = set(), set()
        for c in mI:
            if c in mJ:
                (bi, di), (bj, dj) = mI[c], mJ[c]
                loss += 2 * ((value(I, bi) - value(J, bj)) ** 2 + (value(I, di) - value(J, dj)) ** 2)
                done_I.add(mI[c]); done_J.add(mJ[c])
        for X, done in ((I, done_I), (J, done_J)):
            loss += sum((value(X, b) - value(X, d)) ** 2 for b, d in bars[id(X)][dim] if (b, d) not in done)
    return float(loss)


def ref_betti_matching_3d(pred, label, filtration="superlevel", relative=True, details=False):
    """Betti matching loss of two 3-D volumes as the official C++ code (Stucki et al. 2024, Betti-Matching-3D) computes it,
    sequentially: the values P = sign * X for sublevel sets, the comparison C = min(P_I, P_J); a cube (x, y, z, type) has
    the maximum of its voxels, cubes of one dimension in the order (value, (x, y, z, type)); degrees 0 and 2 by union-find
    (the dual graph of cubes and the outside for degree 2), degree 1 by reducing the squares that do not merge in degree 2,
    in C's order, the rows in I's (J's) order for the image barcodes; pairs of I, J and C of positive length, image pairs
    all; a pair of I and one of J are matched when their image pairs reach the same pair of C. With the essential class
    of degree 0 as `ref_betti_matching` (the official 3-D code leaves it out). With `details` also the matched and unmatched
    pairs as voxel tuples (birth, death) per degree."""
    s = -1.0 if filtration == "superlevel" else 1.0
    def framed(x):
        x = np.asarray(x, float)
        if not relative:
            return x
        out = np.full(tuple(k + 2 for k in x.shape), x.max() if s < 0 else x.min())
        out[1:-1, 1:-1, 1:-1] = x
        return out
    I, J = framed(pred), framed(label)
    PI, PJ = s * I, s * J
    PC = np.minimum(PI, PJ)
    X_, Y_, Z_ = I.shape
    inside = lambda v: all(0 <= a < k for a, k in zip(v, I.shape))
    step = lambda v, t, d=1: tuple(a + d * (i == t) for i, a in enumerate(v))
    voxels = [(x, y, z) for x in range(X_) for y in range(Y_) for z in range(Z_)]
    def corners(v, dim, t):
        """The voxels of the cube of dimension dim at v (of type t): those reached by +1 along its axes."""
        axes = {0: [], 1: [t], 2: [a for a in range(3) if a != t], 3: [0, 1, 2]}[dim]
        out = [v]
        for a in axes:
            out = out + [step(u, a) for u in out]
        return out
    cubes = {d: [(v, t) for v in voxels for t in (range(3) if d in (1, 2) else [0])
                 if all(inside(u) for u in corners(v, d, t))] for d in range(4)}
    def value(P, c, d):
        return max(P[u] for u in corners(c[0], d, c[1]))
    def parent(P, c, d):
        """The voxel the cube's value is read at: the largest corner in (x, y, z) among those of the largest value."""
        return max(u for u in corners(c[0], d, c[1]) if P[u] == value(P, c, d))
    key = lambda P, d: (lambda c: (value(P, c, d), c))
    def faces(c):                                                   # the four edges of a square
        v, t = c
        a, b = [k for k in range(3) if k != t]
        return [(v, a), (v, b), (step(v, b), a), (step(v, a), b)]
    def sides(c):                                                   # the two cubes (or None, the outside) a square separates
        v, t = c
        out = []
        for w in (step(v, t, -1), v):
            ok = all(0 <= w[i] and w[i] + 1 < I.shape[i] for i in range(3))
            out.append((w, 0) if ok else None)
        return out

    def union_find(nodes_of, edges, age):
        """Edges in order; the node that every merging edge retires (the elder rule by `age`: the larger dies)."""
        parent_, out = {}, {}
        def find(x):
            while parent_.setdefault(x, x) != x:
                x = parent_[x]
            return x
        for e in edges:
            a, b = (find(x) for x in nodes_of(e))
            if a != b:
                young, old = (a, b) if age(a) > age(b) else (b, a)
                parent_[young] = old
                out[e] = young
        return out

    def dim0(P, Q=None):
        """Degree 0: {edge: dying vertex}, edges in the order of Q (default P), vertex ages from P."""
        Q = P if Q is None else Q
        ends = lambda e: ((e[0], 0), (step(*e), 0))                 # vertices as cubes (voxel, 0)
        return union_find(ends, sorted(cubes[1], key=key(Q, 1)), lambda v: (P[v[0]], v[0]))
    def dim2(P, Q=None):
        """Degree 2: {square: dying cube}, squares in the reverse order of P, cube ages from Q (later older, the outside oldest)."""
        Q = P if Q is None else Q
        age = lambda c: (-np.inf, ()) if c is None else (-value(Q, c, 3), tuple(-a for a in c[0]))
        return union_find(sides, sorted(cubes[2], key=key(P, 2), reverse=True), age)
    def dim1(P, Q=None):
        """Degree 1: {square: pivot edge} for the squares of Q (default P) that do not merge in degree 2, in Q's order,
        the rows in P's order."""
        Q = P if Q is None else Q
        columns = sorted(set(cubes[2]) - set(dim2(Q)), key=key(Q, 2))
        row = key(P, 1)
        owner, out = {}, {}
        for c in columns:
            col = set()
            for f in faces(c):
                col ^= {f}
            while col:
                low = max(col, key=row)
                if low not in owner:
                    owner[low] = col
                    out[c] = low
                    break
                col ^= owner[low]
        return out

    def plain(P):
        """Pairs (birth cube, death cube) of positive length per degree, and the pairs of degree 1 as {square: edge}."""
        out = [[(v, e) for e, v in dim0(P).items()], [(e, c) for c, e in dim1(P).items()],
               [(q, c) for q, c in dim2(P).items()]]
        dims = [(0, 1), (1, 2), (2, 3)]
        return [[(b, d) for b, d in out[k] if value(P, b, dims[k][0]) < value(P, d, dims[k][1])] for k in range(3)]
    bars = {k: plain(P) for k, P in (("I", PI), ("J", PJ), ("C", PC))}
    def image(P):
        """Image pairs of P in C per degree as {death cube of C: birth cube of P}."""
        return [{e: v for e, v in dim0(P, PC).items()}, dim1(P, PC), {c: q for q, c in dim2(P, PC).items()}]
    im = {"I": image(PI), "J": image(PJ)}

    dims = [(0, 1), (1, 2), (2, 3)]
    first = lambda P: min(voxels, key=lambda v: (P[v], v))
    loss = 2 * (I[first(PI)] - J[first(PJ)]) ** 2
    out = {"matched": [], "I": [], "J": []}
    for k in range(3):
        a, b = dims[k]
        vox = lambda P, pair: (parent(P, pair[0], a), parent(P, pair[1], b))
        def induced(name):
            by_birth = {p[0]: p for p in bars[name][k]}
            return {pc: by_birth[im[name][k][pc[1]]] for pc in bars["C"][k]
                    if pc[1] in im[name][k] and im[name][k][pc[1]] in by_birth}
        mI, mJ = induced("I"), induced("J")
        done = {"I": set(), "J": set()}
        for pc in mI:
            if pc in mJ:
                (bi, di), (bj, dj) = vox(PI, mI[pc]), vox(PJ, mJ[pc])
                loss += 2 * ((I[bi] - J[bj]) ** 2 + (I[di] - J[dj]) ** 2)
                done["I"].add(mI[pc]); done["J"].add(mJ[pc])
                out["matched"].append((k, bi, bj, di, dj))
        for name, X, P in (("I", I, PI), ("J", J, PJ)):
            for pair in bars[name][k]:
                if pair not in done[name]:
                    b_, d_ = vox(P, pair)
                    loss += (X[b_] - X[d_]) ** 2
                    out[name].append((k, b_, d_))
    return (float(loss), out) if details else float(loss)


def diagram(d, dim):
    """Positive length intervals of the flag complex on the finite edges over F2."""
    import pytest
    gudhi = pytest.importorskip("gudhi")
    st = gudhi.SimplexTree()
    for i in range(len(d)):
        st.insert([i], 0.)
        for j in range(i):
            if np.isfinite(d[i, j]):
                st.insert([i, j], float(d[i, j]))
    st.expansion(dim + 1)
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    result = sorted(map(tuple, st.persistence_intervals_in_dimension(dim)))
    if dim == 0:
        result.remove((0., np.inf))  # reduced H0
    return result


def offset_cycle(width):
    """A quadrilateral with one H1 bar. The shared coordinate swamps a float32 Gram sum."""
    x = np.zeros((4, width))
    x[:, :3] = [[0, 0, 32768], [4, 0, 32768], [4, 3, 32768], [0, 2, 32768]]
    # The last side (2, 3) closes the cycle. The shorter diagonal (1, 3) fills it.
    grad = np.zeros_like(x)
    for i, sign in [(2, -1), (1, 1)]:
        diff = x[i] - x[3]
        grad[i] = sign * diff / np.linalg.norm(diff)
        grad[3] -= grad[i]
    return x, np.sqrt([17, 20]), grad
