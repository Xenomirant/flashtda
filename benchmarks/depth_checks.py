'''
Numerical checks for notes/depth.tex: number of iterations of the label recursion.

Everything here depends only on the order of the pairwise distances, so the constructions
are evaluated on rank matrices (exact integer arithmetic where the distances span many
orders of magnitude). NumPy only.

Usage: python benchmarks/depth_checks.py
'''
import math
from itertools import combinations

import numpy as np


def ranks_from_values(n, value):
    '''Rank matrix (1..m, 0 on the diagonal) of the pairs i < j ordered by value(i, j). Values must be distinct.'''
    pairs = list(combinations(range(n), 2))
    vals = [value(i, j) for i, j in pairs]
    assert len(set(vals)) == len(vals), "distances are not distinct"
    order = sorted(range(len(pairs)), key=lambda k: vals[k])
    R = np.zeros((n, n), dtype=np.int32)
    for r, k in enumerate(order, start=1):
        i, j = pairs[k]
        R[i, j] = R[j, i] = r
    return R


def analyse(R):
    '''
    For the minimax witness rule returns
    K: number of critical edges (relative neighbourhood graph minus minimum spanning tree),
    N: number of iterations of the label recursion until the fixed point,
    depth: largest depth of a derivation tree,
    first: largest rank of a child of a non-RNG edge divided by the number of edges.
    '''
    n = R.shape[0]
    m = n * (n - 1) // 2
    X = np.maximum(R[:, :, None], R[None, :, :])        # X[u, w, v]
    best = X.min(axis=1)
    w0 = X.argmin(axis=1)
    rng = best == R
    iu = np.triu_indices(n, 1)
    edges = sorted(zip(R[iu].tolist(), iu[0].tolist(), iu[1].tolist()))

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    is_mst = np.zeros((n, n), bool)
    for _, i, j in edges:                                 # Kruskal
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            is_mst[i, j] = is_mst[j, i] = True

    depth = np.zeros((n, n), dtype=np.int32)
    first = 0
    for r, i, j in edges:                                 # children have smaller ranks
        if not rng[i, j]:
            w = w0[i, j]
            depth[i, j] = depth[j, i] = 1 + max(depth[i, w], depth[w, j])
            first = max(first, R[i, w], R[w, j])

    crit = [(i, j) for _, i, j in edges if rng[i, j] and not is_mst[i, j]]
    K = len(crit)
    N = 0
    if K:
        P = np.zeros((n, n, K), dtype=bool)
        for k, (i, j) in enumerate(crit):
            P[i, j, k] = P[j, i, k] = True
        ar = np.arange(n)
        outside = ~rng
        while True:
            new = np.where(outside[:, :, None], P[ar[:, None], w0] ^ P[w0, ar[None, :]], P)
            if np.array_equal(new, P):
                break
            P = new
            N += 1
    return dict(n=n, K=K, N=N, depth=int(depth.max()), first=first / m)


def simplex_example(m):
    '''
    Theorem 1: points a, c1, c2, b_1..b_m with all distances close to 1 (hence Euclidean in
    dimension n - 1) such that the lune of a b_k is {b_{k-1}} and a b_1 is critical.
    '''
    n = m + 3
    gamma = 1.0 / (8 * n)
    eta = gamma / n ** 2
    a, c1, c2 = 0, 1, 2
    b = lambda k: 2 + k                                   # b_1..b_m
    D = np.zeros((n, n))
    long_values = iter(1 + gamma + gamma * np.arange(1, n * n + 1) / (n * n + 1))

    def put(i, j, v):
        D[i, j] = D[j, i] = v

    for i, j in combinations(range(n), 2):
        put(i, j, next(long_values))
    put(a, c1, 1 - 2 * gamma)
    put(c1, c2, 1 - 2 * gamma + eta)
    put(c2, b(1), 1 - 2 * gamma + 2 * eta)
    for k in range(1, m + 1):
        put(a, b(k), 1 + k * eta)
    for k in range(2, m + 1):
        put(b(k - 1), b(k), 1 - gamma + k * eta)
    # Euclidean realisability: the centred Gram matrix is positive semidefinite
    J = np.eye(n) - np.ones((n, n)) / n
    eig = np.linalg.eigvalsh(-0.5 * J @ (D ** 2) @ J)
    R = ranks_from_values(n, lambda i, j: D[i, j])
    return R, float(eig.min())


def plane_example(m):
    '''
    Example for the minimax rule: a = (0, 0), c1 = (1, -25), c2 = (28, -25), x_j = (10 * 3^j, 0) for j = 1..m.
    Squared distances are exact integers.
    '''
    pts = [(0, 0), (1, -25), (28, -25)] + [(10 * 3 ** j, 0) for j in range(1, m + 1)]
    sq = lambda i, j: (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2
    return ranks_from_values(len(pts), sq)


def ladder_points(k, jitter_seed=0):
    '''
    Theorem 2: two columns a_i = (i * sigma, i), b_i = (L + i * beta, i), i = 0..k, and two
    points p, q above the top rung. Exact rational coordinates, with a tiny rational jitter
    that makes all distances distinct. Returns the points and the unperturbed spread.
    '''
    from fractions import Fraction
    import random
    L = max(10, math.isqrt(100 * k - 1) + 1)              # L^2 >= 100 k
    sigma, beta = Fraction(9, 10 * L), Fraction(1, 4 * L)
    a = [(i * sigma, Fraction(i)) for i in range(k + 1)]
    b = [(L + i * beta, Fraction(i)) for i in range(k + 1)]
    top = L - k * (sigma - beta)                           # length of the top rung
    p = (a[k][0] + top / 30, a[k][1] + 25 * top / 30)
    q = (a[k][0] + 28 * top / 30, a[k][1] + 25 * top / 30)
    pts = a + b + [p, q]
    rnd = random.Random(jitter_seed)
    eps = Fraction(1, 10 ** 9)
    pts = [(x + rnd.randint(-1000, 1000) * eps, y + rnd.randint(-1000, 1000) * eps) for x, y in pts]
    return pts


def ladder_example(k):
    pts = ladder_points(k)
    sq = lambda i, j: (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2
    n = len(pts)
    d = [float(sq(i, j)) ** 0.5 for i, j in combinations(range(n), 2)]
    return ranks_from_values(n, sq), max(d) / min(d)


def uniform_points(n, dim, seed):
    '''Points uniform in the unit cube: order of the distances.'''
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, dim))
    g = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    return ranks_from_values(n, lambda i, j: g[i, j])


def line_example(n):
    '''Remark: collinear points 3^1, ..., 3^n. The relative neighbourhood graph is a path, K = 0.'''
    return ranks_from_values(n, lambda i, j: 3 ** (j + 1) - 3 ** (i + 1))


def random_order(n, seed):
    '''Theorem 3: uniformly random order of the pairs.'''
    rng = np.random.default_rng(seed)
    u = rng.permutation(n * (n - 1) // 2)
    return ranks_from_values(n, lambda i, j, it=iter(u.tolist()): next(it))


def sphere_points(n, dim, seed):
    '''Points uniform on the unit sphere of the given dimension: order of the distances.'''
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    g = x @ x.T
    return ranks_from_values(n, lambda i, j: -g[i, j])


if __name__ == "__main__":
    print("Theorem 1 (near-simplex, every witness rule): expected N >= n - 4")
    for m in (5, 20, 60, 120):
        R, eig = simplex_example(m)
        s = analyse(R)
        print(f"  n={s['n']:>4}  K={s['K']:>3}  N={s['N']:>4}  depth={s['depth']:>4}  min Gram eigenvalue={eig:.2e}")

    print("Example (plane, points 10 * 3^j, minimax rule): expected N >= n - 4")
    for m in (5, 20, 60, 120):
        s = analyse(plane_example(m))
        print(f"  n={s['n']:>4}  K={s['K']:>3}  N={s['N']:>4}  depth={s['depth']:>4}")

    print("Theorem 2 (ladder in the plane, every witness rule): expected N >= 2k = n - 4")
    for k in (5, 20, 50, 100):
        R, spread = ladder_example(k)
        s = analyse(R)
        print(f"  k={k:>4}  n={s['n']:>4}  K={s['K']:>3}  N={s['N']:>4}  depth={s['depth']:>4}  spread={spread:.1f}")

    print("Remark (collinear 3^j, minimax rule): expected derivation depth n - 2, K = 0")
    for n in (8, 32, 128):
        s = analyse(line_example(n))
        print(f"  n={s['n']:>4}  K={s['K']:>3}  N={s['N']:>4}  depth={s['depth']:>4}")

    print("Theorem 3 (uniformly random order, minimax rule), 5 seeds each")
    print(f"  {'n':>5}{'K (mean)':>10}{'N (max)':>9}{'depth (max)':>13}{'ln n':>7}{'first (max)':>13}{'sqrt(ln n / n)':>16}")
    for n in (32, 64, 128, 256, 400):
        runs = [analyse(random_order(n, seed)) for seed in range(5)]
        print(f"  {n:>5}{np.mean([r['K'] for r in runs]):>10.0f}{max(r['N'] for r in runs):>9}"
              f"{max(r['depth'] for r in runs):>13}{math.log(n):>7.2f}{max(r['first'] for r in runs):>13.3f}"
              f"{math.sqrt(math.log(n) / n):>16.3f}")

    print("Points uniform on a sphere (minimax rule), 3 seeds each, n = 128")
    print(f"  {'dim':>6}{'K (mean)':>10}{'N (max)':>9}{'depth (max)':>13}")
    for dim in (2, 8, 64, 1024, 16384):
        runs = [analyse(sphere_points(128, dim, seed)) for seed in range(3)]
        print(f"  {dim:>6}{np.mean([r['K'] for r in runs]):>10.0f}{max(r['N'] for r in runs):>9}{max(r['depth'] for r in runs):>13}")

    print("Theorem 5 setting: points uniform in the unit cube (minimax rule), 3 seeds each")
    print(f"  {'dim':>4}{'n':>6}{'K (mean)':>10}{'N (max)':>9}{'depth (max)':>13}{'log2 n':>8}")
    for dim in (2, 3):
        for n in (64, 128, 256, 400):
            runs = [analyse(uniform_points(n, dim, seed)) for seed in range(3)]
            print(f"  {dim:>4}{n:>6}{np.mean([r['K'] for r in runs]):>10.0f}{max(r['N'] for r in runs):>9}"
                  f"{max(r['depth'] for r in runs):>13}{math.log2(n):>8.2f}")
