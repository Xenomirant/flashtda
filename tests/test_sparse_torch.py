'''Kernels on sparse graphs given as edge lists (PyTorch) against SciPy and Gudhi.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")
sparse_graph = pytest.importorskip("scipy.sparse")
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree  # noqa: E402

from flashtda.torch.sparse import msf_edges  # noqa: E402


@pytest.mark.parametrize("B,n,E", [(1, 2, 1), (3, 10, 15), (4, 50, 120), (2, 200, 1500)])
@pytest.mark.parametrize("ties", [False, True])
def test_msf_against_scipy(B, n, E, ties):
    rng = np.random.default_rng(n + E + ties)
    edges = np.stack([rng.choice(n, size=(E, 2)) for _ in range(B)])
    values = rng.integers(0, 5, (B, E)).astype(float) if ties else rng.random((B, E))
    values[edges[..., 0] == edges[..., 1]] = np.inf                # loops are absent
    values[:, -max(1, E // 10):] = np.inf                          # padding
    found, count = msf_edges(torch.tensor(edges), torch.tensor(values), n)
    for b in range(B):
        ok = np.isfinite(values[b])
        rank = np.empty(E, dtype=np.int64)
        rank[np.lexsort((np.arange(E), np.where(ok, values[b], np.inf)))] = np.arange(E)   # the order (value, index)
        least = {}
        for e in np.flatnonzero(ok):                               # SciPy adds duplicate entries up: keep the least
            pair = (min(edges[b, e]), max(edges[b, e]))
            least[pair] = min(least.get(pair, E), rank[e])
        u, v = (np.array([p[i] for p in least], dtype=np.int64) for i in (0, 1))
        r = np.array(list(least.values()), dtype=float) + 1
        tree = minimum_spanning_tree(sparse_graph.coo_matrix((r, (u, v)), shape=(n, n)).tocsr())
        parts = connected_components(sparse_graph.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)), directed=False)[0]
        got = found[b][found[b] >= 0].numpy()
        assert int(count[b]) == n - parts
        assert np.array_equal(np.sort(rank[got] + 1.0), np.sort(tree.data))


def gudhi_h0(n, edges, f, g):
    gd = pytest.importorskip("gudhi")
    st = gd.SimplexTree()
    for v in range(n):
        st.insert([v], filtration=float(f[v]))
    for (a, b), w in zip(edges, g):
        if np.isfinite(w):
            st.insert([int(a), int(b)], filtration=float(w))
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    bars = np.array(st.persistence_intervals_in_dimension(0)).reshape(-1, 2)
    finite = bars[np.isfinite(bars[:, 1])]
    finite = finite[finite[:, 1] > finite[:, 0]]
    return finite[np.lexsort((finite[:, 1], finite[:, 0]))], np.sort(bars[~np.isfinite(bars[:, 1]), 0])


@pytest.mark.parametrize("kind", ["random", "path", "grid"])
@pytest.mark.parametrize("values", ["distinct", "ties", "narrowing"])
@pytest.mark.parametrize("n", [5, 70, 300])
def test_h0_elder_rule_against_gudhi(kind, values, n):
    # sizes where Boruvka takes all its rounds; narrowing values on a path give the deepest merge trees
    from flashtda.torch.sparse import h0_pairs
    rng = np.random.default_rng(n + len(kind) + len(values))
    if kind == "random":
        edges = rng.integers(0, n, (3 * n, 2))
    elif kind == "path":
        edges = np.stack((np.arange(n - 1), np.arange(1, n)), 1)
    else:
        s = int(np.sqrt(n))
        n = s * s
        idx = np.arange(n).reshape(s, s)
        edges = np.concatenate((np.stack((idx[:, :-1].ravel(), idx[:, 1:].ravel()), 1), np.stack((idx[:-1].ravel(), idx[1:].ravel()), 1)))
    edges = edges[edges[:, 0] != edges[:, 1]]
    fs, gs = [], []
    for b in range(2):
        f = {"distinct": rng.random(n), "ties": rng.integers(0, 4, n).astype(float), "narrowing": np.abs(np.arange(n) - n / 2)}[values]
        g = np.maximum(f[edges[:, 0]], f[edges[:, 1]])
        if b == 1:
            g = g + 0.3 * rng.random(len(edges))                   # edges entering after their ends
            g[rng.random(len(edges)) < 0.2] = np.inf               # absent edges: several components
        fs.append(f)
        gs.append(g)
    birth, death, mask, essential = h0_pairs(torch.tensor(np.stack([edges] * 2)), torch.tensor(np.stack(gs)), torch.tensor(np.stack(fs)))
    for b in range(2):
        m = mask[b].numpy()
        bars = np.stack((fs[b][birth[b].numpy()[m]], gs[b][death[b].numpy()[m]]), 1)
        bars = bars[bars[:, 1] > bars[:, 0]]
        want, want_essential = gudhi_h0(n, edges, fs[b], gs[b])
        assert bars.shape == want.shape and np.allclose(bars[np.lexsort((bars[:, 1], bars[:, 0]))], want)
        assert np.allclose(np.sort(fs[b][essential[b].numpy()]), want_essential)


@pytest.mark.parametrize("d", [2, 10, 50])
@pytest.mark.parametrize("rows", [None, 7, 64])
def test_radius_graph_equals_brute_force(d, rows, monkeypatch):
    from flashtda.torch import sparse
    if rows:
        monkeypatch.setattr(sparse._tuning, "RADIUS_BLOCK", 700 * rows)      # blocks of rows sorted along one coordinate
    gen = torch.Generator().manual_seed(d)
    x = torch.randn(700, d, generator=gen) * 3
    D = (x[:, None] - x[None]).square().sum(-1).sqrt()
    r = float(D[torch.triu(torch.ones_like(D, dtype=torch.bool), 1)].median())    # half of the edges
    if rows == 7:
        r /= 4                                                     # small blocks that skip most columns
    edges, values = sparse.radius_graph(x, r)
    iu = torch.triu_indices(700, 700, 1)
    want = iu[:, D[iu[0], iu[1]] <= r].T
    got = edges[torch.argsort(edges[:, 0] * 700 + edges[:, 1])]
    assert torch.equal(got, want)
    assert torch.allclose(values[torch.argsort(edges[:, 0] * 700 + edges[:, 1])], D[want[:, 0], want[:, 1]])


@pytest.mark.parametrize("d", [2, 4])
def test_radius_graph_grid_equals_brute_force(d, monkeypatch):
    from flashtda.torch import sparse
    gen = torch.Generator().manual_seed(10 + d)
    x = torch.randn(6000, d, generator=gen)
    r = 0.3 if d == 2 else 0.6
    monkeypatch.setattr(sparse._tuning, "RADIUS_GRID_MIN_POINTS", 0)
    grid_edges, grid_values = sparse.radius_graph(x, r)
    monkeypatch.setattr(sparse._tuning, "RADIUS_GRID_MIN_POINTS", 1 << 62)         # the blocks
    monkeypatch.setattr(sparse._tuning, "RADIUS_BLOCK", 6000 * 128)  # blocks of 128 rows
    brute_edges, brute_values = sparse.radius_graph(x, r)
    key = lambda e: e[:, 0] * 6000 + e[:, 1]
    a, b = torch.argsort(key(grid_edges)), torch.argsort(key(brute_edges))
    assert torch.equal(grid_edges[a], brute_edges[b]) and torch.allclose(grid_values[a], brute_values[b])


@pytest.mark.parametrize("d", [4, 10])
def test_radius_graph_keeps_edges_of_length_r_far_from_the_origin(d, monkeypatch):
    # edges of length exactly r (a whole number of float32 ulps on [8192, 16384)) and one point at
    # -16000 on the same line, so that x - min is inexact in float32: the grid lost 195 of 20000
    from flashtda.torch import sparse
    monkeypatch.setattr(sparse._tuning, "RADIUS_GRID_MIN_POINTS", 0)
    r, m = 51 * 2.0 ** -10, 5000
    a = np.random.default_rng(d).uniform(8192, 16000, m).astype(np.float32)
    x = np.zeros((2 * m + 1, d), np.float32)
    x[:m, 0], x[m:2 * m, 0], x[-1, 0] = a, a + np.float32(r), -16000
    edges, _ = sparse.radius_graph(torch.tensor(x), r)
    found = set(map(tuple, edges.tolist()))
    assert all((i, i + m) in found for i in range(m))


@pytest.mark.parametrize("kind", ["plane in 10-D", "Gaussian 10-D", "line in 50-D"])
def test_radius_graph_principal_grid_equals_brute_force(kind, monkeypatch):
    # above RADIUS_GRID_MAX_DIM dimensions the grid runs over principal coordinates (a projection,
    # so no edge is lost); data of high intrinsic dimension falls back to the blocks
    from flashtda.torch import sparse
    rng = np.random.default_rng(len(kind))
    d = 50 if "50" in kind else 10
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    k = {"plane in 10-D": 2, "Gaussian 10-D": 10, "line in 50-D": 1}[kind]
    x = torch.tensor(rng.normal(size=(6000, k)) @ Q[:, :k].T + 1e-3 * rng.normal(size=(6000, d)), dtype=torch.float32)
    r = {"plane in 10-D": 0.05, "Gaussian 10-D": 1.0, "line in 50-D": 0.03}[kind]      # noise: about 0.01 apart in 50-D
    monkeypatch.setattr(sparse._tuning, "RADIUS_GRID_MIN_POINTS", 0)
    monkeypatch.setattr(sparse._tuning, "RADIUS_PRINCIPAL", True)
    grid_edges, grid_values = sparse.radius_graph(x, r)
    monkeypatch.setattr(sparse._tuning, "RADIUS_GRID_MIN_POINTS", 1 << 62)
    brute_edges, brute_values = sparse.radius_graph(x, r)
    key = lambda e: e[:, 0] * 6000 + e[:, 1]
    a, b = torch.argsort(key(grid_edges)), torch.argsort(key(brute_edges))
    assert brute_edges.shape[0] > 0 and torch.equal(grid_edges[a], brute_edges[b]) and torch.allclose(grid_values[a], brute_values[b])


def test_principal_coordinates_do_not_increase_distances():
    # any orthonormal directions keep the grid exact; the global random state is not used
    from flashtda.torch import sparse
    x = torch.randn(3000, 300, generator=torch.Generator().manual_seed(5))
    state = torch.random.get_rng_state()
    y = sparse._principal(x, 5)
    assert torch.equal(state, torch.random.get_rng_state())
    i, j = torch.randint(0, 3000, (2, 5000), generator=torch.Generator().manual_seed(6))
    full = (x[i].double() - x[j].double()).norm(dim=1)
    assert bool(((y[i] - y[j]).norm(dim=1) <= full * (1 + 1e-12) + 1e-12).all())
