'''Sparse Rips filtrations, vertex limits and the graph kernels on irregular edge lists (PyTorch) against Gudhi and Ripser.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")
gd = pytest.importorskip("gudhi")
ripser = pytest.importorskip("ripser").ripser

from flashtda.torch import _tuning, clique, sparse, sparse_rips  # noqa: E402


def gudhi_bars(n, edges, values, dim, limit=None):
    '''Finite bars of positive length and births of the essential classes of the clique complex of a
    graph (the least value of a repeated edge, no loops), with vertex limits through a blocker.'''
    best = {}
    for (a, b), w in zip(edges, values):
        if np.isfinite(w) and a != b and (limit is None or w <= min(limit[a], limit[b])):
            key = (min(int(a), int(b)), max(int(a), int(b)))
            best[key] = min(best.get(key, np.inf), float(w))
    st = gd.SimplexTree()
    for v in range(n):
        st.insert([v], filtration=0.0)
    for key, w in best.items():
        st.insert(list(key), filtration=w)
    if limit is None:
        st.expansion(dim + 1)
    else:
        st.expansion_with_blocker(dim + 1, lambda s: bool(st.filtration(s) > min(limit[v] for v in s)))
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    out = np.array(st.persistence_intervals_in_dimension(dim)).reshape(-1, 2)
    finite = out[np.isfinite(out[:, 1])]
    finite = finite[finite[:, 1] > finite[:, 0]]
    return finite[np.lexsort((finite[:, 1], finite[:, 0]))], np.sort(out[~np.isfinite(out[:, 1]), 0])


def ours(edges, values, n, limit=None):
    birth, death, mask, essential = clique.h1_pairs(torch.tensor(edges)[None], torch.tensor(values)[None], n, None if limit is None else torch.tensor(limit)[None])
    m, e = mask[0].numpy(), essential[0].numpy()
    bars = np.stack((values[birth[0].numpy()[m]], values[death[0].numpy()[m]]), 1)
    bars = bars[bars[:, 1] > bars[:, 0]]
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))], np.sort(values[birth[0].numpy()[e]])


def same(got, want):
    return all(g.shape == w.shape and np.allclose(g, w) for g, w in zip(got, want))


@pytest.mark.parametrize("seed", range(6))
def test_repeated_edges_and_loops_are_not_cycles(seed):
    # a nearest-neighbour list has both (i, j) and (j, i): before 2026-11-20 the second entry was a
    # cycle of two edges, a class of H1 that never dies (wrong in 570 of 12,235 random graphs)
    rng = np.random.default_rng(seed)
    n = 24
    x = rng.normal(size=(n, 2))
    D = np.linalg.norm(x[:, None] - x[None], axis=-1)
    near = np.argsort(D, axis=1)[:, :6]                            # column 0 is the point itself: loops
    edges = np.stack((np.repeat(np.arange(n), 6), near.ravel()), 1)
    values = D[edges[:, 0], edges[:, 1]] + (rng.random(len(edges)) < 0.2) * rng.random(len(edges))    # copies with other values
    assert same(ours(edges, values, n), gudhi_bars(n, edges, values, 1))


def test_empty_edge_lists():
    e, v = torch.zeros((2, 0, 2), dtype=torch.long), torch.zeros((2, 0))
    birth, death, mask, essential = sparse.h0_pairs(e, v, torch.zeros((2, 5)))
    assert not mask.any() and int(essential.sum()) == 10
    assert int(sparse.msf_edges(e, v, 5)[1].sum()) == 0
    assert not clique.h1_pairs(e, v, 5)[2].any()


@pytest.mark.parametrize("alive", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_vertex_limits_against_gudhi(seed, alive, monkeypatch):
    monkeypatch.setattr(_tuning, "CLIQUE_ALIVE", alive)            # rows modulo the dead classes, or all births as packed bits
    monkeypatch.setattr(_tuning, "CLIQUE_SEGMENT", [1, 3, 2048][seed % 3])
    rng = np.random.default_rng(seed)
    n = 30
    edges = np.unique(np.sort(rng.integers(0, n, (150, 2)), axis=1), axis=0)
    values = rng.random(len(edges)) if seed % 2 else rng.integers(0, 4, len(edges)).astype(float)
    limit = np.where(rng.random(n) < 0.5, rng.random(n) * 3, np.inf)
    assert same(ours(edges, values, n, limit), gudhi_bars(n, edges, values, 1, limit))


@pytest.mark.parametrize("segment", [1, 5, 64])
def test_vectors_modulo_the_dead_give_the_same_pairs(segment, monkeypatch):
    # a filtration over many scales (a circle with many points), where columns in the coordinates of
    # all births are reduced through long chains
    rng = np.random.default_rng(0)
    t = rng.random(300) * 2 * np.pi
    x = torch.tensor(np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(300, 2)))
    edges, values, limit, _, _ = sparse_rips.sparse_rips_graph(x, 0.5)
    monkeypatch.setattr(_tuning, "CLIQUE_ALIVE", False)
    want = clique.h1_pairs(edges[None], values[None], 300, limit[None])
    monkeypatch.setattr(_tuning, "CLIQUE_ALIVE", True)
    monkeypatch.setattr(_tuning, "CLIQUE_SEGMENT", segment)
    got = clique.h1_pairs(edges[None], values[None], 300, limit[None])
    assert all(torch.equal(g, w) for g, w in zip(got, want))


def cloud(kind, n, rng):
    if kind == "circle":
        t = rng.random(n) * 2 * np.pi
        return np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(n, 2))
    if kind == "sphere":
        x = rng.normal(size=(n, 3))
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    if kind == "grid":                                             # equal distances and copies of points
        return rng.integers(0, 6, size=(n, 2)).astype(float)
    return rng.normal(size=(n, {"gauss2": 2, "gauss4": 4}[kind]))


def metric(kind, n, rng):
    '''A distance matrix (n, n): of a cloud, or of a metric space that is no cloud of few coordinates.'''
    if kind == "paths":                                            # shortest paths in a graph of near neighbours, and along a path through all points
        from scipy.sparse.csgraph import shortest_path
        x = rng.random((n, 2))
        D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        W = np.where(D < 0.2, D, 0.0)
        i = np.arange(n - 1)
        W[i, i + 1] = W[i + 1, i] = D[i, i + 1]
        return shortest_path(W, directed=False)
    if kind == "walk":                                             # times with the root of their differences: the distances of a random walk
        t = np.sort(rng.random(n)) * n
        return np.sqrt(np.abs(t[:, None] - t[None]))
    x = cloud(kind, n, rng)
    return np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))


def within_its_factor(source, D, eps, ratio, dist, ties):
    n = len(D)
    edges, values, limit, scale, pairs = sparse_rips.sparse_rips_graph(source, eps, ratio, dist=dist)
    assert torch.equal(values, sparse_rips.edge_values(source, edges, scale, pairs, eps, dist))
    assert bool((edges[:, 0] < edges[:, 1]).all()) and len(np.unique(edges.numpy(), axis=0)) == len(edges)
    # the kernels on this complex against Gudhi on the same complex
    for dim in (0, 1, 2):
        got = sparse_rips.sparse_rips_bars(source, dim, eps, ratio, dist=dist).detach().numpy()
        got = got[got[:, 1] > got[:, 0]]
        want = gudhi_bars(n, edges.numpy(), values.numpy(), dim, limit.numpy())[0]
        assert got.shape == want.shape and np.allclose(got[np.lexsort((got[:, 1], got[:, 0]))], want)
    # what the guarantee needs of the radii: for every s, the points with radius >= s are within s of every point
    lam = (limit * eps * (1 - eps) / 2).numpy()
    for s in np.unique(lam[np.isfinite(lam)]):
        assert D[:, lam >= s].min(axis=1).max() <= s * (1 + 1e-9)
    if ties:
        return
    # the guarantee: log-bottleneck distance to the Rips bars at most log(1 / (1 - eps)), and in
    # degree 0 every death between the Rips death and that factor times it
    exact = ripser(D, maxdim=2, distance_matrix=True)["dgms"]
    for dim in (1, 2):
        got = sparse_rips.sparse_rips_bars(source, dim, eps, ratio, dist=dist).detach().numpy()
        e = exact[dim][exact[dim][:, 1] > exact[dim][:, 0]]
        assert gd.bottleneck_distance(np.log(e).reshape(-1, 2), np.log(got).reshape(-1, 2)) <= np.log(1 / (1 - eps)) * (1 + 1e-6)
    h0 = np.sort(sparse_rips.sparse_rips_bars(source, 0, eps, ratio, dist=dist).detach().numpy()[:, 1])
    e0 = np.sort(exact[0][:-1, 1])
    assert len(h0) == n - 1 and np.all(h0 >= e0 * (1 - 1e-5)) and np.all(h0 <= e0 / (1 - eps) * (1 + 1e-5))


@pytest.mark.parametrize("kind", ["circle", "sphere", "gauss2", "gauss4", "grid"])
@pytest.mark.parametrize("eps,ratio,batch", [(0.1, 1.0001, 1), (0.3, 1.25, 4096), (0.5, 2.0, 3), (0.8, 4.0, 16)])
def test_sparse_rips_is_within_its_factor(kind, eps, ratio, batch, monkeypatch):
    monkeypatch.setattr(_tuning, "SPARSE_BATCH", batch)            # 1: the farthest-point order itself
    monkeypatch.setattr(_tuning, "SPARSE_BLOCK", 1 << 10)
    x = cloud(kind, 90, np.random.default_rng(len(kind) + batch))
    within_its_factor(torch.tensor(x), np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)), eps, ratio, False, kind == "grid")


@pytest.mark.parametrize("kind", ["circle", "gauss4", "grid", "paths", "walk"])
@pytest.mark.parametrize("eps,ratio,batch", [(0.1, 1.0001, 1), (0.3, 1.25, 4096), (0.5, 2.0, 3), (0.8, 4.0, 16)])
def test_sparse_rips_of_a_distance_matrix(kind, eps, ratio, batch, monkeypatch):
    # a metric space given by its distances: clouds, shortest paths in a graph, the distances of a random walk
    monkeypatch.setattr(_tuning, "SPARSE_BATCH", batch)
    monkeypatch.setattr(_tuning, "SPARSE_BLOCK", 1 << 10)
    D = metric(kind, 90, np.random.default_rng(len(kind) + batch))
    within_its_factor(torch.tensor(D), D, eps, ratio, True, kind == "grid")


def test_distance_matrix_probe_cap_rounds_and_gradient():
    rng = np.random.default_rng(6)
    t = rng.random(300) * 2 * np.pi
    x = torch.tensor(np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(300, 2)))
    D = torch.cdist(x, x)                                          # as computed: about 1e-8 on the diagonal, the transpose differs in the last bits
    assert float(D.diagonal().abs().max()) > 0
    noise = torch.tensor(rng.normal(size=(1500, 16)))
    noise = torch.cdist(noise, noise)
    # the probe and the cap
    few, complete = sparse_rips.edges_per_point(D, 0.5, sample=200, dist=True)
    assert complete == 99.5 and few < 0.3 * complete
    assert sparse_rips.edges_per_point(noise, 0.5, sample=1000, dist=True)[0] > 0.9 * 499.5
    with pytest.raises(sparse_rips.NotSparse):
        sparse_rips.sparse_rips_bars(noise, 1, 0.5, max_edges_per_point=64, dist=True)
    # the rounds of an earlier call: the same filtration on the same distances
    eps = 0.5
    edges, values, limit, _, _ = sparse_rips.sparse_rips_graph(D, eps, dist=True)
    again = sparse_rips.sparse_rips_graph(D, eps, rounds=limit, dist=True)
    key, key2 = edges[:, 0] * 300 + edges[:, 1], again[0][:, 0] * 300 + again[0][:, 1]
    assert torch.equal(torch.sort(key).values, torch.sort(key2).values)
    assert torch.equal(values[torch.argsort(key)], again[1][torch.argsort(key2)]) and torch.equal(limit, again[2])
    # float32 and half precision
    assert sparse_rips.sparse_rips_bars(D.float(), 1, eps, dist=True).dtype == torch.float32
    assert bool(torch.isfinite(sparse_rips.sparse_rips_bars(D.to(torch.bfloat16), 0, eps, dist=True)).all())
    # the gradient with respect to the distances, through them to the points, against finite differences
    y = x[:80].clone().requires_grad_()

    def loss(z):
        bars = sparse_rips.sparse_rips_bars(torch.cdist(z, z), 1, eps, dist=True)
        return (bars[:, 1] - bars[:, 0]).square().sum()

    grad = torch.autograd.grad(loss(y), y)[0]
    v = torch.tensor(rng.normal(size=(80, 2)))
    h = 1e-7
    numeric = float(loss(y.detach() + h * v) - loss(y.detach() - h * v)) / (2 * h)
    assert float(grad.abs().sum()) > 0 and abs(float((grad * v).sum()) - numeric) <= 1e-5 * max(1.0, abs(numeric))


def test_radii_cover():
    # what the guarantee needs of the radii: for every s, the points with radius >= s are within s
    # of every point (the limit of a vertex is its radius times 2 / (eps (1 - eps)))
    rng = np.random.default_rng(1)
    x = torch.tensor(rng.normal(size=(200, 3)))
    eps = 0.5
    limit = sparse_rips.sparse_rips_graph(x, eps, 2.0)[2]
    lam = (limit * eps * (1 - eps) / 2).numpy()
    D = torch.cdist(x, x).numpy()
    for s in np.unique(lam[np.isfinite(lam)]):
        assert D[:, lam >= s].min(axis=1).max() <= s * (1 + 1e-9)


def test_gradient_and_long_bar():
    rng = np.random.default_rng(2)
    t = rng.random(400) * 2 * np.pi
    x = torch.tensor(np.stack((np.cos(t), np.sin(t)), 1) + 0.02 * rng.normal(size=(400, 2)), requires_grad=True)
    bars = sparse_rips.sparse_rips_bars(x, 1, 0.5)
    length = bars[:, 1] - bars[:, 0]
    assert float(length.max()) > 1.0 and float(torch.sort(length).values[-2]) < 0.5      # the circle, then noise
    length.max().backward()
    assert torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0


def test_cap_on_the_edges_and_the_probe():
    rng = np.random.default_rng(3)
    t = rng.random(1500) * 2 * np.pi
    circle = torch.tensor(np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(1500, 2)))
    noise = torch.tensor(rng.normal(size=(1500, 16)))              # no structure: the complete graph, 750 edges per point
    assert sparse_rips.sparse_rips_graph(circle, 0.5, max_edges_per_point=64)[0].shape[0] <= 64 * 1500
    with pytest.raises(sparse_rips.NotSparse):
        sparse_rips.sparse_rips_graph(noise, 0.5, max_edges_per_point=64)
    with pytest.raises(sparse_rips.NotSparse):
        sparse_rips.sparse_rips_bars(noise, 1, 0.5, max_edges_per_point=64)
    # a cloud of up to 1025 points never reaches the default cap, whatever its structure
    assert sparse_rips.sparse_rips_graph(noise[:1025], 0.5)[0].shape[0] <= 512 * 1025
    state = torch.random.get_rng_state()
    few, complete = sparse_rips.edges_per_point(circle, 0.5, sample=1000)
    many, _ = sparse_rips.edges_per_point(noise, 0.5, sample=1000)
    assert torch.equal(state, torch.random.get_rng_state())        # the global random state is untouched
    assert complete == 499.5 and few < 0.1 * complete and many > 0.9 * complete


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_gradient_is_the_derivative_of_the_bars(dim):
    # the value of an edge to a point that has stopped growing depends on the radius of that point,
    # the length of another pair: with the radius as a constant the gradient missed a term (2026-11-20)
    rng = np.random.default_rng(4)
    t = rng.random(80) * 2 * np.pi
    x = np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(80, 2))
    if dim == 2:                                                   # a sphere: a class of degree 2
        x = rng.normal(size=(80, 3))
        x = x / np.linalg.norm(x, axis=1, keepdims=True) + 0.05 * rng.normal(size=(80, 3))
    x = torch.tensor(x, requires_grad=True)
    edges, values, limit, scale, pairs = sparse_rips.sparse_rips_graph(x, 0.5)
    assert int((scale == 2).sum()) > 0 and bool((pairs[scale == 2][:, 0] != pairs[scale == 2][:, 1]).all())

    def loss(y):
        bars = sparse_rips.sparse_rips_bars(y, dim, 0.5)
        return (bars[:, 1] - bars[:, 0]).square().sum()

    assert float(loss(x)) > 0
    grad = torch.autograd.grad(loss(x), x)[0]
    v = torch.tensor(rng.normal(size=x.shape))
    h = 1e-7                                                       # generic points: the choices do not change on this step
    numeric = float(loss(x.detach() + h * v) - loss(x.detach() - h * v)) / (2 * h)
    assert abs(float((grad * v).sum()) - numeric) <= 1e-5 * max(1.0, abs(numeric))


def test_rounds_of_an_earlier_call():
    rng = np.random.default_rng(5)
    t = rng.random(200) * 2 * np.pi
    x = torch.tensor(np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(200, 2)))
    eps = 0.5
    edges, values, limit, _, _ = sparse_rips.sparse_rips_graph(x, eps)
    # on the same cloud the rounds give the same filtration
    again = sparse_rips.sparse_rips_graph(x, eps, rounds=limit)
    key, key2 = edges[:, 0] * 200 + edges[:, 1], again[0][:, 0] * 200 + again[0][:, 1]
    assert torch.equal(torch.sort(key).values, torch.sort(key2).values)
    assert torch.equal(values[torch.argsort(key)], again[1][torch.argsort(key2)]) and torch.equal(limit, again[2])
    # on the moved cloud: the radii cover (what the guarantee needs), the bars are within the factor
    # of the exact ones and equal Gudhi's on the same complex, and the values have their gradient
    y = x + 0.03 * torch.tensor(rng.normal(size=(200, 2)))
    e2, v2, l2, s2, p2 = sparse_rips.sparse_rips_graph(y, eps, rounds=limit)
    assert torch.equal(v2, sparse_rips.edge_values(y, e2, s2, p2, eps))
    lam = (l2 * eps * (1 - eps) / 2).numpy()
    D = torch.cdist(y, y).numpy()
    for s_ in np.unique(lam[np.isfinite(lam)]):
        assert D[:, lam >= s_].min(axis=1).max() <= s_ * (1 + 1e-9)
    got = sparse_rips.sparse_rips_bars(y, 1, eps, rounds=limit).numpy()
    want = gudhi_bars(200, e2.numpy(), v2.numpy(), 1, l2.numpy())[0]
    assert got.shape == want.shape and np.allclose(got[np.lexsort((got[:, 1], got[:, 0]))], want)
    exact = ripser(D, maxdim=1, distance_matrix=True)["dgms"][1]
    assert gd.bottleneck_distance(np.log(exact[exact[:, 1] > exact[:, 0]]), np.log(got)) <= np.log(1 / (1 - eps)) * (1 + 1e-6)


def test_bars_move_little_with_the_rounds_kept():
    # with the rounds chosen anew at every step the longest bar jumps (0.135 on this kind of path); with the rounds
    # of the first step it moves as the exact bar does
    rng = np.random.default_rng(0)
    t = rng.random(300) * 2 * np.pi
    x = torch.tensor(np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(300, 2)))
    v = torch.tensor(rng.normal(size=(300, 2)))
    limit = sparse_rips.sparse_rips_graph(x, 0.5)[2]
    longest = []
    for k in range(41):
        bars = sparse_rips.sparse_rips_bars(x + 0.000125 * 10 * k * v, 1, 0.5, rounds=limit)
        longest.append(float((bars[:, 1] - bars[:, 0]).max()))
    assert np.abs(np.diff(longest)).max() < 0.02


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("kind", ["circle", "sphere", "gauss2", "gauss4", "grid"])
def test_radius_bars_equal_the_dense_bars_with_a_threshold(kind, dim):
    from flashtda.torch import bars as dense
    rng = np.random.default_rng(dim + len(kind))
    x = torch.tensor(cloud(kind, 120, rng), requires_grad=True)
    D = torch.cdist(x.detach(), x.detach())
    r = float(torch.quantile(D[D > 0], 0.15)) * (1 + 1e-9)        # not a distance of the cloud: sums of floats may differ in the last bit between the routes
    for essential in (None, r):
        got = clique.radius_bars(x, r, dim, essential)
        want, mask = dense.cloud_bars(x[None], dim, threshold=r, essential=essential)
        want = want[0][mask[0]]
        want = want[want[:, 1] > want[:, 0]]
        if dim == 0 and essential is not None:                    # the dense function keeps the padding convention of `Pairs`: compare the finite bars and the count
            assert int((got[:, 1] == r).sum()) == int((want[:, 1] == r).sum())
        a, b = got.detach().numpy(), want.detach().numpy()
        a = a[a[:, 1] > a[:, 0]]                                   # copies of points give bars of length zero in degree 0
        assert a.shape == b.shape and np.allclose(a[np.lexsort((a[:, 1], a[:, 0]))], b[np.lexsort((b[:, 1], b[:, 0]))])
    got.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("dim", [0, 1])
def test_threshold_equal_to_a_distance_of_the_cloud(dim):
    # integer points: sqrt(2) by torch.cdist in exact mode and by the formula of the bars differ in
    # the last bit; until 2026-11-20 the dense route on the CPU left out the edges of length sqrt(2)
    # for the threshold sqrt(2) as any tensor formula gives it
    from flashtda.torch import bars as dense
    rng = np.random.default_rng(4)
    x = torch.tensor(rng.integers(0, 6, size=(120, 2)).astype(float))
    r = float((x[:1] - torch.tensor([[1.0, 1.0]]) - x[:1]).square().sum().sqrt())      # sqrt(2), as the bars compute it
    want = clique.radius_bars(x, r, dim, essential=r).numpy()
    got, mask = dense.cloud_bars(x[None], dim, threshold=r, essential=r)
    got = got[0][mask[0]].numpy()
    want, got = want[want[:, 1] > want[:, 0]], got[got[:, 1] > got[:, 0]]
    assert len(want) > 0 and want.shape == got.shape and np.allclose(want[np.lexsort((want[:, 1], want[:, 0]))], got[np.lexsort((got[:, 1], got[:, 0]))])
    if dim == 1:
        assert int((got[:, 1] < r).sum()) == 0 and int((got[:, 1] == r).sum()) > 0     # the squares of side 1 end at sqrt(2), within the threshold


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("dist", [False, True])
def test_point_with_nan_is_left_out(dist, bad):
    # its NaN distance was taken as the farthest and the construction never ended (2026-12-07); now it is left out,
    # as NaN is +inf (user, 2026-12-07): the bars of the cloud without it, finite gradients. An infinite
    # coordinate or distance gave an infinite covering radius and the same endless loop (2026-12-08)
    from flashtda.torch import sparse_rips
    rng = np.random.default_rng(2)
    t = rng.uniform(0, 2 * np.pi, 150)
    x = torch.tensor(np.stack((np.cos(t), np.sin(t), 0.05 * rng.normal(size=150)), 1))
    y = x.clone()
    y[40, 2] = bad
    rest = torch.cat((x[:40], x[41:]))
    prep = (lambda c: torch.cdist(c, c)) if dist else (lambda c: c)
    for dim in (0, 1):
        got, want = (sparse_rips.sparse_rips_bars(prep(c), dim, dist=dist) for c in (y, rest))
        length = lambda b: np.sort((b[:, 1] - b[:, 0]).detach().numpy())
        assert np.allclose(length(got), length(want))
        v = prep(y).requires_grad_()
        (lambda b: (b[:, 1] - b[:, 0]).sum())(sparse_rips.sparse_rips_bars(v, dim, dist=dist)).backward()
        assert torch.isfinite(v.grad).all() and not v.grad[40].any()
    edges, values, limit, _, _ = sparse_rips.sparse_rips_graph(prep(y), dist=dist)
    assert not (edges == 40).any() and limit[40] == 0
    if dist:
        D = torch.cdist(x, x)
        D[3, 9] = D[9, 3] = bad
        with pytest.raises(ValueError, match="not a metric"):
            sparse_rips.sparse_rips_graph(D, dist=True)


@pytest.mark.parametrize("kind", ["circle", "lattice", "duplicates", "line", "5-D"])
@pytest.mark.parametrize("block", [1 << 14, 1 << 27])
def test_grid_gives_the_slabs_graph(kind, block, monkeypatch):
    # the points in reach from a grid of cells (2026-12-08): the same edges, values, limits, scales and anchors
    # as the slabs along one coordinate, bit for bit, ties (lattice, copies) included, fresh and with the rounds kept
    rng = np.random.default_rng(7)
    if kind == "circle":
        t = rng.uniform(0, 2 * np.pi, 1500)
        x = np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(1500, 2))
    elif kind == "lattice":
        x = np.stack(np.meshgrid(*[np.arange(10.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    elif kind == "duplicates":
        x = rng.uniform(size=(400, 3))
        x = np.concatenate((x, x, x[:100]))
    else:
        x = rng.uniform(size=(1500, 1) if kind == "line" else (800, 5))
    x = torch.tensor(x, dtype=torch.float32)
    monkeypatch.setattr(_tuning, "SPARSE_BLOCK", block)
    monkeypatch.setattr(_tuning, "RADIUS_GRID_MIN_POINTS", 0)

    def graph(grid, rounds=None):
        monkeypatch.setattr(_tuning, "RADIUS_GRID_MAX_DIM", 5 if grid else 0)
        edges, *rest = sparse_rips.sparse_rips_graph(x, 0.5, max_edges_per_point=np.inf, rounds=rounds)
        o = torch.argsort(edges[:, 0] * x.shape[0] + edges[:, 1])
        return edges[o], rest[0][o], rest[1], rest[2][o], rest[3][o]

    slab = graph(False)
    for got, want in ((graph(True), slab), (graph(True, slab[2]), graph(False, slab[2]))):
        for a, b in zip(got, want):
            assert a.shape == b.shape and torch.equal(a, b)


def ours_h2(edges, values, n, limit=None, dev="cpu"):
    t = lambda a: torch.tensor(a, device=dev)[None]
    birth, death, mask, essential = clique.h2_pairs(t(edges), t(values), n, None if limit is None else t(limit))
    m, e = mask[0].cpu().numpy(), essential[0].cpu().numpy()
    b, d = birth[0].cpu().numpy(), death[0].cpu().numpy()
    bars = np.stack((values[b[m]], values[d[m]]), 1)
    bars = bars[bars[:, 1] > bars[:, 0]]
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))], np.sort(values[b[e]])


def random_graph(kind, rng):
    '''A radius graph of a cloud (a sphere: classes of degree 2), with ties, vertex limits or repeated entries and loops.'''
    n = int(rng.integers(20, 120))
    x = rng.normal(size=(n, 3 if kind == "sphere" else int(rng.integers(2, 4))))
    if kind == "sphere":
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    iu = np.triu_indices(n, 1)
    keep = D[iu] <= np.quantile(D[iu], rng.uniform(0.15, 0.5))
    edges, values = np.stack((iu[0][keep], iu[1][keep]), 1), D[iu][keep]
    if kind == "ties":
        values = np.round(values * 4) / 4
    if kind == "repeated":                                         # (j, i) after (i, j), later and earlier copies, loops
        k = rng.choice(len(edges), len(edges) // 3)
        edges = np.concatenate((edges, edges[k][:, ::-1], np.stack((k % n, k % n), 1)))
        values = np.concatenate((values, values[k] * rng.uniform(0.5, 1.5, len(k)), rng.random(len(k))))
    perm = rng.permutation(len(edges))
    limit = rng.uniform(0.5, 1.5, size=n) * values.max() if kind == "limits" else None
    return n, edges[perm], values[perm], limit


@pytest.mark.parametrize("kind", ["cloud", "sphere", "ties", "limits", "repeated"])
@pytest.mark.parametrize("seed", range(6))
def test_h2_pairs_against_gudhi(kind, seed):
    n, edges, values, limit = random_graph(kind, np.random.default_rng(seed))
    want, want_essential = gudhi_bars(n, edges, values, 2, limit)
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        got, got_essential = ours_h2(edges, values, n, limit, dev)
        assert got.shape == want.shape and np.allclose(got, want)
        assert got_essential.shape == want_essential.shape and np.allclose(got_essential, want_essential)


def octahedra(count, rng):
    '''Complete graphs on the vertices of `count` octahedra of nearly equal sizes, with a random sphere graph and a path:
    the class of an octahedron is born at sqrt(2) s and dies at 2 s, and the path (no triangle) puts many edges between,
    so the classes are open after the first passes of the early stop.'''
    m, e, v, _ = random_graph("sphere", rng)
    unit = np.concatenate((np.eye(3), -np.eye(3)))
    iu = np.triu_indices(6, 1)
    edges, values = [e], [v]
    for i in range(count):
        x = unit * (1 + 0.001 * i + 0.0001 * rng.random())
        edges.append(np.stack(iu, 1) + m + 6 * i)
        values.append(np.linalg.norm(x[iu[0]] - x[iu[1]], axis=1))
    m += 6 * count
    P = 8 * (len(e) + 15 * count)
    edges.append(np.stack((np.arange(m, m + P), np.arange(m + 1, m + P + 1)), 1))
    values.append(rng.uniform(1.5, 1.9, P))
    return m + P + 1, np.concatenate(edges), np.concatenate(values)


@pytest.mark.parametrize("count", [1, 5, 60])                      # one word for up to 53 open classes; 60: the rows go on
def test_h2_pairs_with_open_classes_after_the_first_pass(count):
    for seed in range(3):
        n, edges, values = octahedra(count, np.random.default_rng(seed))
        want, want_essential = gudhi_bars(n, edges, values, 2)
        for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            got, got_essential = ours_h2(edges, values, n, None, dev)
            assert got.shape == want.shape and np.allclose(got, want)
            assert got_essential.shape == want_essential.shape and np.allclose(got_essential, want_essential)
    # a batch: clouds with different numbers of open classes after the first pass, and one with none
    rng = np.random.default_rng(11)
    graphs = [octahedra(count, rng), octahedra(3, rng), random_graph("cloud", rng)[:3]]
    n = max(g[0] for g in graphs)
    E = max(len(g[1]) for g in graphs)
    edges = np.zeros((len(graphs), E, 2), dtype=np.int64)
    values = np.full((len(graphs), E), np.inf)
    for i, (_, e, v) in enumerate(graphs):
        edges[i, :len(e)], values[i, :len(v)] = e, v
    birth, death, mask, essential = clique.h2_pairs(torch.tensor(edges), torch.tensor(values), n)
    for i, (m, e, v) in enumerate(graphs):
        want = gudhi_bars(n, e, v, 2)[0]
        got = np.stack((values[i][birth[i].numpy()[mask[i].numpy()]], values[i][death[i].numpy()[mask[i].numpy()]]), 1)
        got = got[got[:, 1] > got[:, 0]]
        assert got.shape == want.shape and np.allclose(got[np.lexsort((got[:, 1], got[:, 0]))], want)


def test_h2_pairs_of_a_batch_and_of_empty_graphs():
    rng = np.random.default_rng(7)
    graphs = [random_graph(kind, rng) for kind in ("sphere", "cloud", "ties")]   # clouds that stop at different rank limits
    n = max(g[0] for g in graphs)
    E = max(len(g[1]) for g in graphs)
    edges = np.zeros((4, E, 2), dtype=np.int64)
    values = np.full((4, E), np.inf)                                # the last graph has no edges at all
    for i, (_, e, v, _) in enumerate(graphs):
        edges[i, :len(e)], values[i, :len(v)] = e, v
    birth, death, mask, essential = clique.h2_pairs(torch.tensor(edges), torch.tensor(values), n)
    for i, (m, e, v, _) in enumerate(graphs):
        want = gudhi_bars(n, e, v, 2)[0]
        got = np.stack((values[i][birth[i].numpy()[mask[i].numpy()]], values[i][death[i].numpy()[mask[i].numpy()]]), 1)
        got = got[got[:, 1] > got[:, 0]]
        assert got.shape == want.shape and np.allclose(got[np.lexsort((got[:, 1], got[:, 0]))], want)
    assert not bool(mask[3].any() or essential[3].any())
    for E0 in (0, 1):                                               # no edges, one edge: no triangle
        out = clique.h2_pairs(torch.zeros((1, E0, 2), dtype=torch.long), torch.ones((1, E0), dtype=torch.float64), 5)
        assert not bool(out[2].any() or out[3].any())
