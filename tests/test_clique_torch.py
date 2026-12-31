'''Degree 1 of clique complexes of sparse weighted graphs (PyTorch) against Gudhi over F2.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")
gd = pytest.importorskip("gudhi")

from flashtda.torch.clique import h1_pairs  # noqa: E402


def gudhi_h1(n, edges, values):
    st = gd.SimplexTree()
    for v in range(n):
        st.insert([v], filtration=0.0)
    for (a, b), w in zip(edges, values):
        if np.isfinite(w):
            st.insert([int(a), int(b)], filtration=float(w))
    st.expansion(2)
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    bars = np.array(st.persistence_intervals_in_dimension(1)).reshape(-1, 2)
    finite = bars[np.isfinite(bars[:, 1])]
    finite = finite[finite[:, 1] > finite[:, 0]]
    return finite[np.lexsort((finite[:, 1], finite[:, 0]))], np.sort(bars[~np.isfinite(bars[:, 1]), 0])


def graph(kind, n, rng):
    if kind == "random":
        edges = rng.integers(0, n, (3 * n, 2))
    elif kind == "knn":                                            # the shape of a top-k attention graph
        x = rng.normal(size=(n, 3))
        D = np.linalg.norm(x[:, None] - x[None], axis=-1)
        near = np.argsort(D, axis=1)[:, 1:7]
        edges = np.stack((np.repeat(np.arange(n), 6), near.ravel()), 1)
    elif kind == "grid":
        s = int(np.sqrt(n))
        idx = np.arange(s * s).reshape(s, s)
        edges = np.concatenate([np.stack((idx[:, :-1].ravel(), idx[:, 1:].ravel()), 1), np.stack((idx[:-1].ravel(), idx[1:].ravel()), 1),
                                np.stack((idx[:-1, :-1].ravel(), idx[1:, 1:].ravel()), 1)])
    else:                                                          # complete graph: random filtrations have torsion
        edges = np.stack(np.triu_indices(n, 1), 1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(np.sort(edges, axis=1), axis=0)


@pytest.mark.parametrize("kind", ["random", "knn", "grid", "complete"])
@pytest.mark.parametrize("values", ["distinct", "ties"])
@pytest.mark.parametrize("n", [16, 49])
def test_against_gudhi(kind, values, n):
    rng = np.random.default_rng(n + len(kind) + len(values))
    edges = graph(kind, n, rng)
    batch = []
    for b in range(2):
        v = rng.random(len(edges)) if values == "distinct" else rng.integers(0, 5, len(edges)).astype(float)
        if b == 1 and kind != "complete":
            v = np.where(rng.random(len(edges)) < 0.15, np.inf, v)  # absent edges
        batch.append(v)
    birth, death, mask, essential = h1_pairs(torch.tensor(np.stack([edges] * 2)), torch.tensor(np.stack(batch)), n)
    for b in range(2):
        v = batch[b]
        m = mask[b].numpy()
        bars = np.stack((v[birth[b].numpy()[m]], v[death[b].numpy()[m]]), 1)
        bars = bars[bars[:, 1] > bars[:, 0]]
        bars = bars[np.lexsort((bars[:, 1], bars[:, 0]))]
        want, want_essential = gudhi_h1(n, edges, v)
        assert bars.shape == want.shape and np.allclose(bars, want)
        assert np.allclose(np.sort(v[birth[b].numpy()[essential[b].numpy()]]), want_essential)


@pytest.mark.parametrize("k", [4, 8, 16])
def test_top_k_graph_is_exact_below_its_certificate(k):
    from flashtda.torch import bars
    from flashtda.torch.clique import top_k_graph
    gen = torch.Generator().manual_seed(k)
    q, kk = torch.randn(2, 80, 16, generator=gen, dtype=torch.float64), torch.randn(2, 80, 16, generator=gen, dtype=torch.float64)
    W = torch.softmax(q @ kk.transpose(1, 2), dim=2)
    D = 1 - torch.maximum(W, W.transpose(1, 2))
    D = D - torch.diag_embed(torch.diagonal(D, dim1=1, dim2=2))
    edges, values, certified = top_k_graph(D, k)
    birth, death, mask, essential = h1_pairs(edges, values, 80)
    full, full_mask = bars.rips_bars(D, 1)
    for b in range(2):
        t = float(certified[b])
        v = values[b]
        ours = torch.stack((v[birth[b][mask[b]]], v[death[b][mask[b]]]), 1)
        ours = ours[(ours[:, 1] > ours[:, 0]) & (ours[:, 1] < t)]
        ref = full[b][full_mask[b]]
        ref = ref[(ref[:, 1] > ref[:, 0]) & (ref[:, 1] < t)]
        a, r = ours.numpy(), ref.numpy()
        a, r = a[np.lexsort((a[:, 1], a[:, 0]))], r[np.lexsort((r[:, 1], r[:, 0]))]
        assert a.shape == r.shape and np.allclose(a, r)


def test_rows_equal_the_reference_with_packed_bits(monkeypatch):
    # the kernel's rows of coordinates modulo the dead classes against its former algebra, kept as a
    # reference: all births as coordinates, packed bits
    from flashtda.torch import _tuning, clique, sparse
    gen = torch.Generator().manual_seed(2)
    x = torch.rand(3000, 3, generator=gen)
    edges, values = sparse.radius_graph(x, 0.08)
    monkeypatch.setattr(_tuning, "CLIQUE_ALIVE", True)
    rows = clique.h1_pairs(edges[None], values[None], 3000)
    monkeypatch.setattr(_tuning, "CLIQUE_ALIVE", False)
    packed = clique.h1_pairs(edges[None], values[None], 3000)
    assert int(rows[2].sum()) > 0 and all(torch.equal(a, b) for a, b in zip(rows, packed))


def nan_and_inf_graphs(seed=4, n=20, E=48):
    '''Graphs with holes given once as NaN and once as +inf (the same pairs: user, 2026-12-07): edges, vertex
    values (an edge enters after its ends, so with them) and vertex limits.'''
    rng = np.random.default_rng(seed)
    e = rng.integers(0, n, (2, E, 2))
    vertex = np.where(rng.random((2, n)) < 0.15, np.nan, rng.random((2, n)))
    edge = np.maximum(np.take_along_axis(vertex, e[..., 0], 1), np.take_along_axis(vertex, e[..., 1], 1)) + rng.random((2, E))
    edge = np.where(rng.random((2, E)) < 0.15, np.nan, edge)
    limit = np.where(rng.random((2, n)) < 0.3, np.nan, rng.random((2, n)) * 3)
    return e, [[np.nan_to_num(a, nan=v, posinf=np.inf) for v in (np.nan, np.inf)] for a in (vertex, edge, limit)]


def test_nan_values_are_infinite():
    from flashtda.torch.sparse import h0_pairs, msf_edges
    e, ((vn, vi), (en, ei), (ln, li)) = nan_and_inf_graphs()
    e, n = torch.tensor(e), vn.shape[1]
    same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b))
    T = torch.tensor
    assert same(msf_edges(e, T(en), n), msf_edges(e, T(ei), n))
    assert same(h0_pairs(e, T(en), T(vn)), h0_pairs(e, T(ei), T(vi)))
    assert same(h1_pairs(e, T(en), n), h1_pairs(e, T(ei), n))
    assert same(h1_pairs(e, T(en), n, T(ln)), h1_pairs(e, T(ei), n, T(li)))


def test_top_k_graph_with_nan():
    # NaN is +inf (user, 2026-12-07): no edge to a point whose distances are NaN, a finite certificate
    from flashtda.torch.clique import top_k_graph
    x = torch.tensor(np.random.default_rng(5).normal(size=(40, 3)))
    D = torch.cdist(x, x)[None]
    nan, inf = D.clone(), D.clone()
    nan[:, 7], nan[:, :, 7] = float("nan"), float("nan")
    inf[:, 7], inf[:, :, 7] = float("inf"), float("inf")
    got, want = top_k_graph(nan, 6), top_k_graph(inf, 6)
    assert all(torch.equal(a, b) for a, b in zip(got, want)) and torch.isfinite(got[2]).all()
