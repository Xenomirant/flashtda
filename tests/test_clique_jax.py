'''Degree 1 of clique complexes of sparse graphs (JAX) against the PyTorch kernel and Gudhi.'''
import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")
import jax.numpy as jnp  # noqa: E402

from flashtda.jax.clique import h1_pairs  # noqa: E402
from test_clique_torch import graph, gudhi_h1  # noqa: E402


@pytest.mark.parametrize("kind", ["random", "knn", "grid", "complete"])
@pytest.mark.parametrize("values", ["distinct", "ties"])
def test_against_gudhi(kind, values):
    n = 36
    rng = np.random.default_rng(len(kind) * 7 + len(values))
    edges = graph(kind, n, rng)
    batch = []
    for b in range(2):
        v = rng.random(len(edges)) if values == "distinct" else rng.integers(0, 5, len(edges)).astype(float)
        if b == 1 and kind != "complete":
            v = np.where(rng.random(len(edges)) < 0.15, np.inf, v)
        batch.append(v.astype(np.float32))
    birth, death, mask, essential = h1_pairs(jnp.asarray(np.stack([edges] * 2)), jnp.asarray(np.stack(batch)), n)
    for b in range(2):
        v = batch[b].astype(np.float64)
        m = np.asarray(mask[b])
        bars = np.stack((v[np.asarray(birth[b])[m]], v[np.asarray(death[b])[m]]), 1)
        bars = bars[bars[:, 1] > bars[:, 0]]
        bars = bars[np.lexsort((bars[:, 1], bars[:, 0]))]
        want, want_essential = gudhi_h1(n, edges, v)
        assert bars.shape == want.shape and np.allclose(bars, want, atol=1e-6)
        assert np.allclose(np.sort(v[np.asarray(birth[b])[np.asarray(essential[b])]]), want_essential, atol=1e-6)


def test_equals_pytorch_on_a_top_k_graph():
    from flashtda.torch.clique import h1_pairs as torch_h1
    rng = np.random.default_rng(3)
    edges = graph("knn", 300, rng)
    values = rng.random((2, len(edges))).astype(np.float32)
    want = torch_h1(torch.tensor(np.stack([edges] * 2)), torch.tensor(values), 300)
    got = h1_pairs(jnp.asarray(np.stack([edges] * 2)), jnp.asarray(values), 300)
    for b in range(2):
        for i in (0, 1):                                           # the same births and deaths as multisets of edges
            w = want[i][b].numpy()[want[2][b].numpy()]
            g = np.asarray(got[i][b])[np.asarray(got[2][b])]
            assert np.array_equal(np.sort(w), np.sort(g))
        assert int(want[3][b].sum()) == int(np.asarray(got[3][b]).sum())


def test_top_k_graph_equals_pytorch():
    from flashtda.jax.clique import top_k_graph
    from flashtda.torch.clique import top_k_graph as torch_top_k
    D = np.random.default_rng(0).random((60, 60))
    D = np.triu(D, 1)
    D = (D + D.T).astype(np.float32)
    want = torch_top_k(torch.tensor(D[None]), 8)
    got = top_k_graph(jnp.asarray(D), 8)
    keep_w, keep_g = np.isfinite(want[1][0].numpy()), np.isfinite(np.asarray(got[1]))
    assert np.array_equal(want[0][0].numpy()[keep_w], np.asarray(got[0])[keep_g])
    assert np.isclose(float(want[2][0]), float(got[2]))


def test_more_vertices_than_int32_keys_allowed():
    # edges were once looked up by keys src * (n + 1) + dst in int32, which stop at 46339 vertices
    from flashtda.torch.clique import h1_pairs as torch_h1
    rng = np.random.default_rng(4)
    edges = graph("knn", 200, rng)
    edges = rng.choice(50000, 200, replace=False)[edges]          # the same graph, labels scattered over 50000 vertices
    v = rng.random(len(edges)).astype(np.float32)
    want = torch_h1(torch.tensor(edges)[None], torch.tensor(v)[None], 50000)
    got = h1_pairs(jnp.asarray(edges[None], jnp.int32), jnp.asarray(v[None]), 50000)
    for w, g in zip(want, got):
        assert w.shape[1] <= g.shape[1] and np.array_equal(w[0].numpy(), np.asarray(g[0])[:w.shape[1]])
    assert int(np.asarray(want[2]).sum()) > 0


@pytest.mark.parametrize("width", [2, 64])
def test_lists_give_the_same_pairs(width, monkeypatch):
    # labels and generators as lists of coordinates against packed bits (width 2 overflows and repeats)
    from flashtda.jax import _tuning, clique
    rng = np.random.default_rng(width)
    x = rng.uniform(size=(1500, 3))
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    u, v = np.nonzero(np.triu(d <= 0.1, 1))
    edges, values = jnp.asarray(np.stack((u, v), 1)[None], jnp.int32), jnp.asarray(d[u, v][None], jnp.float32)
    packed = clique.h1_pairs(edges, values, 1500)
    monkeypatch.setattr(_tuning, "PACKED_MAX_BYTES", 0)
    monkeypatch.setattr(_tuning, "LIST_GAIN", 0)
    monkeypatch.setattr(_tuning, "LIST_WIDTH", width)
    lists = clique.h1_pairs(edges, values, 1500)
    assert int(packed[2].sum()) > 0 and all(bool(jnp.array_equal(a, b)) for a, b in zip(packed, lists))


@pytest.mark.parametrize("limits", [False, True])
def test_repeats_loops_limits_and_empty_lists_equal_pytorch(limits):
    # an edge list with repeated pairs and loops (any nearest-neighbour list) counted the repeats as
    # cycles before 2026-11-20; vertex limits (sparse Rips filtrations) restrict the lunes
    from flashtda.jax import sparse as jsparse
    from flashtda.torch.clique import h1_pairs as torch_pairs
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    n, E = 20, 48
    for trial in range(6):
        e = rng.integers(0, n, (2, E, 2))
        v = np.where(rng.random((2, E)) < 0.5, rng.random((2, E)), rng.integers(0, 4, (2, E))).astype(np.float32)
        v = np.where(rng.random((2, E)) < 0.15, np.inf, v).astype(np.float32)
        lim = np.where(rng.random((2, n)) < 0.5, rng.random((2, n)) * 3, np.inf).astype(np.float32) if limits else None
        want = torch_pairs(torch.tensor(e), torch.tensor(v), n, None if lim is None else torch.tensor(lim))
        got = h1_pairs(jnp.asarray(e), jnp.asarray(v), n, None if lim is None else jnp.asarray(lim))
        for b in range(2):
            def bars(birth, death, mask, essential):
                birth, death, mask, essential = (np.asarray(t[b]) for t in (birth, death, mask, essential))
                finite = np.stack((v[b][birth[mask]], v[b][death[mask]]), 1)
                return finite[np.lexsort((finite[:, 1], finite[:, 0]))], np.sort(v[b][birth[essential]])
            for x, y in zip(bars(*[t.numpy() for t in want]), bars(*got)):
                assert x.shape == y.shape and np.allclose(x, y)
    assert not np.asarray(h1_pairs(jnp.zeros((1, 0, 2), jnp.int32), jnp.zeros((1, 0), jnp.float32), 5)[2]).any()
    out = jsparse.h0_pairs(jnp.zeros((0, 2), jnp.int32), jnp.zeros((0,), jnp.float32), jnp.zeros((5,), jnp.float32))
    assert not np.asarray(out[2]).any() and int(np.asarray(out[3]).sum()) == 5


def test_nan_values_are_infinite():
    from flashtda.jax import sparse as jsparse
    from test_clique_torch import nan_and_inf_graphs
    e, ((vn, vi), (en, ei), (ln, li)) = nan_and_inf_graphs()
    e, n = jnp.asarray(e), vn.shape[1]
    same = lambda a, b: all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    A = lambda a: jnp.asarray(a, jnp.float32)
    for b in range(2):
        assert same(jsparse.msf_edges(e[b], A(en[b]), n), jsparse.msf_edges(e[b], A(ei[b]), n))
        assert same(jsparse.h0_pairs(e[b], A(en[b]), A(vn[b])), jsparse.h0_pairs(e[b], A(ei[b]), A(vi[b])))
    assert same(h1_pairs(e, A(en), n), h1_pairs(e, A(ei), n))
    assert same(h1_pairs(e, A(en), n, A(ln)), h1_pairs(e, A(ei), n, A(li)))
