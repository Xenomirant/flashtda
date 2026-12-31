'''Batched H1 pairs in PyTorch against the single-cloud retraction prototype and against Gudhi.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from prototypes import h1_morse  # noqa: E402
from flashtda.torch import _tuning, bars as torch_bars, h1 as h1_batched  # noqa: E402

KINDS = ["gauss2", "gauss8", "gauss64", "clusters", "circle", "torus", "line"]


def cloud(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind.startswith("gauss"):
        return rng.normal(size=(n, int(kind[5:])))
    if kind == "clusters":
        centers = 6 * rng.normal(size=(4, 8))
        return centers[rng.integers(4, size=n)] + rng.normal(size=(n, 8))
    if kind == "circle":
        t = rng.uniform(0, 2 * np.pi, n)
        return np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(n, 2))
    if kind == "torus":
        u, v = rng.uniform(0, 2 * np.pi, (2, n))
        return np.stack(((2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)), 1)
    if kind == "line":            # collinear points: the Rips complexes have no cycles, K = 0
        return rng.uniform(0, 10, size=(n, 1))
    if kind == "grid":            # integer points, some of them repeated: many equal distances
        return rng.integers(0, 5, size=(n, 3)).astype(float)


def distances(kinds, n, seed):
    xs = [torch.tensor(cloud(kind, n, seed + i)) for i, kind in enumerate(kinds)]
    return torch.stack([torch.cdist(x, x) for x in xs])


def sort_bars(bars):
    bars = bars.detach().numpy()
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


@pytest.mark.parametrize("n,seed", [(12, 0), (30, 1), (60, 2)])
def test_matches_single_cloud(n, seed):
    D = distances(KINDS, n, seed)
    birth, death, mask = h1_batched.rips_h1_pairs(D)
    bars, mask2 = torch_bars.h1_bars(D)
    K = mask.sum(1)
    assert birth.shape == death.shape == (len(KINDS), int(K.max()), 2) and birth.dtype == death.dtype == torch.long
    assert torch.equal(mask, mask2) and bars.shape == birth.shape
    assert K[KINDS.index("line")] == 0 and len(set(K.tolist())) > 2          # clouds with different numbers of pairs
    for b in range(len(KINDS)):
        ref = h1_morse.h1_bars(D[b])
        k = int(K[b])
        assert k == ref.shape[0] and mask[b, :k].all()
        np.testing.assert_array_equal(sort_bars(bars[b, :k]), sort_bars(ref))
        assert (bars[b, :k, 1] > bars[b, :k, 0]).all()
        assert (bars[b, 1:k, 0] > bars[b, :max(k - 1, 0), 0]).all()            # rows in the order of the births
        assert not birth[b, k:].any() and not death[b, k:].any() and not bars[b, k:].any()


def test_component_filter_gives_the_same_pairs():
    for kinds, n in ((KINDS + ["grid"], 40), (["gauss64", "circle"], 90)):
        D = distances(kinds, n, 7)
        for a, b in zip(h1_batched.rips_h1_pairs(D, components=False), h1_batched.rips_h1_pairs(D, components=True)):
            assert torch.equal(a, b)


def test_segments_give_the_same_pairs(monkeypatch):
    # the early stop: ranks in segments (used for large inputs) against all ranks at once
    for kinds, n, threshold in ((KINDS + ["grid"], 40, None), (["gauss64", "circle", "torus"], 90, None), (KINDS, 40, 1.5)):
        D = distances(kinds, n, 11)
        whole = h1_batched.rips_h1_pairs(D, threshold=threshold)
        monkeypatch.setattr(_tuning, "ONE_SEGMENT", 0)
        parts = h1_batched.rips_h1_pairs(D, threshold=threshold)
        monkeypatch.undo()
        assert int(whole[2].sum()) > 0 and all(torch.equal(a, b) for a, b in zip(whole, parts))


def test_generator_pieces_on_repeated_grids(monkeypatch):
    # the candidates enter the reduction in pieces (long tied maps) against all at once
    for kinds, n in ((KINDS + ["grid"], 40), (["grid", "grid", "gauss8"], 90)):
        D = distances(kinds, n, 12)
        whole = h1_batched.rips_h1_pairs(D)
        monkeypatch.setattr(_tuning, "H1_GENERATOR_WORDS", 1)       # one candidate per piece
        parts = h1_batched.rips_h1_pairs(D)
        monkeypatch.undo()
        assert int(whole[2].sum()) > 0 and all(torch.equal(a, b) for a, b in zip(whole, parts))


def test_generator_pieces_give_the_same_pairs(monkeypatch):
    # the candidates entering the reduction in pieces of `H1_GENERATOR_WORDS` words
    for kinds, n in ((KINDS + ["grid"], 40), (["grid", "gauss8", "clusters"], 90)):
        D = distances(kinds, n, 13)
        whole = h1_batched.rips_h1_pairs(D)
        monkeypatch.setattr(_tuning, "H1_GENERATOR_WORDS", 1)
        pieces = h1_batched.rips_h1_pairs(D)
        monkeypatch.undo()
        assert int(whole[2].sum()) > 0 and all(torch.equal(a, b) for a, b in zip(whole, pieces))


def test_batch_without_pairs():
    D = distances(["line"] * 3, 16, 0)
    birth, death, mask = h1_batched.rips_h1_pairs(D)
    assert birth.shape == death.shape == (3, 0, 2) and mask.shape == (3, 0)
    bars, mask = torch_bars.h1_bars(D.requires_grad_())
    assert bars.shape == (3, 0, 2) and mask.shape == (3, 0)
    bars.sum().backward()
    assert not D.grad.any()
    assert torch_bars.h1_bars(D[:, :2, :2])[0].shape == (3, 0, 2)             # two points


def test_batch_of_one():
    D = distances(["gauss8"], 40, 3)
    bars, mask = torch_bars.h1_bars(D)
    assert mask.all() and mask.shape[1] > 0
    np.testing.assert_array_equal(sort_bars(bars[0]), sort_bars(h1_morse.h1_bars(D[0])))


def test_gradient():
    kinds = ["gauss8", "line", "gauss2", "circle"]
    xs = [torch.tensor(cloud(kind, 24, 4 + i), requires_grad=True) for i, kind in enumerate(kinds)]
    bars, mask = torch_bars.h1_bars(torch.stack([torch.cdist(x, x) for x in xs]))
    (bars[..., 1] - bars[..., 0]).sum().backward()
    for x, kind in zip(xs, kinds):
        ref = torch.tensor(x.detach().numpy(), requires_grad=True)
        single = h1_morse.h1_bars(torch.cdist(ref, ref))
        (single[:, 1] - single[:, 0]).sum().backward()
        assert torch.isfinite(x.grad).all() and (x.grad.abs().sum() > 0) == (kind != "line")
        np.testing.assert_allclose(x.grad.numpy(), ref.grad.numpy(), rtol=1e-12, atol=1e-12)


def test_matches_gudhi():
    gd = pytest.importorskip("gudhi")
    kinds = ["gauss2", "gauss8", "torus", "circle", "grid"]
    D = torch.triu(distances(kinds, 50, 5), diagonal=1)
    D = D + D.transpose(1, 2)
    bars, mask = torch_bars.h1_bars(D)
    for b in range(len(kinds)):
        st = gd.RipsComplex(distance_matrix=D[b].numpy()).create_simplex_tree(max_dimension=2)
        st.compute_persistence(homology_coeff_field=2)
        ref = st.persistence_intervals_in_dimension(1)
        ref = ref[ref[:, 1] > ref[:, 0]]
        ours = sort_bars(bars[b][mask[b]])
        ours = ours[ours[:, 1] > ours[:, 0]]                                  # equal distances give bars of zero length
        assert ours.shape == ref.shape and len(ours) > 0
        np.testing.assert_allclose(ours, ref[np.lexsort((ref[:, 1], ref[:, 0]))], rtol=1e-12)
        np.testing.assert_array_equal(sort_bars(bars[b][mask[b]]), sort_bars(h1_morse.h1_bars(D[b])))


@pytest.mark.parametrize("K", [5, 53, 120])
def test_dense_reduction_matches_the_rounds(K):
    from flashtda.torch import _f2
    gen = torch.Generator().manual_seed(K)
    B, G, bits = 3, 200, 53
    cloud = torch.randint(0, B, (G,), generator=gen)               # not sorted, one cloud may be empty
    cloud[cloud == 1] = 0
    dense = torch.rand((G, K), generator=gen) < 0.3
    dense[::7] = False                                             # zero columns
    k = torch.arange(K)
    vecs = torch.zeros((G, (K + bits - 1) // bits), dtype=torch.long)
    vecs.index_put_((torch.arange(G)[:, None].expand(G, K), (k // bits).expand(G, K)), dense.long() << (k % bits), accumulate=True)
    a, b = vecs.clone(), vecs.clone()
    want, got = _f2.reduce(a, cloud, B, K, bits), _f2.reduce_dense(b, cloud, B, K, bits)
    assert torch.equal(want, got)
    assert torch.equal(_f2.lows(a, bits), _f2.lows(b, bits))       # the columns are reduced in place


def test_rows_are_chosen_when_packed_bits_do_not_fit(monkeypatch):
    # the speed rules choose packed bits (few births, few generators); a bound of 0 bytes then moves both kernels to
    # rows modulo the dead classes (`_f2.packed_fits`), with the same pairs
    from flashtda.torch import _f2, clique, sparse
    D = distances(["gauss8", "circle"], 120, 14)
    x = torch.rand(3000, 3, generator=torch.Generator().manual_seed(14))
    edges, values = sparse.radius_graph(x, 0.08)
    monkeypatch.setattr(_tuning, "H1_ALIVE_MIN_BIRTHS", 1 << 40)
    monkeypatch.setattr(_tuning, "CLIQUE_ALIVE_MIN_GENERATORS", 1 << 40)
    made = []
    monkeypatch.setattr(_f2.Alive, "__init__", lambda self, *a, f=_f2.Alive.__init__: made.append(1) or f(self, *a))
    packed = h1_batched.rips_h1_pairs(D), clique.h1_pairs(edges[None], values[None], 3000)
    assert not made                                                # the default bound: packed bits
    monkeypatch.setattr(_tuning, "PACKED_MAX_BYTES", 0)
    rows = h1_batched.rips_h1_pairs(D)
    assert made == [1]
    rows = rows, clique.h1_pairs(edges[None], values[None], 3000)
    assert made == [1, 1]
    for p, r in zip(packed, rows):
        assert int(p[2].sum()) > 0 and all(torch.equal(a, b) for a, b in zip(p, r))
    monkeypatch.setattr(_tuning, "H1_ALIVE", False)               # packed bits forced give way as well
    assert all(torch.equal(a, b) for a, b in zip(h1_batched.rips_h1_pairs(D), rows[0])) and made == [1, 1, 1]


def test_rows_take_over_in_place_when_packed_bits_do_not_fit(monkeypatch):
    # packed bits that do not fit give way to rows at the first segment, where the number of vectors is known, and the
    # kernel goes on from there: one spanning tree per call (it is not started again), the state of the rows made once,
    # and the pairs of packed bits and of rows from the start; one segment of the ranks and several, a threshold, ties
    # and a cloud without pairs in the batch
    from flashtda.torch import _f2
    D = torch.cat((distances(["gauss2", "circle", "grid"], 60, 22), torch.zeros(1, 60, 60)))
    trees, made, bound = [], [], _tuning.PACKED_MAX_BYTES
    monkeypatch.setattr(h1_batched, "mst_edges", lambda R, f=h1_batched.mst_edges: trees.append(1) or f(R))
    monkeypatch.setattr(_f2.Alive, "__init__", lambda self, *a, f=_f2.Alive.__init__: made.append(1) or f(self, *a))
    for threshold in (None, float(D[D > 0].median())):
        for one in (1 << 25, 0):
            monkeypatch.setattr(_tuning, "ONE_SEGMENT", one)
            out = []
            # packed bits, rows from the start, rows taking over from packed bits by the rule and from those asked for
            for alive, limit, rows in ((False, bound, 0), (True, bound, 1), (None, 0, 1), (False, 0, 1)):
                monkeypatch.setattr(_tuning, "H1_ALIVE", alive)
                monkeypatch.setattr(_tuning, "PACKED_MAX_BYTES", limit)
                del trees[:], made[:]
                out.append(h1_batched.rips_h1_pairs(D, threshold=threshold))
                assert len(trees) == 1 and len(made) == rows
            assert int(out[0][2].sum()) > 0
            assert all(torch.equal(a, b) for other in out[1:] for a, b in zip(out[0], other))


@pytest.mark.parametrize("segment", [1, 7, 1 << 15])
def test_rows_modulo_the_dead_give_the_same_pairs(segment, monkeypatch):
    # labels and pairing by `_f2.Alive` (the algebra of the clique kernel) against packed bits, with
    # segments of the ranks, a threshold, ties and clouds without pairs in the batch
    D = torch.cat((distances(["gauss2", "circle", "grid"], 60, 21), torch.zeros(1, 60, 60)))
    for threshold in (None, float(D[D > 0].median())):
        monkeypatch.setattr(_tuning, "H1_ALIVE", False)
        monkeypatch.setattr(_tuning, "ONE_SEGMENT", 1 << 25)
        want = h1_batched.rips_h1_pairs(D, threshold=threshold)
        monkeypatch.setattr(_tuning, "H1_ALIVE", True)
        monkeypatch.setattr(_tuning, "CLIQUE_SEGMENT", segment)
        for one in (1 << 25, 0):                                   # one segment of the ranks, and several
            monkeypatch.setattr(_tuning, "ONE_SEGMENT", one)
            got = h1_batched.rips_h1_pairs(D, threshold=threshold)
            assert int(want[2].sum()) > 0 and all(torch.equal(a, b) for a, b in zip(want, got))
