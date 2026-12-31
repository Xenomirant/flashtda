'''
The interface shared by `flashtda.torch` and `flashtda.jax` (see docs/contract.md): the same
tests run on both backends, against Gudhi and NumPy references.
'''
import importlib

import numpy as np
import pytest

from _reference import ref_dist, ref_landscapes, ref_mst_weight


class Torch:
    name = "torch"

    def __init__(self):
        self.lib = pytest.importorskip("torch")
        for m in ("bars", "subsample", "summaries", "rtd"):
            setattr(self, m, importlib.import_module("flashtda.torch." + m))

    def array(self, a):
        return self.lib.tensor(np.asarray(a))

    def numpy(self, a):
        return a.detach().cpu().numpy()

    def subsets(self, n, size, count):
        return self.subsample.sample_subsets(n, size, count, generator=self.lib.Generator().manual_seed(0))

    def landmarks(self, x, size, count, dist=False):
        return self.subsample.landmark_subsets(x, size, count, dist, generator=self.lib.Generator().manual_seed(0))

    def grad(self, f, a):
        x = self.array(a).requires_grad_()
        f(x).backward()
        return x.grad.numpy()


class Jax:
    name = "jax"

    def __init__(self):
        self.lib = pytest.importorskip("jax")
        self.lib.config.update("jax_enable_x64", True)
        for m in ("bars", "subsample", "summaries", "rtd"):
            setattr(self, m, importlib.import_module("flashtda.jax." + m))

    def array(self, a):
        return self.lib.numpy.asarray(a)

    def numpy(self, a):
        return np.asarray(a)

    def subsets(self, n, size, count):
        return self.subsample.sample_subsets(self.lib.random.PRNGKey(0), n, size, count)

    def landmarks(self, x, size, count, dist=False):
        return self.subsample.landmark_subsets(self.lib.random.PRNGKey(0), x, size, count, dist)

    def grad(self, f, a):
        return np.asarray(self.lib.grad(f)(self.array(a)))


@pytest.fixture(params=[Torch, Jax], ids=["torch", "jax"], scope="module")
def be(request):
    return request.param()


def clouds(B=4, n=22, d=3, seed=0, integer=False):
    # noisy spheres (bars in every dimension), or integer points with repetitions (equal distances)
    rng = np.random.default_rng(seed)
    if integer:
        return rng.integers(0, 4, size=(B, n, d)).astype(float)
    x = rng.normal(size=(B, n, d))
    return x / np.linalg.norm(x, axis=-1, keepdims=True) + 0.05 * rng.normal(size=(B, n, d))


def gudhi_bars(D, dim):
    '''Bars of positive length of a distance matrix in dimension `dim`, each column sorted.'''
    gd = pytest.importorskip("gudhi")
    st = gd.RipsComplex(distance_matrix=D).create_simplex_tree(max_dimension=dim + 1)
    st.compute_persistence(homology_coeff_field=2)
    out = st.persistence_intervals_in_dimension(dim)
    out = out[np.isfinite(out[:, 1]) & (out[:, 1] > out[:, 0])] if len(out) else np.zeros((0, 2))
    return np.sort(out, axis=0)


def positive(bars, mask):
    bars = bars[mask]
    return np.sort(bars[bars[:, 1] > bars[:, 0]], axis=0)


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("integer", [False, True], ids=["generic", "ties"])
def test_pairs_and_bars(be, dim, integer):
    x = clouds(seed=11, integer=integer)
    D = np.stack([ref_dist(c) for c in x])
    pairs = be.bars.rips_pairs(be.array(D), dim)
    assert pairs._fields == ("birth", "death", "mask", "essential") and isinstance(pairs, be.bars.Pairs)
    birth, death, mask, essential = (be.numpy(a) for a in pairs)
    assert not essential.any()
    P = mask.shape[1]
    assert birth.shape == death.shape == (4, P, 2) and mask.shape == (4, P) and mask.dtype == bool
    assert not birth[~mask].any() and not death[~mask].any()
    values, mask2 = be.bars.rips_bars(be.array(D), dim)
    values = be.numpy(values)
    assert values.shape == (4, P, 2) and np.array_equal(be.numpy(mask2), mask) and not values[~mask].any()
    from_pairs = be.numpy(be.bars.bars_from_distances(be.array(D), *pairs[:3]))
    assert np.array_equal(from_pairs, values)
    found = 0
    for i in range(4):
        ours, ref = positive(values[i], mask[i]), gudhi_bars(D[i], dim)
        assert ours.shape == ref.shape and np.allclose(ours, ref)
        found += len(ref)
    assert found > 0
    if dim == 0:
        assert P == x.shape[1] - 1 and mask.all() and np.array_equal(birth[..., 0], birth[..., 1])
    assert getattr(be.bars, f"h{dim}_bars")(be.array(D))[0].shape == values.shape


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("order", ["exact", "gram"])
def test_cloud_bars_and_gradient(be, dim, order):
    x = clouds(seed=1)
    values, mask = be.bars.cloud_bars(be.array(x), dim, order)
    ref, ref_mask = be.bars.rips_bars(be.array(np.stack([ref_dist(c) for c in x])), dim)
    assert np.array_equal(be.numpy(mask), be.numpy(ref_mask)) and np.allclose(be.numpy(values), be.numpy(ref))

    def loss(x):
        values, mask = be.bars.cloud_bars(x, dim, order)
        return be.summaries.total_persistence(values, mask, 2.0).sum()

    g = be.grad(loss, x)
    eps, numeric = 1e-6, np.zeros_like(x)
    for index in [(0, 0, 0), (1, 5, 2), (3, 21, 1)]:
        for sign in (1, -1):
            y = x.copy()
            y[index] += sign * eps
            numeric[index] += sign * float(loss(be.array(y))) / (2 * eps)
        assert np.isclose(g[index], numeric[index], rtol=1e-4, atol=1e-6)
    assert np.isfinite(g).all() and np.abs(g).sum() > 0


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_nan_distances_are_infinite(be, dim):
    # NaN is +inf (user, 2026-12-07): absent edges, the same pairs; the bars are read at present edges only
    D = np.stack([ref_dist(c) for c in clouds(seed=7)])
    i, j = np.random.default_rng(dim).integers(0, D.shape[1], (2, 40))
    i, j = i[i != j], j[i != j]
    nan, inf = D.copy(), D.copy()
    nan[:, i, j] = nan[:, j, i] = np.nan
    inf[:, i, j] = inf[:, j, i] = np.inf
    for threshold in (None, 1.0):
        got, want = ([be.numpy(a) for a in be.bars.rips_pairs(be.array(M), dim, threshold)] for M in (nan, inf))
        assert all(np.array_equal(a, b) for a, b in zip(got, want))
        values, mask = be.bars.rips_bars(be.array(nan), dim, threshold, essential=2.0)
        assert np.isfinite(be.numpy(values)).all() and (be.numpy(mask).any() or dim == 2)


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("order", ["exact", "gram"])
def test_point_with_nan_is_left_out(be, dim, order):
    # a NaN coordinate makes the point's distances NaN, so +inf: the bars of the cloud without it; finite gradients
    x = clouds(B=2, seed=8)
    nan = x.copy()
    nan[0, 5, 1] = nan[1, 0, 0] = np.nan
    values, mask = (be.numpy(a) for a in be.bars.cloud_bars(be.array(nan), dim, order))
    for b, gone in ((0, 5), (1, 0)):
        want = positive(*(be.numpy(a)[0] for a in be.bars.cloud_bars(be.array(np.delete(x[b], gone, 0)[None]), dim, order)))
        got = positive(values[b], mask[b])
        assert got.shape == want.shape and np.allclose(got, want)

    def loss(y):
        values, mask = be.bars.cloud_bars(y, dim, order)
        return be.summaries.total_persistence(values, mask, 2.0).sum()

    g = be.grad(loss, nan)
    assert np.isfinite(g).all() and not g[0, 5].any() and not g[1, 0].any() and np.abs(g).sum() > 0


def gudhi_cut(D, dim, threshold):
    '''Bars of positive length and the births of the bars that never die, edges up to the threshold.'''
    gd = pytest.importorskip("gudhi")
    st = gd.RipsComplex(distance_matrix=D, max_edge_length=threshold).create_simplex_tree(max_dimension=dim + 1)
    st.compute_persistence(homology_coeff_field=2)
    out = st.persistence_intervals_in_dimension(dim).reshape(-1, 2)
    finite = out[np.isfinite(out[:, 1])]
    return np.sort(finite[finite[:, 1] > finite[:, 0]], axis=0), np.sort(out[~np.isfinite(out[:, 1]), 0])


def rows(i, birth, death, mask, essential):
    '''The pairs (ends of an edge sorted) and the births of the essential classes of cloud i as sorted lists.'''
    return (sorted(map(tuple, np.concatenate((np.sort(birth[i], 1), np.sort(death[i], 1)), 1)[mask[i]].tolist())),
            sorted(map(tuple, birth[i][essential[i]].tolist())))


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("integer", [False, True], ids=["generic", "ties"])
def test_threshold_and_essential_classes(be, dim, integer):
    x = clouds(n=26, seed=5, integer=integer)
    D = np.stack([ref_dist(c) for c in x])
    whole = positive(*(be.numpy(a) for a in be.bars.rips_bars(be.array(D[:1]), dim)))
    found = 0
    lengths = D[D > 0]
    for threshold in (np.quantile(lengths, 0.03), np.quantile(lengths, 0.1), np.quantile(lengths, 0.25), np.quantile(lengths, 0.5),
                      1.0, 1.1, 1.2, 1.3, 1.4, 1.01 * D.max(axis=2).min(axis=1).max()):      # the last: above the enclosing radii
        birth, death, mask, essential = (be.numpy(a) for a in be.bars.rips_pairs(be.array(D), dim, threshold))
        assert not (mask & essential).any() and not death[~mask].any() and not birth[~(mask | essential)].any()
        values, mask2 = (be.numpy(a) for a in be.bars.rips_bars(be.array(D), dim, threshold))
        capped, mask3 = (be.numpy(a) for a in be.bars.rips_bars(be.array(D), dim, threshold, essential=threshold))
        from_points, mask4 = (be.numpy(a) for a in be.bars.cloud_bars(be.array(x), dim, "exact", threshold, threshold))
        assert np.array_equal(mask2, mask) and np.array_equal(mask3, mask | essential) and not values[~mask].any()
        assert np.array_equal(mask4, mask3) and np.allclose(from_points, capped)
        # missing edges given as infinite distances
        cut = np.where(D <= threshold, D, np.inf)
        other = [be.numpy(a) for a in be.bars.rips_pairs(be.array(cut), dim)]
        for i in range(4):                                                     # the same pairs, rows and padding may differ
            (f1, e1), (f2, e2) = (rows(i, *p) for p in ((birth, death, mask, essential), other))
            if dim == 0:                                                       # the birth is one end of the death edge
                f1, f2, e1, e2 = sorted(f[2:] for f in f1), sorted(f[2:] for f in f2), len(e1), len(e2)
            assert f1 == f2 and e1 == e2
        for i in range(4):
            ref, ref_births = gudhi_cut(D[i], dim, threshold)
            ours = positive(values[i], mask[i])
            assert ours.shape == ref.shape and np.allclose(ours, ref)
            births = np.sort(capped[i][essential[i]][:, 0])
            assert np.all(capped[i][essential[i]][:, 1] == threshold)
            # in dimension 0 one of the components that never die is omitted
            assert np.allclose(births, ref_births[1:] if dim == 0 else ref_births)
            found += len(births)
        assert len(positive(values[0], mask[0])) <= len(whole)
    assert found > 0 or (integer and dim == 2)                              # no hollow shape among the integer points


def test_small_clouds(be):
    for n, dim in ((1, 1), (2, 1), (3, 2)):
        D = be.array(np.stack([ref_dist(c) for c in clouds(B=2, n=n)]))
        values, mask = be.bars.rips_bars(D, dim)
        assert values.shape[0] == 2 and values.shape[2] == 2 and not be.numpy(mask).any()


def test_summaries(be):
    rng = np.random.default_rng(2)
    bars = np.sort(rng.uniform(0, 2, size=(3, 9, 2)), axis=-1)
    mask = rng.uniform(size=(3, 9)) < 0.7
    grid = np.linspace(0, 2, 50)
    lam = be.numpy(be.summaries.landscapes(be.array(bars), be.array(mask), be.array(grid), 4))
    total = be.numpy(be.summaries.total_persistence(be.array(bars), be.array(mask), 2.0))
    assert lam.shape == (3, 4, 50) and total.shape == (3,)
    for i in range(3):
        assert np.allclose(lam[i], ref_landscapes(bars[i][mask[i]], grid, 4))
        assert np.isclose(total[i], ((bars[i, :, 1] - bars[i, :, 0]) ** 2)[mask[i]].sum())


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_subsets(be, dim):
    x = clouds(B=1, n=200, seed=3)[0]
    idx = be.subsets(200, 22, 10)
    rows = be.numpy(idx)
    assert rows.shape == (10, 22) and all(len(set(r.tolist())) == 22 for r in rows)
    grid = np.linspace(0, 3, 40)
    results = {v: be.subsample.subset_bars(be.array(x), idx, dim, values=v) for v in ("points", "hybrid", "gram")}
    results["dist"] = be.subsample.subset_bars(be.array(ref_dist(x)), idx, dim, dist=True)
    values, mask = (be.numpy(a) for a in results["points"])
    for other, other_mask in results.values():
        assert np.array_equal(be.numpy(other_mask), mask) and np.allclose(be.numpy(other), values)
    for i, r in enumerate(rows):
        ours, ref = positive(values[i], mask[i]), gudhi_bars(ref_dist(x[r]), dim)
        assert ours.shape == ref.shape and np.allclose(ours, ref)
    lam = be.numpy(be.subsample.mean_landscape(be.array(x), idx, be.array(grid), 2, dim))
    assert np.allclose(lam, np.mean([ref_landscapes(values[i][mask[i]], grid, 2) for i in range(10)], axis=0))
    total = float(be.subsample.mean_total_persistence(be.array(x), idx, 1.0, dim))
    assert np.isclose(total, np.mean([(values[i, :, 1] - values[i, :, 0])[mask[i]].sum() for i in range(10)]))
    g = be.grad(lambda x: (be.subsample.mean_landscape(x, idx, be.array(grid), 2, dim) ** 2).sum(), x)
    assert g.shape == x.shape and np.isfinite(g).all() and np.abs(g).sum() > 0


def test_landmarks(be):
    gd = pytest.importorskip("gudhi")
    rng = np.random.default_rng(6)
    t = rng.uniform(0, 2 * np.pi, 300)
    x = np.stack((np.cos(t), np.sin(t)), axis=1) + 0.05 * rng.normal(size=(300, 2))
    D = ref_dist(x)
    rows = be.numpy(be.landmarks(be.array(x), 30, 8))
    assert rows.shape == (8, 30) and len(set(rows[:, 0].tolist())) > 1
    assert np.array_equal(be.numpy(be.landmarks(be.array(D), 30, 8, dist=True)), rows)
    for r in rows:
        assert len(set(r.tolist())) == 30
        for k in range(1, 30):                                     # every point is the farthest from the earlier ones
            far = D[r[:k]].min(axis=0)
            assert np.isclose(far[r[k]], far.max())
    # stability: the bars of the landmarks are within twice the covering radius of the bars of the cloud
    for dim in (0, 1):
        whole = gudhi_bars(D, dim)
        bars, mask = (be.numpy(a) for a in be.subsample.subset_bars(be.array(x), be.array(rows), dim, values="points"))
        for i, r in enumerate(rows):
            assert gd.bottleneck_distance(bars[i][mask[i]], whole) <= 2 * D[r].min(axis=0).max() + 1e-9
        assert dim == 0 or max((bars[i][:, 1] - bars[i][:, 0]).max() for i in range(8)) > 1.0      # the circle is seen


def test_rtd(be):
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(40, 6)), rng.normal(size=(40, 3))
    scores = be.rtd.lite_scores(be.array(x), be.array(y), q=None)
    r1, r2 = ref_dist(x), ref_dist(y)
    w1, w2, wmin, wmax = (ref_mst_weight(r) for r in (r1, r2, np.minimum(r1, r2), np.maximum(r1, r2)))
    assert np.isclose(float(scores["rtd_lite"]), 0.5 * (w1 + w2) - wmin)
    assert np.isclose(float(scores["srtd_lite"]), wmax - wmin)
    assert np.isclose(float(be.rtd.rtd_lite(be.array(x), be.array(y), q=None)), float(scores["rtd_lite"]))
    assert np.isclose(float(be.rtd.max_rtd_lite(be.array(x), be.array(y), q=None)), wmax - 0.5 * (w1 + w2))


@pytest.mark.parametrize("dim", [0, 1])
def test_nan_points_in_subsets_landmarks_and_rtd(be, dim):
    # a point with a NaN coordinate is left out (user, 2026-12-07): subsets and RTD-Lite equal those without it,
    # with finite gradients; farthest-point sampling never chooses it after the random first point
    x = clouds(B=1, n=120, seed=9)[0]
    y = clouds(B=1, n=120, d=2, seed=10)[0]
    nan = x.copy()
    nan[17, 1] = np.nan
    idx = be.subsets(120, 30, 12)
    rows = be.numpy(idx)
    assert (rows == 17).any()
    for v in ("points", "hybrid", "gram"):
        values, mask = (be.numpy(a) for a in be.subsample.subset_bars(be.array(nan), idx, dim, values=v))
        for i, r in enumerate(rows):
            ours, ref = positive(values[i], mask[i]), gudhi_bars(ref_dist(x[r[r != 17]]), dim)
            assert ours.shape == ref.shape and np.allclose(ours, ref)
        g = be.grad(lambda c: (lambda b, m: (b[..., 1] - b[..., 0]) * m)(*be.subsample.subset_bars(c, idx, dim, values=v)).sum(), nan)
        assert np.isfinite(g).all() and not g[17].any() and np.abs(g).sum() > 0
    marks = be.numpy(be.landmarks(be.array(nan), 20, 8))
    assert not (marks[:, 1:] == 17).any() and all(len(set(r.tolist())) == 20 for r in marks)
    for name in ("rtd_lite", "srtd_lite", "max_rtd_lite"):
        f = getattr(be.rtd, name)
        want = float(f(be.array(np.delete(x, 17, 0)), be.array(np.delete(y, 17, 0))))
        assert np.isclose(float(f(be.array(nan), be.array(y))), want, rtol=1e-9)
        assert np.isclose(float(f(be.array(x), be.array(np.where(np.arange(120)[:, None] == 17, np.nan, y)))), want, rtol=1e-9)
        g = be.grad(lambda c: f(c, be.array(y)), nan)
        assert np.isfinite(g).all() and not g[17].any() and np.abs(g).sum() > 0


def test_all_four_vertex_filtrations(be):
    import itertools
    from _reference import diagram
    # Every assignment of two finite levels or absence to all six edges.
    i, j = np.triu_indices(4, 1)
    weights = np.array(list(itertools.product([1., 2., np.inf], repeat=len(i))))
    d = np.zeros((len(weights), 4, 4))
    d[:, i, j] = d[:, j, i] = weights
    x = be.array(d)
    if be.name == "torch" and be.lib.cuda.is_available():
        x = x.cuda()
    for dim in range(3):
        options = {"batch_size": 64} if be.name == "torch" else {"kernel": "jax"}
        b, m = be.bars.rips_bars(x, dim, essential=np.inf, **options)
        for k, (v, mask) in enumerate(zip(be.numpy(b), be.numpy(m))):
            assert sorted(map(tuple, v[mask & (v[:, 1] > v[:, 0])])) == diagram(d[k], dim), (k, dim, weights[k])
