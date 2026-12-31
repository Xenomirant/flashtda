'''Bars layer in JAX: values from coordinates against values from distance matrices.'''
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from flashtda.jax import distances, static as bars  # noqa: E402
from _reference import ref_dist, ref_mst_weight  # noqa: E402

BOUNDS = (64, 2048)


def cloud(n=24, d=6, seed=0):
    return jnp.asarray(np.random.default_rng(seed).normal(size=(n, d)))


@pytest.mark.parametrize("dim", [0, 1])
def test_cloud_bars_equal_rips_bars(dim):
    x = cloud()
    from_points, mask, overflow = jax.jit(lambda x: bars.cloud_bars(x, dim, *BOUNDS))(x)
    from_matrix, mask2, _ = bars.rips_bars(distances.pairwise_distances(x), dim, *BOUNDS)
    assert not bool(overflow) and np.array_equal(mask, mask2) and np.allclose(from_points, from_matrix)
    g1 = jax.grad(lambda x: jnp.sum(bars.cloud_bars(x, dim, *BOUNDS)[0] ** 2))(x)
    g2 = jax.grad(lambda x: jnp.sum(bars.rips_bars(distances.pairwise_distances(x), dim, *BOUNDS)[0] ** 2))(x)
    assert bool(jnp.isfinite(g1).all()) and np.allclose(g1, g2)


def test_dimension_zero():
    x = cloud()
    birth, death, mask, overflow = bars.rips_pairs(distances.pairwise_distances(x), 0)
    assert np.array_equal(birth[:, 0], birth[:, 1]) and bool(mask.all()) and not bool(overflow)
    values, _, _ = bars.h0_bars(distances.pairwise_distances(x))
    assert float(jnp.abs(values[:, 0]).sum()) == 0
    assert np.isclose(float(values[:, 1].sum()), ref_mst_weight(ref_dist(np.asarray(x))))


def test_dimension_zero_equal_distances():
    # integer points, some of them repeated: zero distances and many ties
    for x in np.random.default_rng(12).integers(0, 4, size=(5, 30, 3)).astype(float):
        values, mask, _ = bars.h0_bars(jnp.asarray(ref_dist(x)))
        assert bool(mask.all()) and values.shape == (29, 2)
        assert np.isclose(float(values[:, 1].sum()), ref_mst_weight(ref_dist(x)))


def test_distances():
    x = cloud()
    ref = ref_dist(np.asarray(x))
    assert np.allclose(distances.pairwise_distances(x), ref) and np.allclose(distances.gram_distances(x), ref)
    pairs = jnp.asarray([[0, 1], [3, 3], [5, 2]])
    assert np.allclose(distances.pair_distances(x, pairs), ref[[0, 3, 5], [1, 3, 2]])
    for f in (distances.pairwise_distances, distances.gram_distances, lambda x: distances.pair_distances(x, pairs)):
        assert bool(jnp.isfinite(jax.grad(lambda x: jnp.sum(f(x)))(x)).all())


def test_distances_by_differences_derivatives():
    # the derivative rule of pairwise_distances (two matrix products) against differentiating the written-out differences,
    # in reverse and forward mode, with a repeated point (zero distance, zero derivative)
    x = np.array(cloud()); x[1] = x[0]
    x = jnp.asarray(x)

    def plain(x):
        sq = jnp.sum((x[:, None] - x[None]) ** 2, axis=-1)
        return distances._safe_sqrt(sq, sq > 0)

    W = jnp.asarray(np.random.default_rng(3).standard_normal((x.shape[0],) * 2))
    g = jax.grad(lambda x: jnp.sum(W * distances.pairwise_distances(x)))(x)
    g0 = jax.grad(lambda x: jnp.sum(W * plain(x)))(x)
    t = jnp.asarray(np.random.default_rng(4).standard_normal(x.shape))
    j, j0 = jax.jvp(distances.pairwise_distances, (x,), (t,))[1], jax.jvp(plain, (x,), (t,))[1]
    assert float(distances.pairwise_distances(x)[0, 1]) == 0.0
    assert np.allclose(g, g0, rtol=1e-4, atol=1e-5) and np.allclose(j, j0, rtol=1e-4, atol=1e-5)
    xs = jnp.stack([x, x[::-1]])
    assert np.allclose(jax.vmap(distances.pairwise_distances)(xs)[1], distances.pairwise_distances(x[::-1]), rtol=1e-12, atol=1e-12)


def _no_x64(f, *args):
    jax.config.update("jax_enable_x64", False)
    try:
        return [np.asarray(a) for a in f(*args)]
    finally:
        jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("d", [17, 100, 768])
def test_float32_without_x64_exact(d):
    # clusters of radius 1e-3 at an offset, without x64: by differences (up to 128 coordinates the default, at every
    # width `_differences`, order "differences") exact to float32 (the float32 Gram matrix was off by 17 times the
    # length of the short pairs at 768 coordinates), every distance the value of pair_distances to the bit (2026-12-08)
    rng = np.random.default_rng(5)
    x = 10 + rng.normal(size=(8, d))[rng.integers(0, 8, 64)] + 1e-3 * rng.normal(size=(64, d)) / np.sqrt(d)
    i, j = np.triu_indices(64, 1)
    D, E, P = _no_x64(lambda xf: (jax.jit(distances.pairwise_distances)(xf), jax.jit(distances._differences)(xf),
                                  jax.jit(distances.pair_distances)(xf, jnp.asarray(np.stack([i, j], 1)))), jnp.asarray(x, jnp.float32))
    ref = ref_dist(np.asarray(x, np.float32).astype(np.float64))
    assert E.dtype == np.float32 and np.array_equal(E[i, j], P)
    assert np.max(np.abs(E - ref)[i, j] / ref[i, j]) < 1e-6
    if d <= 128:
        assert np.array_equal(D, E)


def test_pairs_from_the_float64_gram_without_x64():
    # finding pairs in 768 coordinates without x64: the float64 Gram matrix with x64 switched on inside
    # `distances._pair_distances` only, exact to float32 on clusters of radius 1e-3 (the float32 Gram matrix: 689 %
    # off, 2026-12-11); cloud_bars gives the bars of the differences; edges change places in the order only between
    # lengths equal to float32 rounding (958 of 2,016 here: then an equal edge takes the gradient, as PyTorch's "exact"
    # against "differences"); its gradient is finite and warns of no float64 truncation
    import warnings
    from flashtda.jax.bars import cloud_bars
    rng = np.random.default_rng(6)
    x = 10 + rng.normal(size=(8, 768))[rng.integers(0, 8, 64)] + 1e-3 * rng.normal(size=(64, 768)) / np.sqrt(768)
    i, j = np.triu_indices(64, 1)
    ref = ref_dist(np.asarray(x, np.float32).astype(np.float64))
    xf = jnp.asarray(x, jnp.float32)
    def total(order):
        def f(y):
            b, m = cloud_bars(y[None], 1, order)
            return jnp.sum(jnp.where(m, b[..., 1] - b[..., 0], 0.0))
        return f
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        D, E, b, m, g = _no_x64(lambda y: (jax.jit(distances._pair_distances)(y), jax.jit(distances._differences)(y),
                                           *cloud_bars(y[None], 1), jax.grad(total("exact"))(y)), xf)
    assert D.dtype == np.float32 and np.max(np.abs(D - ref)[i, j] / ref[i, j]) < 1e-6
    bd, md = _no_x64(lambda y: cloud_bars(y[None], 1, "differences"), xf)
    assert np.array_equal(m, md) and np.allclose(b, bd, rtol=1e-6) and np.isfinite(g).all()
    a, e = D[i, j], E[i, j]
    oa, oe = np.argsort(a, kind="stable"), np.argsort(e, kind="stable")
    assert np.all(np.abs(e[oa] - e[oe]) <= 1e-6 * e[oe])
    assert not [w for w in caught if "float64" in str(w.message)]


def test_batches_of_small_wide_clouds_compile():
    # 128 clouds of 64 points in 784 coordinates without x64 (the matrix's mnist-activations cell): a batched product of
    # 64 x 64 blocks from 8- or 16-bit inputs segfaulted XLA 0.12's compiler (Triton GEMM autotuning, batches of 64 and
    # more of 48- or 64-point blocks; 2026-12-10, the reason the digit products of da9b8f7 were withdrawn)
    from flashtda.jax import bars as batch_bars
    x = jnp.asarray(np.random.default_rng(8).normal(size=(128, 64, 784)), jnp.float32)

    def total(y):
        b, m = batch_bars.cloud_bars(y, 0)
        return jnp.sum(jnp.where(m, b[..., 1] - b[..., 0], 0.0))
    (g,) = _no_x64(lambda x: (jax.grad(total)(x),), x)
    assert np.isfinite(g).all()


def test_cloud_bars_orders_in_many_coordinates():
    # order "differences": the pairs from differences at every width; "exact" the float64 Gram matrix with x64 (the same
    # bars on these clouds) and the differences without (the same arrays); an unknown order is refused
    from flashtda.jax import bars as batch_bars
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.normal(size=(3, 30, 300)), jnp.float32)
    exact = [batch_bars.cloud_bars(x, dim, "exact") for dim in (0, 1)]
    diff = [batch_bars.cloud_bars(x, dim, "differences") for dim in (0, 1)]
    plain = _no_x64(lambda x: [a for dim in (0, 1) for o in ("exact", "differences") for a in batch_bars.cloud_bars(x, dim, o)], x)
    for e, f in zip(exact, diff):
        assert np.array_equal(e[1], f[1]) and np.allclose(e[0], f[0], rtol=1e-5)
    for i in (0, 4):
        assert np.array_equal(plain[i], plain[i + 2]) and np.array_equal(plain[i + 1], plain[i + 3])
    with pytest.raises(ValueError, match="differences"):
        batch_bars.cloud_bars(x, 1, "difference")


def test_vmap():
    xs = jnp.stack([cloud(seed=s) for s in range(3)])
    out = jax.jit(jax.vmap(lambda x: bars.cloud_bars(x, 1, *BOUNDS)))(xs)
    for i in range(3):
        one = bars.cloud_bars(xs[i], 1, *BOUNDS)
        assert np.allclose(out[0][i], one[0]) and np.array_equal(out[1][i], one[1])


@pytest.mark.parametrize("dim", [0, 1])
def test_subset_values_agree(dim):
    from flashtda.jax import static, subsample
    x = jnp.asarray(np.random.default_rng(1).normal(size=(200, 6)))
    idx = subsample.sample_subsets(jax.random.key(0), 200, 20, 8)
    kw = dict(max_pairs=64, max_generators=2048)
    a = static.subset_bars(x, idx, dim, values="points", **kw)
    for other in (static.subset_bars(x, idx, dim, values="hybrid", **kw), static.subset_bars(x, idx, dim, values="gram", **kw),
                  static.subset_bars(distances.pairwise_distances(x), idx, dim, dist=True, **kw)):
        assert np.allclose(a[0], other[0]) and np.array_equal(a[1], other[1]) and not bool(other[2])
    g = [jax.grad(lambda x: jnp.sum(static.subset_bars(x, idx, dim, values=v, **kw)[0] ** 2))(x) for v in ("points", "hybrid", "gram")]
    assert np.allclose(g[0], g[1]) and np.allclose(g[0], g[2])


@pytest.mark.parametrize("n", [2, 3, 17, 90])
@pytest.mark.parametrize("grid", [False, True])
def test_boruvka_gives_a_minimum_spanning_tree(n, grid):
    from flashtda.jax import mst
    rng = np.random.default_rng(n)
    x = rng.integers(0, 3, size=(n, 2)).astype(float) if grid else rng.normal(size=(n, 3))    # the grid has equal distances
    D = np.linalg.norm(x[:, None] - x[None], axis=-1)
    edges = np.asarray(mst.mst_edges(jnp.asarray(D), "boruvka"))
    prim = np.asarray(mst.mst_edges(jnp.asarray(D), "prim"))
    assert edges.shape == (n - 1, 2)
    label = np.arange(n)                                           # n - 1 edges that join everything: a spanning tree
    for a, b in edges:
        assert label[a] != label[b]
        label[label == label[b]] = label[a]
    assert np.isclose(D[edges[:, 0], edges[:, 1]].sum(), D[prim[:, 0], prim[:, 1]].sum())


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_half_precision_coordinates_are_computed_in_float32(dtype):
    from flashtda.jax import bars
    x = jnp.asarray(np.random.default_rng(1).standard_normal((2, 40, 6)), jnp.float32).astype(dtype)
    for dim in (0, 1):
        b, m = bars.cloud_bars(x, dim)
        ref, mr = bars.cloud_bars(x.astype(jnp.float32), dim)
        assert b.dtype == jnp.float32 and bool(jnp.array_equal(m, mr)) and bool(jnp.allclose(b, ref))
        g = jax.grad(lambda x: jnp.sum(jnp.where(bars.cloud_bars(x, dim)[1], bars.cloud_bars(x, dim)[0][..., 1], 0)))(x)
        assert g.dtype == x.dtype and bool(jnp.isfinite(g.astype(jnp.float32)).all())


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_wide_batched_half_gram(dtype):
    # Compiling the raw half product for this batch can segfault on H100.
    x = jnp.asarray(np.random.default_rng(17).random((128, 64, 768), dtype=np.float32), dtype)
    def loss(y):
        d = jax.vmap(distances.gram_distances)(y)
        return d.sum(), d
    (_, d), g = jax.jit(jax.value_and_grad(loss, has_aux=True))(x)
    assert g.dtype == x.dtype and bool(jnp.isfinite(g).all())
    ref = np.asarray(x[:, :2], dtype=np.float64)
    assert d.dtype == jnp.float32 and bool(jnp.isfinite(d).all())
    np.testing.assert_allclose(d[:, 0, 1], np.linalg.norm(ref[:, 0] - ref[:, 1], axis=1), rtol=1e-5)


@pytest.mark.parametrize("kind", ["activations", "rogue", "duplicates"])
def test_half_precision_gram(kind):
    # Explicit Gram product of bf16 input with float32 accumulation
    from test_bars_torch import half_clouds
    from flashtda.jax import bars as eager
    x = jnp.asarray(half_clouds(kind).float().numpy()).astype(jnp.bfloat16)
    x64 = np.asarray(x.astype(jnp.float64))
    exact = np.sqrt(((x64[:, :, None] - x64[:, None]) ** 2).sum(-1))
    D = jax.vmap(distances.gram_distances)(x)
    assert D.dtype == jnp.float32 and float(np.abs(np.asarray(D, np.float64) - exact).max() / exact.max()) < 1e-4
    g = jax.grad(lambda x: jnp.sum(jax.vmap(distances.gram_distances)(x) ** 2))(x)
    assert g.dtype == jnp.bfloat16 and bool(jnp.isfinite(g.astype(jnp.float32)).all())
    for dim in (0, 1):
        b, m = eager.cloud_bars(x, dim)
        b0, m0 = eager.cloud_bars(x.astype(jnp.float32), dim, order="exact")
        assert int(m.sum()) == int(m0.sum())
        lengths = lambda b, m: np.sort(np.where(np.asarray(m), np.asarray(b[..., 1] - b[..., 0], np.float64), 0).ravel())
        assert float(np.abs(lengths(b, m) - lengths(b0, m0)).max() / exact.max()) < 1e-3


def test_static_tier_nan_is_infinite():
    # inside jit: NaN distances are +inf, a point with a NaN coordinate is left out (user, 2026-12-07)
    from flashtda.jax import static
    rng = np.random.default_rng(11)
    x = rng.normal(size=(24, 3)).astype(np.float32)
    D = np.linalg.norm(x[:, None] - x[None], axis=-1)
    i, j = rng.integers(0, 24, (2, 30))
    i, j = i[i != j], j[i != j]
    nan, inf = D.copy(), D.copy()
    nan[i, j] = nan[j, i] = np.nan
    inf[i, j] = inf[j, i] = np.inf
    for dim, bounds in ((0, ()), (1, (64, 2048)), (2, (64, 4096))):
        f = jax.jit(lambda d: static.rips_pairs(d, dim, *bounds))
        assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(f(jnp.asarray(nan)), f(jnp.asarray(inf))))
    y = x.copy()
    y[7, 2] = np.nan
    bars, mask, overflow = jax.jit(lambda c: static.cloud_bars(c, 1, 64, 2048))(jnp.asarray(y))
    want, wmask, _ = static.cloud_bars(jnp.asarray(np.delete(x, 7, 0)), 1, 64, 2048)
    length = lambda b, m: np.sort(np.asarray(b[:, 1] - b[:, 0])[np.asarray(m)])
    assert not bool(overflow) and np.allclose(length(bars, mask), length(want, wmask), atol=1e-5)
    g = jax.grad(lambda c: jnp.sum(jnp.where(mask, (lambda b: b[:, 1] - b[:, 0])(static.cloud_bars(c, 1, 64, 2048)[0]), 0.0)))(jnp.asarray(y))
    assert np.isfinite(np.asarray(g)).all() and not np.asarray(g)[7].any()


@pytest.mark.parametrize("width", [3, 200])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_half_cycle_and_gradient(width, dtype):
    from _reference import offset_cycle
    from flashtda.jax import bars as eager
    points, interval, grad = offset_cycle(width)
    x = jnp.asarray(points, dtype=dtype)

    def loss(y, compiled):
        if compiled:
            b, m, overflow = bars.cloud_bars(y, 1, *BOUNDS)
        else:
            b, m = eager.cloud_bars(y[None])
            b, m, overflow = b[0], m[0], False
        return jnp.where(m, b[:, 1] - b[:, 0], 0.).sum(), (b, m, overflow)

    for compiled in (False, True):
        step = jax.grad(lambda y: loss(y, compiled), has_aux=True)
        g, (b, m, overflow) = (jax.jit(step) if compiled else step)(x)
        assert not bool(overflow) and int(m.sum()) == 1
        np.testing.assert_allclose(np.asarray(b[m])[0], interval, rtol=1e-6)
        assert jnp.array_equal(g, jnp.asarray(grad, dtype=dtype))


def test_static_invalid_bounds_and_index_range():
    for key in ("max_pairs", "max_generators", "max_rows", "max_kept", "max_rank"):
        limits = dict(max_pairs=4, max_generators=8)
        limits[key] = 0
        with pytest.raises(ValueError, match=key):
            jax.eval_shape(lambda d: bars.rips_bars(d, 1, **limits), jax.ShapeDtypeStruct((4, 4), jnp.float32))
    with pytest.raises(ValueError, match="1625"):
        jax.eval_shape(lambda d: bars.rips_bars(d, 2, *BOUNDS, max_rows=32),
                       jax.ShapeDtypeStruct((1626, 1626), jnp.float32))
