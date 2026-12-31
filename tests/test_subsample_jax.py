'''Subsample averaging in JAX, and the static bounds of `jax_h1`: sizes, calibration, enlargement.'''
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from flashtda.jax import bounds as jax_bounds, h1 as jax_h1, static, subsample, summaries  # noqa: E402
from _reference import ref_dist, ref_landscapes, ref_mst_weight  # noqa: E402

BOUNDS = dict(max_pairs=64, max_generators=2048)


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_half_landmark_selection(dtype):
    x = jnp.asarray(np.random.default_rng(17).normal(32, 1, (64, 768)), dtype)
    key = jax.random.key(4)
    actual = subsample.landmark_subsets(key, x, 8, 4)
    expected = subsample.landmark_subsets(key, x.astype(jnp.float32), 8, 4)
    np.testing.assert_array_equal(actual, expected)
    assert all(len(np.unique(row)) == 8 for row in np.asarray(actual))


def data(n=300, d=6, seed=0):
    return jnp.asarray(np.random.default_rng(seed).normal(size=(n, d)))


def subsets(n, size, count, seed=0):
    return subsample.sample_subsets(jax.random.key(seed), n, size, count)


def test_subsets_are_distinct_and_reproducible():
    idx = np.asarray(subsets(100, 30, 50))
    assert idx.shape == (50, 30) and idx.min() >= 0 and idx.max() < 100
    assert all(len(set(row.tolist())) == 30 for row in idx)
    assert np.array_equal(idx, subsets(100, 30, 50)) and not np.array_equal(idx, subsets(100, 30, 50, seed=1))
    freq = np.bincount(np.asarray(subsets(20, 5, 20000)).reshape(-1), minlength=20) / 20000
    assert np.abs(freq - 0.25).max() < 0.02


def test_sizes_are_the_smallest_bounds():
    x = data()
    D = subsample.subset_distances(x, subsets(len(x), 20, 3))
    for d in D:
        K, G = (int(v) for v in jax_h1.h1_sizes(d))
        *_, mask, overflow = jax_h1.rips_h1_pairs(d, 64, 4096)
        assert K == int(mask.sum()) and not bool(overflow)
        assert not bool(jax_h1.rips_h1_pairs(d, max(K, 1), max(G, 1))[3])
        if K > 1:
            assert bool(jax_h1.rips_h1_pairs(d, K - 1, 4096)[3])
        if G > 1:
            assert bool(jax_h1.rips_h1_pairs(d, 64, G - 1)[3])


def test_sizes_under_jit_and_vmap():
    x = data()
    D = subsample.subset_distances(x, subsets(len(x), 20, 5))
    K, G = jax.jit(jax.vmap(jax_h1.h1_sizes))(D)
    assert [int(v) for v in K] == [int(jax_h1.h1_sizes(d)[0]) for d in D]
    assert [int(v) for v in G] == [int(jax_h1.h1_sizes(d)[1]) for d in D]
    assert [int(v) for v in jax_h1.h1_sizes(D[0, :2, :2])] == [0, 0]


def test_quantile_bound():
    values = np.random.default_rng(0).permutation(np.arange(1, 100))        # 99 samples
    assert jax_bounds.quantile_bound(values) == 99
    assert jax_bounds.quantile_bound(values, 0.01) == 99 and jax_bounds.quantile_bound(values, 0.05) == 95
    assert jax_bounds.quantile_bound(values, 0.5) == 50
    with pytest.raises(ValueError):
        jax_bounds.quantile_bound(values, 0.005)


def test_quantile_bound_holds_at_the_stated_rate():
    rng = np.random.default_rng(1)
    hits = [rng.poisson(30) > jax_bounds.quantile_bound(rng.poisson(30, size=39), 0.1) for _ in range(4000)]
    assert np.mean(hits) < 0.1 + 0.02


def test_round_bounds():
    assert jax_bounds.round_bounds(0, 0) == (32, 64) and jax_bounds.round_bounds(32, 64) == (32, 64)
    assert jax_bounds.round_bounds(33, 65) == (64, 80) and jax_bounds.round_bounds(100, 1000) == (128, 1024)
    for g in (64, 100, 1023, 1025, 5000, 123457):
        r = jax_bounds.round_bounds(1, g)[1]
        assert g <= r <= 1.25 * g + 8


def test_calibrated_bounds_cover_the_sample():
    x = data()
    D = subsample.subset_distances(x, subsets(len(x), 24, 40))
    K, G = jax.vmap(jax_h1.h1_sizes)(D)
    P, Q = jax_bounds.calibrate_bounds(D)
    assert P >= int(K.max()) and Q >= int(G.max()) and P % 32 == 0
    P5, Q5 = jax_bounds.calibrate_bounds(D, 0.2)
    assert P5 <= P and Q5 <= Q
    assert not bool(jax.vmap(lambda d: jax_h1.rips_h1_pairs(d, P, Q)[3])(D).any())


@pytest.mark.parametrize("bounds", [None, (32, 64), (64, 4096)])
def test_pairs_with_enlarged_bounds(bounds):
    x = data()
    idx = subsets(len(x), 24, 10)
    D = subsample.subset_distances(x, idx)
    (birth, death, mask), used = subsample.subset_pairs(x, idx, bounds)
    ref = jax.vmap(lambda d: static.h1_bars(d, 96, 8192))(D)
    assert not bool(ref[2].any())
    bars, mask2 = subsample.bars_from_pairs(x, idx, (birth, death, mask))
    P = bars.shape[1]
    assert P == used[0] and np.array_equal(mask, mask2)
    assert np.array_equal(mask, ref[1][:, :P]) and not bool(ref[1][:, P:].any())
    assert np.allclose(bars, ref[0][:, :P])
    if bounds is not None:
        assert used[0] >= bounds[0] and used[1] >= bounds[1]
    again = subsample.subset_pairs(x, idx, used)
    assert again[1] == used and np.array_equal(again[0][1], death)


def test_bars_of_subsets():
    x = data()
    idx = subsets(len(x), 20, 12)
    bars1, mask1, overflow = static.subset_bars(x, idx, 1, **BOUNDS)
    bars0, mask0, _ = static.subset_bars(x, idx, 0)
    assert not bool(overflow) and bars0.shape == (12, 19, 2) and bool(mask0.all())
    dist = static.subset_bars(jnp.asarray(ref_dist(np.asarray(x))), idx, 1, dist=True, **BOUNDS)
    assert np.allclose(dist[0], bars1) and np.array_equal(dist[1], mask1)
    for i, row in enumerate(np.asarray(idx)):
        D = ref_dist(np.asarray(x)[row])
        assert np.isclose(float(bars0[i, :, 1].sum()), ref_mst_weight(D))
        ref, ref_mask, _ = static.h1_bars(jnp.asarray(D), **BOUNDS)
        assert np.allclose(bars1[i], ref) and np.array_equal(mask1[i], ref_mask)
    assert bool(static.subset_bars(x, idx, 1, max_pairs=64, max_generators=8)[2])


@pytest.mark.parametrize("levels", [1, 3, 70])
def test_landscapes_against_reference(levels):
    x = data()
    idx = subsets(len(x), 24, 6)
    grid = np.linspace(0, 4, 57)
    for dim in (0, 1):
        bars, mask, _ = static.subset_bars(x, idx, dim, **BOUNDS)
        got = np.asarray(summaries.landscapes(bars, mask, jnp.asarray(grid), levels))
        assert got.shape == (6, levels, 57)
        for i in range(6):
            assert np.allclose(got[i], ref_landscapes(np.asarray(bars[i])[np.asarray(mask[i])], grid, levels))


@pytest.mark.parametrize("dim", [0, 1])
def test_jit_grad_and_batches(dim):
    x = data()
    idx = subsets(len(x), 20, 16)
    grid = jnp.linspace(0, 4, 30)

    def loss(x, batch_size=None, p=1.0):
        lam, overflow = static.mean_landscape(x, idx, grid, dim=dim, batch_size=batch_size, **BOUNDS)
        total, _ = static.mean_total_persistence(x, idx, p, dim, batch_size=batch_size, **BOUNDS)
        return jnp.sum(lam ** 2) + total, overflow

    value, overflow = loss(x)
    jitted, _ = jax.jit(loss)(x)
    batched, _ = loss(x, batch_size=5)
    assert not bool(overflow) and np.isclose(value, jitted) and np.isclose(value, batched)
    for p in (0.5, 1.0, 2.0):
        g = jax.jit(jax.grad(lambda x: loss(x, p=p)[0]))(x)
        assert bool(jnp.isfinite(g).all()) and float(jnp.abs(g).sum()) > 0
        used = np.zeros(len(x), bool)
        used[np.asarray(idx).reshape(-1)] = True
        assert float(jnp.abs(g[~used]).sum()) == 0


def test_gradient_through_pairs():
    x = data()
    idx = subsets(len(x), 20, 16)
    grid = jnp.linspace(0, 4, 30)
    pairs, _ = subsample.subset_pairs(x, idx)
    f = jax.jit(lambda x: jnp.sum(subsample.mean_landscape_from_pairs(x, idx, pairs, grid) ** 2))
    g = jax.grad(lambda x: jnp.sum(static.mean_landscape(x, idx, grid, **BOUNDS)[0] ** 2))(x)
    assert np.isclose(f(x), jnp.sum(static.mean_landscape(x, idx, grid, **BOUNDS)[0] ** 2))
    assert np.allclose(jax.grad(f)(x), g)


def test_ph_dimension_and_block_distances():
    from scipy.sparse.csgraph import minimum_spanning_tree
    from flashtda.jax import distances
    rng = np.random.default_rng(3)
    x = rng.random((400, 2))
    key = jax.random.key(1)
    sizes = (60, 120, 240, 400)
    value, used, E = subsample.ph_dimension(key, jnp.asarray(x), sizes=sizes, subsets=3)
    assert used.tolist() == list(sizes) and E.shape == (4, 3) and abs(float(value) - 2) < 0.3
    D = ref_dist(x)
    ref = []
    for i, size in enumerate(sizes):                               # the same subsets
        idx = np.arange(400)[None] if size == 400 else np.asarray(subsample.sample_subsets(jax.random.fold_in(key, i), 400, size, 3))
        ref.append([float(minimum_spanning_tree(D[np.ix_(row, row)]).sum()) for row in idx] * (3 // len(idx)))
    assert np.allclose(np.asarray(E), np.array(ref), rtol=1e-9)
    slope = np.polyfit(np.log(sizes), np.log(np.mean(ref, axis=1)), 1)[0]
    assert abs(float(value) - 1 / (1 - slope)) < 1e-9
    assert np.allclose(np.asarray(subsample.ph_dimension(key, jnp.asarray(D), sizes=sizes, subsets=3, dist=True)[2]), np.array(ref), rtol=1e-9)
    grad = jax.grad(lambda y: subsample.ph_dimension(key, y, sizes=sizes, subsets=3)[0])(jnp.asarray(x))
    assert bool(jnp.all(jnp.isfinite(grad))) and float(jnp.abs(grad).max()) > 0
    with pytest.raises(ValueError, match="sizes"):
        subsample.ph_dimension(key, jnp.asarray(x[:60]))
    # snapshots near a large base, in blocks of different shapes (float32 values, float64 arithmetic)
    base = 5 * rng.normal(size=(64, 32))
    blocks = [(base + 1e-3 * rng.normal(size=(40, 64, 32)).cumsum(0)).astype(np.float32), (1e-3 * rng.normal(size=(40, 50)).cumsum(0) + 7).astype(np.float32)]
    flat = np.concatenate([b.reshape(40, -1).astype(np.float64) for b in blocks], axis=1)
    exact = ref_dist(flat)
    got = distances.block_distances(jnp.asarray(b) for b in blocks)
    assert got.dtype == jnp.float32 and np.array_equal(np.asarray(got), np.asarray(got).T)
    assert float(np.abs(np.asarray(got, dtype=np.float64) - exact).max() / exact[exact > 0].min()) < 1e-6
    assert np.allclose(np.asarray(got), np.asarray(distances.block_distances([jnp.asarray(flat.astype(np.float32))], max_bytes=40 * 8 * 9)), rtol=1e-6)


@pytest.mark.parametrize("dim", [1, 2])
def test_calibrate_gives_every_bound_of_the_static_tier(dim):
    from flashtda.jax import bars as jax_bars, distances
    x = jnp.asarray(np.random.default_rng(dim).normal(size=(3, 40, 3)))
    D = jax.vmap(distances.pairwise_distances)(x)
    limits = jax_bounds.calibrate(D, dim)
    assert ("max_rank" in limits) == (dim == 1) and ("chunk" in limits) == (dim == 2)
    b, m, overflow = jax.jit(jax.vmap(lambda c: static.cloud_bars(c, dim, **limits)))(x)
    want, wm = jax_bars.cloud_bars(x, dim)
    assert not bool(jnp.any(overflow)) and int(m.sum()) == int(wm.sum()) > 0
    got = np.sort(np.asarray(b[..., 1] - b[..., 0])[np.asarray(m)])
    assert np.allclose(got, np.sort(np.asarray(want[..., 1] - want[..., 0])[np.asarray(wm)]), rtol=1e-9)
