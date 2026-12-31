'''H2 kernel in JAX against Gudhi, its bounds, and dimension 2 in the layers above it.'''
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from flashtda.jax import bounds as jax_bounds, h2, static as bars, subsample  # noqa: E402
from flashtda.jax.distances import pairwise_distances  # noqa: E402

BOUNDS = (64, 4096)


def cloud(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "sphere":
        x = rng.normal(size=(n, 3))
        return x / np.linalg.norm(x, axis=1, keepdims=True) + 0.05 * rng.normal(size=(n, 3))
    if kind == "torus":
        u, v = rng.uniform(0, 2 * np.pi, (2, n))
        return np.stack(((2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)), 1)
    return rng.normal(size=(n, int(kind[5:])))


def gudhi_h2(x, dist=False):
    gd = pytest.importorskip("gudhi")
    st = (gd.RipsComplex(distance_matrix=x) if dist else gd.RipsComplex(points=x)).create_simplex_tree(max_dimension=3)
    st.compute_persistence(homology_coeff_field=2)
    out = st.persistence_intervals_in_dimension(2)
    out = out[out[:, 1] > out[:, 0]] if len(out) else np.zeros((0, 2))
    return np.sort(out, axis=0)


@pytest.mark.parametrize("kind", ["gauss3", "gauss8", "gauss64", "sphere", "torus"])
@pytest.mark.parametrize("n", [5, 14, 26])
def test_matches_gudhi(kind, n):
    f = jax.jit(lambda x: bars.cloud_bars(x, 2, *BOUNDS))
    for seed in range(3):
        x = cloud(kind, n, seed)
        values, mask, overflow = f(jnp.asarray(x))
        ours = np.sort(np.asarray(values)[np.asarray(mask)], axis=0)
        ref = gudhi_h2(x)
        assert not bool(overflow) and ours.shape == ref.shape and np.allclose(ours, ref)
        assert float(jnp.abs(values[~mask]).sum()) == 0


def test_equal_distances():
    # integer points, some of them repeated: the pairs follow the stable order of the distances,
    # bars of zero length are possible and Gudhi does not list them
    f = jax.jit(lambda D: bars.h2_bars(D, *BOUNDS))
    found = 0
    for x in np.random.default_rng(11).integers(0, 4, size=(4, 22, 3)).astype(float):
        D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        values, mask, overflow = f(jnp.asarray(D))
        ours = np.asarray(values)[np.asarray(mask)]
        ours = np.sort(ours[ours[:, 1] > ours[:, 0]], axis=0)
        ref = gudhi_h2(D, dist=True)
        assert not bool(overflow) and ours.shape == ref.shape and np.allclose(ours, ref)
        found += len(ref)
    assert found > 0


def test_small_clouds():
    for n in (1, 3):
        birth, death, mask, overflow = h2.rips_h2_pairs(jnp.zeros((n, n)), 8, 16)
        assert birth.shape == (8, 2) and not bool(mask.any()) and not bool(overflow)
        assert [int(v) for v in h2.h2_sizes(jnp.zeros((n, n)))] == [0, 0] and int(h2.h2_critical(jnp.zeros((n, n)))) == 0


def test_sizes_are_the_smallest_bounds():
    for seed in range(2):
        D = pairwise_distances(jnp.asarray(cloud("gauss8", 24, seed)))
        K, N = (int(v) for v in h2.h2_sizes(D))
        assert K == int(h2.h2_critical(D)) and not bool(h2.rips_h2_pairs(D, max(K, 1), max(N, 1))[3])
        ref = h2.rips_h2_pairs(D, 64, 4096)
        tight = h2.rips_h2_pairs(D, max(K, 1), max(N, 1))
        assert int(ref[2].sum()) == int(tight[2].sum())
        if K > 1:
            assert bool(h2.rips_h2_pairs(D, K - 1, 4096)[3])
        if N > 1:
            assert bool(h2.rips_h2_pairs(D, 64, N - 1)[3])


def test_calibration_and_enlarged_bounds():
    x = jnp.asarray(cloud("gauss8", 300, 0))
    idx = subsample.sample_subsets(jax.random.key(0), 300, 20, 12)
    D = subsample.subset_distances(x, idx)
    P, Q = jax_bounds.calibrate_bounds(D, dim=2)
    K, N = jax_bounds.sizes(D, 2)
    assert P >= int(K.max()) and Q >= int(N.max())
    ref = jax.vmap(lambda d: bars.h2_bars(d, 64, 4096))(D)
    for start in (None, (32, 64), (P, Q)):
        (birth, death, mask), used = subsample.subset_pairs(x, idx, start, dim=2)
        values, _ = subsample.bars_from_pairs(x, idx, (birth, death, mask))
        for i in range(12):
            a, b = np.asarray(values[i])[np.asarray(mask[i])], np.asarray(ref[0][i])[np.asarray(ref[1][i])]
            assert a.shape == b.shape and np.allclose(a, b)


def test_jit_grad_vmap_and_subsample():
    x = jnp.asarray(cloud("sphere", 300, 0))
    idx = subsample.sample_subsets(jax.random.key(1), 300, 20, 10)
    grid = jnp.linspace(0, 2, 40)

    def loss(x):
        lam, overflow = bars.mean_landscape(x, idx, grid, dim=2, max_pairs=BOUNDS[0], max_generators=BOUNDS[1])
        return jnp.sum(lam), overflow

    value, overflow = jax.jit(loss)(x)
    g = jax.jit(jax.grad(lambda x: loss(x)[0]))(x)
    assert not bool(overflow) and float(value) > 0 and bool(jnp.isfinite(g).all()) and float(jnp.abs(g).sum()) > 0
    batched = jax.vmap(lambda c: bars.cloud_bars(c, 2, *BOUNDS))(x[idx])
    for i in range(3):
        one = bars.cloud_bars(x[idx[i]], 2, *BOUNDS)
        assert np.allclose(batched[0][i], one[0]) and np.array_equal(batched[1][i], one[1])


def test_vmap_one_cloud_at_a_time(monkeypatch):
    # under vmap the clouds go as many at a time as fit in BATCH_BYTES (`static._by_memory`), here one at a time; the
    # default rule of vmap made every step of the while loops select over the label tables of the whole batch
    from flashtda.jax import _tuning
    monkeypatch.setattr(_tuning, "BATCH_BYTES", 1)
    x = jnp.asarray(np.stack([cloud("sphere", 24, seed) for seed in range(4)]))

    def total(c):
        b, m, _ = bars.cloud_bars(c, 2, *BOUNDS)
        return jnp.sum(jnp.where(m, b[:, 1] - b[:, 0], 0.0))

    g = jax.jit(jax.vmap(jax.grad(total)))(x)
    nested = jax.vmap(jax.vmap(jax.grad(total)))(x.reshape(2, 2, 24, 3)).reshape(4, 24, 3)
    assert float(jnp.abs(g).sum()) > 0
    for i in range(4):
        assert np.allclose(g[i], jax.grad(total)(x[i])) and np.allclose(nested[i], g[i])


def test_vmap_batches_from_xla_memory(monkeypatch):
    # when the bound of `bounds._rows` (4 n^4 bytes a cloud) would split the batch, XLA's figure for the vmapped kernel
    # (`static._cloud_bytes`) decides how many clouds go at a time. CPU and GPU report different
    # temporary sizes. Verify the actual choice against the local estimate and compare every pair.
    from flashtda.jax import _tuning
    n, B = 64, 5
    monkeypatch.setattr(_tuning, "BATCH_BYTES", 3 * 4 * n ** 4)
    estimates, measure = [], bars._cloud_bytes

    def record(*args):
        estimates.append(measure(*args))
        return estimates[-1]

    monkeypatch.setattr(bars, "_cloud_bytes", record)
    sizes, lax_map = [], jax.lax.map
    monkeypatch.setattr(jax.lax, "map", lambda f, xs, batch_size=None: sizes.append(batch_size) or lax_map(f, xs, batch_size=batch_size))
    x = jnp.asarray(np.stack([cloud("sphere", n, seed) for seed in range(B)]))
    D = jax.vmap(pairwise_distances)(x)
    got = jax.jit(jax.vmap(lambda d: bars.rips_pairs(d, 2, *BOUNDS)))(D)
    assert estimates and sizes
    expected = min(B, max(1, _tuning.BATCH_BYTES // estimates[-1])) if estimates[-1] else 3
    assert sizes[-1] == (expected if expected > 1 else None)
    for i in range(B):
        one = bars.rips_pairs(D[i], 2, *BOUNDS)
        assert all(np.array_equal(np.asarray(a[i]), np.asarray(b)) for a, b in zip(got, one))


@pytest.mark.parametrize("chunk", [1, 1 << 9])
@pytest.mark.parametrize("shape", [(30, 3), (60, 6)])
def test_blocks_give_the_same_pairs(chunk, shape, monkeypatch):
    # one rank per block against the default blocks: a block holds whole ranks, so a label row
    # and its parent (same rank) are always updated together. The relations are reduced a block at
    # a time (`_f2.reduce_blocks`) on the larger cloud: one relation per block, and blocks of 256
    # relations that move to smaller arrays as their columns turn zero
    from flashtda.jax import _tuning
    x = np.random.default_rng(4).normal(size=shape)
    D = jnp.asarray(np.linalg.norm(x[:, None] - x[None], axis=-1))
    K, G = (int(v) for v in h2.h2_sizes(D))
    want = h2.rips_h2_pairs(D, max(K, 1), max(G, 1))
    monkeypatch.setattr(_tuning, "CHUNK", chunk)
    got = h2.rips_h2_pairs(D, max(K, 1), max(G, 1))
    assert shape[0] < 60 or (G > chunk // max(1, (K + 31) // 32) and int(want[2].sum()) >= 1)
    for a, b in zip(want, got):
        assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.skipif(jax.default_backend() == "cpu", reason="a cloud above the former limit of 256 points needs a GPU")
def test_above_the_former_size_limit():
    torch = pytest.importorskip("torch")
    from flashtda.jax import bars
    from flashtda.torch import bars as torch_bars
    x = np.random.default_rng(0).normal(size=(1, 300, 3)).astype(np.float32)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    D = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1).astype(np.float32)
    m = np.asarray(bars.rips_pairs(jnp.asarray(D), 2)[2])
    assert int(m.sum()) == int(torch_bars.rips_pairs(torch.tensor(D).cuda(), 2)[2].sum())


@pytest.mark.parametrize("chunk", [None, 1])
def test_staged_wrapper_equals_pytorch(chunk, monkeypatch):
    # the wrapper keeps label rows only for the triangles the relations need, in windows of whole
    # ranks (CHUNK = 1: windows of n + 1 rows, many per cloud)
    torch = pytest.importorskip("torch")
    from flashtda.jax import _tuning, bounds
    from flashtda.torch.h2 import rips_h2_pairs as torch_h2
    if chunk:
        monkeypatch.setattr(_tuning, "CHUNK", chunk)
    # uniform clouds of 120 points in 3-D: with windows ending inside ranks, the first cloud gives
    # wrong pairs (checked by breaking the window boundary); most lune graphs have an apex, whose
    # star forest hides the error at smaller sizes
    x = np.random.default_rng(120).random((2, 120, 3))
    D = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1).astype(np.float32)
    birth, death, mask, _ = bounds.rips_h2_pairs_batch(jnp.asarray(D))
    tb, td, tm = torch_h2(torch.tensor(D))
    assert int(tm.sum()) >= 5
    for b in range(2):
        got = np.sort(np.stack((D[b][tuple(np.asarray(birth[b])[np.asarray(mask[b])].T)], D[b][tuple(np.asarray(death[b])[np.asarray(mask[b])].T)]), 1), axis=0)
        want = np.sort(np.stack((D[b][tuple(tb[b][tm[b]].numpy().T)], D[b][tuple(td[b][tm[b]].numpy().T)]), 1), axis=0)
        assert got.shape == want.shape and np.array_equal(got, want)


def test_static_kernel_with_max_rows():
    from flashtda.jax import bounds, static
    x = np.random.default_rng(120).random((2, 120, 3))
    D = jnp.asarray(np.linalg.norm(x[:, :, None] - x[:, None], axis=-1).astype(np.float32))
    P, G = bounds.calibrate_bounds(D, dim=2)
    limits = bounds.calibrate_limits(D, (P, G), dim=2)
    plain = jax.jit(jax.vmap(lambda d: static.rips_pairs(d, 2, P, G)))(D)
    tight = jax.jit(jax.vmap(lambda d: static.rips_pairs(d, 2, P, G, **limits)))(D)
    assert not bool(jnp.any(plain[3])) and not bool(jnp.any(tight[3])) and int(plain[2].sum()) > 0
    for a, b in zip(plain[:3], tight[:3]):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    rows = int(jnp.max(jax.vmap(lambda d: h2.h2_tables(d, G)[4])(D)))
    assert bool(jnp.any(jax.jit(jax.vmap(lambda d: static.rips_pairs(d, 2, P, G, max_rows=rows - 1)))(D)[3]))


def test_compression_removes_the_killers_of_h1():
    # the wrapper leaves out the critical triangles that kill classes of H1 (Lemma 10); with them
    # gone the pairs are unchanged (test_staged_wrapper_equals_pytorch) and fewer remain
    x = np.random.default_rng(3).normal(size=(60, 3))
    D = jnp.asarray(np.linalg.norm(x[:, None] - x[None], axis=-1), jnp.float32)
    tables, tets, count, need, rows, births, critical = h2.h2_tables(D, 4096)
    _, left, overflow = h2.h2_compress(tables, int(births) + 32, int(critical) + 32)
    assert not bool(overflow) and 0 < int(left) < int(critical)


def test_static_kernel_terminates_with_edges_beyond_the_radius():
    # a distance matrix (30 Gaussian points in R^6, found by review) on which the static kernel
    # without max_rows looped forever: the forests are formed only within the radius cut, and the
    # label rows beyond it followed placeholder parents into a cycle
    import os
    D = jnp.asarray(np.load(os.path.join(os.path.dirname(__file__), "data_h2_cycle.npy")))
    K, G = (int(v) for v in h2.h2_sizes(D))
    birth, death, mask, overflow = jax.jit(lambda d: h2.rips_h2_pairs(d, 512, 16384))(D)
    assert not bool(overflow)
    from flashtda.jax import bounds
    b, d, m, bd = bounds.rips_h2_pairs_batch(D[None], (512, 16384))
    assert m.shape == (1, 512) and int(m.sum()) == int(mask.sum())   # the wrapper keeps max_pairs rows


@pytest.mark.parametrize("kind", ["gauss", "sphere", "grid"])
def test_early_stop_gives_the_pairs_of_the_whole_filtration(kind, monkeypatch):
    # the eager wrappers on large problems: tetrahedra, labels and reduction only up to a limit behind the last
    # edge with a critical triangle, doubled while a class has no death
    from flashtda.jax import _tuning, bounds
    rng = np.random.default_rng(len(kind))
    B, n = (2, 40) if kind == "grid" else (1, 70)
    x = rng.integers(0, 6, (B, n, 3)).astype(float) if kind == "grid" else rng.normal(size=(B, n, 16 if kind == "gauss" else 3))
    if kind == "sphere":
        x = x / np.linalg.norm(x, axis=2, keepdims=True) + 0.05 * rng.normal(size=x.shape)
    D = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1).astype(np.float32)

    def bars(out):
        birth, death, mask = (np.asarray(t) for t in out[:3])
        return [np.sort(np.stack((D[i][birth[i][:, 0], birth[i][:, 1]], D[i][death[i][:, 0], death[i][:, 1]]), 1)[mask[i]], axis=0) for i in range(B)]

    monkeypatch.setattr(_tuning, "H2_STOP_MIN", 1 << 62)
    want = bars(bounds.rips_pairs_batch(jnp.asarray(D), None, 2))
    monkeypatch.setattr(_tuning, "H2_STOP_MIN", 0)
    got = bars(bounds.rips_pairs_batch(jnp.asarray(D), None, 2))
    assert all(a.shape == b.shape and np.allclose(a, b) for a, b in zip(got, want))
