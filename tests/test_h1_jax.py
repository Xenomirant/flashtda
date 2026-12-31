'''H1 pairs in JAX against Gudhi, and their behaviour under jit, grad and vmap.'''
import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from flashtda.jax import _tuning, h1 as jax_h1, static as jax_bars  # noqa: E402
from flashtda.jax.distances import gram_distances as pairwise_distances  # noqa: E402
from _reference import ref_dist  # noqa: E402

KINDS = ["gauss2", "gauss8", "gauss64", "clusters", "circle", "torus"]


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


def gudhi_h1(x, dist=False):
    gd = pytest.importorskip("gudhi")
    st = (gd.RipsComplex(distance_matrix=x) if dist else gd.RipsComplex(points=x)).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2)
    bars = st.persistence_intervals_in_dimension(1)
    bars = bars[bars[:, 1] > bars[:, 0]] if len(bars) else np.zeros((0, 2))
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


@functools.lru_cache(maxsize=None)
def compiled(max_pairs, max_generators):
    return jax.jit(lambda D: jax_bars.h1_bars(D, max_pairs, max_generators))


def bars_of(D, max_pairs=128, max_generators=4096):
    bars, mask, overflow = compiled(max_pairs, max_generators)(D)
    assert not bool(overflow)
    bars = np.asarray(bars)[np.asarray(mask)]
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


def total_persistence(D, max_pairs=64, max_generators=1024):
    bars, mask, _ = jax_bars.h1_bars(D, max_pairs, max_generators)
    return jnp.sum(jnp.where(mask, bars[:, 1] - bars[:, 0], 0.0))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n,seed", [(20, 0), (40, 1), (60, 2)])
def test_matches_gudhi(kind, n, seed):
    x = cloud(kind, n, seed)
    ours, ref = bars_of(jnp.asarray(ref_dist(x))), gudhi_h1(x)
    assert ours.dtype == np.float64 and ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-12)


def test_equal_distances():
    # integer points, some of them repeated: the pairs follow the stable order of the distances,
    # bars of zero length are possible and Gudhi does not list them
    D = ref_dist(np.random.default_rng(10).integers(0, 5, size=(40, 3)).astype(float))
    ours, ref = bars_of(jnp.asarray(D)), gudhi_h1(D, dist=True)
    assert (ours[:, 1] == ours[:, 0]).any()
    ours = ours[ours[:, 1] > ours[:, 0]]
    assert ours.shape == ref.shape and len(ours) > 0
    np.testing.assert_allclose(ours, ref, rtol=1e-12)


def test_float32_without_x64():
    if hasattr(jax, "enable_x64"):
        x32 = jax.enable_x64(False)
    else:                                                                     # older JAX
        from jax.experimental import disable_x64
        x32 = disable_x64()
    x = cloud("gauss8", 40, 3).astype(np.float32)
    ref = gudhi_h1(x.astype(np.float64))
    with x32:
        D = jnp.asarray(ref_dist(x))
        birth, death, mask, overflow = jax.jit(lambda D: jax_h1.rips_h1_pairs(D, 64, 2048))(D)
        bars = jax.jit(lambda D: jax_bars.h1_bars(D, 64, 2048))(D)[0]
    assert bars.dtype == jnp.float32 and birth.dtype == death.dtype == jnp.int32 and not bool(overflow)
    ours = np.asarray(bars)[np.asarray(mask)]
    ours = ours[np.lexsort((ours[:, 1], ours[:, 0]))]
    # float32 can order two almost equal distances differently, which changes bars of almost zero length only
    ours, ref = ours[ours[:, 1] - ours[:, 0] > 1e-4], ref[ref[:, 1] - ref[:, 0] > 1e-4]
    assert ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, rtol=1e-5)


def test_output_layout():
    D = jnp.asarray(ref_dist(cloud("gauss8", 30, 4)))
    birth, death, mask, overflow = jax.jit(lambda D: jax_h1.rips_h1_pairs(D, 40, 1024))(D)
    K = int(mask.sum())
    assert birth.shape == death.shape == (40, 2) and birth.dtype == death.dtype == jnp.int32
    assert 0 < K < 40 and bool(mask[:K].all()) and not bool(overflow)
    b, d = np.asarray(D[birth[:, 0], birth[:, 1]]), np.asarray(D[death[:, 0], death[:, 1]])
    assert (np.diff(b[:K]) > 0).all() and (d[:K] > b[:K]).all()              # rows in the order of the births
    assert not np.asarray(birth[K:]).any() and not np.asarray(death[K:]).any()


def test_jit_traces_once():
    traces = []

    def f(D):
        traces.append(1)
        return jax_bars.h1_bars(D, 32, 512)

    f = jax.jit(f)
    static = jax.jit(jax_bars.h1_bars, static_argnums=(1, 2))
    for seed in (5, 6):
        D = jnp.asarray(ref_dist(cloud("gauss8", 20, seed)))
        eager = jax_bars.h1_bars(D, 32, 512)
        for out in (f(D), static(D, 32, 512)):
            for a, b in zip(out, eager):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert len(traces) == 1


def test_gradient():
    x = jnp.asarray(cloud("gauss8", 30, 7))
    D = pairwise_distances(x)
    K = int(compiled(64, 1024)(D)[1].sum())
    g = np.asarray(jax.jit(jax.grad(total_persistence))(D))
    # the sum of persistences is the sum of D over the death edges minus the sum over the birth edges,
    # every birth edge starts one bar and a death edge can end several bars
    assert K > 0 and (g == -1).sum() == (g < 0).sum() == K and g[g > 0].sum() == K
    loss = jax.jit(lambda p: total_persistence(pairwise_distances(p)))
    gx = np.asarray(jax.jit(jax.grad(loss))(x))
    assert np.isfinite(gx).all() and np.abs(gx).sum() > 0
    eps, v = 1e-6, np.random.default_rng(0).normal(size=x.shape)
    fd = (float(loss(x + eps * v)) - float(loss(x - eps * v))) / (2 * eps)
    np.testing.assert_allclose((gx * v).sum(), fd, rtol=1e-5)


def test_vmap():
    Ds = jnp.asarray(np.stack([ref_dist(cloud(kind, 30, 8)) for kind in ("gauss2", "gauss8", "torus")]))
    batched = jax.jit(jax.vmap(lambda D: jax_bars.h1_bars(D, 64, 1024)))(Ds)
    assert batched[0].shape == (3, 64, 2) and batched[1].shape == (3, 64) and batched[2].shape == (3,)
    assert len(set(np.asarray(batched[1]).sum(1).tolist())) == 3             # clouds with different numbers of pairs
    for i in range(3):
        for a, b in zip(batched, compiled(64, 1024)(Ds[i])):
            np.testing.assert_array_equal(np.asarray(a[i]), np.asarray(b))
    g = jax.jit(jax.grad(lambda Ds: jnp.sum(jax.vmap(total_persistence)(Ds))))(Ds)
    single = jax.jit(jax.grad(total_persistence))
    for i in range(3):
        np.testing.assert_array_equal(np.asarray(g[i]), np.asarray(single(Ds[i])))


def candidates(D):
    '''Number of candidate generators by the definition: witnesses w in the lune of uv with d(w, w0) >= d(u, v).'''
    n, count = len(D), 0
    for u in range(n):
        for v in range(u + 1, n):
            X = np.maximum(D[u], D[v])
            count += int(((X < D[u, v]) & (D[np.argmin(X)] >= D[u, v])).sum())
    return count


def test_overflow():
    D = ref_dist(cloud("gauss8", 30, 9))
    raw, D = candidates(D), jnp.asarray(D)
    G = int(jax_h1.h1_sizes(D)[1])                                 # those that pass the first test
    ref = bars_of(D)
    K = len(ref)
    assert K > 2 and K < G <= raw
    np.testing.assert_array_equal(bars_of(D, K, G), ref)                      # exact bounds are enough
    assert bool(compiled(K - 1, G)(D)[2])                                     # fewer pairs than K
    assert bool(compiled(K, G - 1)(D)[2])                                     # fewer generators than candidates



@pytest.mark.parametrize("kind", ["gauss2", "gauss8", "circle", "torus"])
def test_component_filter(kind, monkeypatch):
    # the first test and the component rule, which are used from FILTER_MIN_POINTS points on
    monkeypatch.setattr(_tuning, "FILTER_MIN_POINTS", 0)
    x = cloud(kind, 60, 3)
    D = jnp.asarray(ref_dist(x))
    K, G = (int(v) for v in jax_h1.h1_sizes(D))
    birth, death, mask, overflow = jax_h1.rips_h1_pairs(D, K, G)
    assert not bool(overflow) and int(mask.sum()) == K
    ours = np.stack((np.asarray(D[birth[:, 0], birth[:, 1]]), np.asarray(D[death[:, 0], death[:, 1]])), axis=1)
    np.testing.assert_allclose(ours[np.lexsort((ours[:, 1], ours[:, 0]))], gudhi_h1(x), rtol=1e-9, atol=1e-12)
    monkeypatch.setattr(_tuning, "FILTER_MIN_POINTS", 10 ** 9)
    assert G < int(jax_h1.h1_sizes(D)[1])                         # fewer candidates than without the test


def test_early_stop_and_max_rank():
    # a small max_rank sets the flag (late births or open classes), the wrapper then finds the
    # pairs of the whole filtration; a big circle and a small far circle give a late class
    from flashtda.jax import bounds
    rng = np.random.default_rng(3)
    t = rng.uniform(0, 2 * np.pi, 150)
    big = np.arange(150) % 3 > 0
    x = np.stack((np.cos(t), np.sin(t)), 1) * np.where(big, 10, 1)[:, None] + np.where(big, 0, 40)[:, None]
    x = x + 0.05 * rng.normal(size=x.shape)
    D = jnp.asarray(np.linalg.norm(x[:, None] - x[None], axis=-1))
    K, G = (int(v) for v in jax_h1.h1_sizes(D))
    full = jax_h1.rips_h1_pairs(D, max(K, 1), max(G, 1))
    E, cut = (int(v) for v in jax_h1.h1_extent(D))
    assert 0 < E <= cut
    assert bool(jax_h1.rips_h1_pairs(D, max(K, 1), max(G, 1), max(1, E // 2))[3])
    want = sorted(zip(np.asarray(full[0][full[2]]).tolist(), np.asarray(full[1][full[2]]).tolist()))
    for birth, death, mask, used in (bounds.rips_pairs_batch(D[None], None, 1), bounds.rips_h1_pairs_batch(D[None])):
        assert len(used) == 3 and used[2] < D.shape[0] * (D.shape[0] - 1) // 2
        ours = sorted(zip(np.asarray(birth[0][mask[0]]).tolist(), np.asarray(death[0][mask[0]]).tolist()))
        assert ours == want


@pytest.mark.skipif(jax.default_backend() == "cpu", reason="a cloud above the former limit of 5792 points needs a GPU")
def test_above_the_former_size_limit():
    # the ranks went through float32 before, which capped the kernel at 5792 points
    torch = pytest.importorskip("torch")
    from flashtda.torch import bars as torch_bars
    x = np.random.default_rng(0).normal(size=(1, 6000, 3)).astype(np.float32)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    D = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1).astype(np.float32)
    from flashtda.jax import bars
    b, d, m, _ = bars.rips_pairs(jnp.asarray(D), 1)
    tb, td, tm, _ = torch_bars.rips_pairs(torch.tensor(D).cuda(), 1)
    count = int(np.sum(np.asarray(m)))
    assert count == int(tm.sum()) and count > 0


@pytest.mark.parametrize("P", [5, 37, 96])
def test_dense_reduction_matches_the_rounds(P):
    from flashtda.jax import _f2
    rng = np.random.default_rng(P)
    G = 300
    bits = rng.random((G, P)) < 0.2
    bits[::9] = False                                              # zero columns
    W = (P + 31) // 32
    vecs = np.zeros((G, W), np.uint32)
    for k in range(P):
        vecs[:, k // 32] |= (bits[:, k].astype(np.uint32) << np.uint32(k % 32))
    rank = jnp.arange(1, G + 1, dtype=jnp.int32)
    want = _f2.reduce(jnp.asarray(vecs), rank, P)                  # the rounds (CPU)
    got = jax.jit(lambda v: _f2.reduce_dense(v, rank, P))(jnp.asarray(vecs))
    assert np.array_equal(np.asarray(want), np.asarray(got))


@pytest.mark.parametrize("kind", ["sphere", "gauss"])
@pytest.mark.parametrize("near", [2, 16])
def test_extent_is_the_last_birth(kind, near, monkeypatch):
    # near-antipodal edges of a sphere pass the nearest-neighbour test without being births; the
    # extent once stopped there (97% of the edges at 2048 points against 1.3% for the last birth).
    # A test on 2 neighbours lets many edges pass at this size
    from flashtda.jax import _tuning, h1
    monkeypatch.setattr(_tuning, "BIRTH_NEAR", near)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((400, 3 if kind == "sphere" else 8))
    if kind == "sphere":
        x = x / np.linalg.norm(x, axis=1, keepdims=True) + 0.01 * rng.standard_normal(x.shape)
    D = jnp.asarray(np.linalg.norm(x[:, None] - x[None], axis=-1), jnp.float32)
    crit = h1._lunes(D, 0)[7]                                      # births over all ranks, a mask over 0..m
    assert int(h1.h1_extent(D)[0]) == int(jnp.max(jnp.nonzero(crit)[0]))


def test_static_kernel_with_limits():
    # max_kept and max_rows (from calibrate_limits) give the pairs of the kernel without them,
    # inside jit, and set overflow when one of them is too small
    from flashtda.jax import bounds, static
    rng = np.random.default_rng(11)
    x = rng.standard_normal((3, 300, 4)).astype(np.float32)
    D = jnp.asarray(np.linalg.norm(x[:, :, None] - x[:, None], axis=-1))
    P, G = bounds.calibrate_bounds(D)
    limits = bounds.calibrate_limits(D, (P, G))
    plain = jax.jit(jax.vmap(lambda d: static.rips_pairs(d, 1, P, G)))(D)
    tight = jax.jit(jax.vmap(lambda d: static.rips_pairs(d, 1, P, G, **limits)))(D)
    assert not bool(jnp.any(plain[3])) and not bool(jnp.any(tight[3]))
    for a, b in zip(plain[:3], tight[:3]):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    _, _, _, kept, rows = jax_h1.h1_tables(D[0], G)
    for name, value in (("max_kept", int(kept)), ("max_rows", int(rows))):
        small = dict(limits, **{name: value - 1})
        assert bool(jax.jit(lambda d: static.rips_pairs(d, 1, P, G, **small))(D[0])[3])


@pytest.mark.parametrize("width", [2, 64])
def test_lists_give_the_same_pairs(width, monkeypatch):
    # labels and generators as lists of coordinates against packed bits in the staged wrapper;
    # width 2 overflows and repeats with wider lists
    from flashtda.jax import bounds
    for kinds, n in ((["gauss8", "clusters", "torus"], 90), (["gauss2", "circle"], 160)):
        D = jnp.stack([jnp.asarray(np.linalg.norm(x[:, None] - x[None], axis=-1)) for x in (cloud(k, n, 20 + i) for i, k in enumerate(kinds))])
        packed = bounds.rips_pairs_batch(D, None, 1)
        monkeypatch.setattr(_tuning, "PACKED_MAX_BYTES", 0)
        monkeypatch.setattr(_tuning, "LIST_GAIN", 0)
        monkeypatch.setattr(_tuning, "LIST_WIDTH", width)
        lists = bounds.rips_pairs_batch(D, None, 1)
        monkeypatch.undo()
        assert int(packed[2].sum()) > 0 and packed[3] == lists[3]
        assert all(bool(jnp.array_equal(a, b)) for a, b in zip(packed[:3], lists[:3]))


def test_lists_are_chosen_when_packed_bits_exceed_the_budget(monkeypatch):
    from flashtda.jax import _f2
    monkeypatch.setattr(_tuning, "PACKED_MAX_BYTES", 0)
    assert _f2.list_width(1 << 20, 10) == _tuning.LIST_WIDTH        # wide vectors: lists
    assert _f2.list_width(64, 10) is None                           # two words: packed bits
    monkeypatch.setattr(_tuning, "PACKED_MAX_BYTES", None)
    assert _f2.list_width(1 << 20, 10) is None                      # within the budget: packed bits
