'''Cubical persistence (JAX) against the PyTorch kernels and Gudhi.'''
import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")
import jax.numpy as jnp  # noqa: E402

from flashtda.jax.cubical import cubical_bars, cubical_pairs  # noqa: E402
from flashtda.torch import cubical as torch_cubical  # noqa: E402
from test_cubical_torch import gudhi_bars, gudhi_with_infinite, images, infinite_regions  # noqa: E402


def _pairs(result, i, image, values=False):
    '''The pairs of image i sorted: (birth pixel, death pixel), or their values (with equal values the pixels are free).'''
    birth, death, mask = (np.asarray(x[i]) for x in result[:3])
    rows = np.stack((birth[mask], death[mask]), 1)
    rows = image.reshape(-1)[rows] if values else rows
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]


@pytest.mark.parametrize("shape", [(5, 7), (24, 17), (4, 5, 6)])
@pytest.mark.parametrize("kind", ["float", "ties", "smooth"])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_equals_pytorch_and_gudhi(shape, kind, construction):
    I = images(kind, shape, np.random.default_rng(sum(shape) + len(kind))).astype(np.float32)
    for dim in (0, len(shape) - 1):
        want = torch_cubical.cubical_pairs(torch.tensor(I), dim, construction)
        got = jax.vmap(lambda x: cubical_pairs(x, dim, construction))(jnp.asarray(I))
        assert np.array_equal(want[3].numpy(), np.asarray(got[3]))
        for i in range(len(I)):                                    # the same pairs; the backends list them in different orders and lengths
            assert np.array_equal(_pairs(want, i, I[i], kind == "ties"), _pairs(got, i, I[i], kind == "ties"))
        f = I[0].reshape(-1)
        m = np.asarray(got[2][0])
        bars = np.stack((f[np.asarray(got[0][0])[m]], f[np.asarray(got[1][0])[m]]), 1).reshape(-1, 2).astype(np.float64)
        bars = bars[np.lexsort((bars[:, 1], bars[:, 0]))]
        ref = gudhi_bars(I[0].astype(np.float64), construction, dim)[0]
        assert bars.shape == ref.shape and np.allclose(bars, ref, atol=1e-6)


def test_jit_and_grad():
    x = jnp.asarray(np.random.default_rng(0).random((16, 16)))
    loss = jax.jit(jax.grad(lambda x: jnp.sum(jnp.where(cubical_bars(x, 1)[1], cubical_bars(x, 1)[0][:, 1] - cubical_bars(x, 1)[0][:, 0], 0.0))))
    g = loss(x)
    assert bool(jnp.all(jnp.isfinite(g))) and int(jnp.sum(g != 0)) > 0


def test_large_image_equals_pytorch():
    # the running minimum along chains once used an offset per chain that overflowed int32
    # from about 46k pixels (384 x 384: 4836 of 16473 bars)
    I = np.random.default_rng(3).random((1, 384, 384)).astype(np.float32)
    want = torch_cubical.cubical_pairs(torch.tensor(I), 0)
    got = jax.jit(jax.vmap(lambda x: cubical_pairs(x, 0)))(jnp.asarray(I))
    assert np.array_equal(_pairs(want, 0, I[0]), _pairs(got, 0, I[0]))


@pytest.mark.parametrize("kind", ["float", "ties"])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_middle_degree_of_a_volume(kind, construction):
    # degree 1 of a volume by the JAX clique kernel on the 26-neighbour voxel graph (T) and its dual
    # (V): the bars of Gudhi, with a gradient; for a concrete volume
    volume = images(kind, (6, 7, 8), np.random.default_rng(len(kind)), B=1)[0].astype(np.float32)
    bars, mask = cubical_bars(jnp.asarray(volume), 1, construction)
    got = np.asarray(bars)[np.asarray(mask)].astype(np.float64)
    want = gudhi_bars(volume.astype(np.float64), construction, 1)[0]
    assert got.shape == want.shape and np.allclose(got[np.lexsort((got[:, 1], got[:, 0]))], want)
    pairs = cubical_pairs(jnp.asarray(volume), 1, construction)
    grad = jax.grad(lambda v: jnp.sum(jnp.where(pairs[2], v.reshape(-1)[pairs[1]] - v.reshape(-1)[pairs[0]], 0.0)))(jnp.asarray(volume))
    assert bool(jnp.all(jnp.isfinite(grad))) and float(jnp.abs(grad).sum()) > 0


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_pairs_from_the_pytorch_kernel(dim):
    volume = images("float", (6, 7, 8), np.random.default_rng(dim), B=1)[0].astype(np.float32)
    want, wm = cubical_bars(jnp.asarray(volume), dim)
    got, gm = cubical_bars(jnp.asarray(volume), dim, kernel="torch")
    length = lambda b, m: np.sort(np.asarray(b[:, 1] - b[:, 0])[np.asarray(m)])
    assert np.allclose(length(got, gm), length(want, wm))


@pytest.mark.parametrize("construction", ["T", "V"])
@pytest.mark.parametrize("kind", ["float", "ties"])
def test_middle_degree_compiled_with_static_bounds(kind, construction):
    # the grid-specific kernel of static shapes under jit and vmap: the bars of Gudhi, a gradient, and the overflow flag
    from flashtda.jax import bounds, static
    volumes = images(kind, (6, 7, 8), np.random.default_rng(len(kind) + 3), B=3).astype(np.float32)
    limits = bounds.calibrate_volumes(jnp.asarray(volumes), construction)
    bars, mask, overflow = jax.jit(jax.vmap(lambda v: static.volume_h1_bars(v, **limits)))(jnp.asarray(volumes))
    assert not bool(jnp.any(overflow))
    for i in range(3):
        got = np.asarray(bars[i])[np.asarray(mask[i])].astype(np.float64)
        want = gudhi_bars(volumes[i].astype(np.float64), construction, 1)[0]
        assert got.shape == want.shape and np.allclose(got[np.lexsort((got[:, 1], got[:, 0]))], want)
    grad = jax.grad(lambda x: jnp.sum(jax.vmap(lambda v: static.volume_h1_bars(v, **limits)[0])(x)))(jnp.asarray(volumes))
    assert bool(jnp.all(jnp.isfinite(grad))) and float(jnp.abs(grad).sum()) > 0
    tight = dict(limits, max_generators=4)
    assert bool(jnp.any(jax.jit(jax.vmap(lambda v: static.volume_h1_bars(v, **tight)))(jnp.asarray(volumes))[2]))


@pytest.mark.parametrize("shape", [(3, 4, 5), (7, 2, 6), (1, 5, 5)])
def test_tables_in_the_program_equal_numpy(shape):
    # the index tables are computed in the program (no constants of the size of the grid); the same as with NumPy
    from flashtda.jax import cubical
    n = int(np.prod(shape))
    index = np.pad(np.arange(n).reshape(shape), 1, constant_values=-1)
    nb = np.stack([index[tuple(slice(1 + d, 1 + d + s) for d, s in zip(o, shape))].reshape(-1) for o in cubical._OFFSETS], axis=1)
    v, j = np.nonzero(nb[:, 13:] >= 0)
    eid = np.full((n, 13), -1); eid[v, j] = np.arange(len(v))
    want = (nb, v, j + 13, np.stack((v, nb[v, j + 13]), axis=1), eid)
    assert all(np.array_equal(np.asarray(a), b) for a, b in zip(cubical._grid(shape), want))
    for s in (shape, shape[1:]):
        for corners in (True, False):
            assert np.array_equal(np.asarray(cubical._edges(s, corners)), cubical.grid_edges(s, corners))
        coords = np.stack(np.meshgrid(*[np.arange(k + 2) for k in s], indexing="ij"), axis=-1).reshape(-1, len(s)) - 1
        inside = np.all((coords >= 0) & (coords < np.array(s)), axis=1)
        original = np.where(inside, np.ravel_multi_index(tuple(np.clip(coords, 0, np.array(s) - 1).T), s), 0)
        got = cubical._inner(s)
        assert np.array_equal(np.asarray(got[0]), original) and np.array_equal(np.asarray(got[1]), inside)


@pytest.mark.parametrize("shape", [(16, 13), (6, 7, 8)])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_minus_infinity(shape, construction):
    # pixels at -inf: the pairs of PyTorch (which has Gudhi's bars, tests/test_cubical_torch.py) in every degree
    rng = np.random.default_rng(len(shape))
    I = images("float", shape, rng, B=1).astype(np.float32)
    I[rng.random(I.shape) < 0.05] = -np.inf
    for dim in range(len(shape)):
        want = torch_cubical.cubical_pairs(torch.tensor(I), dim, construction)
        got = [x[None] for x in cubical_pairs(jnp.asarray(I[0]), dim, construction)]
        assert np.array_equal(_pairs(want, 0, I[0], True), _pairs(got, 0, I[0], True))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("shape", [(24, 17), (6, 7, 8)])
def test_half_precision_input(dtype, shape):
    # bf16 / fp16 images: the pairs of their values, bars in the input's dtype
    x = jnp.asarray(images("smooth", shape, np.random.default_rng(1), B=1)[0]).astype(dtype)
    for construction in "TV":
        for dim in range(len(shape)):
            got, want = cubical_pairs(x, dim, construction), cubical_pairs(x.astype(jnp.float32), dim, construction)
            assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(got, want))
            bars, mask = cubical_bars(x, dim, construction)
            assert bars.dtype == dtype


@pytest.mark.parametrize("shape", [(16, 13), (6, 7, 8)])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_nan_is_infinite(shape, construction):
    # NaN pixels are +inf (user, 2026-12-07): the same pairs and bars; no gradient at them, a finite one elsewhere
    rng = np.random.default_rng(len(shape) + 1)
    I = images("float", shape, rng, B=1)[0].astype(np.float32)
    where = rng.random(I.shape) < 0.05
    nan, inf = (jnp.asarray(np.where(where, v, I).astype(np.float32)) for v in (np.nan, np.inf))
    for dim in range(len(shape)):
        got, want = cubical_pairs(nan, dim, construction), cubical_pairs(inf, dim, construction)
        assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(got, want))
        bars, mask = cubical_bars(nan, dim, construction)
        assert np.array_equal(np.asarray(bars), np.asarray(cubical_bars(inf, dim, construction)[0]))
        finite = np.asarray(mask) & np.isfinite(np.asarray(bars)).all(-1)
        g = np.asarray(jax.grad(lambda v: jnp.sum(jnp.where(finite, (lambda b: b[:, 1] - b[:, 0])(cubical_bars(v, dim, construction)[0]), 0.0)))(nan))
        assert np.isfinite(g).all() and not g[where].any() and g.any()


@pytest.mark.parametrize("shape", [(30, 25), (12, 10, 9)])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_classes_that_die_at_infinite_pixels(shape, construction):
    # as `test_cubical_torch.test_classes_that_die_at_infinite_pixels`, with the JAX kernels
    x = infinite_regions(shape, np.random.default_rng(sum(shape)))
    for dim in range(len(shape)):
        for i in range(len(x)):
            bars, mask = cubical_bars(jnp.asarray(x[i], jnp.float32), dim, construction, kernel="jax")
            got = np.asarray(bars, np.float64)[np.asarray(mask)]
            want = gudhi_with_infinite(np.where(np.isnan(x[i]), np.inf, x[i]), construction, dim)
            assert np.array_equal(got[np.lexsort((got[:, 1], got[:, 0]))], want)
