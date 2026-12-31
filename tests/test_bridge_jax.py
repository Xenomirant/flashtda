'''The hand-over between JAX and the PyTorch kernels (`flashtda.jax._bridge`): its failure modes.'''
import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")
import jax.numpy as jnp  # noqa: E402

from flashtda.jax import _bridge, bars, clique, cubical, sparse, sparse_rips  # noqa: E402

GPU = [d for d in jax.devices() if d.platform == "gpu"]


def cloud(n, seed, d=3):
    return np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)


def calls(device):
    '''Every bridged call on arrays placed on `device`, with what it returns.'''
    x = jax.device_put(jnp.asarray(cloud(120, 0)), device)
    D = jnp.linalg.norm(x[:, None] - x[None], axis=-1)[None]
    volume = jax.device_put(jnp.asarray(np.random.default_rng(1).random((12, 11, 10), dtype=np.float32)), device)
    edges, values = graph(x)
    return [
        (D, lambda: bars.rips_pairs(D, 1, kernel="torch")),
        (values, lambda: sparse.h0_pairs(edges, values, jax.device_put(jnp.zeros(x.shape[0], values.dtype), device), kernel="torch")),
        (values, lambda: clique.h1_pairs(edges[None], values[None], x.shape[0], kernel="torch")),
        (volume, lambda: cubical.cubical_pairs(volume, 1, "V", kernel="torch")),
        (x, lambda: sparse_rips.sparse_rips_pairs(x, 1, 0.5)),
        (x, lambda: sparse_rips.radius_pairs(x, 1.0, 1)),
    ]


def graph(x, r=1.0):
    '''The edges of length at most r of the cloud x, in a fixed order, with their lengths.'''
    n = x.shape[0]
    i, j = np.triu_indices(n, 1)
    keep = np.flatnonzero(np.linalg.norm(np.array(x)[i] - np.array(x)[j], axis=1) <= r)
    edges = jax.device_put(jnp.asarray(np.stack((i[keep], j[keep]), 1), jnp.int32), next(iter(x.devices())))
    return edges, jnp.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)


def bar_set(values, birth, death, mask, vertex=None):
    '''The bars of the pairs as a sorted array (birth value, death value), lengths above zero.'''
    values, birth, death, mask = (np.array(a).reshape(-1) for a in (values, birth, death, mask))
    b = vertex[birth] if vertex is not None else values[birth]
    bars = np.stack((b, values[death]), 1)[mask & (values[death] > (vertex[birth] if vertex is not None else values[birth]))]
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("ties", [False, True])
def test_graph_routes_equal_the_jax_kernels(seed, ties):
    x = jnp.asarray(cloud(150, seed, d=2))
    if ties:
        x = jnp.round(x * 4) / 4                                   # many equal lengths
    edges, values = graph(x, 0.8)
    zero = jnp.zeros(x.shape[0], values.dtype)
    h0 = [sparse.h0_pairs(edges, values, zero, kernel=k) for k in ("jax", "torch")]
    assert np.array_equal(*(bar_set(values, b, d, m, np.array(zero)) for b, d, m, _ in h0))
    assert np.array_equal(*(np.array(e) for *_, e in h0))
    h1 = [clique.h1_pairs(edges[None], values[None], x.shape[0], kernel=k) for k in ("jax", "torch")]
    assert np.array_equal(*(bar_set(values, b, d, m) for b, d, m, _ in h1))


def arrays(out):
    return [a for a in jax.tree_util.tree_leaves(out) if isinstance(a, jax.Array)]


@pytest.mark.parametrize("device", jax.devices()[:1] + GPU[1:2])
def test_input_untouched_and_pairs_where_the_input_is(device):
    # PyTorch sees JAX's buffer without a copy, so it must not write to it; the pairs come back on the input's device
    # (not through the host, and not on the first GPU when the input is on another)
    for given, call in calls(device):
        before = np.array(given)
        out = call()
        assert np.array_equal(np.array(given), before)
        assert all(a.devices() == {device} for a in arrays(out))


def test_same_pairs_on_every_gpu():
    if len(GPU) < 2:
        pytest.skip("needs two GPUs")
    for k, ((_, one), (_, two)) in enumerate(zip(calls(GPU[0]), calls(GPU[1]))):
        for i, (a, b) in enumerate(zip(arrays(one()), arrays(two()))):
            a, b = np.array(a), np.array(b)
            assert np.array_equal(a, b), (k, i, a.shape, b.shape, np.flatnonzero(a.reshape(-1) != b.reshape(-1))[:10])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="stream order is a GPU matter")
def test_stream_order_both_ways():
    # the consumer must wait for the producer's work, which is still running when the array is handed over
    g = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(5):
        a = torch.randn(4096, 4096, device="cuda", generator=g) / 64
        t = a @ a @ a @ a
        got = _bridge.to_jax(t)
        assert np.array_equal(np.array(got), (a @ a @ a @ a).cpu().numpy())
        y = jax.random.normal(jax.random.key(0), (4096, 4096)) / 64
        z = y @ y @ y @ y
        assert np.array_equal(_bridge.to_torch(z, "test").cpu().numpy(), np.array(y @ y @ y @ y))


def test_dtypes_of_indices_and_masks():
    i64 = _bridge.to_jax(torch.arange(5))
    assert i64.dtype == (jnp.int64 if jax.config.jax_enable_x64 else jnp.int32)
    assert _bridge.to_jax(torch.tensor([True, False])).dtype == jnp.bool_


def test_traced_input_is_refused():
    with pytest.raises(TypeError, match="outside jit"):
        jax.jit(lambda D: bars.rips_pairs(D, 1, kernel="torch").birth)(jnp.zeros((1, 4, 4)))


def test_out_of_memory_says_why(monkeypatch):
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    with pytest.raises(torch.OutOfMemoryError, match="XLA_PYTHON_CLIENT_PREALLOCATE"):
        with _bridge.room():
            raise torch.OutOfMemoryError("CUDA out of memory")


def test_array_in_transit_to_another_gpu():
    # JAX's export waits for computations, not for a transfer in flight: PyTorch read an array just moved to the second
    # GPU before it arrived (22 of 40 hand-overs before the wait in `to_torch`)
    if len(GPU) < 2:
        pytest.skip("needs two GPUs")
    ones = jnp.ones((4096, 64))
    for rep in range(20):
        a = jax.device_put(jax.random.normal(jax.random.key(rep), (4096, 4096)) @ ones, GPU[1])
        assert np.array_equal(_bridge.to_torch(a, "test").cpu().numpy(), np.array(a))


@pytest.mark.auto_route
def test_auto_routes_to_torch_outside_jit_and_to_jax_inside(monkeypatch):
    # kernel="auto" (`_bridge.route`): the PyTorch kernels on concrete arrays, the JAX kernels on traced ones
    image = jnp.asarray(np.random.default_rng(2).random((14, 13), dtype=np.float32))
    used = []
    real = cubical._torch_pairs
    monkeypatch.setattr(cubical, "_torch_pairs", lambda *a: used.append(1) or real(*a))
    auto = cubical.cubical_pairs(image, 0, "T", kernel="auto")
    assert used
    want = cubical.cubical_pairs(image, 0, "T", kernel="jax")
    used.clear()
    traced = jax.jit(lambda im: cubical.cubical_bars(im, 0, "T", kernel="auto")[0].sum())(image)
    assert not used and np.isclose(float(traced), float(cubical.cubical_bars(image, 0, "T")[0].sum()))
    for got, ref in ((auto, want),):
        f = np.asarray(image).reshape(-1)
        bars = lambda p: np.sort(f[np.asarray(p[1])[np.asarray(p[2])]] - f[np.asarray(p[0])[np.asarray(p[2])]])
        assert np.allclose(bars(got), bars(ref))
    with pytest.raises(ValueError):
        cubical.cubical_pairs(image, 0, kernel="cuda")


@pytest.mark.parametrize("shape,dim,construction", [((3, 17, 15), 0, "T"), ((3, 17, 15), 1, "V"), ((2, 9, 8, 10), 1, "V"),
                                                    ((2, 9, 8, 10), 1, "T"), ((2, 9, 8, 10), 2, "T")])
def test_batch_through_one_hand_over(shape, dim, construction):
    # `cubical_pairs_batch` / `cubical_bars_batch`: the bars of every image of the batch, and gradients in JAX
    x = jnp.asarray(np.random.default_rng(len(shape) + dim).random(shape, dtype=np.float32))
    bars, mask = cubical.cubical_bars_batch(x, dim, construction)
    for i in range(shape[0]):
        one, m = cubical.cubical_bars(x[i], dim, construction, kernel="torch")
        a, b = np.asarray(bars[i])[np.asarray(mask[i])], np.asarray(one)[np.asarray(m)]
        assert a.shape == b.shape and np.allclose(a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])])
    grad = jax.grad(lambda v: cubical.cubical_bars_batch(v, dim, construction)[0][..., 1].sum())(x)
    assert np.isfinite(np.asarray(grad)).all() and float(jnp.abs(grad).sum()) > 0


@pytest.mark.auto_route
def test_the_default_is_auto(monkeypatch):
    # user, 2026-12-08: the routes whose work follows the data take the PyTorch kernels by default where they can run;
    # clouds keep the JAX kernels (on batches of small clouds they are 2 to 2.7 times faster, docs/contract.md)
    import inspect
    for f in (cubical.cubical_pairs, cubical.cubical_bars, clique.h1_pairs, sparse.h0_pairs):
        assert inspect.signature(f).parameters["kernel"].default == "auto", f.__qualname__
    for f in (bars.rips_pairs, bars.rips_bars, bars.cloud_bars):
        assert inspect.signature(f).parameters["kernel"].default == "jax", f.__qualname__
    used = []
    real = cubical._torch_pairs
    monkeypatch.setattr(cubical, "_torch_pairs", lambda *a: used.append(1) or real(*a))
    cubical.cubical_pairs(jnp.asarray(np.random.default_rng(4).random((9, 8, 10), dtype=np.float32)), 1)
    assert used


@pytest.mark.skipif(not GPU, reason="the points route runs on CUDA (with CuPy)")
@pytest.mark.parametrize("case", ["plain", "nan", "threshold", "ties"])
def test_degree_0_of_clouds_from_the_points(case):
    # kernel="torch" hands the points to `flashtda.torch.bars._h0_pairs_of_points` (no n x n matrix, 2026-12-08):
    # the bars and the classes that never die as the JAX kernel's (the bars are then the same JAX code)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(3, 300, 4)).astype(np.float32)
    if case == "nan":
        x[0, 5, 1] = x[2, 0, 0] = np.nan
    if case == "ties":
        x = np.round(x * 2) / 2
    threshold = 0.5 if case == "threshold" else None
    x = jax.device_put(jnp.asarray(x), GPU[0])
    got, want = (bars.cloud_bars(x, 0, threshold=threshold, essential=-1.0, kernel=k) for k in ("torch", "jax"))
    for i in range(x.shape[0]):
        rows = [np.array(b[i])[np.array(m[i])] for b, m in (got, want)]
        rows = [r[np.lexsort((r[:, 0], r[:, 1]))] for r in rows]
        assert rows[0].shape == rows[1].shape and np.allclose(*rows, atol=1e-6)
