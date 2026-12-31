"""Independent oracle for the experimental geometry loss and its frozen-weight gradient."""
import numpy as np
import pytest


def distances(x):
    sq = ((x[:, :, None]-x[:, None])**2).sum(-1)
    return sq/(sq.mean(axis=(1, 2), keepdims=True)+1.e-8)


def weights(d, width):
    out = np.zeros_like(d)
    for i in range(d.shape[1]):
        for j in range(i):
            first = np.minimum.reduce([np.maximum(d[:, i, k], d[:, k, j])
                                       for k in range(d.shape[1]) if k not in (i, j)])
            out[:, i, j] = out[:, j, i] = 1./(1.+np.exp((d[:, i, j]-first)/width))
    return out


def oracle(x, y, width):
    x, y = x.astype(float), y.astype(float)
    w = weights(distances(x), width)+weights(distances(y), width)

    def loss(a, b):
        return (w*(distances(a)-distances(b))**2).sum()/w.sum()

    gradients = []
    for coords in (x, y):
        g = np.zeros_like(coords)
        for idx in np.ndindex(g.shape):
            old = coords[idx]
            coords[idx] = old+1.e-5
            plus = loss(x, y)
            coords[idx] = old-1.e-5
            minus = loss(x, y)
            coords[idx] = old
            g[idx] = (plus-minus)/2.e-5
        gradients.append(g)
    return loss(x, y), *gradients


def runner(name):
    if name == "jax":
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        from flashtda.jax.geometry import lune_loss
        step = jax.jit(jax.value_and_grad(lune_loss, argnums=(0, 1)), static_argnames=("width",))

        def run(x, y, dtype, width):
            a, b = (jnp.asarray(z, getattr(jnp, dtype)) for z in (x, y))
            v, (dx, dy) = step(a, b, width=width)
            assert dx.dtype == a.dtype and dy.dtype == b.dtype
            return [np.asarray(t, dtype=np.float32) for t in (v, dx, dy)]
    else:
        torch = pytest.importorskip("torch")
        from flashtda.torch.geometry import lune_loss
        if name == "cuda" and not torch.cuda.is_available():
            pytest.skip("requires CUDA")

        def run(x, y, dtype, width):
            a, b = (torch.tensor(z, device=name, dtype=getattr(torch, dtype), requires_grad=True) for z in (x, y))
            with torch.autocast(name, dtype=torch.bfloat16, enabled=dtype == "bfloat16"):
                v = lune_loss(a, b, width=width)
            dx, dy = torch.autograd.grad(v, (a, b))
            assert dx.dtype == a.dtype and dy.dtype == b.dtype
            return [t.detach().float().cpu().numpy() for t in (v, dx, dy)]
    return run


@pytest.mark.parametrize("name", ["cpu", "cuda", "jax"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_lune_loss(name, dtype):
    run = runner(name)
    # All coordinates are exactly representable in BF16. Include duplicates and a tie.
    x = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 0], [0, 0], [1, 3], [1, 2]]])
    y = np.random.default_rng(5).integers(-4, 4, size=(2, 4, 3))
    expected = oracle(x, y, .08)
    actual = run(x, y, dtype, .08)
    p = [2, 3, 1, 0]
    shuffled = run(x[:, p], y[:, p], dtype, .08)
    for k, (a, e) in enumerate(zip(actual, expected)):
        np.testing.assert_allclose(a, e, rtol=.005 if dtype == "bfloat16" else 2e-5, atol=2.e-6)
        np.testing.assert_allclose(shuffled[k], a[:, p] if k else a, rtol=.005, atol=2.e-6)


@pytest.mark.parametrize("name", ["cpu", "cuda", "jax"])
def test_lune_invariants(name):
    run = runner(name)
    x = np.random.default_rng(7).normal(size=(2, 7, 3))
    for a, b in [(x, 2*x+3), (0*x, 0*x)]:
        v, da, db = run(a, b, "float32", .02)
        assert v < 1e-10 and np.max(abs(da)) < 1e-5 and np.max(abs(db)) < 1e-5
    for width in (0., 1.e-60, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="width"):
            run(x, x, "float32", width)
    with pytest.raises(ValueError, match="aligned"):
        run(x, x[:, :-1], "float32", .02)


def test_cuda_lune_tiles():
    torch = pytest.importorskip("torch")
    from flashtda.torch import _compiled
    from flashtda.torch.geometry import _weights
    if not torch.cuda.is_available() or not _compiled.available(torch.device("cuda")):
        pytest.skip("requires built kernels")
    for n in [3, 15, 16, 17, 31, 64, 65, 127, 128]:
        x = torch.randn(3, n, 10, generator=torch.Generator().manual_seed(n))
        d = torch.cdist(x, x).transpose(1, 2)
        d = ((d+d.transpose(1, 2))*.125).transpose(1, 2)
        expected = _weights(d, .02)
        actual = _compiled.soft_lune(d.cuda(), .02)
        torch.testing.assert_close(actual.cpu(), expected, atol=2.e-6, rtol=1.e-5)
