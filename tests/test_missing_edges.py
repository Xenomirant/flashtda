"""Finite Rips bars and gradients with missing edges, padding and large half-precision weights."""
import numpy as np
import pytest


@pytest.fixture(params=["torch", "torch-cuda", "jax", "jax-jit"])
def route(request):
    if request.param.startswith("torch"):
        torch = pytest.importorskip("torch")
        if request.param == "torch-cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA only")
    else:
        pytest.importorskip("jax")
    return request.param


def evaluate(route, data, dim, dtype, *, points=False, cap=None):
    """Differentiate summed deaths in H0 (births fixed at zero), summed lengths otherwise."""
    name = "cloud_bars" if points else "rips_bars"
    if route.startswith("torch"):
        import torch
        from flashtda.torch import bars
        device = "cuda" if route == "torch-cuda" else "cpu"
        x = torch.tensor(data, dtype=getattr(torch, dtype), device=device, requires_grad=True)
        b, m = getattr(bars, name)(x, dim, essential=cap)
        loss = b[..., 1].float().sum() - (b[..., 0].float().sum() if dim else 0)
        g, = torch.autograd.grad(loss, x)
        assert g.dtype == x.dtype
        return b.detach().float().cpu().numpy(), m.cpu().numpy(), g.float().cpu().numpy()

    import jax
    import jax.numpy as jnp
    from flashtda.jax import bars, static

    def loss(x):
        if route == "jax-jit":
            b, m, overflow = getattr(static, name)(x, dim, 16, 128)
        else:
            b, m = getattr(bars, name)(x, dim, essential=cap)
            overflow = False
        b = b.astype(jnp.float32)
        return b[..., 1].sum() - (b[..., 0].sum() if dim else 0), (b, m, overflow)

    step = jax.grad(loss, has_aux=True)
    if route == "jax-jit":
        step = jax.jit(jax.vmap(step))
    x = jnp.asarray(data, dtype=getattr(jnp, dtype))
    g, (b, m, overflow) = step(x)
    assert g.dtype == x.dtype and not np.any(overflow)
    return np.asarray(b), np.asarray(m), np.asarray(g, dtype=np.float32)


def check(b, mask, expected):
    assert not b[~mask].any()
    for rows, active, want in zip(b, mask, expected, strict=True):
        assert sorted(rows[active].tolist()) == sorted(want)


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_missing_and_finite_deaths_in_one_batch(route, dim):
    # One edge and an isolated vertex, a square, or an octahedron. Filling the
    # missing edges kills the surviving class at the first such edge.
    n = 3 if dim == 0 else 2 * (dim + 1)
    D = np.ones((3, n, n), dtype=np.float32)
    D[:, np.arange(n), np.arange(n)] = 0
    missing = [(0, 2), (1, 2)] if not dim else [(i, i + 1) for i in range(0, n, 2)]
    for k, (i, j) in enumerate(missing):
        D[:, i, j] = D[:, j, i] = [3 + k, np.nan, np.inf]
    grad = np.zeros_like(D)
    i, j = missing[0]
    grad[0, i, j] = 1
    if dim:
        D[:, 0, 2] = D[:, 2, 0] = 2  # unique last edge of the cycle or shell
        grad[0, 0, 2] = -1
        expected = [[[2, 3]], [], []]
    else:
        grad[:, 0, 1] = 1
        expected = [[[0, 1], [0, 3]], [[0, 1]], [[0, 1]]]
    b, m, g = evaluate(route, D, dim, "bfloat16")
    check(b, m, expected)
    np.testing.assert_array_equal(g, grad)


def test_bf16_h0_padding_preserves_translation_and_gradient(route):
    x = np.array([[[2], [3], [np.nan]], [[0], [1], [np.nan]], [[np.nan]] * 3])
    b, m, g = evaluate(route, x, 0, "bfloat16", points=True)
    check(b, m, [[[0, 1]], [[0, 1]], []])
    np.testing.assert_array_equal(g[..., 0], [[-1, 1, 0], [-1, 1, 0], [0, 0, 0]])


@pytest.mark.parametrize("dtype,large", [("float16", 65504), ("bfloat16", 2.**127)])
def test_disconnected_graphs_of_different_scales(route, dtype, large):
    # A large value in one graph must not change another graph's forest.
    weights = [1, 32768, large]
    D = np.full((3, 33, 33), np.inf, np.float32)
    D[:, np.arange(33), np.arange(33)] = 0
    D[:, 0, 1] = D[:, 1, 0] = weights
    grad = np.zeros_like(D)
    grad[:, 0, 1] = 1
    b, m, g = evaluate(route, D, 0, dtype)
    check(b, m, [[[0, w]] for w in weights])
    np.testing.assert_array_equal(g, grad)
    if route != "jax-jit":  # static reports finite deaths only
        b, m, g = evaluate(route, D, 0, dtype, cap=8)
        check(b, m, [[[0, w]] + [[0, 8]] * 31 for w in weights])
        np.testing.assert_array_equal(g, grad)
