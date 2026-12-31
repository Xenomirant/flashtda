"""Tiny BF16 cycles next to an ordinary point and a shared offset."""
import numpy as np
import pytest

from _reference import offset_cycle


def cycle():
    x, lengths, gradient = offset_cycle(200)
    scale = 2.**-116
    x[:, :2] *= scale
    x = np.vstack((x, np.zeros((1, x.shape[1]))))
    x[4, :3] = [1., 1., 32768.]
    return x[None], lengths * scale, np.pad(gradient, ((0, 1), (0, 0)))[None]


def check(b, g):
    _, lengths, gradient = cycle()
    np.testing.assert_allclose(b, lengths[None], rtol=2e-6, atol=0)
    np.testing.assert_allclose(g * 512., gradient, rtol=.005, atol=.002)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_wide_scale_torch(device):
    torch = pytest.importorskip("torch")
    from flashtda.torch import bars, summaries
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    x = torch.tensor(cycle()[0], device=device, dtype=torch.bfloat16, requires_grad=True)
    b, m = bars.cloud_bars(x, 1)
    g, = torch.autograd.grad(summaries.total_persistence(b, m).sum() / 512., x)
    check(b[m].detach().cpu().numpy(), g.float().cpu().numpy())


@pytest.mark.parametrize("compiled", [False, True])
def test_wide_scale_jax(compiled):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from flashtda.jax import bars, static, summaries

    def loss(x):
        if compiled:
            b, m, failed = jax.vmap(lambda z: static.cloud_bars(z, 1, 8, 32))(x)
            m = m & ~failed[:, None]
        else:
            b, m = bars.cloud_bars(x, 1)
        return summaries.total_persistence(b, m).sum() / 512., (b, m)

    step = jax.value_and_grad(loss, has_aux=True)
    if compiled:
        step = jax.jit(step)
    (_, (b, m)), g = step(jnp.asarray(cycle()[0], dtype=jnp.bfloat16))
    check(np.asarray(b[m]), np.asarray(g.astype(jnp.float32)))


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_positive_only(backend):
    data = [[[2., 2.], [3., 4.], [0., 0.]]]
    valid = [[True, True, False]]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from flashtda.torch.summaries import total_persistence

        def evaluate(**kw):
            x = torch.tensor(data, requires_grad=True)
            y = total_persistence(x, torch.tensor(valid), **kw).sum()
            return y.item(), torch.autograd.grad(y, x)[0].numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        from flashtda.jax.summaries import total_persistence

        def evaluate(**kw):
            return jax.jit(jax.value_and_grad(lambda x: total_persistence(x, jnp.array(valid), **kw).sum()))(jnp.array(data))

    for kw, tie, slope in [({}, 1, 1), (dict(positive_only=True), 0, 1), (dict(positive_only=True, p=.5), 0, .5)]:
        value, grad = evaluate(**kw)
        assert value == 1.
        np.testing.assert_array_equal(grad, [[[-tie, tie], [-slope, slope], [0., 0.]]])
