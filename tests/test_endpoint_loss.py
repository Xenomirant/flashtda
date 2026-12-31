"""Independent small-cloud tests of the public H1 and H2 training losses."""
import numpy as np
import pytest


def oracle(x, y, strength):
    def distances(z):
        d = ((z[:, None]-z[None, :])**2).sum(-1)
        return d/(d.mean()+1.e-8)

    def weights(z):
        i, j = np.triu_indices(len(z), 1)
        order = distances(z)[i, j].argsort(kind="stable")
        if len(z) == 4:
            # A single cycle closes before either diagonal is inserted.
            np.testing.assert_array_equal(np.sort(order[-2:]), [1, 4])
            edges = order[3:5]
        else:
            # An octahedral surface is complete after all twelve cross
            # edges and disappears at the first of three opposite edges.
            diag = order[-3:]
            assert np.all(i[diag]//2 == j[diag]//2)
            edges = order[11:13]
        w = np.zeros((len(z), len(z)))
        w[i[edges], j[edges]] = 1.
        return w

    x, y = x.astype(float), y.astype(float)
    left = weights(x)
    both = left + weights(y)

    def value(w):
        return (w*(distances(x)-distances(y))**2).sum()/w.sum()

    def grad(w):
        g = np.zeros_like(y)
        for idx in np.ndindex(y.shape):
            v = y[idx]
            y[idx] = v + 1.e-5
            plus = value(w)
            y[idx] = v - 1.e-5
            minus = value(w)
            y[idx] = v
            g[idx] = (plus-minus)/2.e-5
        return g
    g, anchor = grad(both), grad(left)
    along = anchor*np.vdot(anchor, g)/np.vdot(anchor, anchor)
    return value(both), (g+strength*along)/(1+strength)


@pytest.mark.parametrize("name", ["torch", "jax"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("dim", [1, 2])
def test_endpoint_loss(name, dtype, dim):
    x = np.array([[0, 0], [0, 4], [4, 5], [4, 0]], dtype="f")
    y = np.array([[0, 0, 0], [0, 4, 0], [5, 4, 1], [4, 0, 0]], dtype="f")
    if dim == 2:
        axes = np.repeat(np.eye(3, dtype="f"), 2, axis=0)
        axes[1::2] *= -1
        x = axes*np.array([10, 11, 12], dtype="f")
        y = axes*np.array([12, 10, 11], dtype="f")
    if name == "torch":
        torch = pytest.importorskip("torch")
        from flashtda.torch.geometry import h1_loss, h2_loss
        loss = h1_loss if dim == 1 else h2_loss
        def run(a, b, strength):
            u, v = (torch.tensor(t[None], dtype=getattr(torch, dtype), requires_grad=True) for t in (a, b))
            val = loss(u, v, projection=strength)
            dx, dy = torch.autograd.grad(val, (u, v), allow_unused=True)
            assert dx is None and dy.dtype == v.dtype
            return val.item(), dy[0].float().numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        from flashtda.jax.geometry import h1_loss, h2_loss
        loss = h1_loss if dim == 1 else h2_loss
        step = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)), static_argnames=("projection",))
        def run(a, b, strength):
            u, v = (jnp.asarray(t[None], dtype=getattr(jnp, dtype)) for t in (a, b))
            val, (dx, dy) = step(u, v, projection=strength)
            assert not np.any(dx) and dy.dtype == v.dtype
            return float(val), np.array(dy[0], dtype="f")
    for strength in (0., .25):
        val, grad = run(x, y, strength)
        value, g = oracle(x, y, strength)
        np.testing.assert_allclose(val, value, atol=2.e-7)
        np.testing.assert_allclose(grad, g, atol=3.e-7, rtol=.004 if dtype == "bfloat16" else 1.e-5)
    value, grad = run(x*0, y*0, .25)
    assert value == 0 and not grad.any()
    with pytest.raises(ValueError, match="projection"):
        run(x, y, -1.)
