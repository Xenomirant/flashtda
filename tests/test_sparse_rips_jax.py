'''The JAX bridge to the PyTorch graph kernels (sparse Rips, cutoff route): equal bars and gradients.'''
import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")
import jax.numpy as jnp  # noqa: E402

from flashtda.jax import clique as JC, sparse_rips as J  # noqa: E402
from flashtda.torch import clique, sparse_rips as T  # noqa: E402


def circle(n, seed):
    rng = np.random.default_rng(seed)
    t = rng.random(n) * 2 * np.pi
    return (np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(n, 2))).astype(np.float32)


def cloud(n, seed, dim):
    '''A noisy circle, or a noisy sphere in degree 2 (a class to find).'''
    if dim < 2:
        return circle(n, seed)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    return (x / np.linalg.norm(x, axis=1, keepdims=True) + 0.05 * rng.normal(size=(n, 3))).astype(np.float32)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.allclose(a[np.lexsort((a[:, 1], a[:, 0]))], b[np.lexsort((b[:, 1], b[:, 0]))], atol=1e-6)


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_bars_and_gradient_equal_pytorch(dim):
    x = cloud(200, dim, dim)
    xt = torch.tensor(x, requires_grad=True)
    want = T.sparse_rips_bars(xt, dim, 0.5)
    assert same(J.sparse_rips_bars(jnp.asarray(x), dim, 0.5), want.detach().numpy())
    (want[:, 1] - want[:, 0]).square().sum().backward()
    pairs = J.sparse_rips_pairs(x, dim, 0.5, device="cpu")
    loss = jax.jit(lambda y: jnp.sum(jnp.square(J.bars_from_pairs(y, pairs)[:, 1] - J.bars_from_pairs(y, pairs)[:, 0])))
    assert np.allclose(np.asarray(jax.grad(loss)(jnp.asarray(x))), xt.grad.numpy(), atol=1e-4)
    # the rounds of an earlier call are kept: the same points share a round (the radii are computed anew)
    again = J.sparse_rips_pairs(x + 0.001, dim, 0.5, rounds=pairs.rounds, device="cpu")
    groups = [np.unique(np.asarray(p.rounds), return_inverse=True)[1] for p in (pairs, again)]
    assert again.death.shape[0] > 0 and np.array_equal(*groups)
    with pytest.raises(TypeError):
        jax.grad(lambda y: jnp.sum(J.sparse_rips_bars(y, dim)))(jnp.asarray(x))


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_distance_matrix_equals_pytorch(dim):
    x = torch.tensor(cloud(200, 5 + dim, dim))
    D = torch.cdist(x, x).requires_grad_()                         # as computed: not zero on the diagonal
    want = T.sparse_rips_bars(D, dim, 0.5, dist=True)
    assert same(J.sparse_rips_bars(jnp.asarray(D.detach().numpy()), dim, 0.5, dist=True), want.detach().numpy())
    (want[:, 1] - want[:, 0]).square().sum().backward()
    pairs = J.sparse_rips_pairs(D.detach().numpy(), dim, 0.5, device="cpu", dist=True)
    loss = jax.jit(lambda y: jnp.sum(jnp.square(J.bars_from_pairs(y, pairs, True)[:, 1] - J.bars_from_pairs(y, pairs, True)[:, 0])))
    assert np.allclose(np.asarray(jax.grad(loss)(jnp.asarray(D.detach().numpy()))), D.grad.numpy(), atol=1e-4)


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_radius_bars_equal_pytorch(dim):
    x = cloud(150, 3 + dim, dim)
    want = clique.radius_bars(torch.tensor(x), 0.4, dim).numpy()
    got = np.asarray(JC.radius_bars(jnp.asarray(x), 0.4, dim))
    assert same(got, want)
