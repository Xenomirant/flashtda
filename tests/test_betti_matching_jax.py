import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

import jax.numpy as jnp  # noqa: E402

from flashtda.jax import betti_matching as jbm  # noqa: E402
from flashtda.torch import betti_matching as tbm  # noqa: E402
from _reference import ref_betti_matching, ref_betti_matching_3d  # noqa: E402


@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("filtration", ["superlevel", "sublevel"])
def test_as_pytorch_and_the_reference(filtration, relative):
    # the values of PyTorch and of the sequential reference; under jit and grad with the pairs given, the gradient of PyTorch
    rng = np.random.default_rng(7)
    pred = np.stack([rng.random((9, 11)), rng.integers(0, 3, (9, 11)) / 2.0, np.full((9, 11), 0.25)])
    label = np.stack([(rng.random((9, 11)) > t) * 1.0 for t in (0.5, 0.0, 1.1)])
    got = jbm.betti_matching_loss(jnp.asarray(pred), jnp.asarray(label), filtration, relative)
    want = [ref_betti_matching(p, q, filtration, relative) for p, q in zip(pred, label)]
    assert np.allclose(np.asarray(got), want, rtol=1e-12)
    pairs = jbm.betti_matching_pairs(jnp.asarray(pred), jnp.asarray(label), filtration, relative)
    grad = jax.jit(jax.grad(lambda p: jbm.betti_matching_loss(p, jnp.asarray(label), filtration, relative, pairs).sum()))(jnp.asarray(pred))
    t = torch.tensor(pred, requires_grad=True)
    tbm.betti_matching_loss(t, torch.tensor(label), filtration, relative).sum().backward()
    assert np.allclose(np.asarray(grad), t.grad.numpy(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("relative", [True, False])
def test_volumes_as_pytorch_and_the_reference(relative):
    rng = np.random.default_rng(8)
    pred = np.stack([rng.random((4, 5, 3)), rng.integers(0, 3, (4, 5, 3)) / 2.0])
    label = np.stack([(rng.random((4, 5, 3)) > t) * 1.0 for t in (0.5, 0.2)])
    got = jbm.betti_matching_loss(jnp.asarray(pred), jnp.asarray(label), relative=relative)
    want = [ref_betti_matching_3d(p, q, relative=relative) for p, q in zip(pred, label)]
    assert np.allclose(np.asarray(got), want, rtol=1e-12)
    pairs = jbm.betti_matching_pairs(jnp.asarray(pred), jnp.asarray(label), relative=relative)
    grad = jax.jit(jax.grad(lambda p: jbm.betti_matching_loss(p, jnp.asarray(label), relative=relative, pairs=pairs).sum()))(jnp.asarray(pred))
    t = torch.tensor(pred, requires_grad=True)
    tbm.betti_matching_loss(t, torch.tensor(label), relative=relative).sum().backward()
    assert np.allclose(np.asarray(grad), t.grad.numpy(), rtol=1e-12, atol=1e-12)


def test_half_precision():
    x = jax.random.uniform(jax.random.key(0), (2, 16, 16)).astype(jnp.bfloat16)
    label = (jax.random.uniform(jax.random.key(1), (2, 16, 16)) > 0.5).astype(jnp.bfloat16)
    a = jbm.betti_matching_loss(x, label)
    b = jbm.betti_matching_loss(x.astype(jnp.float32), label.astype(jnp.float32))
    assert a.dtype == jnp.float32 and np.array_equal(np.asarray(a), np.asarray(b))


def test_pairs_need_concrete_arrays():
    x = jnp.zeros((1, 4, 4))
    with pytest.raises(TypeError, match="outside jit"):
        jax.jit(lambda p: jbm.betti_matching_loss(p, x))(x)
