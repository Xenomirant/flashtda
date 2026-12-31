import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

import jax.numpy as jnp  # noqa: E402

from flashtda.jax.balance import balanced_loss  # noqa: E402
from flashtda.torch.balance import balanced_loss as torch_balanced_loss  # noqa: E402


def test_as_pytorch_under_jit_and_grad():
    # a training step: the loss of parameters through an output, the norms carried as aux; weight, norms and the
    # gradient as PyTorch's on the same losses, two steps
    rng = np.random.default_rng(0)
    w0, x = rng.normal(size=(5, 7)), rng.normal(size=(7, 9))
    a = np.linspace(-1, 1, 45).reshape(5, 9)
    base = lambda out: jnp.sum(a * out)
    term = lambda out: jnp.sum(out ** 2) / 10

    @jax.jit
    def step(w, norms):
        def total(w):
            loss, weight, new = balanced_loss(base, term, w @ x, norms, ratio=2.0)
            return loss, (weight, new)
        (loss, (weight, new)), grad = jax.value_and_grad(total, has_aux=True)(w)
        return loss, weight, new, grad

    norms, tn = None, None
    for _ in range(2):
        loss, weight, norms, grad = step(jnp.asarray(w0), norms)
        tw = torch.tensor(w0, requires_grad=True)
        out = tw @ torch.tensor(x)
        tloss, tweight, tn = torch_balanced_loss((torch.tensor(a) * out).sum(), (out ** 2).sum() / 10, out, tn, ratio=2.0)
        tloss.backward()
        assert np.allclose(float(weight), float(tweight), rtol=1e-6) and np.allclose(np.asarray(norms), tn.numpy(), rtol=1e-6)
        scale = np.abs(tw.grad.numpy()).max()                      # the weight is float32 in both: rounding at its scale
        assert np.allclose(np.asarray(grad), tw.grad.numpy(), rtol=1e-6, atol=1e-6 * scale) and np.isclose(float(loss), float(tloss.detach()), rtol=1e-6)


def test_term_without_gradient_and_float16():
    out = jnp.ones(4)
    loss, weight, norms = balanced_loss(lambda o: jnp.sum(2 * o), lambda o: jnp.float32(5.0), out)
    assert float(weight) == 0.0 and float(norms[1]) == 0.0 and float(loss) == 8.0
    with pytest.raises(ValueError, match="float16"):
        balanced_loss(jnp.sum, jnp.sum, out.astype(jnp.float16))
