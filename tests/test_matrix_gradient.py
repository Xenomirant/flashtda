"""Check matrix H1 pullback and dual damping against explicit AD Jacobians."""
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_edge_jacobian(backend, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from check_matrix_gradient import normalized, pullback, lm

    rng = np.random.default_rng(13)
    x, y = (rng.standard_normal((1, 6, d)).astype("f") for d in (2, 4))
    a = normalized(x)[1]
    centered, b, s = normalized(y)
    w = np.zeros_like(a)
    i, j = np.array([(0, 1), (0, 2), (1, 3), (1, 5), (3, 4), (4, 5)]).T
    w[0, i, j] = [2, 1, 1, 3, 1, 2]
    if backend == "torch":
        xp = pytest.importorskip("torch")
        jacobian = xp.func.jacrev
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as xp
        jacobian = jax.jacrev

    def residuals(z):
        delta = z[:, None] - z[None]
        d = (delta*delta).sum(axis=-1)
        return xp.asarray(np.sqrt(w[0, i, j]))*(d[i, j]/(d.mean()+1.e-8) - xp.asarray(a[0, i, j]))

    z = xp.asarray(y[0])
    r = np.asarray(residuals(z))
    jac = np.asarray(jacobian(residuals)(z)).reshape(len(i), -1)
    np.testing.assert_allclose(pullback(centered, b, s, w*(b-a)).ravel(), jac.T@r, atol=2.e-6)
    t = .3
    lam = t*(jac*jac).sum()/len(i)
    direction = np.linalg.solve(jac.T@jac+lam*np.eye(z.shape[0]*z.shape[1]), lam*(jac.T@r))
    _, actual = next(lm(centered, b, s, a, w, [t]))
    np.testing.assert_allclose(actual.ravel(), 2*direction/w.sum(), atol=2.e-6)


def test_matrix_projection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from check_matrix_gradient import project
    rng = np.random.default_rng(72)
    g, a = rng.normal(size=(2, 3, 6, 4))
    a[0] = 0.
    shared = project(g, a)
    np.testing.assert_array_equal(shared[0], g[0])
    np.testing.assert_allclose(project(shared, a), shared, atol=1e-12)
    np.testing.assert_allclose(((g-shared)*a).sum((1, 2)), 0., atol=1e-12)
    # Solve the first-order condition of the regularized matrix problem.
    update = shared + (g-shared)/11
    np.testing.assert_allclose(update-g+10*(update-project(update, a)), 0., atol=1e-12)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_matrix_updates(backend, monkeypatch):
    """Check the fixed histogram, forward value and injected direction of every rule."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import check_matrix_gradient as ref
    from matrix_updates import penalty
    from matrix_condition import lm

    if backend == "torch":
        xp = pytest.importorskip("torch")

        def evaluate(fn, arg):
            z = arg.detach().requires_grad_(True)
            v, error = fn(z)
            return v.detach().numpy(), xp.autograd.grad(v, z)[0].numpy(), error
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as xp

        def evaluate(fn, arg):
            (v, error), grad = jax.jit(jax.value_and_grad(fn, has_aux=True))(arg)
            return v, grad, error

    rng = np.random.default_rng(808)
    y = rng.normal(size=(2, 8, 5)).astype("f")
    a = ref.normalized(rng.normal(size=(2, 8, 7)).astype("f"))[1]
    centered, b, s = ref.normalized(y)
    # Include repeated deaths, uneven lengths, missing input support and padding.
    birth = np.array([[[0, 1], [1, 2]], [[0, 0], [0, 0]], [[1, 2], [0, 0]], [[1, 3], [0, 4]]])
    death = np.array([[[2, 4], [2, 4]], [[0, 0], [0, 0]], [[0, 6], [0, 0]], [[1, 5], [1, 6]]])
    valid = birth[..., 1] > 0
    counts = np.zeros((4, 8, 8), dtype="f")
    for k, p in zip(*np.nonzero(valid)):
        for ij in (birth[k, p], death[k, p]):
            counts[k, ij[0], ij[1]] += 1.
    left = counts[:2]
    w = left+counts[2:]

    def pair(d):
        return *(xp.asarray(z[:len(d)]) for z in (birth, death, valid)), 0

    names = dict(matrix="raw", project1="project_1.0", project10="project_10.0",
                 blend1="blend_1.0", reference="anchor_only", graph="graph_10.0",
                 lm="lm_1.0", whiten="whiten_1.0", shrink="shrink_10.0")
    expected = dict(ref.updates(centered, b, s, a, w, left))
    for name, key in names.items():
        def loss(z):
            return penalty(xp, z, xp.asarray(a), xp.asarray(b), name, pair)

        v, grad, overflow = evaluate(loss, xp.asarray(y))
        assert int(overflow) == 0
        weights = left if name == "reference" else w
        np.testing.assert_allclose(v, (weights*(a-b)**2).sum()/weights.sum(), rtol=2.e-6)
        np.testing.assert_allclose(grad, expected[key], atol=3.e-6, rtol=1.e-4)
    _, overflow = lm(xp, *map(xp.asarray, (centered, a, b, s, w)), capacity=1)
    assert int(overflow) == 2


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_bf16_gram_accuracy(backend, monkeypatch):
    """Centering BF16 features produces FP32 mantissas worth preserving in the dot."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from bench_bf16_classifier import normalized_squared
    x = np.random.default_rng(541).integers(-20, 20, size=(128, 257)).astype("f")
    y = x.astype(float).reshape(2, 64, -1)
    d = ((y[:, :, None]-y[:, None])**2).sum(axis=-1)
    expected = d/(d.mean(axis=(1, 2), keepdims=True)+1.e-8)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        actual = normalized_squared(torch.tensor(x, device=device)).cpu().numpy()
    else:
        jax = pytest.importorskip("jax")
        actual = np.asarray(jax.jit(normalized_squared)(x))
    np.testing.assert_allclose(actual, expected, atol=2.e-6, rtol=2.e-6)
