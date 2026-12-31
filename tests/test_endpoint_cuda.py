"""End-to-end BF16 endpoint losses against giotto-ph and a dense NumPy pullback."""
from pathlib import Path

import numpy as np
import pytest

from flashtda.build_histogram import library_path

ROOT = Path(__file__).resolve().parents[1]


def ranked(d, dim):
    gph = pytest.importorskip("gph")
    i, j = np.triu_indices(d.shape[-1], 1)
    out = np.zeros_like(d)
    for hist, matrix in zip(out, d):
        order = matrix[i, j].argsort(kind="stable").argsort()+1
        strict = np.zeros_like(matrix)
        strict[i, j] = strict[j, i] = order
        gens = gph.ripser_parallel(strict, metric="precomputed", maxdim=dim, n_threads=1,
                                   return_generators=True)["gens"]
        u, v = gens[1][dim-1].reshape(-1, 2).T
        np.add.at(hist, (np.minimum(u, v), np.maximum(u, v)), 1.)
    return out


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("wide_groups", [0, 1, 17])
def test_training_call(monkeypatch, backend, dim, wide_groups):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from check_matrix_gradient import normalized, pullback
    n = 64 if dim == 1 else 32
    rng = np.random.default_rng(307)
    x, y = (rng.integers(-8, 9, size=(8, n, d)).astype("f") for d in (7, 9))
    if wide_groups:
        # Regular simplices in orthogonal subspaces. All cross-group
        # edges precede all within-group edges, even after BF16 rounding.
        sizes = (32, 32) if dim == 1 else (8, 8, 16)
        groups = np.repeat(np.arange(len(sizes)), sizes)
        membership = (groups[:, None] == groups[None, :]).astype("f")
        simplex = np.eye(n, dtype="f") - membership/membership.sum(-1)
        # Two matrices per group. 17 groups exercise every block twice
        # and a partial tile. Different permutations catch crossed writes.
        x = np.stack([simplex[rng.permutation(n)] for _ in range(wide_groups)])
        y = np.stack([simplex[rng.permutation(n)] for _ in range(wide_groups)])
    a = normalized(x)[1]
    center, b, scale = normalized(y)
    w = ranked(a, dim)+ranked(b, dim)
    assert w.sum() > 0
    expected = 2*pullback(center, b, scale, w*(b-a))/w.sum()

    if wide_groups:
        assert w.sum() == wide_groups*4*np.prod(np.array(sizes)-1)

    def objective(u, v):
        return (h1_loss if dim == 1 else h2_loss)(u, v, kernel="cuda")

    if backend == "torch":
        xp = pytest.importorskip("torch")
        from flashtda._histogram import packaged
        from flashtda.torch.geometry import h1_loss, h2_loss
        if not xp.cuda.is_available():
            pytest.skip("CUDA required")
        if not (packaged(xp.device("cuda"), dim) or library_path(dim=dim).is_file()):
            pytest.skip("build PyTorch GPU accelerator")
        u, v = (xp.tensor(t, device="cuda", dtype=xp.bfloat16) for t in (x, y))
        with xp.autocast("cuda", dtype=xp.bfloat16):
            value = objective(u, v.requires_grad_())
        grad, = xp.autograd.grad(value, v)
        actual = grad.float().cpu().numpy()
        value = value.detach()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as xp
        from flashtda.jax.geometry import h1_loss, h2_loss
        if jax.default_backend() != "gpu" or not library_path(True, dim).is_file():
            pytest.skip("requires JAX GPU accelerator")
        u, v = (xp.asarray(t, dtype=xp.bfloat16) for t in (x, y))
        value, grad = jax.jit(jax.value_and_grad(objective, argnums=1))(u, v)
        actual = np.asarray(grad, dtype="f")
    assert grad.dtype == xp.bfloat16
    np.testing.assert_allclose(float(value), (w*(b-a)**2).sum()/w.sum(), rtol=2.e-6)
    np.testing.assert_allclose(actual, expected, atol=2.e-8, rtol=.004)
