"""Optional CUDA checks. First run bash benchmarks/build_h1_counts.sh."""
from pathlib import Path

import numpy as np
import pytest

from flashtda.build_histogram import library_path

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture(autouse=True)
def have_accelerator(request):
    if getattr(request.node, "callspec", None) and request.node.callspec.params["backend"] == "jax":
        pytest.importorskip("jax")
        if not library_path(True).exists():
            pytest.skip("build JAX histogram accelerator")
    elif not library_path().exists() and not (ROOT / "flashtda/torch/kernels/histogram.fatbin").exists():
        pytest.skip("build histogram accelerator")


def examples():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(96, 64, 24)).astype("f")
    gram = x@x.transpose(0, 2, 1)
    diag = np.diagonal(gram, axis1=1, axis2=2)
    d = (diag[:, :, None]+diag[:, None, :]-2*gram).clip(min=0)
    d[32:64] = d[32:64].round()
    d[64:] = np.sqrt(d[64:])
    d[0] = 0.
    d[1] = 1.-np.eye(64)
    # K(3,61) has 120 independent births. K(4,60) has 177.
    for idx, k in [(2, 3), (3, 4), (4, 32), (17, 16)]:
        group = np.arange(64) < k
        d[idx] = 1.+(group[:, None] == group[None, :])-2*np.eye(64)
    return d


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_endpoint_counts(backend, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import h1_counts
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from flashtda.torch import bars
    from matrix_updates import histogram
    data = examples()
    reference, _ = histogram(torch, torch.tensor(data, device="cuda"),
                             lambda d: (*bars.rips_pairs(d)[:3], 0))
    expected = reference.cpu().numpy()
    assert expected[2].sum() == 240 and expected[3].sum() == 354
    for components in (False, True):
        if backend == "torch":
            actual, status = h1_counts.counts(torch, torch.tensor(data, device="cuda"), components)
            actual, status = actual.cpu().numpy(), status.cpu().numpy()
        else:
            jax = pytest.importorskip("jax")
            import jax.numpy as jnp
            if jax.default_backend() != "gpu":
                pytest.skip("JAX GPU required")
            actual, status = map(np.asarray, jax.jit(lambda d: h1_counts.counts(jnp, d, components))(data))
        np.testing.assert_array_equal(status, 0)
        np.testing.assert_array_equal(actual[status == 0], expected[status == 0])


def test_ranked_oracle(monkeypatch):
    """Give giotto-ph the identical strict edge refinement, including at ties."""
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("gph")
    from check_matrix_gradient import counts
    from h1_counts import counts as cuda_counts
    data = examples()
    i, j = np.triu_indices(64, 1)
    rank = np.argsort(np.argsort(data[:, i, j], axis=1, kind="stable"), axis=1) + 1
    strict = np.zeros_like(data)
    strict[:, i, j] = strict[:, j, i] = rank
    expected = counts(strict)
    actual, status = cuda_counts(torch, torch.tensor(data, device="cuda"), True)
    assert not status.any()
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_bf16_counts_gradient(backend, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from matrix_updates import penalty
    from check_matrix_gradient import normalized, pullback
    from h1_counts import counts
    if backend == "torch":
        xp = pytest.importorskip("torch")
        if not xp.cuda.is_available():
            pytest.skip("CUDA required")

        def array(v):
            return xp.tensor(v, device="cuda")

        def host(t):
            return t.detach().float().cpu().numpy()

        def evaluate(fn, y):
            z = y.bfloat16().requires_grad_()
            v, status = fn(z.float())
            grad, = xp.autograd.grad(v, z)
            return v, grad, status
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as xp
        if jax.default_backend() != "gpu":
            pytest.skip("JAX GPU required")
        array, host = xp.asarray, lambda x: np.asarray(x, dtype="f")

        def evaluate(fn, y):
            (v, status), grad = jax.jit(jax.value_and_grad(
                lambda z: fn(z.astype(xp.float32)), has_aux=True))(y.astype(xp.bfloat16))
            return v, grad, status

    rng = np.random.default_rng(12)
    y, x = (rng.integers(-12, 13, size=(3, 64, d)).astype("f") for d in [10, 7])
    centered, b, s = normalized(y)
    a = normalized(x)[1]
    w, failed = counts(xp, array(np.concatenate((a, b))))
    assert not host(failed).any()
    w = host(w[:3])+host(w[3:])
    expected = pullback(centered, b, s, w*(b-a))*2/w.sum()
    for mode in ("counts", "components"):
        v, grad, status = evaluate(lambda z: penalty(xp, z, array(a), array(b), mode, None), array(y))
        assert not host(status)
        np.testing.assert_allclose(host(v), (w*(b-a)**2).sum()/w.sum(), rtol=2.e-6)
        np.testing.assert_allclose(host(grad), expected, rtol=.004, atol=1.e-8)
