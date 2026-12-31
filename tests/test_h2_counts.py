"""Strict-rank H2 oracle for the 32-point CUDA implementation."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def cases():
    rng = np.random.default_rng(53)
    x = rng.normal(size=(128, 32, 9)).astype("f")
    d = ((x[:, :, None]-x[:, None])**2).sum(-1)
    d[32:64] = d[32:64].round()
    d[64:96] = rng.uniform(size=d[64:96].shape)
    d[64:96] += d[64:96].transpose(0, 2, 1)
    d[0] = 0
    # Octahedron boundary, then an outside cone. One H2 pair.
    d[1] = 3
    d[1, :6, :6] = 1 + (np.arange(6)[:, None]//2 == np.arange(6)[None, :]//2)
    # The last cross edge births the surface. One FP32 step switches
    # that edge while leaving the number of bars and their values equal.
    d[3] = d[1]
    d[3, 0, 2] = d[3, 2, 0] = d[3, 1, 3] = d[3, 3, 1] = 1.25
    d[4] = d[3]
    d[4, 1, 3] = d[4, 3, 1] = np.nextafter(np.float32(1.25), np.float32(0))
    # Complete tripartite graph. More than 64 independent triangle labels.
    group = np.arange(32)//11
    d[2] = 1 + (group[:, None] == group[None, :])
    d[:, np.arange(32), np.arange(32)] = 0
    return d


@pytest.mark.parametrize("name", ["torch", "jax"])
def test_h2_counts(monkeypatch, name):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from flashtda._histogram import counts, packaged, library_path
    from test_endpoint_cuda import ranked
    data = cases()
    if name == "torch":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        if not packaged(torch.device("cuda"), 2) and not library_path(dim=2).exists():
            pytest.skip("build PyTorch histogram accelerator")
        hist, status = [v.cpu().numpy() for v in counts(torch, torch.tensor(data, device="cuda"), dim=2)]
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        if jax.default_backend() != "gpu":
            pytest.skip("JAX CUDA required")
        if not library_path(True, 2).exists():
            pytest.skip("build JAX histogram accelerator")
        hist, status = map(np.asarray, jax.jit(lambda d: counts(jnp, d, dim=2))(data))
    assert hist[1].sum() == 2
    np.testing.assert_array_equal(status, 0)
    assert hist[2].sum() == 2*10*10*9
    assert hist[3, 1, 3] == hist[4, 0, 2] == 1
    assert hist[3, 0, 2] == hist[4, 1, 3] == 0
    np.testing.assert_array_equal(hist, ranked(data, 2))
