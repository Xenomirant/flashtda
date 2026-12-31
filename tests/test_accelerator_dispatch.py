"""Simulate hardware identities only. These checks do not execute any HIP kernels."""
from types import SimpleNamespace

import pytest

from flashtda import _endpoint, _histogram


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_rocm_never_loads_nvidia_code(backend, monkeypatch):
    if backend == "torch":
        xp = pytest.importorskip("torch")
        from flashtda.torch import bars
        from flashtda.torch.geometry import H1Loss
        monkeypatch.setattr(xp.version, "cuda", None)
        monkeypatch.setattr(xp.version, "hip", "7.0")
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as xp
        from flashtda.jax import static as bars
        monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
        client = SimpleNamespace(platform_version="rocm 7.0")
        monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(client=client)])

    def forbidden(*args, **kwargs):
        pytest.fail("queried an NVIDIA binary on a non-NVIDIA backend")

    for module in (_histogram, _endpoint):
        monkeypatch.setattr(module, "library_path", forbidden)
        monkeypatch.setattr(module, "packaged", forbidden)
    if backend == "torch":
        from flashtda.torch import _prepared
        monkeypatch.setattr(_prepared, "library_path", forbidden)
        assert not H1Loss(cuda_graph=True)._available(xp.device("cuda"))

    class ReachedNative(Exception):
        pass

    def native(*args, **kwargs):
        raise ReachedNative

    monkeypatch.setattr(bars, "rips_pairs", native)
    for dim in (1, 2):
        class Batch:
            shape = (1, 64//dim, 64//dim)
            ndim = 3
            dtype = xp.float32
            is_cuda = True

            def __len__(self):
                return self.shape[0]

        with pytest.raises(ValueError, match="NVIDIA"):
            _histogram.counts(xp, Batch(), dim=dim)
        with pytest.raises(ValueError, match="NVIDIA"):
            _endpoint._histograms(xp, Batch(), "cuda", dim)
        if backend == "jax":
            monkeypatch.setattr(jax, "vmap", lambda fn: fn)
        with pytest.raises(ReachedNative):
            _endpoint._histograms(xp, Batch(), "auto", dim)
