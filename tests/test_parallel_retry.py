"""Parallel CUDA retry workspace, mixed tiles and serial H2 spill."""
import numpy as np
import pytest

from flashtda import _histogram as hist


@pytest.mark.parametrize("batch", [1, 2, 6, 7, 15, 16, 17, 33, 256])
def test_workspace(batch):
    workers = min(batch, 16)
    assert hist._workspace(batch, 1) == (workers, 2016*batch + workers*48640)
    assert hist._workspace(batch, 2) == (workers, 4960*batch + max(773760, workers*124800))


def mixed(dim):
    n = 64//dim
    rng = np.random.default_rng(550)
    d = np.zeros((33, n, n), dtype="f")
    for i in (0, 1, 2, 5, 14, 15, 16, 17, 20, 29, 30, 31, 32):
        groups = rng.permutation(np.arange(n) % (dim+1))
        d[i] = 1.+(groups[:, None] == groups[None, :])-2*np.eye(n)
    return d


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("dim", [1, 2])
def test_mixed_tiles(backend, dim):
    from test_endpoint_cuda import ranked
    data = mixed(dim)
    expected = ranked(data, dim)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available() or not hist.packaged(torch.device("cuda"), dim):
            pytest.skip("requires CUDA fatbins")

        def run(a):
            result = hist.counts(torch, torch.tensor(a, device="cuda"), True, dim=dim)
            return [r.cpu().numpy() for r in result]
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        if not hist.nvidia_backend(jnp) or not hist.library_path(True, dim).is_file():
            pytest.skip("requires CUDA FFI")
        fn = jax.jit(lambda a: hist.counts(jnp, a, True, dim=dim))

        def run(a):
            return [np.asarray(r) for r in fn(a)]
    for ids in [np.arange(6), np.arange(7), np.arange(33), np.arange(32,-1,-1)]:
        actual, status = run(data[ids])
        np.testing.assert_array_equal(status, 0)
        np.testing.assert_array_equal(actual, expected[ids])


def test_h2_spill_rebuilds_from_input(monkeypatch):
    """Force the serial spill on a real flagged batch by bypassing the short retry."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not hist.packaged(torch.device("cuda"), 2):
        pytest.skip("requires CUDA fatbins")
    from flashtda.torch import _driver
    d = torch.tensor(mixed(2)[:6], device="cuda")
    expected, status = hist.counts(torch, d, dim=2)
    assert not status.any() and expected[0].sum() > 0
    calls = []
    original = _driver.Function.__call__

    def skip_short(fn, grid, block, args, *rest, **kwargs):
        calls.append((fn.name, grid))
        if fn.name == "retry32":
            assert args[2][0] == 1
            # Leave the retry flags set, with arbitrary previous program data.
            args[3].fill_(-1)
            return
        return original(fn, grid, block, args, *rest, **kwargs)

    monkeypatch.setattr(_driver.Function, "__call__", skip_short)
    actual, status = hist.counts(torch, d, dim=2)
    assert calls == [("histogram32", (6,)), ("retry32", (6,)), ("spill32", (1,))]
    assert not status.any() and torch.equal(actual, expected)
