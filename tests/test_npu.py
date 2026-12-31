"""Hardware tests for the packaged Triton-Ascend kernels."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from flashtda.torch import _npu, _tuning, bars, distances


@pytest.mark.parametrize("soc,expected", [("Ascend910A", False), ("Ascend910_9382", True)])
def test_soc_dispatch(soc, expected, monkeypatch):
    device = torch.device("cpu")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda _: soc), raising=False)
    _npu._supported_device.cache_clear()
    try:
        assert _npu._supported_device(device) is expected
    finally:
        _npu._supported_device.cache_clear()


@pytest.fixture
def npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or not _npu.available(torch.device("npu:0")):
        pytest.skip("Ascend NPU and Triton-Ascend required")
    return torch.device("npu:0")


@pytest.mark.parametrize("shape", [(2, 19, 1), (3, 33, 3), (1, 37, 128)])
def test_distances(npu, shape):
    x = torch.randn(shape[0], shape[2], shape[1], generator=torch.Generator().manual_seed(13))
    x[:, :, 1] = x[:, :, 0]
    x[0, 0, -1] = float("nan")
    x = x.transpose(1, 2)
    actual = _npu.distances(x.to(npu))
    torch.testing.assert_close(actual.cpu(), distances._differences(x), equal_nan=True)


@pytest.mark.parametrize("n", [19, 1024])
def test_lunes(npu, monkeypatch, n):
    batch = 3
    monkeypatch.setattr(_tuning, "CHUNK", batch * n * 4)
    left, right = torch.triu_indices(n, n, offset=1)
    order = torch.stack([torch.randperm(left.numel(), generator=torch.Generator().manual_seed(i)) for i in range(batch)])
    left, right = left[order], right[order]
    cloud = torch.arange(batch)[:, None]
    ranks = torch.zeros(batch, n, n, dtype=torch.int32)
    ranks[cloud, left, right] = torch.arange(1, left.shape[1] + 1, dtype=torch.int32)
    ranks = ranks + ranks.transpose(1, 2)
    lo, hi = 11, 81
    count = torch.tensor([29, 75, 81])
    done = torch.tensor([False, False, True])
    score = torch.maximum(ranks[cloud, left[:, lo:hi]], ranks[cloud, right[:, lo:hi]])
    best, witness = score.min(dim=2)
    rank = torch.arange(lo + 1, hi + 1)[None, :]
    flags = (score < rank[..., None]) & (ranks[cloud, witness] >= rank[..., None])
    flags &= ((rank <= count[:, None]) & ~done[:, None])[..., None]
    native_b, native_e, native_w = torch.nonzero(flags, as_tuple=True)
    minimum, w0, candidates = _npu.lunes(ranks.to(npu), left.to(npu), right.to(npu), lo, hi,
                                         count.to(npu), done.to(npu))
    torch.testing.assert_close(minimum.cpu(), best)
    torch.testing.assert_close(w0.cpu(), witness)
    actual_b, actual_e, actual_w = (part.cpu() for part in candidates)

    def code(b, e, w):
        return (b * hi + e) * n + w

    torch.testing.assert_close(code(actual_b, actual_e, actual_w).sort().values,
                               code(native_b, lo + native_e, native_w).sort().values)


@pytest.mark.parametrize("dim,threshold,dtype", [
    (0, None, torch.float32),
    (1, None, torch.float32),
    (1, None, torch.bfloat16),
    (1, 1.1, torch.float32),
    (2, None, torch.float32),
])
def test_cloud_bars(npu, dim, threshold, dtype):
    t = torch.arange(17) * (2 * torch.pi / 17)
    ring = torch.stack((t.sin(), t.cos()), dim=1)
    jitter = torch.randn((2, *ring.shape), generator=torch.Generator().manual_seed(15)) * 0.01
    x = (ring + jitter).to(dtype)
    x[0, -1] = float("nan")

    def evaluate(device):
        z = x.to(device).requires_grad_()
        diagram, mask = bars.cloud_bars(z, dim, threshold=threshold, essential=2.)
        loss = (diagram[..., 1] - diagram[..., 0])[mask].sum()
        grad, = torch.autograd.grad(loss, z)
        return diagram.cpu(), mask.cpu(), grad.cpu()

    with patch.object(_npu, "available", return_value=False):
        native = evaluate(npu)
    actual = evaluate(npu)
    for reference in (native, evaluate("cpu")):
        for value, expected in zip(actual, reference):
            torch.testing.assert_close(value, expected)


def test_h1_endpoint_loss(npu):
    from flashtda.torch.geometry import h1_loss

    phi = torch.arange(64) * (2 * torch.pi / 64)
    rng = torch.Generator().manual_seed(31)
    circle = torch.stack((phi.cos(), phi.sin()), dim=1) @ torch.randn((2, 16), generator=rng)
    reference = circle + 0.08 * torch.randn((8, 64, 16), generator=rng)
    features = reference + 0.04 * torch.randn(reference.shape, generator=rng)

    def evaluate(device):
        student = features.to(device=device, dtype=torch.bfloat16).requires_grad_()
        teacher = reference.to(device=device, dtype=torch.bfloat16)
        loss = h1_loss(teacher, student)
        grad, = torch.autograd.grad(loss, student)
        return loss.cpu(), grad.cpu()

    for actual, expected in zip(evaluate(npu), evaluate("cpu")):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=0.01)
