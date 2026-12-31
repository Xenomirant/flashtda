'''PyTorch bars with the pairs of the JAX kernels (kernel="jax") against the PyTorch kernels.'''
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("jax")

from flashtda.torch import bars  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def multiset(b, m):
    return [sorted(map(tuple, b[i][m[i] & (b[i][:, 1] > b[i][:, 0])].tolist())) for i in range(b.shape[0])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim,B,n", [(0, 6, 30), (1, 8, 24), (1, 2, 70), (2, 6, 14), (2, 2, 30)])
@pytest.mark.parametrize("cut", [False, True])
def test_same_bars_and_gradient(dim, B, n, cut, device):
    gen = torch.Generator().manual_seed(dim * 100 + n)
    x = torch.randn(B, n, 3, generator=gen).to(device)
    threshold = float(torch.cdist(x, x).quantile(0.5)) if cut else None
    out = []
    for kernel in ("torch", "jax"):
        leaf = x.clone().requires_grad_()
        b, m = bars.cloud_bars(leaf, dim, threshold=threshold, essential=None if threshold is None else threshold, kernel=kernel)
        ((b[..., 1] - b[..., 0]) * m).sum().backward()
        out.append((multiset(b.detach().cpu(), m.cpu()), leaf.grad))
    assert out[0][0] == out[1][0]
    assert torch.allclose(out[0][1], out[1][1], atol=1e-5)


def test_float64_needs_x64():
    import jax
    if jax.config.jax_enable_x64:
        pytest.skip("x64 is on in this process")
    with pytest.raises(ValueError):
        bars.rips_bars(torch.rand(1, 5, 5, dtype=torch.float64), 1, kernel="jax")
