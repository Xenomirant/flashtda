'''The CUDA paths of the PyTorch kernels (dense reduction, larger blocks and pieces) against the CPU.'''
import pytest

torch = pytest.importorskip("torch")
from flashtda.torch import _f2, _tuning, h1, h2  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def clouds(B, n, kind, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(B, n, 3, dtype=torch.float64, generator=gen)
    if kind == "sphere":
        x = x / x.norm(dim=2, keepdim=True)
    if kind == "grid":                                             # equal distances and repeated points
        x = torch.randint(0, 4, (B, n, 3), generator=gen).double()
    return torch.cdist(x, x)


@pytest.mark.parametrize("kind", ["gauss", "sphere", "grid"])
@pytest.mark.parametrize("kernel,B,n", [(h1.rips_h1_pairs, 5, 60), (h1.rips_h1_pairs, 1, 500), (h2.rips_h2_pairs, 4, 30), (h2.rips_h2_pairs, 1, 90)])
def test_same_pairs_as_on_the_cpu(kernel, B, n, kind):
    D = clouds(B, n, kind, B + n)
    for a, b in zip(kernel(D), kernel(D.cuda())):
        assert torch.equal(a, b.cpu())


def test_dense_reduction_is_used_and_agrees(monkeypatch):
    monkeypatch.setattr(_tuning, "COMPILED", False)                # the choice among the tensor reductions (tests/test_compiled.py has the compiled one)
    D = clouds(3, 200, "gauss", 0).cuda()
    calls = []
    dense = _f2.reduce_dense
    monkeypatch.setattr(_f2, "reduce_dense", lambda *args: calls.append(1) or dense(*args))
    with_dense = h1.rips_h1_pairs(D)
    assert calls
    monkeypatch.setattr(_tuning, "DENSE_MAX_SIZE", 0)
    for a, b in zip(with_dense, h1.rips_h1_pairs(D)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("check", [1, 8])
@pytest.mark.parametrize("kind", ["gauss", "grid"])
def test_rounds_with_rare_syncs_agree_with_the_cpu(check, kind, monkeypatch):
    monkeypatch.setattr(_tuning, "COMPILED", False)
    # without the dense reduction, CUDA runs the rounds on all live columns with a host check
    # every ROUNDS_CHECK rounds (and compaction there); H1 and H2 (whose compression reduces too)
    monkeypatch.setattr(_tuning, "DENSE_MAX_SIZE", 0)
    monkeypatch.setattr(_tuning, "ROUNDS_CHECK", check)
    calls = []
    rare = _f2.reduce_synced_rarely
    monkeypatch.setattr(_f2, "reduce_synced_rarely", lambda *args: calls.append(1) or rare(*args))
    for kernel, B, n in ((h1.rips_h1_pairs, 3, 200), (h2.rips_h2_pairs, 2, 60)):
        D = clouds(B, n, kind, n)
        for a, b in zip(kernel(D), kernel(D.cuda())):
            assert torch.equal(a, b.cpu())
    assert calls


@pytest.mark.parametrize("shape", [(5, 40, 3), (40, 7), (2, 50, 100), (2, 30, 200)])
def test_distances_equal_cdist_with_gradient(shape):
    from flashtda.torch.distances import pairwise_distances
    x = torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0)).cuda()
    x[..., 1, :] = x[..., 0, :]                                    # a repeated point: zero distance, zero gradient
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    da, db = pairwise_distances(a), torch.cdist(b, b, compute_mode="donot_use_mm_for_euclid_dist")
    assert torch.allclose(da, db, atol=1e-12)
    weight = torch.randn(da.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1)).cuda()
    (da * weight).sum().backward()
    (db * weight).sum().backward()
    assert bool(torch.isfinite(a.grad).all()) and torch.allclose(a.grad, b.grad, atol=1e-10)
