"""Bounded Compute Sanitizer entry point. Verify the kernels actually launched."""
import pytest

torch = pytest.importorskip("torch")
from flashtda.torch import _compiled, _driver, _tuning, cubical, h1


@pytest.mark.skipif(not torch.cuda.is_available() or not _driver.loadable(), reason="requires built CUDA kernels")
def test_all_modules(monkeypatch):
    assert _compiled.available(torch.device("cuda"))
    seen = set()
    launch = _driver.Function._launch

    def trace(self, *args, **kwargs):
        launch(self, *args, **kwargs)
        seen.add(self.module)

    monkeypatch.setattr(_driver.Function, "_launch", trace)
    rng = torch.Generator().manual_seed(17)
    points = torch.randn(2, 64, 3, generator=rng).cuda()
    d = torch.cdist(points, points)
    for distances in (d, d.double()):
        _compiled.mst(distances)
    h1.rips_h1_pairs(d)
    assert _compiled.small_h1(d, None) is not None
    from flashtda._histogram import counts
    # Exercise the wide retry as well as the usual fast path.
    group = torch.arange(64, device=d.device) < 4
    d[0] = 1. + (group[:, None] == group[None, :])
    hist, status = counts(torch, d, components=True)
    assert not status.any() and hist[0].sum() == 354
    group = torch.arange(32, device=d.device)//11
    tripartite = 1. + (group[:, None] == group[None, :])
    hist, status = counts(torch, tripartite[None], dim=2)
    assert not status.any() and hist.sum() == 1800
    assert _compiled.soft_lune(d, .02).isfinite().all()
    volume = torch.rand(2, 11, 9, 10, generator=rng).cuda()
    cubical.cubical_pairs(volume, 0, "V")
    cubical.cubical_pairs(volume, 1, "V")
    monkeypatch.setattr(_tuning, "COMPILED_MAX_EDGES", 1)
    cubical.cubical_pairs(volume, 0, "V")
    ids = torch.zeros(4, dtype=torch.long, device="cuda")
    packed = torch.tensor([[1], [3], [2], [3]], device="cuda")
    expected = torch.tensor([0, 1], device="cuda")
    assert torch.equal(_compiled.reduce(packed, ids, 1, 2, 53), expected)
    c, r = torch.tensor([[1, 0], [1, 1], [0, 1], [1, 1]], device="cuda").nonzero(as_tuple=True)
    for cooperative in (True, False):
        if not cooperative:
            monkeypatch.setattr(_driver.Function, "resident", lambda *_: 0)
        assert torch.equal(_compiled.reduce_sparse(c, r, ids, 1, 2, race=True), expected)
    torch.cuda.synchronize()
    assert seen == set(_compiled.MODULES)
