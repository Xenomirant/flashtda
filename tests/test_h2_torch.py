'''Batched H2 kernel in PyTorch against Gudhi, and dimension 2 in the layers above it.'''
import numpy as np
import pytest

gd = pytest.importorskip("gudhi")
torch = pytest.importorskip("torch")

from flashtda.torch import _tuning, bars, h2, subsample, summaries  # noqa: E402
from test_h2_prototype import KINDS, cloud, gudhi_h2  # noqa: E402


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [5, 14, 26])
def test_matches_gudhi(kind, n):
    xs = np.stack([cloud(kind, n, seed) for seed in range(4)])
    D = torch.cdist(torch.tensor(xs), torch.tensor(xs))
    birth, death, mask = h2.rips_h2_pairs(D)
    values, mask2 = bars.h2_bars(D)
    assert torch.equal(mask, mask2) and birth.shape == death.shape == values.shape
    for i in range(4):
        ours = np.sort(values[i][mask[i]].numpy(), axis=0)
        ref = gudhi_h2(xs[i])
        assert ours.shape == ref.shape and np.allclose(ours, ref)
        assert float(values[i][~mask[i]].abs().sum()) == 0
        b = D[i][birth[i][mask[i]][:, 0], birth[i][mask[i]][:, 1]]
        assert bool((b[1:] >= b[:-1]).all())                       # ordered by birth


def test_batch_equals_single_clouds():
    xs = np.stack([cloud("gauss8", 20, s) for s in range(3)] + [cloud("sphere", 20, 0)[:, [0, 1, 2, 0, 1, 2, 0, 1]]])
    D = torch.cdist(torch.tensor(xs), torch.tensor(xs))
    values, mask = bars.h2_bars(D)
    for i in range(4):
        one, one_mask = bars.h2_bars(D[i:i + 1])
        assert torch.equal(values[i][mask[i]], one[0][one_mask[0]])


def test_equal_distances():
    # integer points, some of them repeated: the pairs follow the stable order of the distances,
    # bars of zero length are possible and Gudhi does not list them
    xs = np.random.default_rng(11).integers(0, 4, size=(4, 22, 3)).astype(float)
    D = torch.cdist(torch.tensor(xs), torch.tensor(xs))
    values, mask = bars.h2_bars(D)
    found = 0
    for i in range(4):
        ours = values[i][mask[i]].numpy()
        ours = np.sort(ours[ours[:, 1] > ours[:, 0]], axis=0)
        ref = gudhi_h2(D[i].numpy(), dist=True)
        assert ours.shape == ref.shape and np.allclose(ours, ref)
        found += len(ref)
    assert found > 0


def test_small_and_empty():
    for n in (1, 3, 4):
        D = torch.rand(2, n, n)
        D = D + D.transpose(1, 2)
        assert h2.rips_h2_pairs(D)[0].shape == (2, 0, 2)


@pytest.mark.parametrize("order", ["exact", "gram"])
def test_cloud_bars_and_gradient(order):
    x = torch.tensor(np.stack([cloud("sphere", 22, s) for s in range(3)]), requires_grad=True)
    values, mask = bars.cloud_bars(x, 2, order)
    ref, ref_mask = bars.h2_bars(torch.cdist(x, x))
    assert torch.equal(mask, ref_mask) and torch.allclose(values, ref)
    summaries.total_persistence(values, mask).sum().backward()
    assert bool(torch.isfinite(x.grad).all()) and float(x.grad.abs().sum()) > 0


def test_subsample_dimension_two():
    x = torch.tensor(cloud("sphere", 300, 0), requires_grad=True)
    idx = subsample.sample_subsets(300, 20, 12, generator=torch.Generator().manual_seed(0))
    grid = torch.linspace(0, 2, 40, dtype=torch.float64)
    whole = subsample.mean_landscape(x, idx, grid, dim=2)
    parts = subsample.mean_landscape(x, idx, grid, dim=2, max_bytes=1)
    assert torch.allclose(whole, parts) and float(whole.max()) > 0
    values, mask = subsample.subset_bars(x, idx, 2, values="points")
    for i, row in enumerate(idx.numpy()):
        ref = gudhi_h2(x.detach().numpy()[row])
        ours = np.sort(values[i][mask[i]].detach().numpy(), axis=0)
        assert ours.shape == ref.shape and np.allclose(ours, ref)
    whole.sum().backward()
    assert bool(torch.isfinite(x.grad).all())


def test_compression_gives_the_same_pairs(monkeypatch):
    from flashtda.torch import h2
    D = torch.cdist(*(torch.randn(3, 28, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(5)),) * 2)
    plain = h2.rips_h2_pairs(D)
    monkeypatch.setattr(_tuning, "COMPRESS", 0)
    for a, b in zip(plain, h2.rips_h2_pairs(D)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("seed,grid", [(0, False), (0, True), (1, False), (5, True)])
def test_label_blocks_end_between_ranks(monkeypatch, seed, grid):
    '''Many small blocks of labels give the pairs of one block (blocks that end inside a rank do not on these inputs).'''
    from flashtda.torch import h2
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (2, 40, 3), generator=gen).double() if grid else torch.randn(2, 40, 3, dtype=torch.float64, generator=gen)
    D = torch.cdist(x, x)
    monkeypatch.setattr(_tuning, "H2_LABEL_LEAST", (1 << 40, 1 << 40))
    one = h2.rips_h2_pairs(D)
    monkeypatch.setattr(_tuning, "H2_LABEL_LEAST", (1, 1))
    for a, b in zip(one, h2.rips_h2_pairs(D)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("n,dim,seed,grid", [(128, 16, 0, False), (128, 16, 2, False), (96, 8, 1, True)])
def test_matches_ripser_on_larger_clouds(n, dim, seed, grid):
    '''Sizes at which the labels take several blocks (the tests against Gudhi stop at 26 points).'''
    ripser = pytest.importorskip("ripser").ripser
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (1, n, dim), generator=gen).double() if grid else torch.randn(1, n, dim, dtype=torch.float64, generator=gen)
    D = torch.cdist(x, x)
    values, mask = bars.h2_bars(D)
    ours = values[0][mask[0]].numpy()
    ours = ours[ours[:, 1] > ours[:, 0]]
    ref = ripser(D[0].numpy(), maxdim=2, distance_matrix=True)["dgms"][2]
    ref = ref[ref[:, 1] > ref[:, 0]]
    assert ours.shape == ref.shape and np.allclose(np.sort(ours, axis=0), np.sort(ref, axis=0), atol=1e-5)


@pytest.mark.parametrize("kind", ["gauss", "sphere", "grid", "square"])
@pytest.mark.parametrize("ahead", [4, 10 ** 9])
def test_early_stop_gives_the_pairs_of_the_whole_filtration(kind, ahead, monkeypatch):
    # large problems find the edges with a critical triangle first and run the kernel up to a limit
    # behind the last of them, doubling while a class has not died (ahead = 10^9: from the last
    # birth itself, so that the limit has to double); with and without a threshold, ties, batches
    from flashtda.torch import _tuning
    g = torch.Generator().manual_seed(len(kind))
    B, n = (2, 60) if kind == "grid" else (1, 90)
    if kind == "grid":
        x = torch.randint(0, 6, (B, n, 3), generator=g).double()
    elif kind == "square":
        x = torch.rand(B, n, 2, generator=g, dtype=torch.float64)
    else:
        x = torch.randn(B, n, 16 if kind == "gauss" else 3, generator=g, dtype=torch.float64)
    if kind == "sphere":
        x = x / x.norm(dim=2, keepdim=True) + 0.05 * torch.randn(x.shape, generator=g, dtype=torch.float64)
    D = torch.cdist(x, x)
    for threshold in (None, float(D.quantile(0.3)), float(D.median())):
        monkeypatch.setattr(_tuning, "H2_STOP_MIN", 1 << 62)
        want = h2.rips_h2_pairs(D, threshold)
        monkeypatch.setattr(_tuning, "H2_STOP_MIN", 0)
        monkeypatch.setattr(_tuning, "H2_STOP_AHEAD", ahead)
        got = h2.rips_h2_pairs(D, threshold)
        assert all(torch.equal(a, b) for a, b in zip(got, want))
