'''Subsample averaging in PyTorch: subsets, bars of the subsets, landscapes, gradients.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from prototypes import h1_morse  # noqa: E402
from flashtda.torch import bars as torch_bars, subsample, summaries  # noqa: E402
from _reference import ref_dist, ref_landscapes, ref_mst_weight  # noqa: E402


def data(n=300, d=6, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d))


def subsets(n, size, count, seed=0):
    return subsample.sample_subsets(n, size, count, generator=torch.Generator().manual_seed(seed))


def test_subsets_are_distinct_and_reproducible():
    idx = subsets(100, 30, 50)
    assert idx.shape == (50, 30) and int(idx.min()) >= 0 and int(idx.max()) < 100
    assert all(len(set(row.tolist())) == 30 for row in idx)
    assert torch.equal(idx, subsets(100, 30, 50)) and not torch.equal(idx, subsets(100, 30, 50, seed=1))
    assert sorted(subsets(7, 7, 1)[0].tolist()) == list(range(7))


def test_subsets_are_uniform():
    idx = subsets(20, 5, 20000)
    freq = torch.bincount(idx.flatten(), minlength=20) / 20000
    assert float((freq - 0.25).abs().max()) < 0.02


@pytest.mark.parametrize("dist", [False, True])
def test_bars_of_subsets(dist):
    x = data()
    idx = subsets(len(x), 20, 12)
    xt = torch.tensor(ref_dist(x) if dist else x)
    bars1, mask1 = subsample.subset_bars(xt, idx, dim=1, dist=dist)
    bars0, mask0 = subsample.subset_bars(xt, idx, dim=0, dist=dist)
    assert bars0.shape == (12, 19, 2) and bool(mask0.all())
    for i, row in enumerate(idx.numpy()):
        D = ref_dist(x[row])
        assert np.isclose(float(bars0[i, :, 1].sum()), ref_mst_weight(D))
        ref = h1_morse.h1_bars(torch.tensor(D)).numpy()
        got = bars1[i][mask1[i]].numpy()
        assert got.shape == ref.shape and np.allclose(np.sort(got, axis=0), np.sort(ref, axis=0))
        assert float(bars1[i][~mask1[i]].abs().sum()) == 0


@pytest.mark.parametrize("dim", [0, 1])
def test_chunks_give_the_same_result(dim):
    x = torch.tensor(data())
    idx = subsets(len(x), 16, 9)
    grid = torch.linspace(0, 4, 40, dtype=torch.float64)
    whole = subsample.subset_bars(x, idx, dim)
    parts = subsample.subset_bars(x, idx, dim, max_bytes=1)
    assert torch.equal(whole[1], parts[1]) and torch.allclose(whole[0], parts[0])
    assert torch.allclose(subsample.mean_landscape(x, idx, grid, dim=dim), subsample.mean_landscape(x, idx, grid, dim=dim, max_bytes=1))
    assert torch.allclose(subsample.mean_total_persistence(x, idx, dim=dim), subsample.mean_total_persistence(x, idx, dim=dim, max_bytes=1))
    assert torch.allclose(subsample.mean_total_persistence(x, idx, dim=dim), summaries.total_persistence(*whole).mean())


@pytest.mark.parametrize("levels", [1, 3, 40])
def test_landscapes_against_reference(levels):
    x = torch.tensor(data())
    idx = subsets(len(x), 24, 6)
    grid = np.linspace(0, 4, 57)
    for dim in (0, 1):
        bars, mask = subsample.subset_bars(x, idx, dim)
        got = summaries.landscapes(bars, mask, torch.tensor(grid), levels).numpy()
        assert got.shape == (6, levels, 57)
        for i in range(6):
            assert np.allclose(got[i], ref_landscapes(bars[i][mask[i]].numpy(), grid, levels))


def test_circle_has_one_long_bar():
    t = np.random.default_rng(0).uniform(0, 2 * np.pi, 2000)
    x = torch.tensor(np.stack((np.cos(t), np.sin(t)), 1))
    idx = subsets(len(x), 48, 64)
    lam = subsample.mean_landscape(x, idx, torch.linspace(0, 2, 200, dtype=torch.float64), levels=2)
    assert float(lam[0].max()) > 0.4 and float(lam[1].max()) < 0.05


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("p", [0.5, 1.0, 2.0])
def test_gradients(dim, p):
    x = torch.tensor(data(), requires_grad=True)
    idx = subsets(len(x), 20, 16)
    grid = torch.linspace(0, 4, 30, dtype=torch.float64)
    loss = subsample.mean_landscape(x, idx, grid, dim=dim).square().sum() + subsample.mean_total_persistence(x, idx, p, dim)
    loss.backward()
    assert bool(torch.isfinite(x.grad).all()) and float(x.grad.abs().sum()) > 0
    used = torch.zeros(len(x), dtype=torch.bool)
    used[idx.flatten()] = True
    assert float(x.grad[~used].abs().sum()) == 0


def test_average_converges():
    x = torch.tensor(data(n=400, d=3))
    grid = torch.linspace(0, 3, 50, dtype=torch.float64)
    ref = subsample.mean_landscape(x, subsets(400, 16, 4000, seed=1), grid)
    err = [float((subsample.mean_landscape(x, subsets(400, 16, c, seed=2), grid) - ref).abs().max()) for c in (10, 1000)]
    assert err[1] < 0.5 * err[0]


def test_equal_distances():
    '''Points of a grid have many equal distances. The bars of positive length do not depend on the order of ties.'''
    gd = pytest.importorskip("gudhi")
    g = np.stack(np.meshgrid(np.arange(5.0), np.arange(5.0)), -1).reshape(-1, 2)
    x = np.concatenate((g, g[:6] + 0.5))
    st = gd.RipsComplex(points=x).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2)
    ref = st.persistence_intervals_in_dimension(1)
    ref = ref[ref[:, 1] > ref[:, 0]]
    bars, mask = torch_bars.rips_bars(torch.tensor(ref_dist(x))[None], 1)
    got = bars[0][mask[0]].numpy()
    got = got[got[:, 1] > got[:, 0]]
    assert got.shape == ref.shape and np.allclose(np.sort(got, axis=0), np.sort(ref, axis=0))
