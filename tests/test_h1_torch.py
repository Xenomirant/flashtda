import numpy as np
import pytest

gd = pytest.importorskip("gudhi")
torch = pytest.importorskip("torch")

from prototypes import h1_cohomology, h1_dense, h1_morse
from prototypes.h1_dense import rips_h1_pairs


def gudhi_h1(x):
    st = gd.RipsComplex(points=x).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2)
    bars = st.persistence_intervals_in_dimension(1)
    bars = bars[bars[:, 1] > bars[:, 0]] if len(bars) else np.zeros((0, 2))
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


def clouds():
    rng = np.random.default_rng(0)
    for n in (5, 8, 12, 20, 30, 40):
        for d in (2, 3, 8, 64):
            yield f"gauss n={n} d={d}", rng.normal(size=(n, d))
    for n in (16, 32, 40):
        t = rng.uniform(0, 2 * np.pi, n)
        yield f"circle n={n}", np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(n, 2))
        u, v = rng.uniform(0, 2 * np.pi, (2, n))
        yield f"torus n={n}", np.stack(((2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)), 1)


@pytest.mark.parametrize("impl", [h1_dense, h1_cohomology, h1_morse], ids=["dense", "cohomology", "morse"])
@pytest.mark.parametrize("name,x", list(clouds()), ids=[c[0] for c in clouds()])
def test_matches_gudhi(name, x, impl):
    D = torch.cdist(torch.tensor(x), torch.tensor(x))
    ours = impl.h1_bars(D).numpy()
    ours = ours[np.lexsort((ours[:, 1], ours[:, 0]))]
    ref = gudhi_h1(x)
    assert ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-12)


def test_gradient_flows():
    x = torch.tensor(np.random.default_rng(1).normal(size=(24, 3)), requires_grad=True)
    bars = h1_cohomology.h1_bars(torch.cdist(x, x))
    (bars[:, 1] - bars[:, 0]).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_positive_births_are_rng_edges():
    x = np.random.default_rng(2).normal(size=(30, 4))
    D = torch.cdist(torch.tensor(x), torch.tensor(x))
    _, _, s = rips_h1_pairs(D, return_stats=True)
    assert s["positive"] == s["rng_non_mst"] == int(h1_cohomology.critical_edges(D).sum())


def test_morse_pairs_every_critical_edge():
    for seed in range(5):
        x = np.random.default_rng(seed).normal(size=(36, 5))
        D = torch.cdist(torch.tensor(x), torch.tensor(x))
        _, _, s = h1_morse.rips_h1_pairs(D, return_stats=True)
        assert s["paired"] == s["K"] == int(h1_cohomology.critical_edges(D).sum())


@pytest.mark.parametrize("hops", [1, 2, 3])
def test_morse_hops_give_same_bars(hops):
    rng = np.random.default_rng(11)
    for x in (rng.normal(size=(40, 3)), rng.normal(size=(30, 64))):
        D = torch.cdist(torch.tensor(x), torch.tensor(x))
        b, d = h1_morse.rips_h1_pairs(D, hops=hops)
        ours = torch.stack((D[b[:, 0], b[:, 1]], D[d[:, 0], d[:, 1]]), 1).numpy()
        ours = ours[np.lexsort((ours[:, 1], ours[:, 0]))]
        np.testing.assert_allclose(ours, gudhi_h1(x), rtol=1e-9, atol=1e-12)
