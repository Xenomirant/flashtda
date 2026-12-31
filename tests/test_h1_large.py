'''Larger clouds: the retraction prototype against Gudhi and against the cohomology prototype.'''
import numpy as np
import pytest

gd = pytest.importorskip("gudhi")
torch = pytest.importorskip("torch")

from prototypes import h1_cohomology, h1_morse  # noqa: E402


def gudhi_h1(x):
    st = gd.RipsComplex(points=x).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2)
    bars = st.persistence_intervals_in_dimension(1)
    bars = bars[bars[:, 1] > bars[:, 0]] if len(bars) else np.zeros((0, 2))
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


def cloud(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "gauss2":
        return rng.normal(size=(n, 2))
    if kind == "gauss8":
        return rng.normal(size=(n, 8))
    if kind == "gauss768":
        return rng.normal(size=(n, 768))
    if kind == "cone768":
        return 5.0 + rng.normal(size=(n, 16)) @ rng.normal(size=(16, 768)) + 0.1 * rng.normal(size=(n, 768))
    if kind == "clusters":
        centers = 6 * rng.normal(size=(6, 16))
        return centers[rng.integers(6, size=n)] + rng.normal(size=(n, 16))
    if kind == "circle":
        t = rng.uniform(0, 2 * np.pi, n)
        return np.stack((np.cos(t), np.sin(t)), 1) + 0.05 * rng.normal(size=(n, 2))
    if kind == "two_circles":
        t = rng.uniform(0, 2 * np.pi, n)
        c = np.where(np.arange(n) % 2 == 0, 0.0, 3.0)
        return np.stack((np.cos(t) + c, np.sin(t)), 1) + 0.05 * rng.normal(size=(n, 2))
    if kind == "torus":
        u, v = rng.uniform(0, 2 * np.pi, (2, n))
        return np.stack(((2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)), 1)


KINDS = ["gauss2", "gauss8", "gauss768", "cone768", "clusters", "circle", "two_circles", "torus"]


def sorted_bars(D, pairs):
    b, d = pairs
    bars = torch.stack((D[b[:, 0], b[:, 1]], D[d[:, 0], d[:, 1]]), 1).numpy()
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n,seed", [(100, 0), (150, 1)])
def test_morse_matches_gudhi(kind, n, seed):
    x = cloud(kind, n, seed)
    D = torch.cdist(torch.tensor(x), torch.tensor(x))
    ours = sorted_bars(D, h1_morse.rips_h1_pairs(D))
    ref = gudhi_h1(x)
    assert ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_morse_matches_cohomology_prototype(kind):
    x = cloud(kind, 80, 2)
    D = torch.cdist(torch.tensor(x), torch.tensor(x))
    np.testing.assert_array_equal(sorted_bars(D, h1_morse.rips_h1_pairs(D)), sorted_bars(D, h1_cohomology.rips_h1_pairs(D)))
