'''H2 prototype against Gudhi, and its consistency with the H1 pairs.'''
import numpy as np
import pytest

gd = pytest.importorskip("gudhi")
torch = pytest.importorskip("torch")

from prototypes import h1_morse, h2_morse  # noqa: E402

KINDS = ["gauss3", "gauss8", "gauss64", "sphere", "torus", "clusters"]


def cloud(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind.startswith("gauss"):
        return rng.normal(size=(n, int(kind[5:])))
    if kind == "sphere":
        x = rng.normal(size=(n, 3))
        return x / np.linalg.norm(x, axis=1, keepdims=True) + 0.05 * rng.normal(size=(n, 3))
    if kind == "torus":
        u, v = rng.uniform(0, 2 * np.pi, (2, n))
        return np.stack(((2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)), 1)
    centers = 6 * rng.normal(size=(4, 8))
    return centers[rng.integers(4, size=n)] + rng.normal(size=(n, 8))


def gudhi_h2(x, dist=False):
    st = (gd.RipsComplex(distance_matrix=x) if dist else gd.RipsComplex(points=x)).create_simplex_tree(max_dimension=3)
    st.compute_persistence(homology_coeff_field=2)
    bars = st.persistence_intervals_in_dimension(2)
    bars = bars[bars[:, 1] > bars[:, 0]] if len(bars) else np.zeros((0, 2))
    return np.sort(bars, axis=0)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [5, 12, 24, 36])
def test_matches_gudhi(kind, n):
    for seed in range(2):
        x = cloud(kind, n, seed)
        D = torch.cdist(torch.tensor(x), torch.tensor(x))
        birth, death, stats = h2_morse.rips_h2_pairs(D, return_stats=True)
        ours = np.sort(h2_morse.h2_bars(D).numpy(), axis=0)
        ref = gudhi_h2(x)
        assert ours.shape == ref.shape and np.allclose(ours, ref)
        # the critical triangles that are not births of H2 are the deaths of H1
        assert stats["K"] - stats.get("paired", 0) == h1_morse.rips_h1_pairs(D)[0].shape[0]


def test_sphere_has_a_long_bar():
    x = cloud("sphere", 40, 1)
    D = torch.cdist(torch.tensor(x), torch.tensor(x))
    bars = h2_morse.h2_bars(D)
    assert float((bars[:, 1] - bars[:, 0]).max()) > 0.2


def test_small_and_gradient():
    assert h2_morse.rips_h2_pairs(torch.zeros(3, 3))[0].shape == (0, 2)
    x = torch.tensor(cloud("sphere", 20, 0), requires_grad=True)
    bars = h2_morse.h2_bars(torch.cdist(x, x))
    (bars[:, 1] - bars[:, 0]).sum().backward()
    assert bool(torch.isfinite(x.grad).all()) and (bars.shape[0] == 0 or float(x.grad.abs().sum()) > 0)
