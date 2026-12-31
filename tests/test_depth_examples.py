'''Configurations of notes/depth.tex with linear depth: the ladder of Theorem 2 and a planar example for the minimax rule.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from prototypes import h1_morse  # noqa: E402


def plane_points(m):
    return np.array([(0.0, 0.0), (1.0, -25.0), (28.0, -25.0)] + [(10.0 * 3 ** j, 0.0) for j in range(1, m + 1)])


@pytest.mark.parametrize("m", [5, 12, 20])
def test_plane_example_needs_linear_depth(m):
    x = plane_points(m)                      # coordinates up to 10 * 3^20, exact in float64
    D = torch.cdist(torch.tensor(x), torch.tensor(x), compute_mode="donot_use_mm_for_euclid_dist")
    birth, death, stats = h1_morse.rips_h1_pairs(D, return_stats=True)
    assert stats["K"] == 1 and stats["depth"] >= m - 1
    # the only class is born at the edge a x_1 of length 30
    assert sorted(birth[0].tolist()) == [0, 3]
    assert float(D[birth[0, 0], birth[0, 1]]) == 30.0


def test_plane_example_matches_gudhi():
    gd = pytest.importorskip("gudhi")
    x = plane_points(8)
    D = torch.cdist(torch.tensor(x), torch.tensor(x), compute_mode="donot_use_mm_for_euclid_dist")
    b, d = h1_morse.rips_h1_pairs(D)
    ours = np.array([[float(D[b[0, 0], b[0, 1]]), float(D[d[0, 0], d[0, 1]])]])
    st = gd.RipsComplex(points=x).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2)
    ref = st.persistence_intervals_in_dimension(1)
    ref = ref[ref[:, 1] > ref[:, 0]]
    np.testing.assert_allclose(ours, ref, rtol=1e-9)


def ladder_points(k):
    L = max(10.0, np.ceil(10 * np.sqrt(k)))
    sigma, beta = 0.9 / L, 0.25 / L
    a = [(i * sigma, float(i)) for i in range(k + 1)]
    b = [(L + i * beta, float(i)) for i in range(k + 1)]
    top = L - k * (sigma - beta)
    p = (a[k][0] + top / 30, k + 25 * top / 30)
    q = (a[k][0] + 28 * top / 30, k + 25 * top / 30)
    x = np.array(a + b + [p, q])
    return x + 1e-7 * np.random.default_rng(0).normal(size=x.shape)      # distinct distances


@pytest.mark.parametrize("k", [5, 15, 30])
def test_ladder_needs_linear_depth_for_every_rule(k):
    x = ladder_points(k)
    D = torch.cdist(torch.tensor(x), torch.tensor(x), compute_mode="donot_use_mm_for_euclid_dist")
    _, _, stats = h1_morse.rips_h1_pairs(D, return_stats=True)
    assert stats["depth"] >= 2 * k
    # the lunes of the rungs and of the diagonals are single points, so every witness rule is forced
    d = D.numpy()
    lune = lambda u, v: [w for w in range(len(x)) if w not in (u, v) and max(d[u, w], d[w, v]) < d[u, v]]
    for i in range(k):
        assert lune(i, k + 1 + i) == [i + 1]                 # rung a_i b_i -> a_{i+1}
        assert lune(i + 1, k + 1 + i) == [k + 2 + i]          # diagonal a_{i+1} b_i -> b_{i+1}
    assert lune(k, 2 * k + 1) == []                           # top rung is an RNG edge


def test_ladder_matches_gudhi():
    gd = pytest.importorskip("gudhi")
    x = ladder_points(8)
    D = torch.cdist(torch.tensor(x), torch.tensor(x), compute_mode="donot_use_mm_for_euclid_dist")
    b, d = h1_morse.rips_h1_pairs(D)
    ours = torch.stack((D[b[:, 0], b[:, 1]], D[d[:, 0], d[:, 1]]), 1).numpy()
    ours = ours[np.lexsort((ours[:, 1], ours[:, 0]))]
    st = gd.RipsComplex(points=x).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2)
    ref = st.persistence_intervals_in_dimension(1)
    ref = ref[ref[:, 1] > ref[:, 0]]
    ref = ref[np.lexsort((ref[:, 1], ref[:, 0]))]
    np.testing.assert_allclose(ours, ref, rtol=1e-9)
