"""GUDHI's diagram values must map to the actual endpoint edges on ties."""
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("dim", [1, 2])
def test_gudhi_tied_edges(monkeypatch, dim):
    rips = pytest.importorskip("gudhi.sklearn.rips_persistence").RipsPersistence
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import bench_library_wall as bench

    n = 64//dim
    m = 2*(dim+1)
    distances = np.full((3, n, n), 3., dtype="f")
    # A square or octahedron. All cross edges tie, so the final cross
    # edge in lexicographic order births the cycle. The first diagonal kills it.
    group = np.arange(m)//2
    distances[1, :m, :m] = 1 + (group[:, None] == group[None, :])
    distances[:, np.arange(n), np.arange(n)] = 0
    counts = np.full_like(distances, -1.)
    model = rips(dim, input_type="full distance matrix", num_collapses=0,
                 homology_coeff_field=2, n_jobs=1).fit([])
    for name, value in dict(shared=distances, counts=counts, gudhi={dim: model},
                            triangle={dim: np.triu_indices(n, 1)}).items():
        monkeypatch.setattr(bench, name, value, raising=False)
    bench.pair(("GUDHI", dim, 1, 3))
    expected = np.zeros_like(distances)
    expected[0] = -1  # owned by a different worker
    expected[1, m-3, m-1] = expected[1, 0, 1] = 1
    np.testing.assert_array_equal(counts, expected)
