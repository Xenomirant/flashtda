"""Benchmark adapters must map diagram values back to endpoint edges on ties."""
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


@pytest.mark.parametrize("dim", [1, 2])
def test_ripserpp_rank_mapping(monkeypatch, dim):
    """Test the packed input and structured barcode adapter without requiring a GPU."""
    import sys
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import bench_library_wall as bench

    n = 64 // dim
    u, v = np.triu_indices(n, 1)
    # Only (0, 1) is out of order. Every other edge is tied.
    distances = np.zeros((2, n, n), dtype="f")
    distances[0, 0, 1] = distances[0, 1, 0] = 1
    counts = np.full_like(distances, -1.)
    for name, value in dict(shared=distances, counts=counts, triangle={dim: (u, v)}).items():
        monkeypatch.setattr(bench, name, value, raising=False)
    packed = []

    def run(options, matrix):
        assert options == f"--format lower-distance --dim {dim}"
        packed.append(matrix)
        if len(packed) == 2:
            return {dim: np.array([])}
        bars = np.array([(1, len(u))], dtype=[("birth", "f4"), ("death", "f4")])
        return {dim: bars}

    monkeypatch.setitem(sys.modules, "ripserplusplus", SimpleNamespace(run=run))
    bench.pair(("Ripser++", dim, 0, 2))
    # Lower triangle starts with (1,0), (2,0), (2,1).
    np.testing.assert_array_equal(packed[0][:3], [len(u), 1, n-1])
    np.testing.assert_array_equal(packed[1][:3], [1, 2, n])
    expected = np.zeros_like(counts)
    expected[0, 0, 1:3] = 1
    np.testing.assert_array_equal(counts, expected)
