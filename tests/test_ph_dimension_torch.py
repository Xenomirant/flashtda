'''
Persistent-homology dimension and distances of snapshots in PyTorch.

What can go wrong, listed before the code was written, each with its test below:
- snapshots that differ by far less than their norm (iterates of training near convergence): a Gram
  matrix of the snapshots themselves cancels;
- equal snapshots: zero distances and a finite gradient;
- blocks of different shapes, blocks cut into chunks, half precision, a block of another length;
- the energies E of the subsets and the fitted dimension against an independent computation
  (SciPy's spanning tree, Ripser, a line fit in NumPy);
- sets of known dimension: a segment, a square, a random walk (the path of a diffusion has dimension 2);
- a cloud that looks infinite-dimensional (far more coordinates than points): the slope reaches 1;
- a size at which the subsets have no bars (degree 1): no logarithm of zero;
- the gradient against finite differences; a distance matrix in place of coordinates.
'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")
scipy_mst = pytest.importorskip("scipy.sparse.csgraph").minimum_spanning_tree

from flashtda.torch import distances, subsample  # noqa: E402
from _reference import ref_dist  # noqa: E402


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def walk(n, d, seed=0):
    return torch.randn((n, d), dtype=torch.float64, generator=gen(seed)).cumsum(dim=0)


# distances of snapshots

def snapshots(K=40, seed=0):
    '''Blocks (K, ...) of float32 snapshots: a base of norm about 500 plus a walk with steps of 1e-3.'''
    shapes, g = [(64, 32), (64,), (200, 10)], gen(seed)
    return [(5 * torch.randn(s, generator=g) + 1e-3 * torch.randn((K, *s), generator=g).cumsum(dim=0)).float() for s in shapes]


def exact(blocks):
    x = torch.cat([b.double().flatten(1) for b in blocks], dim=1)
    sq = (x[:, None] - x[None]).square().sum(dim=-1)
    pos = sq > 0                                                   # no gradient through the root at zero
    return torch.where(pos, torch.where(pos, sq, torch.ones_like(sq)).sqrt(), torch.zeros_like(sq))


def test_snapshots_near_a_large_base():
    blocks = snapshots()
    D, ref = distances.block_distances(blocks), exact(blocks)
    assert D.dtype == torch.float32 and D.shape == (40, 40) and torch.equal(D, D.T)
    assert float((D.double() - ref).abs().max() / ref[ref > 0].min()) < 1e-6      # error against the smallest distance
    # what the test guards against: the Gram matrix of the snapshots themselves in their precision
    x = torch.cat([b.flatten(1) for b in blocks], dim=1)
    naive = (x.square().sum(1)[:, None] + x.square().sum(1)[None] - 2 * x @ x.T).clamp(min=0).sqrt()
    assert float((naive.double() - ref).abs().max() / ref[ref > 0].min()) > 1


def test_chunks_and_shapes():
    blocks = snapshots()
    D = distances.block_distances(blocks)
    assert torch.allclose(D, distances.block_distances(blocks, max_bytes=40 * 8 * 7), rtol=1e-6, atol=0)
    assert torch.allclose(D, distances.block_distances(iter([torch.cat([b.flatten(1) for b in blocks], dim=1)])), rtol=1e-6, atol=0)
    with pytest.raises(ValueError):
        distances.block_distances([blocks[0], blocks[1][:-1]])
    half = distances.block_distances([b.to(torch.bfloat16) for b in blocks])
    assert half.dtype == torch.float32 and bool(torch.isfinite(half).all())


def test_equal_snapshots_and_gradient():
    blocks = [b.double().requires_grad_() for b in snapshots(K=12)]
    with torch.no_grad():
        blocks[0][5], blocks[1][5], blocks[2][5] = blocks[0][2], blocks[1][2], blocks[2][2]      # snapshot 5 equals snapshot 2
    D = distances.block_distances(blocks)
    assert float(D.detach()[2, 5]) < 1e-7 * float(D.detach().max()) and float(D.detach().diagonal().abs().max()) == 0
    weight = torch.rand((12, 12), dtype=torch.float64, generator=gen(1))
    got = torch.autograd.grad((D * weight).sum(), blocks)
    want = torch.autograd.grad((exact(blocks) * weight).sum(), blocks)
    for a, b in zip(got, want):
        assert bool(torch.isfinite(a).all())
        assert torch.allclose(a, b, rtol=1e-6, atol=1e-9 * float(b.abs().max()))


# the dimension

def ref_energy(D, dim, alpha):
    if dim == 0:
        return float((scipy_mst(D).data ** alpha).sum())
    ripser = pytest.importorskip("ripser").ripser
    bars = ripser(D, maxdim=dim, distance_matrix=True)["dgms"][dim]
    return float(((bars[:, 1] - bars[:, 0]) ** alpha).sum())


@pytest.mark.parametrize("dim,alpha,dist", [(0, 1.0, False), (0, 0.5, True), (0, 2.5, False), (1, 1.0, False), (1, 1.0, True)])
def test_against_reference(dim, alpha, dist):
    x = torch.rand((400, 3), dtype=torch.float64, generator=gen())
    D = ref_dist(x.numpy())
    sizes = (60, 120, 240, 400)
    value, used, E = subsample.ph_dimension(torch.tensor(D) if dist else x, dim, alpha, sizes, subsets=3, dist=dist, generator=gen(5))
    assert used.tolist() == list(sizes) and E.shape == (4, 3)
    g = gen(5)                                                     # the same subsets, drawn in the same order
    ref = []
    for size in sizes:
        idx = torch.arange(400)[None] if size == 400 else subsample.sample_subsets(400, size, 3, generator=g)
        ref.append([ref_energy(D[np.ix_(row, row)], dim, alpha) for row in idx.numpy()] * (3 // len(idx)))
    tol = 1e-9 if dim == 0 else 1e-6                               # Ripser works in float32
    assert np.allclose(E.numpy(), np.array(ref), rtol=tol)
    slope = np.polyfit(np.log(sizes), np.log(np.mean(ref, axis=1)), 1)[0]
    assert abs(float(value) - alpha / (1 - slope)) < 10 * tol


@pytest.mark.parametrize("name,expected", [("segment", 1.0), ("square", 2.0), ("walk", 2.0)])
def test_known_dimensions(name, expected):
    g = gen(2)
    if name == "segment":                                          # a segment in 10 dimensions
        x = torch.rand((2000, 1), dtype=torch.float64, generator=g) * torch.randn((1, 10), dtype=torch.float64, generator=g)
    elif name == "square":
        x = torch.rand((2000, 2), dtype=torch.float64, generator=g)
    else:                                                          # a random walk in 300 dimensions
        x = walk(2000, 300, 2)
    value = float(subsample.ph_dimension(x, generator=gen(3))[0])
    assert abs(value - expected) < 0.15 * expected, value


def test_more_coordinates_than_points():
    x = torch.randn((300, 5000), dtype=torch.float64, generator=gen())
    value, _, E = subsample.ph_dimension(x, generator=gen(1))
    assert not 0 < float(value) < 50                               # all distances nearly equal: the slope is 1, no finite dimension


def test_sizes():
    x = torch.rand((60, 2), dtype=torch.float64, generator=gen())
    with pytest.raises(ValueError, match="sizes"):
        subsample.ph_dimension(x)                                  # the default sizes start at 40 points
    with pytest.raises(ValueError, match="sizes"):
        subsample.ph_dimension(x, sizes=(30,))
    line = torch.arange(200, dtype=torch.float64)[:, None] * torch.ones((1, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="no bars"):
        subsample.ph_dimension(line, dim=1, sizes=(50, 100, 200))  # points of a line: no H1


@pytest.mark.parametrize("dim", [0, 1])
def test_gradient(dim):
    x = torch.rand((90, 2), dtype=torch.float64, generator=gen(4)).requires_grad_()
    def f(y):
        return subsample.ph_dimension(y, dim, sizes=(30, 50, 70, 90), subsets=4, values="points", generator=gen(6))[0]
    grad = torch.autograd.grad(f(x), x)[0]
    assert bool(torch.isfinite(grad).all()) and float(grad.abs().max()) > 0
    direction = torch.randn(x.shape, dtype=torch.float64, generator=gen(7))
    h = 1e-6
    with torch.no_grad():
        numeric = (f(x + h * direction) - f(x - h * direction)) / (2 * h)
    assert abs(float((grad * direction).sum()) - float(numeric)) < 1e-4 * max(1.0, abs(float(numeric)))
