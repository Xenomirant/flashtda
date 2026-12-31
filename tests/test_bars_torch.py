'''Bars layer in PyTorch: values from coordinates against values from distance matrices.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flashtda.torch import bars, distances, subsample  # noqa: E402
from _reference import ref_dist, ref_mst_weight  # noqa: E402


def clouds(B=5, n=24, d=6, seed=0):
    return torch.tensor(np.random.default_rng(seed).normal(size=(B, n, d)))


@pytest.mark.parametrize("dim", [0, 1])
def test_cloud_bars_equal_rips_bars(dim):
    x = clouds().requires_grad_()
    from_points, mask = bars.cloud_bars(x, dim)
    from_matrix, mask2 = bars.rips_bars(distances.pairwise_distances(x), dim)
    assert torch.equal(mask, mask2) and torch.allclose(from_points, from_matrix)
    g1, = torch.autograd.grad(from_points.square().sum(), x)
    g2, = torch.autograd.grad(from_matrix.square().sum(), x)
    assert bool(torch.isfinite(g1).all()) and torch.allclose(g1, g2)


def test_dimension_zero():
    x = clouds()
    birth, death, mask, _ = bars.rips_pairs(distances.pairwise_distances(x), 0)
    assert torch.equal(birth[..., 0], birth[..., 1]) and bool(mask.all()) and death.shape == (5, 23, 2)
    values, _ = bars.h0_bars(distances.pairwise_distances(x))
    assert float(values[..., 0].abs().sum()) == 0
    for i in range(5):
        assert np.isclose(float(values[i, :, 1].sum()), ref_mst_weight(ref_dist(x[i].numpy())))


def test_dimension_zero_equal_distances():
    # integer points, some of them repeated: zero distances and many ties
    x = torch.tensor(np.random.default_rng(12).integers(0, 4, size=(5, 30, 3)).astype(float))
    values, mask = bars.h0_bars(distances.pairwise_distances(x))
    assert bool(mask.all()) and values.shape == (5, 29, 2)
    for i in range(5):
        assert np.isclose(float(values[i, :, 1].sum()), ref_mst_weight(ref_dist(x[i].numpy())))


@pytest.mark.parametrize("method", ["minimax", "boruvka", "prim", "auto"])
@pytest.mark.parametrize("ties", [False, True])
def test_spanning_tree_methods(method, ties):
    from flashtda.torch.mst import mst_edges
    rng = np.random.default_rng(3)
    x = rng.integers(0, 4, size=(4, 40, 3)).astype(float) if ties else rng.normal(size=(4, 40, 3))
    D = distances.pairwise_distances(torch.tensor(x))
    edges = mst_edges(D, method)
    assert edges.shape == (4, 39, 2) and torch.equal(mst_edges(D[0], method), edges[0])
    for i in range(4):
        assert np.isclose(float(D[i, edges[i, :, 0], edges[i, :, 1]].sum()), ref_mst_weight(ref_dist(x[i])))


def test_cloud_bars_orders_in_many_coordinates():
    # order "differences": the pairs from differences at every width (`torch.cdist` above 128 coordinates), as with
    # WIDE_GRAM off; "exact" (the float64 Gram matrix there) the same bars on these clouds; an unknown order is refused
    from flashtda.torch import _tuning
    x = torch.randn(3, 30, 300, generator=torch.Generator().manual_seed(7))
    for dim in (0, 1):
        diff, exact = bars.cloud_bars(x, dim, "differences"), bars.cloud_bars(x, dim, "exact")
        _tuning.WIDE_GRAM = False
        try:
            off = bars.cloud_bars(x, dim, "exact")
        finally:
            _tuning.WIDE_GRAM = True
        assert all(torch.equal(a, b) for a, b in zip(diff, off))
        assert torch.equal(exact[1], diff[1]) and torch.allclose(exact[0], diff[0], rtol=1e-5)
    with pytest.raises(ValueError, match="differences"):
        bars.cloud_bars(x, 1, "difference")


def test_distances():
    x = clouds()
    ref = np.stack([ref_dist(c.numpy()) for c in x])
    assert np.allclose(distances.pairwise_distances(x).numpy(), ref)
    assert np.allclose(distances.gram_distances(x).numpy(), ref)
    assert np.allclose(distances.gram_distances(x.float() + 1000).numpy(), ref, atol=1e-3)     # float64 inside
    pairs = torch.tensor([[[0, 1], [3, 3], [5, 2]]]).expand(5, 3, 2)
    y = x.clone().requires_grad_()
    d = distances.pair_distances(y, pairs)
    assert np.allclose(d.detach().numpy(), ref[:, [0, 3, 5], [1, 3, 2]])
    d.sum().backward()
    assert bool(torch.isfinite(y.grad).all()) and float(y.grad[:, 3].abs().sum()) == 0


@pytest.mark.parametrize("dim", [0, 1])
def test_subset_values_agree(dim):
    x = torch.tensor(np.random.default_rng(1).normal(size=(200, 6)), requires_grad=True)
    idx = subsample.sample_subsets(200, 20, 8, generator=torch.Generator().manual_seed(0))
    a, mask = subsample.subset_bars(x, idx, dim, values="points")
    b, mask_b = subsample.subset_bars(x, idx, dim, values="gram")
    c, mask_c = subsample.subset_bars(distances.pairwise_distances(x), idx, dim, dist=True)
    assert torch.equal(mask, mask_b) and torch.equal(mask, mask_c)
    assert torch.allclose(a, b) and torch.allclose(a, c)
    ga, = torch.autograd.grad(a.square().sum(), x)
    gb, = torch.autograd.grad(b.square().sum(), x)
    h, mask_h = subsample.subset_bars(x, idx, dim, values="hybrid")
    gh, = torch.autograd.grad(h.square().sum(), x)
    assert torch.allclose(ga, gb) and torch.equal(mask, mask_h) and torch.allclose(a, h) and torch.allclose(ga, gh)


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_batch_size_gives_the_same_pairs(dim):
    from flashtda.torch import bars
    x = torch.randn(5, 30, 3, generator=torch.Generator().manual_seed(dim), dtype=torch.float64)
    D = torch.cdist(x, x)
    want = bars.rips_pairs(D, dim, threshold=1.5)
    got = bars.rips_pairs(D, dim, threshold=1.5, batch_size=2)
    P = want.mask.shape[1]
    for a, b in zip(want, got):
        assert torch.equal(a, b[:, :P]) and not b[:, P:].any()
    b1, m1 = bars.cloud_bars(x, dim, batch_size=3)
    b2, m2 = bars.cloud_bars(x, dim)
    assert torch.equal(m1[:, :m2.shape[1]], m2) and torch.allclose(b1[:, :b2.shape[1]], b2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("order", ["exact", "gram"])
def test_half_precision_coordinates_are_computed_in_float32(dtype, order):
    # mixed-precision training hands over bf16 / fp16 activations: the result is that of float32 on
    # the same values (not the tied filtration of half-precision distances), the gradient in the input dtype
    from flashtda.torch import bars
    x = torch.randn(2, 40, 6, generator=torch.Generator().manual_seed(1)).to(dtype).requires_grad_()
    for dim in (0, 1):
        b, m = bars.cloud_bars(x, dim, order=order)
        ref, mr = bars.cloud_bars(x.detach().float(), dim, order=order)
        assert b.dtype == torch.float32 and torch.equal(m, mr) and torch.allclose(b, ref)
        (b[..., 1] - b[..., 0]).sum().backward()
        assert x.grad.dtype == dtype and bool(torch.isfinite(x.grad).all())


def half_clouds(kind, B=3, n=200, d=256, seed=0):
    '''Activation-like bf16 clouds: low rank plus noise; with rogue coordinates (a large value shared by every
    point in a few coordinates); with every point twice (zero distances).'''
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, n, 8, generator=g) @ torch.randn(8, d, generator=g) / 2 + 0.3 * torch.randn(B, n, d, generator=g)
    if kind == "rogue":
        x[..., :4] += 60.0
    if kind == "duplicates":
        x[:, 1::2] = x[:, ::2]
    return x.bfloat16()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the half-precision product with float32 accumulation is CUDA only")
@pytest.mark.parametrize("kind", ["activations", "rogue", "duplicates"])
def test_half_precision_gram(kind):
    x = half_clouds(kind).cuda()
    exact = torch.cdist(x.double(), x.double(), compute_mode="donot_use_mm_for_euclid_dist")
    D = distances.gram_distances(x, torch.bfloat16)
    assert D.dtype == torch.float32 and float((D.double() - exact).abs().max() / exact.max()) < 1e-4
    # the derivative rule against differentiating the squared distances in float64
    xr = x.double().requires_grad_()
    W = torch.randn(D.shape, device="cuda", dtype=torch.float64)
    sq = (xr[:, :, None] - xr[:, None]).square().sum(-1)
    want, = torch.autograd.grad((W * sq).sum(), xr)
    xh = x.clone().requires_grad_()
    got, = torch.autograd.grad((W.float() * distances._HalfSquares.apply(xh)).sum(), xh)
    assert got.dtype == torch.bfloat16 and float((got.double() - want).abs().max() / want.abs().max()) < 2e-2
    # the default route of a bf16 cloud: the same bars as the exact route on the same values
    for dim in (0, 1):
        b, m = bars.cloud_bars(x, dim)
        b0, m0 = bars.cloud_bars(x.float(), dim, order="exact")
        assert int(m.sum()) == int(m0.sum())
        lengths = lambda b, m: torch.sort((b[..., 1] - b[..., 0]).masked_fill(~m, 0).flatten()).values
        assert float((lengths(b, m) - lengths(b0, m0)).abs().max() / exact.max()) < 1e-3


@pytest.mark.parametrize("width", [3, 200])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_cycle_and_gradient(width, dtype):
    from _reference import offset_cycle
    points, interval, grad = offset_cycle(width)
    x = torch.tensor(points[None], dtype=dtype, requires_grad=True)
    b, m = bars.cloud_bars(x)
    assert int(m.sum()) == 1
    np.testing.assert_allclose(b[m].detach().numpy()[0], interval, rtol=1e-6)
    g, = torch.autograd.grad(b[m].diff(dim=-1).sum(), x)
    assert torch.equal(g[0], torch.tensor(grad, dtype=dtype))


def test_mst_input_guards():
    from flashtda.torch import _compiled
    with pytest.raises(ValueError, match="n, n"):
        bars.rips_bars(torch.zeros(1, 2, 3), 0)
    with pytest.raises(ValueError, match="square"):
        _compiled.mst(torch.zeros(1, 2, 3))
    with pytest.raises(ValueError, match="float32"):
        _compiled.mst_points(torch.zeros(1, 3, 2, dtype=torch.float16))
    with pytest.raises(ValueError, match="mask"):
        _compiled.mst_points(torch.zeros(1, 3, 2), torch.zeros(1, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="CUDA"):
        _compiled.mst(torch.zeros(1, 2, 2, device="cpu"))
    with pytest.raises(ValueError, match="real"):
        bars.cloud_bars(torch.zeros(1, 3, 2, dtype=torch.complex64), 0)
