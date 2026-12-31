import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flashtda.torch.betti_matching import betti_matching_loss, betti_matching_pairs  # noqa: E402
from _reference import ref_betti_matching, ref_betti_matching_3d  # noqa: E402


def _images(rng, m, n, kind):
    pred = [rng.random((m, n)), rng.integers(0, 4, (m, n)) / 3.0, np.full((m, n), 0.5), (rng.random((m, n)) > 0.5) * 1.0,
            np.round(rng.random((m, n)), 1)][kind]                 # distinct values, ties, constant, binary, few levels
    label = (rng.random((m, n)) > [0.5, 0.0, 1.1, 0.8][kind % 4]) * 1.0  # random, full, empty, sparse
    return pred, label


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])     # CUDA: the compiled elder rule; CPU: sparse.h0_pairs


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("filtration", ["superlevel", "sublevel"])
@pytest.mark.parametrize("relative", [True, False])
def test_as_the_sequential_reference(filtration, relative, device):
    # one batch of images of every kind, against union-find in the order of the official code (which tests/_reference
    # follows; it gave the official code's losses on 480 pairs of images, 2026-12-10)
    rng = np.random.default_rng(3)
    for m, n in ((2, 2), (3, 7), (9, 5), (12, 12)):
        pairs = [_images(rng, m, n, k) for k in range(5) for _ in range(2)]
        pred = torch.tensor(np.stack([p for p, _ in pairs]))
        label = torch.tensor(np.stack([q for _, q in pairs]))
        got = betti_matching_loss(pred.to(device), label.to(device), filtration, relative)
        want = [ref_betti_matching(p, q, filtration, relative) for p, q in pairs]
        assert np.allclose(got.cpu().numpy(), want, rtol=1e-12, atol=1e-12), (m, n)


@pytest.mark.parametrize("device", DEVICES)
def test_image_matching_order(device):
    # A 3x3 counterexample to treating the image and Betti-Matching-3D
    # conventions as interchangeable. Distinct pixel values can still give
    # equal filtration values to multiple cells in the lower star.
    x = np.array([[.12, .56, .20], [.81, .66, .70], [.34, .83, .41]])
    y = np.array([[0., 0., 1.], [0., 1., 0.], [1., 1., 0.]])
    expected = ref_betti_matching(x, y, "sublevel", False)
    assert expected == pytest.approx(.7722 + 2 * .12 ** 2)
    p, q = (torch.tensor(a[None], device=device) for a in (x, y))
    loss = betti_matching_loss(p, q, "sublevel", False)
    assert loss.item() == pytest.approx(expected)


def test_gradient():
    # distinct values: the order holds under small changes, the loss is a polynomial of the values there
    x = torch.rand(2, 6, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    label = (torch.rand(2, 6, 5, generator=torch.Generator().manual_seed(1)) > 0.5).double()
    assert torch.autograd.gradcheck(lambda p: betti_matching_loss(p, label), (x.requires_grad_(),))


def test_zero_when_the_prediction_is_the_label():
    label = (torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(2)) > 0.5).float()
    assert torch.equal(betti_matching_loss(label.clone(), label), torch.zeros(3))


@pytest.mark.parametrize("device", DEVICES)
def test_thin_images(device):
    rng = np.random.default_rng(4)
    for m, n in ((1, 1), (1, 9), (9, 1), (2, 30)):                 # without the frame: no squares, or no edges at all
        pred, label = rng.random((1, m, n)), (rng.random((1, m, n)) > 0.5) * 1.0
        for relative in (True, False):
            got = betti_matching_loss(torch.tensor(pred, device=device), torch.tensor(label, device=device), relative=relative)
            assert np.isclose(float(got[0]), ref_betti_matching(pred[0], label[0], relative=relative), rtol=1e-12)


@pytest.mark.parametrize("shape", [(0, 4, 4), (0, 3, 3, 3)])
def test_no_images(shape):
    x = torch.rand(shape)
    pairs = betti_matching_pairs(x, x)
    assert [tuple(p.shape) for p in pairs] == [(0, 0, 4), (0, 0, 2), (0, 0, 2), (0, 2)]
    assert betti_matching_loss(x, x).shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_as_cpu():
    g = torch.Generator().manual_seed(5)
    pred = torch.sigmoid(4 * torch.nn.functional.avg_pool2d(torch.randn(4, 1, 64, 64, generator=g), 5, 1, 2))[:, 0]
    label = (torch.nn.functional.avg_pool2d(torch.randn(4, 1, 64, 64, generator=g), 7, 1, 3)[:, 0] > 0.1).float()
    a = pred.clone().requires_grad_()
    b = pred.cuda().requires_grad_()
    la, lb = betti_matching_loss(a, label), betti_matching_loss(b, label.cuda())
    la.sum().backward(); lb.sum().backward()
    assert torch.allclose(la, lb.cpu(), rtol=1e-5) and torch.allclose(a.grad, b.grad.cpu(), atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_precision(dtype):
    # computed in float32 from the half-precision values: the loss of their float32 copies, the gradient in the input's dtype
    g = torch.Generator().manual_seed(6)
    pred = torch.rand(3, 20, 20, generator=g).to(dtype).requires_grad_()
    label = (torch.rand(3, 20, 20, generator=g) > 0.5).to(dtype)
    full = pred.detach().float().requires_grad_()
    a, b = betti_matching_loss(pred, label), betti_matching_loss(full, label.float())
    a.sum().backward(); b.sum().backward()
    assert a.dtype == torch.float32 and torch.equal(a, b) and pred.grad.dtype == dtype and torch.equal(pred.grad, full.grad.to(dtype))


def test_pairs_given():
    # the loss from the pairs found once equals the loss that finds them; the pairs carry indices only
    g = torch.Generator().manual_seed(7)
    pred, label = torch.rand(3, 12, 10, generator=g), (torch.rand(3, 12, 10, generator=g) > 0.5).float()
    pairs = betti_matching_pairs(pred, label)
    assert all(not p.is_floating_point() for p in pairs)
    assert torch.equal(betti_matching_loss(pred, label, pairs=pairs), betti_matching_loss(pred, label))


def _volumes(rng, shape, kind):
    pred = [rng.random(shape), rng.integers(0, 4, shape) / 3.0, np.full(shape, 0.5), (rng.random(shape) > 0.5) * 1.0,
            np.round(rng.random(shape), 1)][kind]
    label = (rng.random(shape) > [0.5, 0.0, 1.1, 0.8][kind % 4]) * 1.0
    return pred, label


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("filtration", ["superlevel", "sublevel"])
@pytest.mark.parametrize("relative", [True, False])
def test_volumes_as_the_sequential_reference(filtration, relative, device):
    # against tests/_reference.py's sequential version of the official 3-D code; thin volumes have no cubes or squares,
    # the larger ones leave hundreds of columns to the reduction after the apparent pairs
    rng = np.random.default_rng(8)
    for shape in ((1, 1, 1), (1, 3, 5), (4, 1, 3), (2, 3, 4), (5, 4, 5), (8, 7, 6)):
        pairs = [_volumes(rng, shape, k) for k in range(5)]
        pred = torch.tensor(np.stack([p for p, _ in pairs]))
        label = torch.tensor(np.stack([q for _, q in pairs]))
        got = betti_matching_loss(pred.to(device), label.to(device), filtration, relative)
        want = [ref_betti_matching_3d(p, q, filtration, relative) for p, q in pairs]
        assert np.allclose(got.cpu().numpy(), want, rtol=1e-12, atol=1e-12), shape


def test_volume_gradient():
    x = torch.rand(1, 3, 3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    label = (torch.rand(1, 3, 3, 4, generator=torch.Generator().manual_seed(10)) > 0.5).double()
    assert torch.autograd.gradcheck(lambda p: betti_matching_loss(p, label), (x.requires_grad_(),))


def test_volume_zero_when_the_prediction_is_the_label():
    label = (torch.rand(2, 12, 10, 9, generator=torch.Generator().manual_seed(11)) > 0.5).float()
    assert torch.equal(betti_matching_loss(label.clone(), label), torch.zeros(2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_volume_cuda_as_cpu():
    # the compiled elder rule and path walk against the tensor versions, on smooth and noisy volumes
    g = torch.Generator().manual_seed(12)
    smooth = torch.sigmoid(4 * torch.nn.functional.avg_pool3d(torch.randn(2, 1, 24, 24, 24, generator=g), 5, 1, 2))[:, 0]
    pred = torch.cat((smooth, torch.rand(1, 24, 24, 24, generator=g)))
    label = (torch.nn.functional.avg_pool3d(torch.randn(3, 1, 24, 24, 24, generator=g), 7, 1, 3)[:, 0] > 0.1).float()
    a = pred.clone().requires_grad_()
    b = pred.cuda().requires_grad_()
    la, lb = betti_matching_loss(a, label), betti_matching_loss(b, label.cuda())
    la.sum().backward(); lb.sum().backward()
    assert torch.allclose(la, lb.cpu(), rtol=1e-5) and torch.allclose(a.grad, b.grad.cpu(), atol=1e-6)


def test_image_order_as_stated():
    # used squares keep their places in C's order; the others, run by run, in the own order
    from flashtda.torch.betti_matching import _image_order
    g = torch.Generator().manual_seed(13)
    S = 60
    c_rank, own_rank = torch.rand(4, S, generator=g).argsort(1).argsort(1), torch.rand(4, S, generator=g).argsort(1).argsort(1)
    used = torch.rand(4, S, generator=g) < torch.tensor([0.0, 0.1, 0.5, 1.0])[:, None]     # none, few, half, all
    order, got = _image_order(c_rank, used, own_rank)              # the squares in the order, their ranks (int32)
    assert torch.equal(got[0].long(), own_rank[0]) and torch.equal(got[3].long(), c_rank[3])
    for b in range(4):
        want, run = [], []
        for s in c_rank[b].argsort().tolist():                     # the squares along C's order
            if used[b, s]:
                want += sorted(run, key=lambda t: int(own_rank[b, t])) + [s]
                run = []
            else:
                run.append(s)
        want += sorted(run, key=lambda t: int(own_rank[b, t]))
        assert order[b].tolist() == want and got[b].argsort().tolist() == want, b


def _handed(monkeypatch, pred, label, filtration, relative):
    """The pairs (as sorted rows) and, for the image problems, what `_f2.reduce_entries` gets and gives: the columns of
    every problem, the entries before and the entries of the reduced columns."""
    from flashtda.torch import _f2
    reduce, handed = _f2.reduce_entries, []
    def counted(column, coordinate, cloud, B, K, columns=False, race=False):
        out = reduce(column, coordinate, cloud, B, K, True)
        handed.append((torch.bincount(cloud, minlength=B).tolist(), column.shape[0], out[1].shape[0]))
        return out if columns else out[0]
    monkeypatch.setattr(_f2, "reduce_entries", counted)
    pairs = betti_matching_pairs(pred, label, filtration, relative)
    monkeypatch.setattr(_f2, "reduce_entries", reduce)
    (image,) = [k for k in handed if len(k[0]) == 2]               # 3 problems: the barcodes; 2: the image barcodes
    return [sorted(map(tuple, t[0].tolist())) for t in pairs[:3]] + [pairs[3].tolist()], image


@pytest.mark.parametrize("device", DEVICES)
def test_volume_image_columns_in_the_rows_order(device, monkeypatch):
    # noise against a block: in C's order the image barcode of the prediction left the reduction columns that filled in
    # (240 s and 56 GB at 192 x 192 x 96); the pairs are the same in either order
    from flashtda.torch import betti_matching as bm
    g = torch.Generator().manual_seed(13)
    pred = torch.rand(1, 16, 16, 16, dtype=torch.float64, generator=g).to(device)
    label = torch.zeros(1, 16, 16, 16, dtype=torch.float64, device=device)
    label[:, 4:12, 4:12, 4:12] = 1                                 # the background: one level of C, first in its order
    pairs, (_, _, entries) = _handed(monkeypatch, pred, label, "sublevel", False)
    monkeypatch.setattr(bm, "_image_order", lambda c_rank, used, own_rank: (c_rank.argsort(1), c_rank))
    pairs_c, (_, _, entries_c) = _handed(monkeypatch, pred, label, "sublevel", False)
    assert pairs == pairs_c
    assert 2 * entries <= entries_c, (entries, entries_c)


@pytest.mark.parametrize("device", DEVICES)
def test_volume_ramp_does_not_fill_in(device, monkeypatch):
    # a ramp along the reversed axes against a full label, default settings: with C's zero columns taken out of the
    # image order the reduced columns grew with the length (4 x 4 x 960: 16,324 entries became 936,962; 4 x 4 x 3600
    # took 20 s against 0.1 s); with the zero columns of the order itself nothing is added
    L = 60
    pred = (torch.arange(16 * L, dtype=torch.float64).view(L, 4, 4).permute(2, 1, 0) / (16 * L - 1))[None].contiguous().to(device)
    _, (_, before, after) = _handed(monkeypatch, pred, torch.ones_like(pred), "superlevel", True)
    assert after == before, (before, after)


def test_volumes_refuse_more_voxels_than_int32_cubes():
    from flashtda.torch.betti_matching import _volume_pairs
    flat = torch.empty((3, 2 ** 26), device="meta")                # 201M voxels: the check comes before any work
    with pytest.raises(ValueError, match="pass fewer volumes"):
        _volume_pairs(flat, flat, -1.0, (2 ** 9, 2 ** 9, 2 ** 8))


def test_volume_tables_of_the_last_shape_only():
    # the tables of a shape stay for the next call; those of the shape before leave (a cache of every shape seen grew
    # without bound: 5.3 GB after 12 crop shapes)
    import flashtda.torch.betti_matching as bm
    for shape in ((4, 5, 6), (6, 5, 4)):
        betti_matching_pairs(torch.rand(1, *shape), torch.rand(1, *shape))
    assert [k[0] for k in bm._CELLS if k[1] == "cpu"] == [(8, 7, 6)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_volume_peak_memory():
    # about 900 bytes per voxel at 64^3 (sublevel, no frame); 3,240 before the cubes were int32 and the degrees matched
    # in turn (2026-12-13)
    g = torch.Generator().manual_seed(14)
    pred = torch.rand(1, 64, 64, 64, generator=g).cuda()
    label = (torch.nn.functional.avg_pool3d(torch.randn(1, 1, 64, 64, 64, generator=g), 7, 1, 3)[:, 0] > 0.1).float().cuda()
    betti_matching_pairs(pred, label, "sublevel", False)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    betti_matching_pairs(pred, label, "sublevel", False)
    assert torch.cuda.max_memory_allocated() - before < 1500 * 64 ** 3


def test_refused():
    x = torch.rand(1, 4, 4)
    with pytest.raises(ValueError, match="filtration"):
        betti_matching_loss(x, x, "both")
    with pytest.raises(ValueError, match="finite"):
        betti_matching_loss(torch.full((1, 4, 4), float("nan")), x)
    with pytest.raises(ValueError, match="shape"):
        betti_matching_loss(x, x[:, :3])
    with pytest.raises(ValueError, match="shape"):
        betti_matching_loss(x[0], x[0])
    with pytest.raises(ValueError, match="at least one pixel"):
        betti_matching_loss(x[:, :0], x[:, :0])
