'''Cubical persistence of images and volumes (PyTorch) against Gudhi.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")
gd = pytest.importorskip("gudhi")

from flashtda.torch.cubical import cubical_bars, cubical_pairs  # noqa: E402


def gudhi_bars(image, construction, dim):
    cc = gd.CubicalComplex(**({"top_dimensional_cells": image} if construction == "T" else {"vertices": image}))
    cc.compute_persistence(homology_coeff_field=2)
    bars = np.array(cc.persistence_intervals_in_dimension(dim)).reshape(-1, 2)
    finite = bars[np.isfinite(bars[:, 1])]
    finite = finite[finite[:, 1] > finite[:, 0]]
    return finite[np.lexsort((finite[:, 1], finite[:, 0]))], np.sort(bars[~np.isfinite(bars[:, 1]), 0])


def gudhi_with_infinite(image, construction, dim):
    '''Gudhi's bars of positive length, those of death +inf included (classes that die when +inf pixels enter), without
    the one class of degree 0 that never dies (here in `essential`), sorted.'''
    cc = gd.CubicalComplex(**({"top_dimensional_cells": image} if construction == "T" else {"vertices": image}))
    cc.compute_persistence(homology_coeff_field=2, min_persistence=-1)
    bars = np.array(cc.persistence_intervals_in_dimension(dim)).reshape(-1, 2)
    bars = bars[bars[:, 1] > bars[:, 0]]
    if dim == 0:
        i = np.flatnonzero(np.isinf(bars[:, 1]))
        bars = np.delete(bars, i[np.argmin(bars[i, 0])], axis=0)
    return bars[np.lexsort((bars[:, 1], bars[:, 0]))]


def infinite_regions(shape, rng):
    '''Images with +inf regions that cut the finite part: a slab, a shell (or a ring in 2-D), scattered pixels with
    -inf and NaN among them, and an image without.'''
    x = rng.random((4,) + shape).astype(np.float32).astype(np.float64)   # values of float32, for the JAX kernel
    g = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    x[0][:, shape[1] // 2] = np.inf
    x[1][np.abs(np.linalg.norm(g - (np.array(shape) - 1) / 2, axis=-1) - shape[0] / 3) < 1.0] = np.inf
    x[2][rng.random(shape) < 0.2] = np.inf
    x[2][rng.random(shape) < 0.05] = -np.inf
    x[2][rng.random(shape) < 0.05] = np.nan
    return x


def images(kind, shape, rng, B=2):
    if kind == "float":
        return rng.random((B,) + shape)
    if kind == "ties":
        return rng.integers(0, 4, (B,) + shape).astype(float)
    if kind == "constant":
        return np.zeros((B,) + shape)
    if kind == "background":                                       # a flat background around a rough patch, and a rough image: basins of very different numbers
        I = rng.random((B,) + shape)
        I[(0,) + (slice(1, -1),) * len(shape)] *= 0
        return I[::-1].copy() if B > 1 else I
    grid = np.meshgrid(*[np.linspace(0, 6, n) for n in shape], indexing="ij")
    return np.stack([np.sin(grid[0] + rng.random() * 3) * np.cos(sum(grid[1:]) + rng.random()) + 0.1 * rng.random(shape) for _ in range(B)])


@pytest.mark.parametrize("shape", [(5, 7), (24, 17), (4, 5, 6), (8, 8, 8)])
@pytest.mark.parametrize("kind", ["float", "ties", "smooth", "constant", "background"])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_against_gudhi(shape, kind, construction):
    I = images(kind, shape, np.random.default_rng(sum(shape) + len(kind)))
    for dim in (0, len(shape) - 1):
        birth, death, mask, essential = cubical_pairs(torch.tensor(I), dim, construction)
        for b in range(I.shape[0]):
            f = I[b].reshape(-1)
            m = mask[b].numpy()
            bars = np.stack((f[birth[b].numpy()[m]], f[death[b].numpy()[m]]), 1).reshape(-1, 2)
            bars = bars[np.lexsort((bars[:, 1], bars[:, 0]))]
            want, want_essential = gudhi_bars(I[b], construction, dim)
            assert bars.shape == want.shape and np.allclose(bars, want)
            assert np.allclose(np.sort(f[essential[b].numpy()]), want_essential)


@pytest.mark.parametrize("shape", [(16, 13), (9, 8, 10)])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_infinite_region(shape, construction):
    # pixels at +inf (outside a design region, as in GINN): the finite bars are those of the image with a large value there
    rng = np.random.default_rng(len(shape))
    I = images("smooth", shape, rng)
    I[0, :3], I[1, ..., 5:] = np.inf, np.inf
    for dim in range(len(shape)):
        birth, death, mask, _ = cubical_pairs(torch.tensor(I), dim, construction)
        for b in range(I.shape[0]):
            f = I[b].reshape(-1)
            m = mask[b].numpy()
            bars = np.stack((f[birth[b].numpy()[m]], f[death[b].numpy()[m]]), 1).reshape(-1, 2)
            bars = bars[np.isfinite(bars[:, 1])]
            bars = bars[np.lexsort((bars[:, 1], bars[:, 0]))]
            want = gudhi_bars(np.where(np.isfinite(I[b]), I[b], 1e6), construction, dim)[0]
            want = want[want[:, 1] < 1e6]
            assert bars.shape == want.shape and np.allclose(bars, want)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("shape", [(16, 13), (9, 8, 10)])
@pytest.mark.parametrize("construction", ["T", "V"])
@pytest.mark.parametrize("device", DEVICES)
def test_minus_infinity(shape, construction, device):
    # pixels at -inf enter first: Gudhi's bars, those born at -inf of infinite length among them
    rng = np.random.default_rng(len(shape))
    I = images("float", shape, rng)
    I[rng.random(I.shape) < 0.05] = -np.inf
    for dim in range(len(shape)):
        birth, death, mask, essential = (t.cpu() for t in cubical_pairs(torch.tensor(I, device=device), dim, construction))
        for b in range(I.shape[0]):
            f = I[b].reshape(-1)
            m = mask[b].numpy()
            bars = np.stack((f[birth[b].numpy()[m]], f[death[b].numpy()[m]]), 1).reshape(-1, 2)
            bars = bars[np.lexsort((bars[:, 1], bars[:, 0]))]
            want, want_essential = gudhi_bars(I[b], construction, dim)
            assert bars.shape == want.shape and np.allclose(bars, want)
            assert np.allclose(np.sort(f[essential[b].numpy()]), want_essential)


@pytest.mark.parametrize("shape", [(16, 13), (9, 8, 10)])
@pytest.mark.parametrize("construction", ["T", "V"])
@pytest.mark.parametrize("device", DEVICES)
def test_nan_is_infinite(shape, construction, device):
    # NaN pixels are +inf (user, 2026-12-07): the same pairs and bars; no gradient at them, a finite one elsewhere
    rng = np.random.default_rng(len(shape) + 1)
    I = images("float", shape, rng)
    where = rng.random(I.shape) < 0.05
    nan, inf = (torch.tensor(np.where(where, v, I), device=device) for v in (np.nan, np.inf))
    for dim in range(len(shape)):
        assert all(torch.equal(a, b) for a, b in zip(cubical_pairs(nan, dim, construction), cubical_pairs(inf, dim, construction)))
        x = nan.clone().requires_grad_()
        bars, mask = cubical_bars(x, dim, construction)
        assert torch.equal(bars, cubical_bars(inf, dim, construction)[0])
        finite = mask & torch.isfinite(bars).all(dim=-1)
        (bars[..., 1] - bars[..., 0])[finite].sum().backward()
        assert torch.isfinite(x.grad).all() and not x.grad[nan.isnan()].any() and x.grad.any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(24, 17), (9, 8, 10)])
@pytest.mark.parametrize("device", DEVICES)
def test_half_precision_input(dtype, shape, device):
    # bf16 / fp16 images (mixed-precision training): the pairs of their values (many ties), bars in the input's dtype
    x = torch.tensor(images("smooth", shape, np.random.default_rng(1)), device=device).to(dtype).requires_grad_()
    for construction in "TV":
        for dim in range(len(shape)):
            got, want = cubical_pairs(x, dim, construction), cubical_pairs(x.detach().double(), dim, construction)
            assert all(torch.equal(a, b) for a, b in zip(got, want))
            bars, mask = cubical_bars(x, dim, construction)
            assert bars.dtype == dtype
            x.grad = None
            (bars[..., 1] - bars[..., 0])[mask].sum().backward()
            assert x.grad.dtype == dtype and torch.isfinite(x.grad).all()


def test_gradient_reaches_two_pixels_per_bar():
    x = torch.rand(2, 12, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(0)).requires_grad_()
    for dim in (0, 1):
        bars, mask = cubical_bars(x, dim)
        x.grad = None
        (bars[..., 1] - bars[..., 0])[mask].sum().backward()
        assert torch.isfinite(x.grad).all()
        assert int((x.grad != 0).sum()) <= 2 * int(mask.sum()) and int((x.grad != 0).sum()) > 0


@pytest.mark.parametrize("shape", [(4, 5, 6), (9, 8, 10), (12, 12, 12), (1, 7, 9), (2, 9, 2)])
@pytest.mark.parametrize("kind", ["float", "ties", "smooth", "constant", "background"])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_middle_degree_of_volumes_against_gudhi(shape, kind, construction):
    # degree 1 of a volume: the critical cells of a discrete gradient (`morse.h1_pairs`) for V, its dual for T; equal
    # values, constant volumes and batches of volumes with very different numbers of critical cells included
    x = images(kind, shape, np.random.default_rng(len(kind) + shape[0]))
    xt = torch.tensor(x, requires_grad=True)
    bars, mask = cubical_bars(xt, 1, construction)
    for i in range(len(x)):
        got = bars[i][mask[i]].detach().numpy()
        want = gudhi_bars(x[i], construction, 1)[0]
        assert got.shape == want.shape and np.allclose(got[np.lexsort((got[:, 1], got[:, 0]))], want)
    if int(mask.sum()):
        (bars[..., 1] - bars[..., 0]).sum().backward()
        assert bool(torch.isfinite(xt.grad).all()) and float(xt.grad.abs().sum()) > 0


def test_middle_degree_with_rows(monkeypatch):
    # the reduction on rows of any length (`_f2.reduce_rows`, for matrices too large for packed bits), forced by a bound of one byte
    from flashtda.torch import _f2, _tuning
    monkeypatch.setattr(_tuning, "PACKED_MAX_BYTES", 1)
    used = []
    monkeypatch.setattr(_f2, "reduce_rows", lambda *a, f=_f2.reduce_rows: used.append(1) or f(*a))
    x = np.random.default_rng(0).random((2, 14, 12, 13))
    x[1] = np.round(3 * x[1])                                      # equal values in the second volume
    for construction in ("T", "V"):
        bars, mask = cubical_bars(torch.tensor(x), 1, construction)
        for i in range(2):
            got = bars[i][mask[i]].numpy()
            want = gudhi_bars(x[i], construction, 1)[0]
            assert got.shape == want.shape and np.allclose(got[np.lexsort((got[:, 1], got[:, 0]))], want)
    assert used


@pytest.mark.parametrize("shape", [(30, 25), (12, 10, 9), (16, 16, 12)])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_classes_that_die_at_infinite_pixels(shape, construction):
    # +inf pixels enter last: a class that dies when they enter has the bar [b, +inf), as in Gudhi, in every degree;
    # degree 0 has one essential class. Until 2026-12-08 degree 0 left such classes in `essential` and the middle
    # degree of T lost some (the border of the dual was -inf, tied with them)
    x = infinite_regions(shape, np.random.default_rng(sum(shape)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for dim in range(len(shape)):
        bars, mask = cubical_bars(torch.tensor(x, device=device), dim, construction)
        for i in range(len(x)):
            got = bars[i][mask[i]].cpu().numpy()
            want = gudhi_with_infinite(np.where(np.isnan(x[i]), np.inf, x[i]), construction, dim)
            assert np.array_equal(got[np.lexsort((got[:, 1], got[:, 0]))], want)
    essential = cubical_pairs(torch.tensor(x, device=device), 0, construction)[3]
    assert essential.sum(dim=1).tolist() == [1] * len(x)


@pytest.mark.parametrize("kind", ["float", "ties", "background", "smooth"])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_edges_between_basins_in_pieces(kind, construction, monkeypatch):
    # the compiled kernel writes the edges between basins in pieces of at most CHUNK, each thinned to one edge per pair
    # of basins as it comes (2026-12-09: all at once with their sort were most of the memory): the same pairs, pixels
    # included, ties too, in every degree (the top degree is degree 0 of the dual)
    from flashtda.torch import _compiled, _tuning
    if not (torch.cuda.is_available() and _compiled.available(torch.device("cuda"))):
        pytest.skip("the compiled kernels need CUDA and CuPy")
    rng = np.random.default_rng(5)
    I = torch.tensor(images(kind, (14, 12, 11), rng, B=3), device="cuda")
    whole = [cubical_pairs(I, dim, construction) for dim in range(3)]
    monkeypatch.setattr(_tuning, "CHUNK", 97)
    for dim in range(3):
        for got, want in zip(cubical_pairs(I, dim, construction), whole[dim]):
            assert torch.equal(got, want)


def test_degree_1_refuses_more_voxels_than_int32_edges():
    from flashtda.torch import morse
    values = torch.empty((3, 2 ** 28), device="meta")              # 805M voxels: the check comes before any work
    with pytest.raises(ValueError, match="pass fewer volumes"):
        morse.h1_pairs(values, (2 ** 10, 2 ** 9, 2 ** 9))
