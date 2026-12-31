import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flashtda.torch import rtd  # noqa: E402
from _reference import RTD_CONFIGS, RTD_PROPER_CONFIGS, paired_clouds, ref_dist, ref_lite_scores, ref_rtd  # noqa: E402


@pytest.mark.parametrize("kw", RTD_CONFIGS)
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("method", ["minimax", "boruvka", "prim"])
def test_scores_match_reference(kw, seed, method):
    x, y = paired_clouds(seed)
    ref = ref_lite_scores(x, y, **kw)
    out = rtd.lite_scores(torch.tensor(x), torch.tensor(y), method=method, **kw)
    for k in ref:
        np.testing.assert_allclose(float(out[k]), ref[k], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(float(rtd.rtd_lite(torch.tensor(x), torch.tensor(y), method=method, **kw)), ref["rtd_lite"], rtol=1e-9)
    np.testing.assert_allclose(float(rtd.srtd_lite(torch.tensor(x), torch.tensor(y), method=method, **kw)), ref["srtd_lite"], rtol=1e-9)
    np.testing.assert_allclose(float(rtd.max_rtd_lite(torch.tensor(x), torch.tensor(y), method=method, **kw)), ref["max_rtd_lite"], rtol=1e-9)


def test_properties():
    x, y = (torch.tensor(a) for a in paired_clouds(3))
    s = rtd.lite_scores(x, y)
    assert all(float(v) >= -1e-12 for v in s.values())
    np.testing.assert_allclose(float(s["srtd_lite"]), float(s["rtd_lite"] + s["max_rtd_lite"]), rtol=1e-12)
    np.testing.assert_allclose(float(rtd.rtd_lite(x, x)), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(rtd.rtd_lite(x, y)), float(rtd.rtd_lite(y, x)), rtol=1e-12)


def test_distance_matrix_input():
    x, y = paired_clouds(4)
    a = rtd.rtd_lite(torch.tensor(x), torch.tensor(y))
    b = rtd.rtd_lite(torch.tensor(ref_dist(x)), torch.tensor(ref_dist(y)), dist=True)
    np.testing.assert_allclose(float(a), float(b), rtol=1e-9)


@pytest.mark.parametrize("name", ["rtd_lite", "srtd_lite", "max_rtd_lite"])
@pytest.mark.parametrize("q", [None, 0.9])
def test_gradient_matches_finite_differences(name, q):
    x, y = paired_clouds(5, n=20, d1=4, d2=3)
    fn = getattr(rtd, name)
    xt = torch.tensor(x, requires_grad=True)
    fn(xt, torch.tensor(y), q=q).backward()
    g = xt.grad.numpy()
    assert np.isfinite(g).all()
    rng = np.random.default_rng(0)
    eps = 1e-6
    for _ in range(5):
        v = rng.normal(size=x.shape)
        fd = (ref_lite_scores(x + eps * v, y, q=q)[name] - ref_lite_scores(x - eps * v, y, q=q)[name]) / (2 * eps)
        np.testing.assert_allclose((g * v).sum(), fd, rtol=1e-4, atol=1e-7)


def test_training_reduces_rtd():
    x, _ = paired_clouds(6, n=40, d1=6, d2=2)
    x = torch.tensor(x)
    z = torch.nn.Parameter(torch.tensor(np.random.default_rng(0).normal(size=(40, 2))))
    opt = torch.optim.Adam([z], lr=0.05)
    first = float(rtd.rtd_lite(x, z))
    for _ in range(150):
        opt.zero_grad()
        rtd.rtd_lite(x, z).backward()
        opt.step()
    assert float(rtd.rtd_lite(x, z)) < 0.85 * first


@pytest.mark.parametrize("dev", ["cuda", "mps"])
def test_accelerator(dev):
    available = torch.cuda.is_available() if dev == "cuda" else torch.backends.mps.is_available()
    if not available:
        pytest.skip(f"{dev} not available")
    x, y = paired_clouds(7)
    ref = ref_lite_scores(x, y)
    xt = torch.tensor(x, dtype=torch.float32, device=dev, requires_grad=True)
    out = rtd.lite_scores(xt, torch.tensor(y, dtype=torch.float32, device=dev))
    out["rtd_lite"].backward()
    assert out["rtd_lite"].device.type == dev and torch.isfinite(xt.grad).all()
    for k in ref:
        np.testing.assert_allclose(float(out[k]), ref[k], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("kw", RTD_PROPER_CONFIGS)
@pytest.mark.parametrize("seed", [0, 1])
def test_rtd_matches_reference(kw, seed):
    pytest.importorskip("gudhi")
    x, y = paired_clouds(seed, n=30 if kw.get("dim") == 2 else 50)
    want = ref_rtd(x, y, **kw)
    got = rtd.rtd(torch.tensor(x), torch.tensor(y), **kw)
    np.testing.assert_allclose([float(v) for v in got], want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("mode", ["minimum", "maximum"])
def test_rtd_gradient_matches_finite_differences(mode):
    x, y = (torch.tensor(a) for a in paired_clouds(4, n=24))
    y.requires_grad_()
    rtd.rtd(x, y, mode=mode)[2].backward()
    rng = np.random.default_rng(0)
    for _ in range(5):
        i, j, h = rng.integers(24), rng.integers(3), 1e-6
        e = torch.zeros_like(y)
        e[i, j] = h
        with torch.no_grad():
            fd = (rtd.rtd(x, y + e, mode=mode)[2] - rtd.rtd(x, y - e, mode=mode)[2]) / (2 * h)
        np.testing.assert_allclose(float(y.grad[i, j]), float(fd), rtol=1e-5, atol=1e-7)


def test_rtd_properties():
    x, y = (torch.tensor(a) for a in paired_clouds(5))
    assert all(float(v) == 0 for v in rtd.rtd(x, x, card=None, transfer=False))   # the cross-barcode of a cloud with itself
    m = rtd.cross_matrices(torch.tensor(ref_dist(x.numpy())), torch.tensor(ref_dist(y.numpy())))
    assert m.shape == (100, 100) and torch.equal(m, m.T)
    # with transfer=False the value is the sum of the bars' lengths, which no tie changes; card=None counts them all
    assert float(rtd.rtd(x, y, card=None, transfer=False)[0]) >= float(rtd.rtd(x, y, card=5, transfer=False)[0]) > 0
    y.requires_grad_()
    rtd.rtd(x, y, p=0.5)[2].backward()                            # the padding of the pairs: no 0 ** p in the gradient
    assert torch.isfinite(y.grad).all()


def test_rtd_with_the_jax_kernels():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)                     # float64 distances
    x, y = (torch.tensor(a) for a in paired_clouds(6, n=40))
    np.testing.assert_allclose([float(v) for v in rtd.rtd(x, y, kernel="jax")], [float(v) for v in rtd.rtd(x, y)], rtol=1e-12)
