import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from flashtda.jax import rtd  # noqa: E402
from _reference import RTD_CONFIGS, RTD_PROPER_CONFIGS, paired_clouds, ref_dist, ref_lite_scores, ref_rtd  # noqa: E402


@pytest.mark.parametrize("kw", RTD_CONFIGS)
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("method", ["minimax", "boruvka", "prim"])
def test_scores_match_reference(kw, seed, method):
    x, y = paired_clouds(seed)
    ref = ref_lite_scores(x, y, **kw)
    out = rtd.lite_scores(jnp.asarray(x), jnp.asarray(y), method=method, **kw)
    for k in ref:
        np.testing.assert_allclose(float(out[k]), ref[k], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(float(rtd.rtd_lite(jnp.asarray(x), jnp.asarray(y), method=method, **kw)), ref["rtd_lite"], rtol=1e-9)
    np.testing.assert_allclose(float(rtd.srtd_lite(jnp.asarray(x), jnp.asarray(y), method=method, **kw)), ref["srtd_lite"], rtol=1e-9)


def test_properties():
    x, y = (jnp.asarray(a) for a in paired_clouds(3))
    s = rtd.lite_scores(x, y)
    assert all(float(v) >= -1e-12 for v in s.values())
    np.testing.assert_allclose(float(s["srtd_lite"]), float(s["rtd_lite"] + s["max_rtd_lite"]), rtol=1e-12)
    np.testing.assert_allclose(float(rtd.rtd_lite(x, x)), 0.0, atol=1e-12)


def test_distance_matrix_input():
    x, y = paired_clouds(4)
    a = rtd.rtd_lite(jnp.asarray(x), jnp.asarray(y))
    b = rtd.rtd_lite(jnp.asarray(ref_dist(x)), jnp.asarray(ref_dist(y)), dist=True)
    np.testing.assert_allclose(float(a), float(b), rtol=1e-9)


@pytest.mark.parametrize("name", ["rtd_lite", "srtd_lite", "max_rtd_lite"])
@pytest.mark.parametrize("q", [None, 0.9])
def test_gradient_matches_finite_differences(name, q):
    x, y = paired_clouds(5, n=20, d1=4, d2=3)
    fn = getattr(rtd, name)
    g = np.asarray(jax.jit(jax.grad(lambda p: fn(p, jnp.asarray(y), q=q)))(jnp.asarray(x)))
    assert np.isfinite(g).all()
    rng = np.random.default_rng(0)
    eps = 1e-6
    for _ in range(5):
        v = rng.normal(size=x.shape)
        fd = (ref_lite_scores(x + eps * v, y, q=q)[name] - ref_lite_scores(x - eps * v, y, q=q)[name]) / (2 * eps)
        np.testing.assert_allclose((g * v).sum(), fd, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("order", ["exact", "gram"])
def test_equals_pytorch_for_both_distance_routes(order):
    torch = pytest.importorskip("torch")
    from flashtda.torch import rtd as torch_rtd
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(64, 5)), rng.normal(size=(64, 3))
    got = rtd.lite_scores(jnp.asarray(x, jnp.float32), jnp.asarray(y, jnp.float32), order=order)
    want = torch_rtd.lite_scores(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), order=order)
    for key in want:
        assert np.isclose(float(got[key]), float(want[key]), rtol=1e-4, atol=1e-5), key


@pytest.mark.parametrize("kw", RTD_PROPER_CONFIGS)
@pytest.mark.parametrize("kernel", ["jax", "torch"])
def test_rtd_matches_reference(kw, kernel):
    pytest.importorskip("gudhi")
    if kernel == "torch":
        pytest.importorskip("torch")
    x, y = paired_clouds(0, n=30 if kw.get("dim") == 2 else 50)
    want = ref_rtd(x, y, **kw)
    got = rtd.rtd(jnp.asarray(x), jnp.asarray(y), kernel=kernel, **kw)
    np.testing.assert_allclose([float(v) for v in got], want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("mode", ["minimum", "maximum"])
def test_rtd_gradient_matches_torch(mode):
    torch = pytest.importorskip("torch")
    from flashtda.torch import rtd as trtd
    x, y = paired_clouds(4, n=24)
    g = jax.grad(lambda y: rtd.rtd(jnp.asarray(x), y, mode=mode)[2])(jnp.asarray(y))
    yt = torch.tensor(y, requires_grad=True)
    trtd.rtd(torch.tensor(x), yt, mode=mode)[2].backward()
    np.testing.assert_allclose(np.asarray(g), yt.grad.numpy(), rtol=1e-9, atol=1e-12)
