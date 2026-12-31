'''PyTorch and JAX implementations agree in value and gradient (needs both installed).'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402


@pytest.mark.parametrize("name", ["rtd_lite", "srtd_lite", "max_rtd_lite"])
def test_rtd_jax_matches_torch(name):
    from flashtda.jax import rtd as jax_rtd
    from flashtda.torch import rtd
    from _reference import paired_clouds
    x, y = paired_clouds(8)
    xt = torch.tensor(x, requires_grad=True)
    a = getattr(rtd, name)(xt, torch.tensor(y))
    a.backward()
    b, gb = jax.value_and_grad(lambda p: getattr(jax_rtd, name)(p, jnp.asarray(y)))(jnp.asarray(x))
    np.testing.assert_allclose(float(a.detach()), float(b), rtol=1e-9)
    np.testing.assert_allclose(xt.grad.numpy(), np.asarray(gb), rtol=1e-6, atol=1e-10)


def test_h1_jax_matches_torch():
    from prototypes import h1_morse
    from flashtda.jax import static as jax_bars
    x = torch.tensor(np.random.default_rng(9).normal(size=(40, 5)))
    D = torch.cdist(x, x)
    a = h1_morse.h1_bars(D).numpy()
    bars, mask, overflow = jax.jit(lambda d: jax_bars.h1_bars(d, 64, 2048))(jnp.asarray(D.numpy()))
    b = np.asarray(bars)[np.asarray(mask)]
    assert not bool(overflow) and len(a) > 0
    np.testing.assert_array_equal(b[np.lexsort((b[:, 1], b[:, 0]))], a[np.lexsort((a[:, 1], a[:, 0]))])


def test_subsample_landscapes_agree():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from flashtda.jax import static as jax_subsample
    from flashtda.torch import subsample
    x = np.random.default_rng(0).normal(size=(200, 5))
    idx = subsample.sample_subsets(200, 24, 20, generator=torch.Generator().manual_seed(0))
    grid = np.linspace(0, 4, 40)
    for dim in (0, 1):
        a = subsample.mean_landscape(torch.tensor(x), idx, torch.tensor(grid), dim=dim).numpy()
        b, overflow = jax_subsample.mean_landscape(jax.numpy.asarray(x), jax.numpy.asarray(idx.numpy()), jax.numpy.asarray(grid),
                                                   dim=dim, max_pairs=64, max_generators=4096)
        assert not bool(overflow) and np.allclose(a, np.asarray(b))


def test_h2_backends_agree():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from flashtda.jax import static as jax_bars
    from flashtda.torch import bars as torch_bars
    x = np.random.default_rng(3).normal(size=(4, 26, 6))
    values, mask = torch_bars.cloud_bars(torch.tensor(x), 2)
    out = jax.jit(jax.vmap(lambda c: jax_bars.cloud_bars(c, 2, 64, 4096)))(jax.numpy.asarray(x))
    for i in range(4):
        a = np.sort(values[i][mask[i]].numpy(), axis=0)
        b = np.sort(np.asarray(out[0][i])[np.asarray(out[1][i])], axis=0)
        assert not bool(out[2][i]) and a.shape == b.shape and np.allclose(a, b)


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_ties_are_broken_as_by_a_small_perturbation(dim):
    # At equal distances the pairs (and so the gradient) are those of D + eps * (the stable order
    # of the edges): the one-sided derivative from that side (Leygonie et al. 2021, Prop. 4.5,
    # Thm. 4.19). Both backends, integer grids with many ties.
    from flashtda.torch import bars as torch_bars
    from flashtda.jax import bars as jax_bars
    rng = np.random.default_rng(dim)
    n = 40 if dim < 2 else 18                                  # above 32: Prim on the CPU in H0
    for _ in range(3):
        x = rng.integers(0, 4, size=(n, 3)).astype(np.float64)
        D = np.linalg.norm(x[:, None] - x[None], axis=-1)
        iu = np.triu_indices(n, 1)
        order = np.argsort(D[iu], kind="stable")
        rank = np.empty_like(order); rank[order] = np.arange(1, order.size + 1)
        E = np.zeros_like(D); E[iu] = rank; E = E + E.T
        nudged = D + 1e-6 * E / order.size                         # distinct, ordered as our tie-break
        Dt, Nt = torch.tensor(D)[None], torch.tensor(nudged)[None]
        def pairs(p):                                              # the set of (birth edge, death edge); H0: death edges
            b, d, m = (np.asarray(t[0]) for t in p[:3])
            rows = np.concatenate((np.sort(b[m], axis=-1), np.sort(d[m], axis=-1)), axis=1)
            return sorted(map(tuple, rows[:, 2:] if dim == 0 else rows))

        want = pairs(torch_bars.rips_pairs(Nt, dim))
        assert want == pairs(torch_bars.rips_pairs(Dt, dim))
        assert want == pairs(jax_bars.rips_pairs(jnp.asarray(D)[None], dim))


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_each_backend_takes_the_pairs_of_the_other(dim):
    # kernel="torch" in JAX and kernel="jax" in PyTorch: the same bars and the same gradient
    import jax
    import jax.numpy as jnp
    import torch
    from flashtda.jax import bars as jb
    from flashtda.torch import bars as tb
    x = np.random.default_rng(dim).normal(size=(2, 30, 3)).astype(np.float32)
    want, wm = jb.cloud_bars(jnp.asarray(x), dim)
    got, gm = jb.cloud_bars(jnp.asarray(x), dim, kernel="torch")
    length = lambda b, m: np.sort(np.asarray(b[..., 1] - b[..., 0])[np.asarray(m)])
    assert np.allclose(length(got, gm), length(want, wm), atol=1e-6)
    both, bm = tb.cloud_bars(torch.tensor(x), dim, kernel="jax")
    assert np.allclose(length(both.numpy(), bm.numpy()), length(want, wm), atol=1e-6)
    first, fm = jb.persistence(jnp.asarray(x), dim)
    assert np.allclose(length(first, fm), length(want, wm), atol=1e-6)
    pairs = jb.rips_pairs(jnp.asarray(np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)), dim, kernel="torch")
    grad = jax.grad(lambda y: jnp.sum(jb.bars_from_points(y, pairs.birth, pairs.death, pairs.mask)))(jnp.asarray(x))
    assert bool(jnp.all(jnp.isfinite(grad)))
    with pytest.raises(TypeError):
        jax.jit(lambda y: jb.cloud_bars(y, dim, kernel="torch"))(jnp.asarray(x))
