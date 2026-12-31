"""Retry only failing clouds and differentiate the final pairs."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from flashtda.jax import adaptive, bars, distances


def batch():
    # Two disjoint quadrilaterals with different scales and unique longest
    # sides. A collinear cloud needs no H1 capacity.
    ring = np.array([[0, 0], [4, 0], [4, 3], [0, 2]])
    double = np.concatenate([ring, ring * 2 + 20])
    line = np.column_stack([np.arange(8), np.zeros(8)])
    return jnp.asarray([double, line, double + 2, line, double + 4], dtype=jnp.bfloat16)


@pytest.mark.parametrize("dist", [False, True])
def test_adaptive_retries_and_gradient(dist):
    x = batch()
    if dist:
        x = jax.vmap(distances.pairwise_distances)(x)
    plan = adaptive.Plan(8, adaptive.Limits(1, 64, 28, 64, 28), adaptive.Limits(8, 128, 28, 128, 28), 2)
    route = "rips_bars" if dist else "cloud_bars"

    def loss(z, retry):
        if retry:
            b, m, failed = getattr(adaptive, route)(z, plan)
        else:
            b, m = getattr(bars, route)(z, 1)
            failed = jnp.zeros(len(z), bool)
        y = (b[..., 1] - b[..., 0]).sum(axis=1)
        return jnp.sum(y**2), (y, m.sum(axis=1), failed)

    step = jax.value_and_grad(loss, has_aux=True)
    (_, (y, counts, failed)), g = jax.jit(step, static_argnums=1)(x, True)
    (_, (expected, _, _)), grad = step(x, False)
    np.testing.assert_array_equal(counts, [2, 0, 2, 0, 2])
    assert not failed.any()
    np.testing.assert_allclose(y, expected)
    np.testing.assert_allclose(g.astype(float), grad.astype(float), atol=1e-5)


def test_residual_overflow_and_invalid_plan():
    x = batch()
    small = adaptive.Limits(1, 64, 28, 64, 28)
    plan = adaptive.Plan(8, small, small, 1)
    b, m, failed = jax.jit(adaptive.cloud_bars, static_argnums=1)(x, plan)
    assert failed.tolist() == [True, False, True, False, True]
    assert not m.any() and not b.any()
    with pytest.raises(ValueError, match="retry_size"):
        adaptive.Plan(8, small, small, 0)
    with pytest.raises(ValueError, match="match"):
        adaptive.cloud_bars(x[:, :-1], plan)


def test_calibration_and_padded_points():
    x = batch()[:2].at[0, 4:].set(jnp.nan)
    plan = adaptive.calibrate(x)
    b, m, failed = jax.jit(adaptive.cloud_bars, static_argnums=1)(x, plan)
    assert not failed.any() and m.sum(axis=1).tolist() == [1, 0]
    np.testing.assert_allclose(b[0, 0], np.sqrt([17, 20]), rtol=1e-6)
    with pytest.raises(ValueError, match="factor"):
        adaptive.calibrate(x, factor=3)


def test_retry_capacity_tracks_longer_prefix():
    """The early stop needs 112 candidate slots, the complete prefix needs 142."""
    from dataclasses import replace
    x = np.random.default_rng(4).normal(size=(32, 10))
    d = jnp.asarray(np.linalg.norm(x[:, None] - x[None, :], axis=-1)[None], jnp.float32)
    plan = adaptive.calibrate(d, dist=True, factor=1., retry_factor=1.)
    assert plan.first.max_rank < plan.retry.max_rank
    assert plan.retry.max_generators > plan.first.max_generators
    forced = replace(plan, first=plan.first._replace(max_pairs=1))

    def total(z, current):
        b, m, failed = adaptive.rips_bars(z, current)
        return jnp.where(m, b[..., 1] - b[..., 0], 0.).sum(), failed

    (value, failed), grad = jax.jit(jax.value_and_grad(total, has_aux=True), static_argnums=1)(d, forced)
    assert not failed.any()
    reference = lambda z: jnp.diff(bars.rips_bars(z, 1)[0], axis=-1).sum()
    expected, expected_grad = jax.value_and_grad(reference)(d)
    np.testing.assert_allclose(value, expected, rtol=1e-6)
    np.testing.assert_array_equal(grad, expected_grad)
