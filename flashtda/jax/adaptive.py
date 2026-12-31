"""Batched H1 inside jit with automatic, bounded retries on the accelerator.

Calibrate outside jit using representative inputs, then close over the resulting
plan or pass it as a static argument. Both entry points return (bars, mask,
overflow). Reject the step if any overflow remains and increase the retry bounds.
"""
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import _tuning, bars, bounds, static
from .._checks import require


class Limits(NamedTuple):
    max_pairs: int
    max_generators: int
    max_rank: int
    max_kept: int
    max_rows: int


@dataclass(frozen=True)
class Plan:
    """Two static H1 capacities. retry_size bounds simultaneous retries, not their total."""
    n: int
    first: Limits
    retry: Limits
    retry_size: int = 16

    def __post_init__(self):
        require(self.n >= 3, "adaptive H1 needs at least three points")
        require(isinstance(self.retry_size, int) and self.retry_size > 0, "retry_size must be a positive integer")
        require(all(0 < a <= b for a, b in zip(self.first, self.retry)), "expected positive, nondecreasing bounds")


def _distances(x):
    clean, absent = bars._without_nan(jax.lax.stop_gradient(x))
    return bars._exact(clean, absent)


def calibrate(sample, *, dist=False, factor=1.25, retry_factor=2., retry_size=16):
    """Build an H1 plan on clouds (B,n,d), or distance matrices (B,n,n) with dist=True.

    The first pass scales the observed rank limit. The retry uses all ranks.
    Recount candidates at both limits before applying the capacity factors.
    Neither factor guarantees capacity on future inputs.
    """
    require(sample.ndim == 3 and sample.shape[0] > 0 and sample.shape[1] >= 3,
            "expected nonempty batches with at least three points")
    n = sample.shape[1]
    require(not dist or sample.shape[-1] == n, "distance matrices must be square")
    require(1 <= factor <= retry_factor and math.isfinite(retry_factor),
            "expected 1 <= factor <= retry_factor < infinity")
    D = bars._nan_inf(sample) if dist else _distances(sample)
    P, G, rank = bounds.rips_pairs_batch(D, None, 1)[3]
    m = n * (n - 1) // 2

    def scaled(scale, limit):
        # Extending the prefix can more than double the number of candidate
        # triangles, even for the calibration sample. Recount at the new rank.
        generators = G
        if limit > rank:
            _, candidates = bounds._h1_sizes_kernel(limit)(D)
            generators = max(G, bounds.round_bounds(0, int(candidates.max()))[1])
        if n < _tuning.FILTER_MIN_POINTS:
            # Every candidate is kept and at most one row per rank is reached.
            kept, rows = generators, limit
        else:
            measured = bounds.calibrate_limits(D, (P, generators), max_rank=limit)
            kept, rows = measured["max_kept"], measured["max_rows"]
        return Limits(math.ceil(P * scale), math.ceil(generators * scale), limit,
                      math.ceil(kept * scale), min(limit, math.ceil(rows * scale)))

    first = scaled(factor, min(m, math.ceil(rank * factor)))
    retry = scaled(retry_factor, m)
    return Plan(n, first, Limits(*map(max, first, retry)), retry_size)


def _pairs(D, plan):
    # Only discrete indices cross the dynamic loop. Read differentiable
    # lengths once after the last replacement, including for coupled losses.
    D = jax.lax.stop_gradient(D)
    size = min(plan.retry_size, len(D))

    def run(batch, limits):
        return jax.vmap(lambda d: static.rips_pairs(d, 1, **limits._asdict()))(batch)

    birth, death, mask, overflow = run(D, plan.first)
    extra = plan.retry.max_pairs - plan.first.max_pairs
    pad = ((0, 0), (0, extra))
    initial = (jnp.pad(birth, pad + ((0, 0),)), jnp.pad(death, pad + ((0, 0),)),
               jnp.pad(mask, pad), overflow)
    # Snapshot the initial failures. A failed retry remains flagged and is
    # never enqueued again. Out-of-range destinations drop the padded tail.
    count = overflow.sum(dtype=jnp.int32)
    ids, = jnp.nonzero(overflow, size=len(D) + size - 1, fill_value=len(D))

    def replace(i, state):
        idx = jax.lax.dynamic_slice_in_dim(ids, i * size, size)
        new = run(D[jnp.minimum(idx, len(D) - 1)], plan.retry)
        return tuple(old.at[idx].set(value, mode="drop") for old, value in zip(state, new))

    birth, death, mask, failed = jax.lax.fori_loop(0, (count + size - 1) // size, replace, initial)
    return birth, death, mask & ~failed[:, None], failed


def cloud_bars(x, plan: Plan):
    """Finite H1 bars of (B,n,d) clouds, with an overflow flag per cloud."""
    require(x.ndim == 3 and len(x) > 0 and x.shape[1] == plan.n, "batch does not match the H1 plan")
    birth, death, mask, failed = _pairs(_distances(x), plan)
    return bars.bars_from_points(x, birth, death, mask), mask, failed


def rips_bars(D, plan: Plan):
    """Finite H1 bars of (B,n,n) distance matrices, with an overflow flag per cloud."""
    require(D.ndim == 3 and len(D) > 0 and D.shape[1:] == (plan.n, plan.n), "batch does not match the H1 plan")
    birth, death, mask, failed = _pairs(bars._nan_inf(D), plan)
    return bars.bars_from_distances(D, birth, death, mask), mask, failed
