'''Summaries of bars (JAX).'''
import jax
import jax.numpy as jnp


def landscapes(bars, mask, grid, levels: int = 3):
    '''
    Persistence landscapes: level k at t is the k-th largest value of max(0, min(t - b, d - t))
    over the bars [b, d]. bars, mask: (..., P, 2) and (..., P), grid: (T,). Returns (..., levels, T).
    '''
    tents = jnp.maximum(jnp.minimum(grid - bars[..., 0:1], bars[..., 1:2] - grid), 0) * mask[..., None]
    if tents.shape[-2] < levels:
        tents = jnp.pad(tents, [(0, 0)] * (tents.ndim - 2) + [(0, levels - tents.shape[-2]), (0, 0)])
    return jnp.moveaxis(jax.lax.top_k(jnp.moveaxis(tents, -2, -1), levels)[0], -1, -2)


def total_persistence(bars, mask, p: float = 1.0, *, positive_only: bool = False):
    """Sum of (death - birth)^p over the bars, shape (...).

    With positive_only, zero-length bars contribute no gradient. Otherwise
    the selected pairing defines a one-sided derivative at a tie for p=1.
    """
    if positive_only:
        mask = mask & (bars[..., 1] > bars[..., 0])
    length = jnp.where(mask, bars[..., 1] - bars[..., 0], 1.0)     # 1 on the padding: finite gradient for p < 1
    return jnp.sum(length ** p * mask, axis=-1)


def diagrams(bars, mask):
    '''
    The bars of every cloud as a NumPy array (k, 2) of [birth, death], the format of other tools
    (ripser's `dgms`, persim, Gudhi, giotto-tda). bars, mask: (B, P, 2) and (B, P), or one cloud
    (P, 2) and (P,), which gives one array. Runs outside `jit`, no gradient.
    '''
    import numpy as np
    if bars.ndim == 2:
        return diagrams(bars[None], mask[None])[0]
    b, m = np.asarray(bars), np.asarray(mask)
    return [b[i][m[i]] for i in range(b.shape[0])]
