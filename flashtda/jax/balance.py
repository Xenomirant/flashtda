'''
The weight of a topological loss term from gradient norms (JAX), as `flashtda.torch.balance`: the term weighted so
that its gradient at the network's output is `ratio` times the base loss's (GradNorm-like matching), the norms averaged
over steps. Here base and term are functions of the output, so that their gradients there can be taken; the result's
norms go back in at the next step (with `has_aux` in a training step), and it runs under jit and grad.
'''
import jax
import jax.numpy as jnp

from .._checks import require


def balanced_loss(base, term, output, norms=None, ratio: float = 1.0, decay: float = 0.9):
    '''
    base(output) + weight * term(output), the weight making the gradient of the term at `output` `ratio` times that of
    base; see `flashtda.torch.balance.balanced_loss`.

    Args:
    base, term: functions of output to scalars (e.g. Dice; `betti_matching_loss(..., pairs=pairs).mean()` with the
        pairs found before the step)
    output: the array both take, usually the network's output; float32 or bfloat16 (not float16: pass it in float32)
    norms: (2,) the moving averages of the two gradient norms from the previous step (None at the first)
    ratio, decay: as in PyTorch

    Returns loss (its gradient that of base plus weight times that of term), weight (no gradient; 0 while the term has
    had no gradient at output), norms (2,) for the next step (no gradient).
    '''
    require(output.dtype != jnp.float16, "output in float16: gradients per pixel round to zero; pass it in float32")
    now = jax.lax.stop_gradient(jnp.stack([jnp.linalg.norm(jax.grad(f)(output).astype(jnp.float32)) for f in (base, term)]))
    if norms is not None:
        norms = jax.lax.stop_gradient(jnp.asarray(norms, jnp.float32))
        now = jnp.where(norms > 0, decay * norms + (1 - decay) * now, now)
    weight = jnp.where(now[1] > 0, ratio * now[0] / jnp.maximum(now[1], jnp.finfo(jnp.float32).tiny), 0.0)
    return base(output) + weight * term(output), weight, now
