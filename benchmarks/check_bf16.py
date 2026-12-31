"""Check MNIST H1 bars and total-length gradients on one CUDA device with both frameworks."""
import json

import matrix
import jax
import jax.numpy as jnp
import numpy as np
import torch

from flashtda.jax import bars as eager, bounds, distances, static
from flashtda.torch import bars


def reference(x):
    # Use the same quantized coordinates. Direct binary64 differences avoid Gram cancellation.
    y = x.detach().double().requires_grad_()
    with torch.no_grad():
        d = torch.cdist(y, y, compute_mode="donot_use_mm_for_euclid_dist")
        birth, death, mask, _ = bars.rips_pairs(d, 1)
    intervals = bars.bars_from_points(y, birth, death, mask)[mask]
    lengths = intervals.diff(dim=-1).flatten()
    grad, = torch.autograd.grad(lengths.sum(), y)
    return np.sort(lengths.detach().cpu().numpy()), grad.bfloat16().float().cpu().numpy()


def main():
    if jax.default_backend() != "gpu":
        raise RuntimeError("requires a JAX GPU backend")
    key = "cloud/mnist-activations@bf16/one cloud of 4096"
    x = matrix.data(*next(row for row in matrix.inputs() if row[0] == key)[:4])
    t = torch.tensor(x, device="cuda").bfloat16().requires_grad_()
    y = jnp.asarray(x, dtype=jnp.bfloat16)
    np.testing.assert_array_equal(t.detach().float().cpu().numpy(), np.asarray(y, dtype=np.float32))
    expected, gradient = reference(t)

    def check(route, lengths, grad):
        lengths = np.sort(lengths)
        np.testing.assert_allclose(lengths, expected, atol=2e-6, rtol=0)
        np.testing.assert_allclose(grad, gradient, atol=2e-3, rtol=0)
        print(json.dumps(dict(route=route, bars=len(lengths),
                              max_length_error=float(np.max(abs(lengths - expected))),
                              max_gradient_error=float(np.max(abs(grad - gradient))))))

    b, m = bars.cloud_bars(t, 1)
    lengths = b[m].diff(dim=-1).flatten()
    g, = torch.autograd.grad(lengths.sum(), t)
    check("torch", lengths.detach().cpu().numpy(), g.float().cpu().numpy())

    limits = bounds.calibrate(jax.vmap(distances.pairwise_distances)(y), 1)

    def loss(z, compiled):
        if compiled:
            b, m, overflow = static.cloud_bars(z, 1, **limits)
        else:
            b, m = eager.cloud_bars(z, 1)
            overflow = False
        lengths = jnp.where(m, b[..., 1] - b[..., 0], 0.)
        return lengths.sum(), (lengths, m, overflow)

    for compiled in (False, True):
        step = jax.grad(lambda z: loss(z, compiled), has_aux=True)
        if compiled:
            step = jax.jit(jax.vmap(step))
        g, (lengths, mask, overflow) = step(y)
        if np.any(overflow):
            raise ValueError("invalid static result (overflow)")
        check("jax-jit" if compiled else "jax", np.asarray(lengths)[np.asarray(mask)], np.asarray(g, dtype=np.float32))


if __name__ == "__main__":
    main()
