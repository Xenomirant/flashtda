"""Isolate the batched bfloat16 H100 failure without downloading any data.

Run each case in a fresh subprocess, since a compiler fault can terminate Python.
The optional --worker product imports no FlashTDA code and can crash Python.
Use --order differences to test
the explicit coordinate-differences route in both public JAX entry points.
"""
import argparse
import os
import subprocess
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def check(args):
    import jax
    import jax.numpy as jnp
    import numpy as np

    if jax.default_backend() != "gpu":
        raise RuntimeError("requires JAX GPU support")
    x = jnp.asarray(np.random.default_rng(17).random((args.batch, 64, args.width), dtype=np.float32), args.dtype)
    if args.worker == "product":
        g = jax.jit(jax.vmap(lambda v: jnp.matmul(v, v.T, preferred_element_type=jnp.float32)))(x)
        if not np.isfinite(np.asarray(g)).all():
            raise ValueError("nonfinite Gram matrix")
        return
    from flashtda.jax import bars, bounds, distances, static
    if args.worker == "jit":
        limits = bounds.calibrate(jax.vmap(distances.pairwise_distances)(x), args.dim) if args.dim else {}

        def loss(z):
            v, m, overflow = static.cloud_bars(z, args.dim, order=args.order, **limits)
            return jnp.where(m, v[:, 1] - v[:, 0], 0.).sum(), overflow

        (value, overflow), grad = jax.jit(jax.vmap(jax.value_and_grad(loss, has_aux=True)))(x)
        if np.any(overflow):
            raise ValueError("invalid static result (overflow)")
    else:
        def loss(z):
            v, m = bars.cloud_bars(z, args.dim, order=args.order, kernel="jax")
            return jnp.where(m, v[..., 1] - v[..., 0], 0.).sum()

        value, grad = jax.value_and_grad(loss)(x)
    if not all(np.isfinite(np.asarray(a)).all() for a in (value, grad)):
        raise ValueError("nonfinite value or gradient")
    print(args.worker, args.dim, args.order, float(value.sum()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=3072)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--order", choices=["auto", "gram", "differences"], default="auto")
    parser.add_argument("--worker", choices=["product", "eager", "jit"])
    parser.add_argument("--dim", type=int, choices=range(3), default=0)
    args = parser.parse_args()
    if args.worker:
        check(args)
        return 0
    failed = False
    for worker in ("eager", "jit"):
        for dim in range(3):
            try:
                status = subprocess.run([sys.executable, "-X", "faulthandler", *sys.argv, "--worker", worker,
                                         "--dim", str(dim)], timeout=300).returncode
            except subprocess.TimeoutExpired:
                status = "timeout"
            print(worker, dim, "exit", status, flush=True)
            failed |= status != 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
