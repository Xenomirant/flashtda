'''
Times RTD-Lite + backward: this package (torch on device, jitted JAX) against a plain
Prim loop on CPU, which is how the published reference code computes the three trees.
'''
import time

import torch

from flashtda.torch import rtd
from flashtda.torch.mst import _mst_prim

dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
sync = {"cuda": lambda: torch.cuda.synchronize(), "mps": lambda: torch.mps.synchronize(), "cpu": lambda: None}[dev]
try:
    import jax
    import jax.numpy as jnp
    from flashtda.jax import rtd as jax_rtd
except ImportError:
    jax = None


def cpu_prim_rtd_lite(x, y):
    '''Three sequential Prim runs on CPU copies of the matrices, gradients through the tree edges.'''
    r1, r2 = rtd._distances(x, y, False, 0.9, False)
    total = []
    for r in (r1, r2, torch.minimum(r1, r2)):
        a, b = _mst_prim(r.detach().cpu())
        total.append(r[a.to(r.device), b.to(r.device)].sum())
    return 0.5 * (total[0] + total[1]) - total[2]


def timeit(f, reps):
    for _ in range(3):
        f()
    sync()
    s = time.perf_counter()
    for _ in range(reps):
        f()
    sync()
    return (time.perf_counter() - s) / reps * 1e3


print("torch", torch.__version__, dev, torch.cuda.get_device_name(0) if dev == "cuda" else "",
      "| jax", (jax.__version__, str(jax.devices()[0])) if jax else None)
print(f"{'n':>5}{'torch device':>14}{'cpu prim loop':>15}{'jax jit':>10}   [ms, RTD-Lite + backward, 768-d vs 32-d]")
for n in (64, 128, 256, 512, 1024):
    x = torch.randn(n, 768, device=dev, requires_grad=True)
    y = torch.randn(n, 32, device=dev, requires_grad=True)
    t_dev = timeit(lambda: rtd.rtd_lite(x, y).backward(), 10)
    t_cpu = timeit(lambda: cpu_prim_rtd_lite(x, y).backward(), 3)
    tj = float("nan")
    if jax:
        xj, yj = jnp.asarray(x.detach().cpu().numpy()), jnp.asarray(y.detach().cpu().numpy())
        g = jax.jit(jax.grad(lambda a, b: jax_rtd.rtd_lite(a, b), argnums=(0, 1)))
        g(xj, yj)[0].block_until_ready()
        s = time.perf_counter()
        for _ in range(10):
            g(xj, yj)[0].block_until_ready()
        tj = (time.perf_counter() - s) / 10 * 1e3
    print(f"{n:>5}{t_dev:>14.2f}{t_cpu:>15.1f}{tj:>10.2f}")
