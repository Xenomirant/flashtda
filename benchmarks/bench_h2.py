'''
Times the H2 pairs of a batch of B clouds of n Gaussian points in 16 dimensions and of noisy
spheres: `flashtda.torch.h2` on the whole batch, the jitted `flashtda.jax` kernel with bounds
measured on the batch, and Gudhi on the CPU in a loop. Checks that the numbers of bars agree.

    python benchmarks/bench_h2.py [DEVICE] [B]
'''
import sys
import time

import numpy as np

try:
    import torch
    from flashtda.torch import h2 as torch_h2
except ImportError:
    torch = None
try:
    import jax
    import jax.numpy as jnp
    from flashtda.jax import bounds as jax_bounds
except ImportError:
    jax = None
try:
    import gudhi as gd
except ImportError:
    gd = None

B = int(sys.argv[2]) if len(sys.argv) > 2 else 16
if torch:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dev = sys.argv[1] if len(sys.argv) > 1 else dev


def timeit(f, reps=3):
    f()
    start = time.perf_counter()
    for _ in range(reps):
        out = f()
    return out, (time.perf_counter() - start) / reps * 1e3


print("torch", (torch.__version__, dev) if torch else None, "| jax", (jax.__version__, jax.default_backend()) if jax else None, "| B =", B)
print(f"{'data':>10}{'n':>5}{'bars':>7}{'torch ms':>10}{'torch MB':>10}{'jax ms':>9}{'jax bounds':>16}{'gudhi ms':>10}")
for kind in ("gauss16", "sphere"):
    for n in (16, 24, 32, 48, 64):
        rng = np.random.default_rng(n)
        x = rng.normal(size=(B, n, 16 if kind == "gauss16" else 3))
        if kind == "sphere":
            x = x / np.linalg.norm(x, axis=-1, keepdims=True) + 0.05 * rng.normal(size=x.shape)
        x = x.astype(np.float32)
        D = np.sqrt(((x[:, :, None] - x[:, None, :]) ** 2).sum(-1))
        count = t_torch = mb = t_jax = t_gd = float("nan")
        used = ""
        if torch:
            Dt = torch.tensor(D, device=dev)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()

            def run():
                out = torch_h2.rips_h2_pairs(Dt)
                if dev == "cuda":
                    torch.cuda.synchronize()
                return out

            out, t_torch = timeit(run)
            count = int(out[2].sum())
            mb = torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else float("nan")
        if jax:
            Dj = jnp.asarray(D)
            used = jax_bounds.rips_pairs_batch(Dj, None, 2)[3]
            out, t_jax = timeit(lambda: [a.block_until_ready() for a in jax_bounds.rips_pairs_batch(Dj, used, 2)[:3]])
            assert count != count or int(out[2].sum()) == count, "torch and jax disagree"
            count = int(out[2].sum())
        if gd and n <= 48:
            start = time.perf_counter()
            total = 0
            for c in x.astype(np.float64):
                st = gd.RipsComplex(points=c).create_simplex_tree(max_dimension=3)
                st.compute_persistence(homology_coeff_field=2)
                bars = st.persistence_intervals_in_dimension(2)
                total += int((bars[:, 1] > bars[:, 0]).sum()) if len(bars) else 0
            t_gd = (time.perf_counter() - start) * 1e3
            assert total == count, f"gudhi has {total} bars"
        print(f"{kind:>10}{n:>5}{count:>7}{t_torch:>10.1f}{mb:>10.0f}{t_jax:>9.1f}{str(used):>16}{t_gd:>10.1f}", flush=True)
print("DONE")
