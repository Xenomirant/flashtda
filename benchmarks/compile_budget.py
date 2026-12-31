'''
Compile times of the JAX entry points over a grid of shapes, against a budget: the check that no shape
we support makes XLA compile for minutes (the fused distance reduction once took it more than ten
minutes on one cloud of 1,024 points in 200 coordinates; constant tables of the size of a volume made it
fold for seconds per instruction). Compiled entry points are timed as lower + compile of the step a
user jits (bars, sum of lengths, gradient); eager ones as the first call less the second.

    python benchmarks/compile_budget.py            results in benchmarks/results/compile/<commit>.json
    COMPILE_ONLY=<substring> COMPILE_NAME=<file>   some cases, another results file

Exit code 1 when a case compiles for more than BUDGET seconds or does not finish within LIMIT (data,
bounds and compile together; the case is then stopped and the next one runs in a new process).
'''
import json
import multiprocessing
import os
from queue import Empty
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUDGET = float(os.environ.get("COMPILE_BUDGET", 60))
LIMIT = float(os.environ.get("COMPILE_LIMIT", 600))

# (structure, mode, dim, shape): clouds (B, n, d), images (B, h, w), volumes (B, s, s, s)
CASES = (
    [("distances", "compiled", None, (1, n, d)) for n in (256, 1024, 4096, 8192) for d in (3, 16, 200, 784, 3072)]
    + [("cloud", "compiled", 0, s) for s in ((1, 1024, 3), (1, 1024, 200), (1, 8192, 16), (1, 8192, 3072), (128, 64, 16))]
    + [("cloud", "compiled", 1, s) for s in ((1, 256, 16), (1, 1024, 16), (1, 1024, 784), (1, 4096, 16), (128, 64, 16))]
    + [("cloud", "compiled", 2, s) for s in ((1, 64, 16), (1, 256, 16), (1, 1024, 16), (128, 64, 16))]
    + [("cloud", "eager", k, s) for k in (0, 1) for s in ((1, 1024, 200), (1, 4096, 16), (128, 64, 16))]
    + [("cloud", "eager", 2, s) for s in ((1, 256, 16), (128, 64, 16))]
    + [("image", "compiled", k, s) for k in (0, 1) for s in ((64, 64, 64), (1, 256, 256), (1, 1024, 1024))]
    + [("volume", "compiled", k, (1, s, s, s)) for k in (0, 1, 2) for s in (32, 64, 128)]
    + [("volume", "eager", 1, (1, 64, 64, 64))]
)


def key(case):
    structure, mode, dim, shape = case
    return f"{structure}/{mode}/{'' if dim is None else f'H{dim}/'}{'x'.join(map(str, shape))}"


def measure(case):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flashtda.jax import bars, bounds, cubical, distances, static
    structure, mode, dim, shape = case
    x = jnp.asarray(np.random.default_rng(0).standard_normal(shape).astype(np.float32))
    out = {}

    def summed(b, m):
        return jnp.sum(jnp.where(m, b[..., 1] - b[..., 0], 0.0))

    if structure == "distances":
        f = jax.vmap(distances.pairwise_distances)
    elif mode == "compiled" and structure == "cloud":
        start = time.perf_counter()
        limits = bounds.calibrate(jax.vmap(distances.pairwise_distances)(x), dim) if dim else {}
        out["bounds s"] = round(time.perf_counter() - start, 2)
        f = jax.vmap(jax.grad(lambda c: summed(*static.cloud_bars(c, dim, **limits)[:2])))
    elif mode == "compiled" and structure == "volume" and dim == 1:
        start = time.perf_counter()
        limits = bounds.calibrate_volumes(x)
        out["bounds s"] = round(time.perf_counter() - start, 2)
        f = jax.vmap(jax.grad(lambda v: summed(*static.volume_h1_bars(v, **limits)[:2])))
    elif mode == "compiled":
        f = jax.vmap(jax.grad(lambda v: summed(*cubical.cubical_bars(v, dim))))
    elif structure == "cloud":
        g = jax.grad(lambda c: summed(*bars.cloud_bars(c, dim)))
    else:
        g = lambda v: [cubical.cubical_pairs(w, dim) for w in v]
    if mode == "compiled":
        start = time.perf_counter()
        jax.jit(f).lower(x).compile()
        out["compile s"] = round(time.perf_counter() - start, 2)
    else:
        times = []
        for _ in range(2):
            start = time.perf_counter()
            jax.block_until_ready(g(x))
            times.append(time.perf_counter() - start)
        out["compile s"] = round(times[0] - times[1], 2)
        out["run s"] = round(times[1], 3)
    return out


def child(cases, queue):
    sys.path.insert(0, ROOT)
    import jax
    jax.config.update("jax_enable_compilation_cache", False)    # every compile is measured, none read from a cache
    for case in cases:
        try:
            queue.put((key(case), measure(case)))
        except Exception as e:                                     # noqa: BLE001 (reported per case)
            queue.put((key(case), {"status": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}))


def main():
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out_dir = os.path.join(HERE, "results", "compile")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, (os.environ.get("COMPILE_NAME") or commit) + ".json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    only = os.environ.get("COMPILE_ONLY")                        # a substring of the cases to run, for trying the harness
    todo = [c for c in CASES if key(c) not in results and (not only or only in key(c))]
    ctx = multiprocessing.get_context("spawn")
    while todo:
        queue = ctx.Queue()
        proc = ctx.Process(target=child, args=(todo, queue))
        proc.start()
        while todo:
            deadline, got = time.monotonic() + LIMIT, None
            while got is None and time.monotonic() < deadline and (proc.is_alive() or not queue.empty()):
                try:
                    got = queue.get(timeout=max(0, min(5, deadline - time.monotonic())))
                except Empty:
                    pass
            restart = got is None
            if got is None:
                alive = proc.is_alive()
                got = key(todo[0]), {"status": f"not finished within {LIMIT:.0f} s" if alive else f"crashed (exit code {proc.exitcode})"}
                if alive:
                    proc.kill()
            name, cell = got
            results[name] = cell
            todo = [c for c in todo if key(c) != name]
            json.dump(results, open(path + ".tmp", "w"), indent=1, sort_keys=True)
            os.replace(path + ".tmp", path)
            print(name, cell, flush=True)
            # kill() is asynchronous. Never attribute this worker's eventual
            # exit signal to the next case it did not get to measure.
            if restart or not proc.is_alive():
                break
        proc.join()
        queue.close()
    bad = {k: v for k, v in results.items() if "compile s" not in v or v["compile s"] > BUDGET}
    print(f"\n{len(results) - len(bad)} of {len(results)} cases compile within {BUDGET:.0f} s")
    for k, v in sorted(bad.items()):
        print("  OVER", k, v)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
