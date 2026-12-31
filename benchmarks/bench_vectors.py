'''
Labels and generators of the JAX dense H1 and clique kernels as packed bits or as lists of coordinates
(`flashtda.jax._f2.list_width`): time and peak memory of the whole call, pairs checked equal. Each case runs in a
child process per mode (its peak memory counter cannot be reset), the second call timed after a first one that
compiles. (The PyTorch kernels have no lists since 2026-12-08: packed bits or rows of any length, `_f2.packed_fits`;
packed bits against rows: `benchmarks/bench_sparse_rips.py`.)

    python benchmarks/bench_vectors.py        results in benchmarks/results/vectors.json

Modes: packed (packed bits whatever the size), lists (lists of `LIST_WIDTH` coordinates whatever
the size), default (packed bits unless they exceed the memory budget). Data: attention maps saved by
the probe (`VECTORS_MAPS`, default `maps` under `FLASHTDA_DATA`; skipped when absent) and
radius graphs. Run on an exclusive GPU only (`scripts/gpu_queue.sh`).
'''
import json
import multiprocessing
import os
import time

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "vectors.json")
MAPS = os.environ.get("VECTORS_MAPS", os.path.join(os.environ.get("FLASHTDA_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "maps"))
MODES = {"packed": (1 << 60, 1), "lists": (0, 0), "default": (None, 4)}       # PACKED_MAX_BYTES, LIST_GAIN


def jax_cell(name, mode, queue):
    '''One JAX case in one mode, in a child process: (ms, peak GB, pairs as numpy arrays).'''
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    import jax
    import jax.numpy as jnp
    import torch
    from flashtda.jax import _tuning as jt, bounds, clique as jclique
    from flashtda.torch import sparse
    jt.PACKED_MAX_BYTES, jt.LIST_GAIN = MODES[mode]
    if name.startswith("attention"):
        D = jnp.asarray(np.load(os.path.join(MAPS, "qwen7_4096_l0.npy"), mmap_mode="r")[int(name.split()[-1])][None])
        f = lambda: bounds.rips_pairs_batch(D, None, 1)[:3]
    else:
        rng = np.random.default_rng(3)
        x = {"radius graph Gaussian 4-D 200K": (lambda: rng.standard_normal((200000, 4)), 0.23),
             "radius graph uniform 3-D 500K": (lambda: rng.uniform(size=(500000, 3)), 0.02)}[name]
        xt = torch.tensor(x[0](), dtype=torch.float32, device="cuda")
        e, v = sparse.radius_graph(xt, x[1])
        e, v, n = jnp.asarray(e.cpu().numpy(), jnp.int32)[None], jnp.asarray(v.cpu().numpy())[None], xt.shape[0]
        del xt
        torch.cuda.empty_cache()
        f = lambda: jclique.h1_pairs(e, v, n)
    try:
        jax.block_until_ready(f())
        start = time.perf_counter()
        out = jax.block_until_ready(f())
        ms = 1e3 * (time.perf_counter() - start)
        peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 2 ** 30
        queue.put((ms, peak, [np.asarray(o) for o in out]))
    except Exception as error:
        queue.put(f"{type(error).__name__}: {str(error)[:120]}")


JAX_CASES = ["attention Qwen2.5-7B 4096 tokens layer 0 head 4", "radius graph Gaussian 4-D 200K", "radius graph uniform 3-D 500K"]


def run_jax(results):
    ctx = multiprocessing.get_context("spawn")
    for name in JAX_CASES:
        if name.startswith("attention") and not os.path.exists(os.path.join(MAPS, "qwen7_4096_l0.npy")):
            continue
        reference = None
        for mode in MODES:
            queue = ctx.Queue()
            child = ctx.Process(target=jax_cell, args=(name, mode, queue))
            child.start()
            try:
                got = queue.get(timeout=600)
            except Exception:
                got = f"no result after 600 s or crashed (exit code {child.exitcode})"
            child.kill()
            child.join()
            if isinstance(got, str):
                cell = {"status": got}
            else:
                ms, peak, out = got
                same = reference is None or all(np.array_equal(a, b) for a, b in zip(reference, out))
                reference = out if reference is None else reference
                cell = {"ms": ms, "peak GB": peak, "equal pairs": bool(same)}
            results[f"jax {name}/{mode}"] = cell
            print("jax", name, mode, cell, flush=True)


if __name__ == "__main__":
    results = {}
    run_jax(results)
    json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
    os.replace(OUT + ".tmp", OUT)
