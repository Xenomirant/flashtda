'''
Times of persistence in dimensions 0, 1, 2 in two regimes, a batch of small clouds and one large
cloud, for this package on the accelerator and for Ripser and giotto-ph on the CPU.

    python benchmarks/bench_kernels.py [METHOD ...]

Methods (all by default):
    torch, jax            `bars.cloud_bars` of the backend without a gradient: distances, pairs, bars
    torch-step, jax-step  the same with the gradient of the total length of the bars
    jax-jit-step          the step compiled as a whole, as a JAX training loop runs it: `jit` of the
                          gradient through `flashtda.jax.static`, over the clouds of the batch, with the
                          static bounds of the cell's own clouds (found before the timing; in dimension 1
                          with the early stop, `max_rank`, as `bounds.rips_pairs_batch` returns it: without
                          it the compiled kernel runs over all edges and was up to 4 times slower). jax-step
                          runs eagerly: it finds the bounds from the data and traces the gradient at
                          every call
    ripser                `ripser.ripser` in a loop over the clouds, one thread
    ripser-pool           `ripser.ripser` on the clouds in a pool of THREADS processes (batches only;
                          the start of the pool is not timed)
    gph                   `gph.ripser_parallel` in a loop over the clouds, THREADS threads
    gph-collapse          the same with `collapse_edges=True` (dimensions 1 and 2)
    gph-step              our re-creation of the pipeline of torch-topological without the library:
                          distances on the accelerator, `gph.ripser_parallel` with generators on
                          the CPU in a loop, bars gathered on the accelerator, and the gradient
    tt-step               `torch_topological.nn.VietorisRipsComplex` itself (giotto-ph inside, THREADS
                          threads) on the accelerator tensor, with the same gradient
    flash-ph              `flash_ph.rips_persistence` (Triton kernels, Numba reduction on the CPU;
                          H2 through giotto-ph with edge collapse, as the library does) in a loop over
                          the clouds, backend "gpu", threshold just above the enclosing radius (computed
                          in the timed call, as Ripser does): the full filtration
    ripser++              `ripserplusplus.run` (CUDA kernels for the filtration and apparent pairs,
                          the other columns on the CPU) on the point clouds in a loop, built for sm_90

flash-ph and Ripser++ are specialised kernels (Triton, CUDA C++) for one cloud and no gradient;
this package uses PyTorch and JAX operations only. The comparison is end to end on the same
output, the bars of positive length.

Data: Gaussian points in 16 dimensions, points near the unit sphere in 3 dimensions, and uniform
points in the unit square (low intrinsic dimension, where edge collapse helps), float32.
Time: best of up to 3 runs after a warm-up (CPU methods: no warm-up). A series of growing
sizes stops after a cell that fails or is slower than LIMIT seconds; CPU cells run in a child
process that is stopped after LIMIT seconds.

Results go to benchmarks/results/kernels.json after every cell, and finished cells are skipped,
so an interrupted run continues when the command is repeated. `python benchmarks/bench_kernels.py
table` prints the stored results.
'''
import json
import multiprocessing
import os
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "kernels.json")
LIMIT = 120.0
THREADS = 16                       # the cores every measurement is pinned to (scripts/gpu_queue.sh): the CPU tools get all of them
METHODS = ("torch", "torch-step", "jax", "jax-step", "jax-jit-step", "ripser", "ripser-pool", "gph", "gph-collapse", "gph-step",
           "tt-step", "flash-ph", "ripser++")
CPU = ("ripser", "ripser-pool", "gph", "gph-collapse")
CHILD = CPU + ("flash-ph", "ripser++")                             # in a child process, stopped after LIMIT seconds
KINDS = ("gauss16", "sphere", "square")
SERIES = [                                                         # regime, dimension, sizes (clouds, points)
    ("batch", 0, [(256, 32), (256, 64), (256, 128), (256, 256)]),
    ("batch", 1, [(256, 16), (256, 32), (256, 64), (256, 128)]),
    ("batch", 2, [(256, 16), (256, 32), (256, 48), (256, 64)]),
    ("single", 0, [(1, 1024), (1, 2048), (1, 4096), (1, 8192)]),
    ("single", 1, [(1, 256), (1, 512), (1, 1024), (1, 2048), (1, 4096), (1, 8192)]),
    ("single", 2, [(1, 64), (1, 128), (1, 192), (1, 256), (1, 320), (1, 512), (1, 768), (1, 1024)]),
]


def data(kind, B, n):
    rng = np.random.default_rng(n)
    if kind == "square":
        return rng.uniform(size=(B, n, 2)).astype(np.float32)
    x = rng.normal(size=(B, n, 16 if kind == "gauss16" else 3))
    if kind == "sphere":
        x = x / np.linalg.norm(x, axis=-1, keepdims=True) + 0.05 * rng.normal(size=x.shape)
    return x.astype(np.float32)


def best(f, warm):
    '''Result of f and the best time in ms of up to 3 runs, fewer if they take more than 30 s together.'''
    if warm:
        f()
    times = []
    while len(times) < 3 and sum(times) < 30:
        start = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - start)
    return out, min(times) * 1e3, len(times)


def positive(bars, mask):
    return int(((bars[..., 1] > bars[..., 0]) & mask).sum())


def run_torch(x, dim, step):
    import torch
    from flashtda.torch import bars
    xt = torch.tensor(x, device="cuda")

    def f():
        if step:
            leaf = xt.clone().requires_grad_()
            b, m = bars.cloud_bars(leaf, dim)
            ((b[..., 1] - b[..., 0]) * m).sum().backward()
        else:
            with torch.no_grad():
                b, m = bars.cloud_bars(xt, dim)
        count = positive(b, m)
        torch.cuda.synchronize()
        return count

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        count, ms, runs = best(f, True)
    except torch.OutOfMemoryError:
        return {"status": "out of memory"}
    return {"status": "ok", "ms": ms, "runs": runs, "bars": count, "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20}


def run_jax(x, dim, step):
    import jax
    import jax.numpy as jnp
    from flashtda.jax import bars
    xj = jnp.asarray(x)
    bars._bounds.clear()                                           # the bounds of the cells before would be tried first

    def total(x):
        b, m = bars.cloud_bars(x, dim)
        return jnp.sum((b[..., 1] - b[..., 0]) * m), (b, m)

    def f():
        if step:
            g, (b, m) = jax.grad(total, has_aux=True)(xj)
            g.block_until_ready()
        else:
            b, m = bars.cloud_bars(xj, dim)
        return positive(np.asarray(b), np.asarray(m))

    try:
        count, ms, runs = best(f, True)
    except Exception as e:                                         # XLA reports exhausted memory as a runtime error
        if "RESOURCE_EXHAUSTED" in str(e) or "out of memory" in str(e).lower():
            return {"status": "out of memory"}
        if isinstance(e, OverflowError):                           # the static kernels have a largest cloud size
            return {"status": "above the size limit"}
        raise
    return {"status": "ok", "ms": ms, "runs": runs, "bars": count}


def run_jax_jit(x, dim):
    import jax
    import jax.numpy as jnp
    from flashtda.jax import bounds, distances, static
    xj = jnp.asarray(x)
    B, n = xj.shape[:2]
    limits, rows = {}, B
    try:
        if dim > 0:                                                # the bounds of these clouds: not timed
            D = jax.lax.map(distances.pairwise_distances, xj)
            if dim == 1:                                           # with the early stop: the bounds the eager wrappers end with carry max_rank
                found = bounds.rips_pairs_batch(D, None, 1)[3]
                limits = dict(max_pairs=found[0], max_generators=found[1], max_rank=found[2],
                              **bounds.calibrate_limits(D, found[:2], dim=1, max_rank=found[2]))
            else:
                found = bounds.calibrate_bounds(D, dim=dim)
                limits = dict(max_pairs=found[0], max_generators=found[1], **bounds.calibrate_limits(D, found, dim=dim))
            rows = min(B, bounds._rows(n, dim))                    # clouds at a time, as the package's own batches
            del D

        def total(cloud):
            b, m, overflow = static.cloud_bars(cloud, dim, **limits)
            return jnp.sum((b[:, 1] - b[:, 0]) * m), (b, m, overflow)

        step = jax.jit(lambda clouds: jax.lax.map(jax.grad(total, has_aux=True), clouds, batch_size=rows if rows > 1 else None))

        def f():
            g, (b, m, overflow) = step(xj)
            g.block_until_ready()
            assert not bool(overflow.any()), "a static bound was too small"
            return positive(np.asarray(b), np.asarray(m))

        count, ms, runs = best(f, True)
    except Exception as e:                                         # XLA reports exhausted memory as a runtime error
        if "RESOURCE_EXHAUSTED" in str(e) or "out of memory" in str(e).lower():
            return {"status": "out of memory"}
        if isinstance(e, OverflowError):                           # the static kernels have a largest cloud size
            return {"status": "above the size limit"}
        raise
    return {"status": "ok", "ms": ms, "runs": runs, "bars": count}


def run_gph_step(x, dim):
    import torch
    from gph import ripser_parallel
    xt = torch.tensor(x, device="cuda")

    def f():
        leaf = xt.clone().requires_grad_()
        D = torch.cdist(leaf, leaf)
        total, count = 0.0, 0
        for b, d in enumerate(D.detach().cpu().numpy()):
            gens = ripser_parallel(d, metric="precomputed", maxdim=dim, return_generators=True, n_threads=THREADS)["gens"]
            g = torch.as_tensor(np.asarray(gens[0] if dim == 0 else gens[1][dim - 1]), dtype=torch.long, device="cuda")
            death = D[b, g[:, -2], g[:, -1]]
            length = death if dim == 0 else death - D[b, g[:, 0], g[:, 1]]
            total, count = total + length.sum(), count + int((length > 0).sum())
        total.backward()
        torch.cuda.synchronize()
        return count

    count, ms, runs = best(f, True)
    return {"status": "ok", "ms": ms, "runs": runs, "bars": count}


def run_tt_step(x, dim):
    import torch
    from torch_topological.nn import VietorisRipsComplex
    xt = torch.tensor(x, device="cuda")
    layer = VietorisRipsComplex(dim=dim, n_threads=THREADS)

    def f():
        leaf = xt.clone().requires_grad_()
        total, count = 0.0, 0
        for cloud in layer(leaf):
            d = cloud[dim].diagram
            assert cloud[dim].dimension == dim
            total, count = total + (d[:, 1] - d[:, 0]).sum(), count + int((d[:, 1] > d[:, 0]).sum())
        total.backward()
        torch.cuda.synchronize()
        return count

    count, ms, runs = best(f, True)
    return {"status": "ok", "ms": ms, "runs": runs, "bars": count}


def positive_count(d):
    d = np.asarray(d, np.float64).reshape(-1, 2)
    return int((np.isfinite(d[:, 1]) & (d[:, 1] > d[:, 0])).sum())


def run_flashph(x, dim):
    import torch
    import flash_ph
    clouds = [torch.tensor(c, device="cuda") for c in x]

    def run():
        count = 0
        for c in clouds:
            r = float(torch.cdist(c, c).amax(dim=1).amin()) * (1 + 1e-5)    # the enclosing radius: all finite bars die below it
            out = flash_ph.rips_persistence(c, max_edge_length=r, max_dim=dim, backend="gpu")
            d = out[dim]
            count += positive_count(d.cpu().numpy() if hasattr(d, "cpu") else d)
        torch.cuda.synchronize()
        return count

    count, ms, runs = best(run, True)
    return {"status": "ok", "ms": ms, "runs": runs, "bars": count}


def run_rpp(x, dim):
    import ripserplusplus as rpp
    if dim == 0:                                                   # it would also compute H1 through --dim 1
        return {"status": "unsupported: ripserplusplus crashes with --dim 0 (core dump, 200 points)"}

    def run():
        count = 0
        for c in x:
            d = rpp.run(f"--format point-cloud --dim {dim}", c)[dim]
            count += positive_count(np.array([[t[0], t[1]] for t in d]) if len(d) else np.zeros((0, 2)))
        return count

    count, ms, runs = best(run, True)
    return {"status": "ok", "ms": ms, "runs": runs, "bars": count}


def ripser_bars(args):
    from ripser import ripser
    d = ripser(args[0], maxdim=args[1])["dgms"][args[1]]
    return int((np.isfinite(d[:, 1]) & (d[:, 1] > d[:, 0])).sum())


def run_cpu(method, x, dim):
    x = x.astype(np.float64)
    if method == "ripser-pool":
        with multiprocessing.get_context("spawn").Pool(THREADS) as pool:
            pool.map(ripser_bars, [(c, dim) for c in x[:4 * THREADS]], chunksize=1)     # the workers import the library
            count, ms, runs = best(lambda: sum(pool.map(ripser_bars, [(c, dim) for c in x])), False)
        return {"status": "ok", "ms": ms, "runs": runs, "bars": count}
    if method == "ripser":
        from ripser import ripser
        f = lambda c: ripser(c, maxdim=dim)["dgms"][dim]           # noqa: E731
    else:
        from gph import ripser_parallel
        f = lambda c: ripser_parallel(c, maxdim=dim, n_threads=THREADS, collapse_edges=method == "gph-collapse")["dgms"][dim]     # noqa: E731

    def run():
        return sum(int((np.isfinite(d[:, 1]) & (d[:, 1] > d[:, 0])).sum()) for d in map(f, x))

    count, ms, runs = best(run, False)
    return {"status": "ok", "ms": ms, "runs": runs, "bars": count}


def cell(method, kind, dim, B, n, queue=None):
    try:
        out = run_cell(method, kind, dim, B, n)
    except Exception as error:                                     # e.g. flash-ph's fixed buffer of 10M triangles
        out = {"status": f"error: {type(error).__name__}: {str(error)[:200]}"}
    if queue is None:
        return out
    queue.put(out)


def run_cell(method, kind, dim, B, n):
    x = data(kind, B, n)
    if method in ("torch", "torch-step"):
        out = run_torch(x, dim, method == "torch-step")
    elif method in ("jax", "jax-step"):
        out = run_jax(x, dim, method == "jax-step")
    elif method == "jax-jit-step":
        out = run_jax_jit(x, dim)
    elif method == "gph-step":
        out = run_gph_step(x, dim)
    elif method == "tt-step":
        out = run_tt_step(x, dim)
    elif method == "flash-ph":
        out = run_flashph(x, dim)
    elif method == "ripser++":
        out = run_rpp(x, dim)
    else:
        out = run_cpu(method, x, dim)
    return out


def in_child(*args):
    '''A CPU cell in a child process, stopped after LIMIT seconds (the libraries cannot be interrupted).'''
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    child = ctx.Process(target=cell, args=(*args, queue))
    child.start()
    start = time.time()
    try:
        while time.time() - start < LIMIT:
            try:
                return queue.get(timeout=1)
            except Exception:
                if not child.is_alive():                           # a crash (a C++ library) ends the wait at once
                    return {"status": f"crashed (exit code {child.exitcode})"}
        return {"status": f"stopped after {LIMIT:.0f} s"}
    finally:
        child.kill()
        child.join()


def save(results):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(results, f, indent=1, sort_keys=True)
    os.replace(OUT + ".tmp", OUT)


def environment():
    import torch
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader", "-i",
                          os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout.strip()
    return {"torch": torch.__version__, "gpu before the run (name, load, memory used)": smi,
            "threads of gph": THREADS, "time": time.strftime("%Y-%m-%d %H:%M")}


def table(results):
    for regime, dim, sizes in SERIES:
        for kind in KINDS:
            print(f"\n{regime}, H{dim}, {kind}: ms (peak MB for torch), then the numbers of bars")
            print(f"{'clouds x n':>12}" + "".join(f"{m:>14}" for m in METHODS) + "   bars")
            for B, n in sizes:
                row, counts = f"{f'{B} x {n}':>12}", set()
                for m in METHODS:
                    r = results.get(f"{regime}/{kind}/H{dim}/{B}x{n}/{m}")
                    if r is None:
                        row += f"{'':>14}"
                    elif r["status"] != "ok":
                        row += f"{r['status'][:13]:>14}"
                    else:
                        counts.add(r["bars"])
                        row += f"{r['ms']:>14.1f}" if "peak_mb" not in r else f"{f'{r['ms']:.1f} ({r['peak_mb']:.0f})':>14}"
                print(row + "   " + " ".join(map(str, sorted(counts))))


if __name__ == "__main__":
    import _quiet
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if sys.argv[1:] == ["table"]:
        table(results)
        sys.exit()
    busy = streak = 0                                              # cells not kept (other processes used the CPUs meanwhile), and how many in a row
    for method in sys.argv[1:] or METHODS:
        assert method in METHODS, method
        if method not in CPU:
            results["environment/" + method] = environment()
        for regime, dim, sizes in SERIES:
            if (method == "ripser-pool" and regime == "single") or (method == "gph-collapse" and dim == 0):
                continue
            for kind in KINDS:
                for B, n in sizes:
                    key = f"{regime}/{kind}/H{dim}/{B}x{n}/{method}"
                    if key not in results:
                        with _quiet.Others(THREADS if method in ("ripser-pool", "gph", "gph-collapse", "gph-step") else 1) as load:
                            out = in_child(method, kind, dim, B, n) if method in CHILD else cell(method, kind, dim, B, n)
                        if load.busy:                              # throttled or too few free CPUs: measured again in a later run
                            busy, streak = busy + 1, streak + 1
                            print(key, f"not kept: other processes used {load.cpus:.1f} CPUs meanwhile, box throttled {load.throttled} times", out, flush=True)
                            if streak == 3:                        # the box is busy: no use in measuring on
                                print("three cells in a row were not kept: run again when the CPUs are quiet", flush=True)
                                sys.exit(_quiet.BUSY)
                            break
                        streak = 0
                        if method in CHILD and load.cpus is not None:
                            out["others cpus"] = round(load.cpus, 2)
                        out["at"] = load.at
                        results[key] = out
                        save(results)
                        print(key, results[key], flush=True)
                    if results[key]["status"] != "ok" or results[key]["ms"] > LIMIT * 1e3:
                        break                                      # larger sizes of the series are not run

    if busy:
        print(f"{busy} series stopped at a cell measured while other processes used the CPUs: run again", flush=True)
        sys.exit(_quiet.BUSY)
