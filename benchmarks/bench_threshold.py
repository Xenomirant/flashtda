'''
Persistence with a distance cutoff (only edges up to the threshold enter): the setting flash-ph is
built for, with its own configurations (README of github.com/ot-triton-lab/flash-ph: Gaussian
points, `torch.randn`, thresholds that keep the graph sparse).

    python benchmarks/bench_threshold.py [METHOD ...]      results in benchmarks/results/threshold.json

Methods:
    flash-ph      `flash_ph.rips_persistence(points, threshold, max_dim, backend="gpu")`
    torch-graph   FlashTDA on the radius graph: edges up to the threshold by `sparse.radius_graph`
                  (timed), H0 by `sparse.h0_pairs`, H1 by `clique.h1_pairs`; no H2 (no sparse kernel)
    jax-graph     the same with the JAX kernels (the radius graph from PyTorch, DLPack)
    torch-dense   FlashTDA dense kernels with `threshold` on the full distance matrix (n <= 20K)
    gph           giotto-ph with `thresh`, 8 threads (it builds a sparse radius graph itself)
    ripser++      Ripser++ with `--threshold` on the point cloud

Every cell records the numbers of finite bars of positive length and of classes that never die per
degree (FlashTDA leaves out one class of degree 0 that never dies, the others list it: the check
compares the finite bars); `... table` prints the cells with a check that all methods agree. Time: best of up to 3
runs after a warm-up; CPU and C++ methods in a child process stopped after LIMIT seconds.
'''
import json
import multiprocessing
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
import numpy as np  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "threshold.json")
LIMIT = 300.0
METHODS = ("flash-ph", "torch-graph", "jax-graph", "torch-dense", "gph", "ripser++")
# (dimensions of the points, number of points, threshold, highest degree): flash-ph's README tables
CELLS = [(10, 500, 2.8, 2), (10, 1000, 2.5, 2), (10, 2000, 2.2, 2), (10, 5000, 1.8, 2), (10, 10000, 1.6, 2), (10, 20000, 1.4, 2),
         (50, 500, 8.0, 2), (50, 1000, 7.5, 2),
         (10, 100000, 1.1, 1), (10, 500000, 0.9, 1), (50, 50000, 6.2, 1), (50, 200000, 6.0, 1),
         (4, 50000, 0.35, 1), (4, 200000, 0.23, 1), (4, 500000, 0.15, 1), (4, 1000000, 0.11, 1)]


def points(d, n):
    return np.random.default_rng(n + d).standard_normal((n, d)).astype(np.float32)


def counts(diagrams):
    '''Numbers of finite bars of positive length and of classes that never die, per degree.'''
    out = {}
    for k, d in enumerate(diagrams):
        d = np.asarray(d, np.float64).reshape(-1, 2)
        out[f"H{k}"] = int((np.isfinite(d[:, 1]) & (d[:, 1] > d[:, 0])).sum())
        out[f"H{k} essential"] = int((~np.isfinite(d[:, 1])).sum())
    return out


def best(f):
    out = f()
    times = []
    while len(times) < 3 and sum(times) < 60:
        start = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - start)
    return out, min(times) * 1e3, len(times)


def radius_graph(x, r):
    '''Edges with distance <= r and their lengths (`flashtda.torch.sparse.radius_graph`).'''
    from flashtda.torch.sparse import radius_graph as graph
    return graph(x, r)


def run_flashph(x, r, dim):
    import torch
    import flash_ph
    xt = torch.tensor(x, device="cuda")

    def f():
        out = flash_ph.rips_persistence(xt, max_edge_length=r, max_dim=dim, backend="gpu")
        torch.cuda.synchronize()
        return [o.cpu().numpy() for o in out]

    out, ms, runs = best(f)
    return {"status": "ok", "ms": ms, "runs": runs, **counts(out)}


def graph_diagrams(edges, values, n, backend):
    '''H0 and H1 of the radius graph with the kernels of one backend, as diagrams (inf for classes that never die).'''
    import torch
    if backend == "torch":
        from flashtda.torch import clique, sparse
        e, v = edges[None], values[None]
        b0, d0, m0, ess0 = sparse.h0_pairs(e, v, torch.zeros((1, n), device=v.device))
        b1, d1, m1, ess1 = clique.h1_pairs(e, v, n)
        torch.cuda.synchronize()
        h0 = np.concatenate((np.stack((np.zeros(int(m0.sum())), v[0][d0[0][m0[0]]].cpu().numpy()), 1),
                             np.tile([0.0, np.inf], (int(ess0.sum()) - 1, 1))))           # one class of a connected graph is left out by convention
        vv = v[0].cpu().numpy()
        h1 = np.concatenate((np.stack((vv[b1[0][m1[0]].cpu().numpy()], vv[d1[0][m1[0]].cpu().numpy()]), 1),
                             np.stack((vv[b1[0][ess1[0]].cpu().numpy()], np.full(int(ess1.sum()), np.inf)), 1)))
        return [h0, h1]
    import jax
    import jax.numpy as jnp
    from flashtda.jax import clique, sparse
    e, v = jnp.asarray(edges.cpu().numpy(), jnp.int32), jnp.asarray(values.cpu().numpy())
    b0, d0, m0, ess0 = jax.jit(sparse.h0_pairs)(e, v, jnp.zeros(n, v.dtype))
    b1, d1, m1, ess1 = clique.h1_pairs(e[None], v[None], n)
    vv, d0, m0, ess0 = np.asarray(v), np.asarray(d0), np.asarray(m0), np.asarray(ess0)
    b1, d1, m1, ess1 = (np.asarray(t[0]) for t in (b1, d1, m1, ess1))
    h0 = np.concatenate((np.stack((np.zeros(int(m0.sum())), vv[d0[m0]]), 1), np.tile([0.0, np.inf], (int(ess0.sum()) - 1, 1))))
    h1 = np.concatenate((np.stack((vv[b1[m1]], vv[d1[m1]]), 1), np.stack((vv[b1[ess1]], np.full(int(ess1.sum()), np.inf)), 1)))
    return [h0, h1]


def run_graph(x, r, dim, backend):
    import torch
    xt = torch.tensor(x, device="cuda")

    def f():
        edges, values = radius_graph(xt, r)
        return graph_diagrams(edges, values, x.shape[0], backend)

    out, ms, runs = best(f)
    edges, _ = radius_graph(xt, r)
    return {"status": "ok", "ms": ms, "runs": runs, "edges": int(edges.shape[0]), **counts(out),
            **({"note": "no H2: no kernel for H2 of sparse graphs"} if dim == 2 else {})}


def run_dense(x, r, dim):
    import torch
    from flashtda.torch import bars
    from flashtda.torch.distances import pairwise_distances
    if x.shape[0] > 20000:
        return {"status": "skipped: the dense route forms the n x n distance matrix (n <= 20000 here)"}
    xt = torch.tensor(x, device="cuda")

    def f():
        D = pairwise_distances(xt)[None]
        out = []
        for k in range(dim + 1):
            b, m = bars.rips_bars(D, k, threshold=r, essential=float("inf"))
            out.append(b[0][m[0]].cpu().numpy())
        torch.cuda.synchronize()
        return out

    out, ms, runs = best(f)
    return {"status": "ok", "ms": ms, "runs": runs, **counts(out)}


def run_gph(x, r, dim):
    from gph import ripser_parallel
    out, ms, runs = best(lambda: ripser_parallel(x, maxdim=dim, thresh=r, n_threads=16)["dgms"])
    return {"status": "ok", "ms": ms, "runs": runs, **counts(out)}


def run_rpp(x, r, dim):
    import ripserplusplus as rpp
    if dim == 0:
        return {"status": "unsupported: crashes with --dim 0"}

    def f():
        res = rpp.run(f"--format point-cloud --dim {dim} --threshold {r}", x)
        return [np.array([[t[0], t[1]] for t in res[k]]) if len(res[k]) else np.zeros((0, 2)) for k in range(dim + 1)]

    out, ms, runs = best(f)
    return {"status": "ok", "ms": ms, "runs": runs, **counts(out)}


def cell(method, d, n, r, dim, queue=None):
    try:
        x = points(d, n)
        out = {"flash-ph": lambda: run_flashph(x, r, dim), "torch-graph": lambda: run_graph(x, r, dim, "torch"),
               "jax-graph": lambda: run_graph(x, r, dim, "jax"), "torch-dense": lambda: run_dense(x, r, dim),
               "gph": lambda: run_gph(x, r, dim), "ripser++": lambda: run_rpp(x, r, dim)}[method]()
    except Exception as error:
        out = {"status": f"error: {type(error).__name__}: {str(error)[:200]}"}
    if queue is None:
        return out
    queue.put(out)


def in_child(*args):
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
                if not child.is_alive():
                    return {"status": f"crashed (exit code {child.exitcode})"}
        return {"status": f"stopped after {LIMIT:.0f} s"}
    finally:
        child.kill()
        child.join()


def table(results):
    for d, n, r, dim in CELLS:
        key = f"d{d}/n{n}/r{r}"
        row = {m: results.get(f"{key}/{m}") for m in METHODS}
        ok = {m: v for m, v in row.items() if v and v.get("status") == "ok"}
        degrees = range(min(dim, 1) + 1) if not ok else range(dim + 1)
        agree = all(len({v.get(f"H{k}") for m, v in ok.items() if f"H{k}" in v}) <= 1 for k in degrees)
        print(key, f"H0-H{dim}", {m: (f"{v['ms']:.0f}" if v and v.get("status") == "ok" else (v or {}).get("status", "-")[:24]) for m, v in row.items()},
              "bars agree" if agree else "BARS DIFFER")


if __name__ == "__main__":
    import _quiet
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if sys.argv[1:] == ["table"]:
        table(results)
        sys.exit()
    busy = streak = 0                                              # cells not kept (other processes used the CPUs meanwhile), and how many in a row
    for method in sys.argv[1:] or METHODS:
        assert method in METHODS, method
        for d, n, r, dim in CELLS:
            key = f"d{d}/n{n}/r{r}/{method}"
            if key in results:
                continue
            with _quiet.Others(16 if method == "gph" else 1) as load:  # giotto-ph runs 16 threads, on the 16 pinned cores
                out = in_child(method, d, n, r, dim)
            if load.busy:                          # throttled or too few free CPUs, any method (2026-11-24)
                busy, streak = busy + 1, streak + 1
                print(key, f"not kept: other processes used {load.cpus:.1f} CPUs meanwhile, box throttled {load.throttled} times", out, flush=True)
                if streak == 3:                                # the box is busy: no use in measuring on
                    print("three cells in a row were not kept: run again when the CPUs are quiet", flush=True)
                    sys.exit(_quiet.BUSY)
                continue
            streak = 0
            if load.cpus is not None:
                out["others cpus"] = round(load.cpus, 2)
            out["at"] = load.at
            results[key] = out
            json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
            os.replace(OUT + ".tmp", OUT)
            print(key, results[key], flush=True)
    if busy:
        print(f"{busy} cells were measured while other processes used the CPUs and are not kept: run again", flush=True)
        sys.exit(_quiet.BUSY)
