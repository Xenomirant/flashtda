'''
The sparse Rips route, the clique kernel on graphs of one scale, and the algebra of the dense H1 kernel, timed.

    python benchmarks/bench_sparse_rips.py        results in benchmarks/results/sparse_rips.json

Cells:
- sparse Rips (`sparse_rips.sparse_rips_graph`, then `sparse.h0_pairs` and `clique.h1_pairs` with the
  vertex limits) on clouds of low intrinsic dimension: time and peak memory of the builder (also with
  the rounds of the first call kept), of H0 and of H1, the edges per point, `edges_per_point` on a subset;
- `clique.h1_pairs` on graphs of one scale: radius graphs and top-k graphs of an attention head;
- the dense H1 kernel with labels and pairing by packed bits where they fit (`_tuning.H1_ALIVE` False,
  `_f2.packed_fits`) against rows of coordinates modulo the dead classes (True): batches of small clouds, one large
  cloud, attention heads. The first column is still called "packed bits or lists" (the lists are gone since 2026-12-08),
  so that the result files of earlier commits stay comparable; "packed bits or lists ran" says what ran in it:
  "packed bits" or "rows".

Until 2b167a1 the graph cells also timed the clique kernel's former algebra (all births as coordinates,
packed bits or lists): `benchmarks/results/sparse_rips_2b167a1.json`.

A cell is run twice when it takes under 5 s and the faster run is kept. Run on an exclusive GPU only
(`scripts/gpu_queue.sh`, step `sparse-rips`); finished cells are kept in the results file.
'''
import json
import math
import os
import time

import numpy as np
import torch

from flashtda.torch import _f2, _tuning, clique, h1, sparse, sparse_rips

OUT = os.environ.get("SPARSE_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sparse_rips.json"))
MAPS = os.environ.get("VECTORS_MAPS", os.path.join(os.environ.get("FLASHTDA_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "maps"))
dev = torch.device("cuda")


def cloud(kind: str, n: int):
    g = torch.Generator(device=dev).manual_seed(0)
    if kind == "noisy circle":
        t = torch.rand(n, device=dev, generator=g) * 2 * math.pi
        return torch.stack((torch.cos(t), torch.sin(t)), 1) + 0.05 * torch.randn((n, 2), device=dev, generator=g)
    if kind == "torus surface":
        a, b = (torch.rand(n, device=dev, generator=g) * 2 * math.pi for _ in range(2))
        return torch.stack(((2 + torch.cos(a)) * torch.cos(b), (2 + torch.cos(a)) * torch.sin(b), torch.sin(a)), 1)
    if kind == "uniform 3-D":
        return torch.rand((n, 3), device=dev, generator=g)
    if kind == "Gaussian 4-D":
        return torch.randn((n, 4), device=dev, generator=g)
    if kind == "clusters 4-D":
        centres = torch.randn((50, 4), device=dev, generator=g) * 5
        return centres[torch.randint(0, 50, (n,), device=dev, generator=g)] + 0.1 * torch.randn((n, 4), device=dev, generator=g)
    if kind == "2-D patches at 64 centres in 16-D":
        centres = torch.randn((64, 16), device=dev, generator=g) * 10
        return centres[torch.randint(0, 64, (n,), device=dev, generator=g)] + torch.rand((n, 2), device=dev, generator=g) @ torch.randn((2, 16), device=dev, generator=g)
    raise ValueError(kind)


def timed(f):
    '''Result, seconds and peak GB of f; the faster of two runs when the first takes under 5 s.'''
    best = None
    for _ in range(2):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = f()
        torch.cuda.synchronize()
        seconds, peak = time.perf_counter() - start, torch.cuda.max_memory_allocated() / 2 ** 30
        if best is None or seconds < best[1]:
            best = (out, seconds, peak)
        if seconds >= 5:
            break
    return best


def h1_cell(edges, values, n, limit):
    '''H1 of the graph by `clique.h1_pairs`: a dict of time, peak and the numbers of pairs and classes that never die.'''
    out, seconds, peak = timed(lambda: clique.h1_pairs(edges[None], values[None], n, None if limit is None else limit[None]))
    return {"h1 modulo the dead s": round(seconds, 4), "h1 modulo the dead GB": round(peak, 2), "pairs": int(out[2].sum()), "essential": int(out[3].sum())}


def cells():
    for kind, n, eps in [("noisy circle", 20000, 0.5), ("noisy circle", 100000, 0.5), ("torus surface", 20000, 0.5), ("torus surface", 100000, 0.5),
                         ("torus surface", 20000, 0.2), ("2-D patches at 64 centres in 16-D", 20000, 0.5), ("2-D patches at 64 centres in 16-D", 100000, 0.5),
                         ("uniform 3-D", 20000, 0.5), ("uniform 3-D", 100000, 0.5), ("torus surface", 1000000, 0.5)]:
        def run(kind=kind, n=n, eps=eps):
            x = cloud(kind, n)
            (edges, values, limit, _, _), seconds, peak = timed(lambda: sparse_rips.sparse_rips_graph(x, eps))
            cell = {"n": n, "eps": eps, "edges per point": round(edges.shape[0] / n, 1), "graph s": round(seconds, 4), "graph GB": round(peak, 2)}
            kept, seconds, _ = timed(lambda: sparse_rips.sparse_rips_graph(x, eps, rounds=limit))    # the rounds of the first call kept
            cell["graph with rounds kept s"], cell["same edges with rounds kept"] = round(seconds, 4), kept[0].shape[0] == edges.shape[0]
            del kept
            _, seconds, peak = timed(lambda: sparse.h0_pairs(edges[None], values[None], torch.zeros((1, n), dtype=values.dtype, device=dev)))
            cell["h0 s"], cell["h0 GB"] = round(seconds, 4), round(peak, 2)
            cell.update(h1_cell(edges, values, n, limit))
            (_, _), seconds, _ = timed(lambda: sparse_rips.edges_per_point(x, eps))
            cell["probe s"], cell["probe edges per point"] = round(seconds, 4), round(sparse_rips.edges_per_point(x, eps)[0], 1)
            return cell
        yield f"sparse Rips, {kind}, {n} points, eps {eps}", run
    # graphs of one scale: radius graphs and top-k graphs
    for kind, n, r in [("uniform 3-D", 100000, 0.0322), ("uniform 3-D", 1000000, 0.0119), ("Gaussian 4-D", 200000, 0.23),
                       ("uniform 3-D", 200000, 0.03), ("uniform 3-D", 500000, 0.02), ("clusters 4-D", 500000, 0.03)]:
        def run(kind=kind, n=n, r=r):
            x = cloud(kind, n)
            edges, values = sparse.radius_graph(x, r)
            return {"n": n, "edges per point": round(edges.shape[0] / n, 1), **h1_cell(edges, values, n, None)}
        yield f"radius graph, {kind}, {n} points, r {r}", run
    path = os.path.join(MAPS, "qwen7_4096_l0.npy")
    if os.path.exists(path):
        for k in (16, 64):
            def run(k=k):
                D = torch.tensor(np.array(np.load(path, mmap_mode="r")[4:5]), device=dev).float()
                edges, values, _ = clique.top_k_graph(D, k)
                return {"n": D.shape[-1], "edges": int(torch.isfinite(values).sum()), **h1_cell(edges[0], values[0], D.shape[-1], None)}
            yield f"top-{k} graph of an attention head (Qwen2.5-7B, 4096 tokens)", run


def dense_cells():
    '''The dense H1 kernel with labels and pairing by packed bits where they fit (`_tuning.H1_ALIVE` False; the column
    "packed bits or lists", and "packed bits or lists ran" says which ran: packed bits, or rows when they did not fit)
    against rows of coordinates modulo the dead classes (True): batches of small clouds, one large cloud, attention
    heads.'''
    def gauss(B, n):
        x = torch.randn((B, n, 16), device=dev, generator=torch.Generator(device=dev).manual_seed(0))
        return torch.cdist(x, x)

    def sphere(n):
        g = torch.Generator(device=dev).manual_seed(0)
        x = torch.randn((1, n, 3), device=dev, generator=g)
        x = x / x.norm(dim=2, keepdim=True) + 0.01 * torch.randn((1, n, 3), device=dev, generator=g)
        return torch.cdist(x, x)

    cases = [("256 clouds of 64 Gaussian points", lambda: gauss(256, 64)), ("256 clouds of 128 Gaussian points", lambda: gauss(256, 128)),
             ("4 clouds of 512 Gaussian points", lambda: gauss(4, 512))]
    cases += [(f"{n} Gaussian points", lambda n=n: gauss(1, n)) for n in (1024, 2048, 4096, 8192)]
    cases += [(f"{n} points of a noisy sphere", lambda n=n: sphere(n)) for n in (4096, 8192)]
    path = os.path.join(MAPS, "qwen7_4096_l0.npy")
    if os.path.exists(path):
        cases += [(f"attention head {h} (Qwen2.5-7B, 4096 tokens)", lambda h=h: torch.tensor(np.array(np.load(path, mmap_mode="r")[h:h + 1]), device=dev))
                  for h in (0, 3, 15, 4)]
    for name, make in cases:
        def run(make=make):
            D, cell, out, saved, init, made = make(), {}, {}, _tuning.H1_ALIVE, _f2.Alive.__init__, []
            _f2.Alive.__init__ = lambda self, *a: made.append(1) or init(self, *a)    # the state of the rows: rows ran
            try:
                for label, alive in (("packed bits or lists", False), ("rows", True)):
                    _tuning.H1_ALIVE = alive
                    del made[:]
                    try:
                        out[label], seconds, peak = timed(lambda: h1.rips_h1_pairs(D))
                        cell[f"{label} s"], cell[f"{label} GB"] = round(seconds, 4), round(peak, 2)
                        if not alive:
                            cell[f"{label} ran"] = "rows" if made else "packed bits"
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        cell[f"{label} s"] = "out of memory"
            finally:
                _tuning.H1_ALIVE, _f2.Alive.__init__ = saved, init
            one = next(iter(out.values()))
            cell["pairs"] = int(one[2].sum())
            if len(out) == 2:
                cell["same pairs"] = all(torch.equal(a, b) for a, b in zip(*out.values()))
            return cell
        yield f"dense H1, {name}", run


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    sparse_rips.sparse_rips_bars(cloud("noisy circle", 2000), 1)    # warm-up: CUDA start, first allocations
    for name, run in list(cells()) + list(dense_cells()):
        if name in results:
            continue
        try:
            results[name] = run()
        except torch.OutOfMemoryError as error:                     # a cell too large for the device is a result
            results[name] = {"error": "out of memory: " + str(error)[:200]}
        except Exception as error:                                  # reported, not kept: the cell is tried again
            print(name, "FAILED:", type(error).__name__, str(error)[:300], flush=True)
            raise
        print(name, results[name], flush=True)
        json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(OUT + ".tmp", OUT)
        torch.cuda.empty_cache()
