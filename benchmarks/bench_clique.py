'''
Where the time of `flashtda.torch.clique.h1_pairs` goes, per kind of graph, with the degree
distribution of each (hubs: a few vertices with many neighbours, as in high-dimensional clouds and
attention maps, widen the chunks of the lune search and the lune graphs).

    python benchmarks/bench_clique.py         results in benchmarks/results/clique.json

Per kind: the time of the call, the degree quantiles, and the ten source lines of the kernel that
take the most time (a line trace with a device synchronisation after every line of the kernel, so
these shares are of a slower run). Run on an exclusive GPU only (`scripts/gpu_queue.sh`).
'''
import json
import os
import sys
import time

import numpy as np
import torch

from flashtda.torch import clique, sparse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "clique.json")
MAPS = os.environ.get("VECTORS_MAPS", os.path.join(os.environ.get("FLASHTDA_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "maps"))


def graphs():
    rng = np.random.default_rng(7)
    for name, x, r in [("radius graph Gaussian 50-D 200K", rng.standard_normal((200000, 50)), 6.0),
                       ("radius graph Gaussian 10-D 100K", rng.standard_normal((100000, 10)), 1.1),
                       ("radius graph Gaussian 4-D 200K", rng.standard_normal((200000, 4)), 0.23),
                       ("radius graph uniform 3-D 500K", rng.uniform(size=(500000, 3)), 0.02)]:
        x = torch.tensor(x, dtype=torch.float32, device="cuda")
        e, v = sparse.radius_graph(x, r)
        yield name, e[None], v[None], x.shape[0]
    path = os.path.join(MAPS, "qwen7_4096_l0.npy")
    if os.path.exists(path):
        D = torch.tensor(np.array(np.load(path, mmap_mode="r")[4:5]), device="cuda")
        for k in (16, 64):
            e, v, _ = clique.top_k_graph(D, k)
            yield f"top-{k} graph of an attention head (Qwen2.5-7B, 4096 tokens)", e, v, D.shape[-1]


def degrees(e, v, n):
    ok = torch.isfinite(v[0])
    d = torch.bincount(e[0][ok].reshape(-1), minlength=n).float()
    return {f"degree {q}": float(torch.quantile(d, q)) for q in (0.5, 0.99)} | {"degree max": float(d.max()), "degree mean": float(d.mean())}


def line_shares(f):
    code, times, last = clique.h1_pairs.__code__, {}, [None, 0.0]

    def tracer(frame, event, arg):
        if frame.f_code is not code:
            return None
        if event in ("line", "return"):
            torch.cuda.synchronize()
            now = time.perf_counter()
            if last[0] is not None:
                times[last[0]] = times.get(last[0], 0.0) + now - last[1]
            last[0], last[1] = frame.f_lineno, time.perf_counter()
        return tracer

    sys.settrace(tracer)
    try:
        f()
    finally:
        sys.settrace(None)
    total = sum(times.values())
    src = open(clique.__file__).read().splitlines()
    return [{"line": ln, "share": t / total, "code": src[ln - 1].strip()[:90]} for ln, t in sorted(times.items(), key=lambda kv: -kv[1])[:10]]


if __name__ == "__main__":
    results = {}
    for name, e, v, n in graphs():
        f = lambda: clique.h1_pairs(e, v, n)
        f()
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = f()
        torch.cuda.synchronize()
        cell = {"ms": 1e3 * (time.perf_counter() - start), "edges": int(torch.isfinite(v).sum()), "pairs": int(out[2].sum()),
                **degrees(e, v, n), "lines": line_shares(f)}
        results[name] = cell
        print(name, {k: val for k, val in cell.items() if k != "lines"}, flush=True)
        for row in cell["lines"][:5]:
            print(f"   {100 * row['share']:5.1f}%  line {row['line']}: {row['code']}", flush=True)
        torch.cuda.empty_cache()
    json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
    os.replace(OUT + ".tmp", OUT)
