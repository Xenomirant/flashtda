'''
The compiled Kruskal (`flashtda.torch._compiled`, one thread per graph) against the tensor kernels along the size of the
graphs, to set `_tuning.COMPILED_MAX_EDGES`: degree 0 of 16 rough images and of 16 smooth ones per side, with the
kernel forced on and off. Time: best of 5 after a warm-up.

    python benchmarks/bench_compiled.py           results in benchmarks/results/compiled.json
'''
import json
import os
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from flashtda.torch import _tuning, cubical

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "compiled.json")


def best(f, runs=5):
    f()
    out = []
    for _ in range(runs):
        start = time.perf_counter()
        f()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - start)
    return 1e3 * min(out)


def main():
    results = {}
    rng = np.random.default_rng(0)
    edges = []
    kept = torch.bincount
    def spy(x, **k):                                               # the edges between basins of the largest image: the second bincount of `_h0`
        out = kept(x, **k)
        edges.append(int(out.max()))
        return out
    for side in (32, 64, 128, 256, 512):
        for kind in ("rough", "smooth"):
            y = rng.standard_normal((16, side, side))
            x = torch.tensor(gaussian_filter(y, (0, 4, 4)) if kind == "smooth" else y, dtype=torch.float32, device="cuda")
            cell = {}
            for name, limit in (("tensor ms", -1), ("compiled ms", 1 << 62)):
                _tuning.COMPILED_MAX_EDGES = limit
                cell[name] = best(lambda: cubical.cubical_pairs(x, 0, "V"))
            edges.clear()
            torch.bincount = spy
            cubical.cubical_pairs(x, 0, "V")
            torch.bincount = kept
            cell["edges of the largest graph"] = edges[0]
            results[f"{kind}/16x{side}x{side}"] = cell
            print(f"{kind}/16x{side}x{side}", cell, flush=True)
    json.dump(results, open(OUT, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
