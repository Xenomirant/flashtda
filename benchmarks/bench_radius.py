'''
`flashtda.torch.sparse.radius_graph` on several kinds of clouds: the edges against a float64
reference (100K points) and the time of the grid against the sorted blocks (100K and 1M points).

    python benchmarks/bench_radius.py         results in benchmarks/results/radius.json

Run on an exclusive GPU only (`scripts/gpu_queue.sh`).
'''
import json
import os
import time

import numpy as np
import torch

from flashtda.torch import _tuning, sparse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "radius.json")


def kinds(n, rng):
    '''(name, points, radius) with about 1-10 edges per point.'''
    scale = (100000 / n) ** 0.5
    centres = rng.normal(size=(20, 4)) * 5
    plane10 = np.linalg.qr(rng.normal(size=(10, 10)))[0][:, :2]
    yield "Gaussian 4-D", rng.standard_normal((n, 4)), 0.11 * (1e6 / n) ** 0.25
    yield "clusters 4-D", centres[rng.integers(20, size=n)] + 0.01 * rng.normal(size=(n, 4)), 0.004 * (1e5 / n) ** 0.25
    yield "line in 4-D, extent 1e4", np.outer(rng.uniform(0, 1, n), [1e4, 1, 1, 1]) + 0.01 * rng.normal(size=(n, 4)), 0.05
    yield "Cauchy 4-D", rng.standard_cauchy(size=(n, 4)), 0.05
    yield "integer grid 3-D, r = 1", rng.integers(0, int(40 * (n / 1e5) ** (1 / 3)), size=(n, 3)).astype(float), 1.0
    yield "sphere surface 3-D", (lambda z: z / np.linalg.norm(z, axis=1, keepdims=True))(rng.normal(size=(n, 3))), 0.01 * scale
    yield "Gaussian 2-D", rng.standard_normal((n, 2)), 0.01 * scale
    yield "plane in 10-D", rng.normal(size=(n, 2)) @ plane10.T, 0.01 * scale
    yield "Gaussian 10-D", rng.standard_normal((n, 10)), 1.1 * (1e5 / n) ** 0.1
    if n <= 100000:                                                # wide clouds (embeddings): the blocks are n^2 d
        yield "Gaussian 4096-D", rng.standard_normal((n, 4096)).astype(np.float32), 86.0
        latent = rng.standard_normal((n, 3)) @ rng.standard_normal((3, 4096)) / 64
        yield "3-D latent in 4096-D", (latent + 1e-3 * rng.standard_normal((n, 4096))).astype(np.float32), 0.2


def reference(x, r):
    '''Edges by float64 distances with a margin, then the library's own float32 formula.'''
    n, y, out = x.shape[0], x.double(), []
    step = max(1, (1 << 27) // n)
    for i in range(0, n, step):
        u, v = torch.nonzero(torch.cdist(y[i:i + step], y[i:]) <= r * (1 + 1e-4) + 1e-9, as_tuple=True)
        keep = v > u
        u, v = u[keep] + i, v[keep] + i
        ok = (x[u] - x[v]).square().sum(dim=1).sqrt() <= r
        out.append(torch.stack((u[ok], v[ok]), 1))
    return torch.cat(out)


def keys(e, n):
    return torch.sort(e[:, 0] * n + e[:, 1])[0]


def timed(f):
    f()
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = f()
    torch.cuda.synchronize()
    return out, 1e3 * (time.perf_counter() - start)


if __name__ == "__main__":
    results = {}
    for n in (100000, 1000000):
        for name, x, r in kinds(n, np.random.default_rng(n)):
            x = torch.tensor(x, dtype=torch.float32, device="cuda")
            (e, _), default = timed(lambda: sparse.radius_graph(x, r))
            least = _tuning.RADIUS_GRID_MIN_POINTS
            _tuning.RADIUS_GRID_MIN_POINTS = 1 << 62                   # the blocks
            (eb, _), blocks = timed(lambda: sparse.radius_graph(x, r))
            _tuning.RADIUS_GRID_MIN_POINTS = least
            cell = {"edges": int(e.shape[0]), "default ms": default, "blocks ms": blocks,
                    "default equals blocks": bool(torch.equal(keys(e, n), keys(eb, n)))}
            if x.shape[1] > _tuning.RADIUS_GRID_MAX_DIM:            # the grid over principal coordinates (off by default)
                _tuning.RADIUS_PRINCIPAL = True
                (ep, _), principal = timed(lambda: sparse.radius_graph(x, r))
                _tuning.RADIUS_PRINCIPAL = False
                cell.update({"principal grid ms": principal, "principal equals blocks": bool(torch.equal(keys(ep, n), keys(eb, n)))})
            if n <= 100000:
                cell["equal to the float64 reference"] = bool(torch.equal(keys(e, n), keys(reference(x, r), n)))
            results[f"{name}/{n}"] = cell
            print(name, n, cell, flush=True)
    json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
    os.replace(OUT + ".tmp", OUT)
