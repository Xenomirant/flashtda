'''
Random inputs through the cubical kernels three ways: compiled, tensor, and Cubical Ripser (Gudhi for images one pixel
wide, where cripser returns no finite bars). Shapes, batch sizes and kinds (noise, smooth, ties, binary, +inf outside a
ball, +inf regions that cut the finite part, mixed batches) at random, both constructions, every degree. The bars that die
at +inf pixels are compared with Gudhi's infinite intervals (degree 0 without its one essential class). Not collected by
pytest.

    python tests/stress_cubical.py SEED SECONDS [--device cpu|cuda]
'''
import argparse
import time

import numpy as np
import torch
import cripser
import tcripser
from scipy.ndimage import gaussian_filter
from flashtda.torch import cubical, _tuning, _compiled


def make(rng, kind, shape, B):
    y = rng.standard_normal((B,) + shape)
    if kind == "smooth":
        y = gaussian_filter(y, (0,) + (rng.uniform(1, 3),) * len(shape))
    if kind == "ties":
        y = np.round(y * rng.choice([0.5, 1, 3]))
    if kind == "binary":
        y = (y > rng.uniform(-0.5, 0.5)).astype(float)
    if kind == "inf":
        y = gaussian_filter(y, (0,) + (1.5,) * len(shape))
        rng.random(y.shape)  # preserve the sequence of the original seed-based reproducer
        g = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij"))
        y[:, np.linalg.norm(g, axis=0) > rng.uniform(0.7, 1.2)] = np.inf
    if kind == "cut":
        for i in range(B):
            if min(shape) > 2:
                axis = int(rng.integers(len(shape)))
                plane = int(rng.integers(1, min(shape) - 1))
                y[(i,) + (slice(None),) * axis + (plane,)] = np.inf
            y[i][rng.random(shape) < rng.uniform(0, 0.3)] = np.inf
            y[i][rng.random(shape) < 0.03] = -np.inf
    if kind == "mixed" and B > 1:
        y[0] = gaussian_filter(y[0], 2)
        y[-1] = 0
    return y.astype(np.float32)


def ours(x, d, c, compiled):
    previous = _tuning.COMPILED
    try:
        _tuning.COMPILED = compiled
        b, e, m, _ = cubical.cubical_pairs(x, d, c)
    finally:
        _tuning.COMPILED = previous
    f = x.flatten(1)
    out = []
    for i in range(len(x)):
        v = torch.stack((f[i][b[i][m[i]]], f[i][e[i][m[i]]]), 1).cpu().numpy()
        out.append(v[np.lexsort((v[:, 1], v[:, 0]))])
    return out


def gudhi_intervals(y, d, c):
    import gudhi
    cc = gudhi.CubicalComplex(**({"vertices": y} if c == "V" else {"top_dimensional_cells": y}))
    cc.compute_persistence(homology_coeff_field=2, min_persistence=-1)
    return np.asarray(cc.persistence_intervals_in_dimension(d)).reshape(-1, 2)


def at_inf(y, d, c):
    """Gudhi infinite intervals, excluding the essential H0 class."""
    v = gudhi_intervals(y, d, c)
    v = v[np.isinf(v[:, 1]) & (v[:, 1] > v[:, 0])]
    if d == 0 and len(v):
        v = np.delete(v, np.argmin(v[:, 0]), axis=0)
    return np.sort(v[:, 0].astype(np.float32))


def ref(y, d, c):
    if 1 in y.shape:  # cripser returns no finite bars for images one pixel wide
        v = gudhi_intervals(y, d, c)
        v = v[np.isfinite(v[:, 1]) & (v[:, 1] > v[:, 0])].astype(np.float32)
    else:
        ph = (cripser if c == "V" else tcripser).computePH(y.astype(np.float64), maxdim=d)
        ph = ph[ph[:, 0] == d]
        v = ph[(ph[:, 2] < 1e300) & np.isfinite(ph[:, 2]) & (ph[:, 2] > ph[:, 1])][:, 1:3].astype(np.float32)
    return v[np.lexsort((v[:, 1], v[:, 0]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("seconds", type=float)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if not 0 < args.seconds < float("inf"):
        parser.error("seconds must be positive and finite")
    cuda = args.device == "cuda"
    if cuda and not _compiled.available(torch.device("cuda")):
        parser.error("CUDA with built kernels required, or use --device cpu for tensor checks only")
    rng = np.random.default_rng(args.seed)
    total = cases = 0
    start = time.monotonic()
    while time.monotonic() - start < args.seconds:
        shape = tuple(map(int, rng.integers(1, 28, 3) if rng.random() < 0.6 else rng.integers(1, 90, 2)))
        B = int(rng.integers(1, 6))
        kind = rng.choice(["noise", "smooth", "ties", "binary", "inf", "cut", "mixed"])
        y = make(rng, kind, shape, B)
        x = torch.from_numpy(y).to(args.device)
        cases += 1
        for c in "TV":
            for d in range(len(shape)):
                tensor = ours(x, d, c, False)
                actual = ours(x, d, c, True) if cuda else tensor
                for i, a in enumerate(actual):
                    context = f"seed={args.seed} case={cases} {kind} {shape} B={B} {c} H{d} batch={i}"
                    np.testing.assert_array_equal(a, tensor[i], err_msg=context)
                    finite = np.isfinite(a[:, 1])
                    np.testing.assert_allclose(a[finite], ref(y[i], d, c), err_msg=context)
                    np.testing.assert_array_equal(np.sort(a[~finite, 0]), at_inf(y[i].astype(np.float64), d, c),
                                                  err_msg=context)
                    total += 1
    print(f"{args.device} seed {args.seed}: {cases} batches, {total} comparisons, 0 mismatches", flush=True)
    return int(total == 0)


if __name__ == "__main__":
    raise SystemExit(main())
