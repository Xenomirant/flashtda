"""Replay giotto-ph with JAX's own normalized matrices and isolate selector effects."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

import bench_giotto_pool as gph
from bench_lune import runner
from matrix_updates import direction


def audit(pool, shared, path, clouds, args):
    import jax
    import jax.numpy as xp
    import torch
    from flashtda._histogram import counts
    from flashtda.jax.geometry import _normalized as jax_normalized
    from flashtda.torch.geometry import _normalized as torch_normalized
    n = 64//args.dim
    array, host, fused = runner("jax")
    shape = (2*clouds, n, n)
    dst = np.frombuffer(shared, np.float32, count=int(np.prod(shape))).reshape(shape)
    splits = np.linspace(0, len(dst), args.workers+1, dtype=int)
    tasks = [(shape, args.dim, int(i), int(j)) for i, j in zip(splits, splits[1:])]

    @jax.jit
    def matrices(x, y):
        return xp.concatenate((jax_normalized(x.reshape(clouds, n, -1)),
                               jax_normalized(y.reshape(clouds, n, -1))))

    @jax.jit
    def evaluate(y, d, w):
        a, b = d[:clouds], d[clouds:]
        value = (w*(b-a)**2).sum()/w.sum().clip(min=1)
        grad, _ = direction(xp, y.astype(xp.float32).reshape(clouds, n, -1), a, b, None, w, "matrix")
        return value, grad.reshape(y.shape).astype(y.dtype)

    @jax.jit
    def count(d):
        return counts(xp, d, True, dim=args.dim)

    def cpu(x, y):
        d = matrices(x, y)
        dst[:] = np.asarray(d)
        edges = np.concatenate(pool.map(gph._pair, tasks, chunksize=1))
        w = np.zeros(shape, dtype="f")
        for col in (1, 3):
            i, j = edges[:, col], edges[:, col+1]
            np.add.at(w, (edges[:, 0], np.minimum(i, j), np.maximum(i, j)), 1.)
        result = evaluate(y, d, xp.asarray(w[:clouds]+w[clouds:]))
        return jax.block_until_ready(result), d, w

    with np.load(path) as data:
        x, y, dataset = data["x"], data["y"], str(data["dataset"])
    rows = []
    for i in range(-3, args.runs):
        rng = np.random.default_rng(1425+i)
        idx = np.concatenate([rng.permutation(len(y)) for _ in range(1+clouds*n//len(y))])[:clouds*n]
        a, b = array(x[idx]), array(y[idx])
        times = {}
        for mode in (("cpu", "jax") if i % 2 else ("jax", "cpu")):
            start = time.perf_counter()
            if mode == "cpu":
                ref, d, w = cpu(a, b)
            else:
                result = fused(a, b, "full" if args.dim == 1 else "h2_counts")
            times[mode] = 1000*(time.perf_counter()-start)
        if i < 0:
            continue
        hist, status = count(d)
        if np.asarray(status).any():
            raise ValueError("unresolved status")
        z = host(hist)
        tx, ty = [torch.tensor(v[idx], dtype=torch.bfloat16, device="cuda").float() for v in (x, y)]
        td = torch.cat((torch_normalized(tx.reshape(clouds, n, -1)), torch_normalized(ty.reshape(clouds, n, -1))))
        tw, failed = counts(torch, td, True, dim=args.dim)
        if failed.any():
            raise ValueError("unresolved torch status")
        value, grad = map(host, result)
        base, g = map(host, ref)
        rows.append(dict(times=times, value_error=float(abs(value-base)),
                         grad_rel=float(np.linalg.norm(grad-g)/max(1.e-15, np.linalg.norm(g))),
                         coordinate_diff=int(np.sum(host(a) != tx.cpu().numpy())+np.sum(host(b) != ty.cpu().numpy())),
                         max_distance_diff=float(np.max(abs(dst-td.cpu().numpy()))),
                         different_clouds=int((tw.cpu().numpy() != z).any((1, 2)).sum()),
                         selector_errors=int((z != w).any((1, 2)).sum())))
    return dict(dataset=dataset, clouds=clouds, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--dim", type=int, choices=(1, 2), default=1)
    parser.add_argument("--clouds", type=int, nargs="+", default=[16, 128])
    args = parser.parse_args()
    if min(*args.clouds, args.runs, args.workers) < 1:
        parser.error("all sizes must be positive")
    ctx = mp.get_context("spawn")
    shared = ctx.RawArray("f", 2*max(args.clouds)*(64//args.dim)**2)
    ready = ctx.Queue()
    report = dict(dim=args.dim, workers=args.workers, runs=args.runs, cases=[])
    with ctx.Pool(args.workers, initializer=gph._init, initargs=(shared, ready)) as pool:
        for _ in range(args.workers):
            ready.get(timeout=180)
        for path in args.inputs:
            for n in args.clouds:
                case = audit(pool, shared, path, n, args)
                rows = case["rows"]
                print(path.stem, n, {k:np.median([r["times"][k] for r in rows]) for k in ["cpu","jax"]},
                      {k:max(r[k] for r in rows) for k in rows[0] if k != "times"}, flush=True)
                report["cases"].append(case)
                args.out.write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
