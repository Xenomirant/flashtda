"""CPU-parallel giotto-ph comparison for BF16 total persistence on CUDA.

Share a pinned-by-affinity pool across all steps. Workers read disjoint distance
matrices from one host buffer and return only generator indices. PyTorch computes
the batch of distances on the GPU and differentiates just the chosen edges.
Run this on its own with one BLAS thread per process. A 4-D array cycles
through batches along axis zero. Saved outputs correspond to the last step.
"""
import argparse
import json
import multiprocessing as mp
import time
from importlib import metadata
from pathlib import Path

import numpy as np


def _init(buffer, ready):
    global _buffer, _ripser
    from gph import ripser_parallel
    _buffer, _ripser = buffer, ripser_parallel
    ready.put(True)


def _pair(task):
    shape, dim, start, end = task
    matrices = np.frombuffer(_buffer, np.float32, count=int(np.prod(shape))).reshape(shape)
    rows = []
    for k in range(start, end):
        gens = _ripser(matrices[k], metric="precomputed", maxdim=dim, return_generators=True, n_threads=1)["gens"]
        edges = np.asarray(gens[1][dim - 1] if dim else gens[0]).reshape(-1, 4 if dim else 3)
        rows.append(np.column_stack((np.full(len(edges), k, dtype=np.int64), edges)))
    return np.concatenate(rows)


def pool_step(pool, buffer, b, n, dim, workers):
    """Build the resident CPU pairing baseline for a fixed batch shape."""
    import torch
    matrix = torch.frombuffer(buffer, dtype=torch.float32, count=b*n*n).view(b, n, n)
    splits = np.linspace(0, b, min(workers, b) + 1, dtype=int)
    tasks = [((b, n, n), dim, int(i), int(j)) for i, j in zip(splits[:-1], splits[1:])]

    def step(features):
        x = features.detach().requires_grad_()
        z = x.float()
        with torch.no_grad():
            matrix.copy_(torch.cdist(z, z, compute_mode="donot_use_mm_for_euclid_dist"))
            rows = np.concatenate(pool.map(_pair, tasks, chunksize=1))
            idx = torch.as_tensor(rows, device=x.device, dtype=torch.long)
        batch = idx[:, 0]

        def lengths(i, j):
            return torch.linalg.vector_norm(z[batch, idx[:, i]] - z[batch, idx[:, j]], dim=1)

        values = lengths(-2, -1)
        if dim:
            values = values - lengths(1, 2)
        totals = z.new_zeros(b).scatter_add(0, batch, values)
        grad, = torch.autograd.grad(totals.sum(), x)
        torch.cuda.synchronize()
        return totals.detach(), grad

    return step


def benchmark(pool, buffer, data, dim, args, prefix):
    import torch
    batches = torch.tensor(data, device="cuda", dtype=torch.bfloat16)
    if batches.ndim == 3:
        batches = batches.unsqueeze(0)
    b, n, _ = data.shape[-3:]
    evaluate = pool_step(pool, buffer, b, n, dim, args.workers)

    def step(k):
        return evaluate(batches[k % len(batches)])

    for k in range(args.warmup):
        step(k)
    samples = []
    for k in range(args.runs):
        start = time.perf_counter()
        totals, grad = step(k)
        samples.append((time.perf_counter() - start) * 1000)
    if not (totals.isfinite().all() and grad.isfinite().all()):
        raise ValueError("nonfinite loss or gradient")
    np.savez(prefix.with_suffix(".npz"), values=totals.cpu().numpy(), grad=grad.float().cpu().numpy())
    row = dict(route="giotto-pool", gph=metadata.version("giotto-ph"), torch=torch.__version__,
               device=str(batches.device), direct=True, dim=dim, shape=data.shape, threads=1, workers=args.workers,
               warmup=args.warmup, runs=args.runs, total=float(totals.sum()), gradient_norm=float(grad.float().norm()),
               median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)), samples_ms=samples)
    prefix.with_suffix(".json").write_text(json.dumps(row))
    print(prefix.name, row["median_ms"], row["p95_ms"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("cases", nargs="+", metavar="DIM=FEATURES.npy")
    args = parser.parse_args()
    if min(args.workers, args.runs, args.warmup) < 1:
        parser.error("workers, runs and warmup must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    cases = []
    for spec in args.cases:
        dim, path = spec.split("=", 1)
        data = np.load(path, mmap_mode="r")
        if dim not in ("0", "1", "2") or data.ndim not in (3, 4) or not all(data.shape):
            parser.error("use 0, 1 or 2 and nonempty (B, n, d) or (steps, B, n, d) features")
        cases.append((int(dim), data, Path(path).stem))
    ctx = mp.get_context("spawn")
    buffer = ctx.RawArray("f", max(x.shape[-3] * x.shape[-2]**2 for _, x, _ in cases))
    ready = ctx.Queue()
    with ctx.Pool(args.workers, initializer=_init, initargs=(buffer, ready)) as pool:
        for _ in range(args.workers):
            ready.get(timeout=180)
        for dim, data, name in cases:
            benchmark(pool, buffer, data, dim, args, args.out / f"{name}h{dim}_pool{args.workers}")


if __name__ == "__main__":
    main()
