"""Matched H1 or H2 feature loss + gradient, with GPU selectors or giotto-ph on CPU.

Run separately from training with one BLAS thread per process. Both CPU
routes share GPU normalization and a matrix backward pass with PyTorch.
"""
import argparse
from importlib import metadata
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

import bench_giotto_pool as gph
from bench_bf16_classifier import N
from bench_lune import runner
from matrix_updates import direction


def cpu_route(pool, workers, shared, clouds, dim):
    import torch
    from flashtda.torch.geometry import _normalized
    n = N if dim == 1 else 32
    shape = (2*clouds, n, n)
    dst = torch.frombuffer(shared, dtype=torch.float32, count=int(np.prod(shape))).view(shape)
    splits = np.linspace(0, len(dst), workers+1, dtype=int)
    tasks = [(shape, dim, int(i), int(j)) for i, j in zip(splits, splits[1:])]

    def run(x, z, serial):
        a, b = _normalized(x.float().reshape(clouds, n, -1)), _normalized(z.float().reshape(clouds, n, -1))
        dst.copy_(torch.cat((a, b)))
        if serial:
            edges = gph._pair((shape, dim, 0, len(dst)))
        else:
            edges = np.concatenate(pool.map(gph._pair, tasks, chunksize=1))
        # Group repeated endpoints without differentiating through the CPU.
        w = np.zeros((clouds, n, n), dtype="f")
        for col in (1, 3):
            i, j = edges[:, col], edges[:, col+1]
            np.add.at(w, (edges[:, 0] % clouds, np.minimum(i, j), np.maximum(i, j)), 1.)
        w = torch.as_tensor(w, device=z.device)
        val = (w*(b-a)**2).sum()/w.sum().clip(min=1)
        grad, _ = direction(torch, z.float().reshape(clouds, n, -1), a, b, None, w, "matrix")
        grad = grad.reshape_as(z).to(z.dtype)
        torch.cuda.synchronize()
        return val, grad
    return run


def capture(x, y, mode):
    """Capture the whole feature penalty. Include staging copies on every replay."""
    import torch
    from bench_bf16_classifier import geometry
    a, b = x.clone(), y.clone().requires_grad_()

    def run():
        loss, status = geometry(a.float(), b.float(), mode, None, torch, None)
        grad, = torch.autograd.grad(loss, b)
        return loss.detach(), status, grad

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream):
        loss, status, grad = run()

    def replay(inputs, features):
        with torch.no_grad():
            a.copy_(inputs)
            b.copy_(features)
        graph.replay()
        torch.cuda.synchronize()
        if bool(status):
            raise ValueError("unresolved histogram status")
        return loss, grad
    return replay


def compare(data, clouds, args, pool, shared, backends):
    import torch
    tx, thost, torch_step = backends["torch"]
    jx, jhost, jax_step = backends["jax"]
    x, y = data["x"], data["y"]
    cpu_step = cpu_route(pool, args.workers, shared, clouds, args.dim)
    n, fast, native = (64, "full", "h1") if args.dim == 1 else (32, "h2_counts", "h2_native")
    modes = ["serial", "pool", "torch", "jax", "torch_h"+str(args.dim), "graph"]
    sample = {m: [] for m in modes}
    discrepancies = {m: [] for m in modes}
    for i in range(-4, args.runs):
        rng = np.random.default_rng(1425+i)
        # Independent permutations avoid repeats within any cloud.
        idx = np.concatenate([rng.permutation(len(y)) for _ in range(1+clouds*n//len(y))])[:clouds*n]
        inputs, outputs = x[idx], y[idx]
        a, b = tx(inputs), tx(outputs)
        c, d = jx(inputs), jx(outputs)
        torch.cuda.synchronize()
        if i == -4:
            replay = capture(a, b, fast)
        results = {}
        shift = i % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            start = time.perf_counter()
            if mode == "jax":
                result = jax_step(c, d, fast)
            elif mode == "graph":
                result = replay(a, b)
            elif mode.startswith("torch"):
                result = torch_step(a, b, fast if mode == "torch" else native)
            else:
                result = cpu_step(a, b, mode == "serial")
            elapsed = 1000*(time.perf_counter()-start)
            if i >= 0:
                sample[mode].append(elapsed)
            results[mode] = result
        if i < 0:
            continue
        ref, g = map(thost, results["pool"])
        for m, pair in results.items():
            val, grad = map(jhost if m == "jax" else thost, pair)
            diff = np.linalg.norm(grad-g)/max(1.e-15, np.linalg.norm(g))
            discrepancies[m].append(dict(value=float(val), abs_error=float(abs(val-ref)), grad_rel=float(diff)))
    return dict(dataset=str(data["dataset"]), clouds=clouds, samples_ms=sample, vs_pool=discrepancies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dim", type=int, choices=(1, 2), default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--clouds", nargs="+", type=int, default=[16, 128])
    args = parser.parse_args()
    if min(args.runs, args.workers, *args.clouds) < 1 or args.workers > 2*min(args.clouds):
        parser.error("positive sizes and at most two workers per cloud required")
    ctx = mp.get_context("spawn")
    shared = ctx.RawArray("f", 2*max(args.clouds)*N*N)
    ready = ctx.Queue()
    report = dict(dim=args.dim, giotto=metadata.version("giotto-ph"), workers=args.workers, runs=args.runs, cases=[])
    with ctx.Pool(args.workers, initializer=gph._init, initargs=(shared, ready)) as pool:
        for _ in range(args.workers):
            ready.get(timeout=180)
        gph._init(shared, ready)
        backends = {name: runner(name) for name in ("torch", "jax")}
        for path in args.inputs:
            with np.load(path) as data:
                for n in args.clouds:
                    case = compare(data, n, args, pool, shared, backends)
                    report["cases"].append(case)
                    print(path.stem, n, {k: float(np.median(v)) for k, v in case["samples_ms"].items()}, flush=True)
                    args.out.write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
