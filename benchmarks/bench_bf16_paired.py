"""Rotate native PyTorch, adaptive JAX and a persistent giotto-ph pool on the same changing features."""
import argparse
import json
import multiprocessing as mp
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from bench_bf16_training import jax_step, torch_step
from bench_giotto_pool import _init, pool_step

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def measure(features, shape, runs, workers, pool, buffer):
    import jax
    import jax.numpy as jnp
    import torch

    b, n = shape

    def sample(rng):
        return features[np.stack([rng.choice(len(features), n, replace=False) for _ in range(b)])]

    first = sample(np.random.default_rng(117))
    native, _, info = torch_step(first, 1, "torch", 1, False)
    cpu = pool_step(pool, buffer, b, n, 1, workers)
    compiled, _, limits = jax_step(first, 1, True, 1.25, adaptive_mode=True)
    steps = {"torch": native, "jax-adaptive": compiled, "pool": cpu}
    samples = {k: [] for k in steps}
    errors = {k: [] for k in steps if k != "pool"}
    names = list(steps)
    rng = np.random.default_rng(118)
    for i in range(-5, runs):
        data = first if i < 0 else sample(rng)
        t = torch.as_tensor(data, device="cuda", dtype=torch.bfloat16)
        j = jax.block_until_ready(jnp.asarray(data, dtype=jnp.bfloat16))
        torch.cuda.synchronize()
        order = names[i % 3:] + names[:i % 3]
        result = {}
        for name in (order if i % 2 else reversed(order)):
            x = j if name == "jax-adaptive" else t
            start = time.perf_counter()
            result[name] = steps[name](x)
            elapsed = 1000 * (time.perf_counter() - start)
            if i >= 0:
                samples[name].append(elapsed)
        # Convert after all three timings. Check every cloud, even if no bars were found.
        if i < 0:
            continue
        result["jax-adaptive"] = tuple(torch.from_dlpack(a) for a in result["jax-adaptive"])
        y0, g0 = result["pool"]
        for name in errors:
            y, g = result[name]
            if not (g.isfinite().all() and y.isfinite().all() and g0.isfinite().all() and y0.isfinite().all()):
                raise ValueError(f"nonfinite result or residual overflow at batch {i} for {name}")
            delta = g.float() - g0.float()
            errors[name].append([float((y-y0).abs().max()), float(delta.norm()), float(g0.float().norm()),
                                 float(delta.abs().amax())])
    report = {}
    for name, timings in samples.items():
        row = dict(median_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings, 95)), samples_ms=timings)
        if name in errors:
            value, diff, norm, grad = np.array(errors[name]).T
            row.update(max_value_error_vs_pool=float(value.max()), max_grad_error_vs_pool=float(grad.max()),
                       relative_grad_l2_vs_pool=float(np.linalg.norm(diff)/np.linalg.norm(norm)) if norm.any() else None,
                       pool_speedup=float(np.median(samples["pool"])/np.median(timings)))
        report[name] = row
    return dict(shape=first.shape, gpu=torch.cuda.get_device_name(), torch=info["torch"], limits=limits, results=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--shape", nargs="+", default=["512x64"])
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--runs", type=int, default=105)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    features = np.load(args.features)
    shapes = [tuple(map(int, s.split("x"))) for s in args.shape]
    if min(args.runs, args.workers) < 1 or any(b < 1 or not 3 <= n <= len(features) for b, n in shapes):
        parser.error("expected positive runs, workers and batches with 3 to len(features) points")
    report = dict(workers=args.workers, runs=args.runs, gph=version("giotto-ph"), warmup=5, seed=118, cases=[])
    ctx = mp.get_context("spawn")
    buffer = ctx.RawArray("f", max(b*n*n for b,n in shapes))
    ready = ctx.Queue()
    with ctx.Pool(args.workers, initializer=_init, initargs=(buffer, ready)) as pool:
        for _ in range(args.workers):
            ready.get(timeout=180)
        for shape in shapes:
            row = measure(features, shape, args.runs, args.workers, pool, buffer)
            report["cases"].append(row)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(shape, {k: round(v["median_ms"], 3) for k, v in row["results"].items()}, flush=True)


if __name__ == "__main__":
    main()
