"""Check H1 on changing batches sampled without replacement within each cloud.

Pass a matrix of features. Batch zero calibrates JAX, ten new batches are timed
in rotation. All ten must fit before accepting any timings. The saved output
corresponds to the last timed batch. Use --export to prepare the pool input.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from bench_bf16_training import jax_step, torch_step


def compare_general(step, batches, runs):
    """Control for distance ordering, readout and autograd. Only switch the H1 solver."""
    import torch
    from unittest.mock import patch
    from flashtda.torch import _compiled

    if not _compiled.available(batches[0].device):
        raise RuntimeError("build the CUDA kernels before running the paired benchmark")
    block = _compiled.small_h1

    def checked(*args):
        pairs = block(*args)
        if pairs is None:
            raise RuntimeError("block capacity exceeded, cannot time this as a block run")
        return pairs

    samples = {"general": [], "block": []}
    order = list(samples)
    for i in range(-5, runs):
        x = batches[0 if i < 0 else 1 + i % (len(batches) - 1)]
        results = {}
        for name in order:
            solver = checked if name == "block" else lambda *args: None
            with patch.object(_compiled, "small_h1", solver):
                torch.cuda.synchronize(x.device)
                start = time.perf_counter()
                results[name] = step(x)
                elapsed = 1000 * (time.perf_counter() - start)
            if i >= 0:
                samples[name].append(elapsed)
        for a, b in zip(results["block"], results["general"]):
            torch.testing.assert_close(a, b, rtol=0., atol=0.)
            if not a.isfinite().all():
                raise ValueError("nonfinite output")
        order.reverse()
    report = {name: dict(median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)), samples_ms=t)
              for name, t in samples.items()}
    return results["block"], report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--route", choices=("torch", "torch-jax", "jax", "jax-torch", "jax-jit", "jax-adaptive", "giotto-ph", "torch-topological"))
    parser.add_argument("--factor", type=float)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--holdout", action="store_true", help="105 fresh batches from seed 118, each timed once")
    parser.add_argument("--compare-general", action="store_true", help="alternate the two PyTorch H1 solvers and check both outputs")
    args = parser.parse_args()
    if args.compare_general and args.route != "torch":
        parser.error("--compare-general requires --route torch")
    x = np.load(args.features)
    if x.ndim != 2 or len(x) < 64 or not np.isfinite(x).all():
        parser.error("expected a finite feature matrix with at least 64 rows")
    rng = np.random.default_rng(117)
    def sample():
        return x[np.stack([rng.choice(len(x), size=64, replace=False) for _ in range(512)])]

    calib = sample()
    if args.holdout:
        rng = np.random.default_rng(118)
    data = [calib] + [sample() for _ in range(105 if args.holdout else 10)]
    if args.export:
        np.save(args.export, np.stack(data[1:]))
    if not args.route:
        if args.export:
            return
        parser.error("choose --route or --export")
    if args.factor is None:
        args.factor = 1.25 if args.route == "jax-adaptive" else 1.
    if args.factor != 1.0 and args.route not in ("jax-jit", "jax-adaptive"):
        parser.error("--factor applies to jax-jit and jax-adaptive only")
    if args.route.startswith("jax"):
        import jax.numpy as jnp
        batches = [jnp.asarray(a, jnp.bfloat16) for a in data]
        step, array, info = jax_step(data[0], 1, args.route == "jax-jit", args.factor,
                                     adaptive_mode=args.route == "jax-adaptive", kernel="torch" if args.route == "jax-torch" else "jax")
    else:
        import torch
        batches = [torch.tensor(a, device="cuda", dtype=torch.bfloat16) for a in data]
        direct = args.route in ("giotto-ph", "torch-topological")
        step, array, info = torch_step(data[0], 1, args.route, 1, direct)
    info.update(route=args.route, shape=data[0].shape, factor=args.factor)
    if args.compare_general:
        (y, g), info["paired"] = compare_general(step, batches, 105 if args.holdout else 30)
        if args.save:
            np.savez(args.save, values=array(y), grad=array(g))
        print(json.dumps(info))
        return
    invalid = []
    for t in batches[1:]:
        y, g = step(t)
        invalid.append(int((~np.isfinite(array(y))).sum()))
        if not np.isfinite(array(g)).all():
            raise ValueError("nonfinite input gradient")
    info.update(invalid_clouds=invalid)
    if any(invalid):
        print(json.dumps(info))
        raise SystemExit(1)
    for _ in range(5):
        step(batches[0])
    samples = []
    for k in range(105 if args.holdout else 30):
        t = batches[1 + k % (len(batches) - 1)]
        start = time.perf_counter()
        y, g = step(t)
        samples.append(1000 * (time.perf_counter() - start))
    if args.save:
        np.savez(args.save, values=array(y), grad=array(g))
    info.update(median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)), samples_ms=samples)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
