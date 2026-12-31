"""Synthetic training and analysis examples. Run from an installation of FlashTDA.

    python benchmarks/workflows.py --device cpu
    python benchmarks/workflows.py --device cuda --large --runs 20 --out workflows.json

Each timing includes pairing, the loss and its input gradient. The graph example
is analysis only. For the JAX bridges we recompute pairs outside grad every call.
"""
import argparse
from importlib.metadata import version
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np

CASES = ("embedding", "geometry", "attention", "image", "volume", "field")


def inputs(name, large, seed):
    rng = np.random.default_rng(seed)
    if name == "embedding":
        x = rng.normal(size=(512, 128) if large else (24, 8))
        y = rng.normal(size=(len(x), 6))
    elif name == "geometry":
        t = np.linspace(0, 2 * np.pi, 1024 if large else 24, endpoint=False)
        x = np.stack([np.cos(t), np.sin(t)], axis=1) + rng.normal(size=(len(t), 2)) * .01
        y = None
    elif name == "attention":
        n = 512 if large else 32
        w = np.exp(rng.normal(size=(n, n)))
        w /= w.sum(axis=1, keepdims=True)
        x = 1 - np.maximum(w, w.T)
        np.fill_diagonal(x, 0.)
        y = None
    elif name in ("image", "volume"):
        shape = ((4, 128, 128) if large else (2, 12, 12)) if name == "image" else (
            (1, 24, 64, 64) if large else (1, 4, 7, 8))
        y = rng.random(shape) > .6
        x = np.clip(y * .6 + rng.random(shape) * .4, 0, 1)
    else:
        n = 64 if large else 10
        z, y, x = np.mgrid[-1:1:complex(0, n), -1:1:complex(0, n), -1:1:complex(0, n)]
        x = (np.sqrt(x*x + y*y) - .65)**2 + z*z + rng.random(x.shape) * .001
        y = None
    return x.astype(np.float32), None if y is None else y.astype(np.float32)


def torch_step(name, data, device):
    import torch
    from flashtda.torch import betti_matching, clique, cubical, rtd, sparse_rips
    x, y = [None if a is None else torch.as_tensor(a, device=device) for a in data]

    def step(x):
        if name == "attention":
            edges, values, r = clique.top_k_graph(x[None], 8)
            _, death, valid, _ = clique.h1_pairs(edges, values, len(x))
            return torch.stack((r[0], (valid & (values[0, death] < r[0])).sum())), None
        x = x.detach().requires_grad_()
        if name == "embedding":
            loss = rtd.rtd_lite(x, y, q=None)
        elif name in ("image", "volume"):
            loss = betti_matching.betti_matching_loss(x, y).mean()
        else:
            b = (sparse_rips.sparse_rips_bars(x, 1) if name == "geometry"
                 else cubical.cubical_bars(x[None], 1, "V")[0])
            loss = (b[..., 1] - b[..., 0]).sum()
        return loss.detach(), torch.autograd.grad(loss, x)[0]

    return x, step


def jax_step(name, data):
    import jax
    import jax.numpy as jnp
    from flashtda.jax import betti_matching, clique, cubical, rtd, sparse_rips
    x, y = [None if a is None else jnp.asarray(a) for a in data]
    if name == "attention":
        def step(x):
            edges, values, r = clique.top_k_graph(x, 8)
            _, death, valid, _ = clique.h1_pairs(edges[None], values[None], len(x), kernel="jax")
            return jnp.stack((r, (valid & (values[death] < r)).sum())), None
        return x, step
    if name == "embedding":
        return x, jax.jit(jax.value_and_grad(lambda z: rtd.rtd_lite(z, y, q=None)))
    if name in ("volume", "image"):
        pairs = lambda z: betti_matching.betti_matching_pairs(z, y)
        loss = lambda z, p: betti_matching.betti_matching_loss(z, y, pairs=p).mean()
    elif name == "geometry":
        pairs = lambda z: sparse_rips.sparse_rips_pairs(z, 1)
        def loss(z, p):
            b = sparse_rips.bars_from_pairs(z, p)
            return (b[:, 1] - b[:, 0]).sum()
    else:
        pairs = lambda z: cubical.cubical_pairs(z, 1, "V", kernel="torch")
        def loss(z, p):
            b, d, m, _ = p
            return jnp.where(m, z.ravel()[d] - z.ravel()[b], 0.).sum()
    vg = jax.jit(jax.value_and_grad(loss))
    return x, lambda z: vg(z, pairs(z))


def measure(name, backend, data, args):
    if backend == "torch":
        import torch
        x, step = torch_step(name, data, args.device)
        sync = torch.cuda.synchronize if x.is_cuda else lambda: None
        array = lambda z: z.detach().cpu().numpy()
        if x.is_cuda:
            torch.cuda.reset_peak_memory_stats()
        route = "torch"
    else:
        import jax
        x, step = jax_step(name, data)
        if jax.default_backend() != ("gpu" if args.device == "cuda" else "cpu"):
            raise RuntimeError(f"unexpected JAX backend {jax.default_backend()}")
        sync = lambda: None
        array = np.asarray
        route = {"attention": "jax", "embedding": "jax-jit"}.get(name, "torch pairs + jax-jit")
        x.block_until_ready()
    sync()
    times = []
    for i in range(args.runs + 1):
        t = time.perf_counter()
        value, grad = step(x)
        if backend == "jax":
            jax.block_until_ready((value, grad))
        sync()
        times.append((time.perf_counter() - t) * 1000)
        result = [array(value)] + ([] if grad is None else [array(grad)])
        if not all(np.isfinite(a).all() for a in result):
            raise ValueError(f"nonfinite {name} {backend}")
        if i == 0:
            first = result
        else:
            for got, want in zip(result, first):
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    row = dict(route=route, shape=list(x.shape), first_ms=times[0], median_ms=float(np.median(times[1:])),
               p95_ms=float(np.percentile(times[1:], 95)), value=first[0].tolist())
    if grad is not None:
        # Training changes pairings, and on a bridge it can change compiled shapes too.
        memory = []
        for i in range(args.steps):
            x = x - 1e-3 * grad
            new_value, grad = step(x)
            if not (np.isfinite(array(new_value)).all() and np.isfinite(array(grad)).all()):
                raise ValueError(f"nonfinite after update {i + 1}: {name} {backend}")
            if args.device == "cuda" and (i == 0 or (i + 1) % 10 == 0 or i + 1 == args.steps):
                used = (torch.cuda.memory_allocated() if backend == "torch" else
                        (jax.devices()[0].memory_stats() or {}).get("bytes_in_use"))
                memory.append([i + 1, used])
        row.update(last_value=float(array(new_value)), live_bytes=memory)
    if backend == "torch" and x.is_cuda:
        row.update(peak_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
    return row, first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--backend", choices=["torch", "jax", "both"], default="both")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1, help="untimed SGD steps, recomputing pairings")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.runs, args.steps) < 1:
        parser.error("--runs and --steps must be positive")
    if args.device == "cpu":
        os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    backends = ["torch", "jax"] if args.backend == "both" else [args.backend]
    results = {"device": args.device, "seed": args.seed, "runs": args.runs, "steps": args.steps,
               "large": args.large, "versions": {b: version(b) for b in backends}, "cells": {}, "complete": False}
    for name in args.case or CASES:
        data = inputs(name, args.large, args.seed)
        ref = None
        for backend in backends:
            row, actual = measure(name, backend, data, args)
            print(name, backend, row, flush=True)
            if ref is not None:
                for a, b in zip(actual, ref, strict=True):
                    np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-5, err_msg=name)
            ref = actual
            results["cells"][name + "/" + backend] = row
            if args.out:
                args.out.write_text(json.dumps(results, indent=2) + "\n")
    if args.out:
        results["complete"] = True
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
