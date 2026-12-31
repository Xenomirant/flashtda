"""JAX H1 experiment with bounded on-device retries for changing BF16 batches.

The returned overflow flags remain authoritative. This example retries up to 16
clouds per batch and rejects a step if any overflow remains. It differentiates
each cloud's total persistence independently before replacing failed rows.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jnp
import numpy as np

from flashtda.jax import bounds, distances, static


def evaluate(x, limits):
    def total(c):
        b, m, overflow = static.cloud_bars(c, 1, **limits)
        return jnp.where(m, b[:, 1] - b[:, 0], 0.).sum(), overflow

    (y, overflow), g = jax.vmap(jax.value_and_grad(total, has_aux=True))(x)
    return y, g, overflow


def retry(x, limits, backup, slots=16):
    y, g, overflow = evaluate(x, limits)

    def replace():
        idx, = jnp.nonzero(overflow, size=slots, fill_value=len(x))
        res = evaluate(x[jnp.minimum(idx, len(x) - 1)], backup)
        return tuple(a.at[idx].set(b, mode="drop") for a, b in zip((y, g, overflow), res))

    return (*jax.lax.cond(overflow.any(), replace, lambda: (y, g, overflow)), overflow.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--mode", choices=["retry", "retry-125", "expanded", "full-rank"], required=True)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    x = np.load(args.features)
    if x.ndim != 2 or len(x) < 64 or not np.isfinite(x).all():
        parser.error("expected a finite feature matrix with at least 64 rows")
    if jax.default_backend() != "gpu":
        raise RuntimeError("this benchmark requires a GPU")

    def generate(seed, count):
        rng = np.random.default_rng(seed)
        return [jnp.asarray(x[np.stack([rng.choice(len(x), size=64, replace=False) for _ in range(512)])],
                            dtype=jnp.bfloat16) for _ in range(count)]

    calib, *stream = generate(117, 11)
    holdout = generate(118, 105)
    jax.block_until_ready((stream, holdout))
    base = bounds.calibrate(jax.vmap(distances.pairwise_distances)(calib), 1)

    def scale(factor):
        limits = {k: int(np.ceil(v * factor)) for k, v in base.items()}
        limits["max_rank"] = min(2016, limits["max_rank"])
        return limits

    backup = scale(2)
    first = scale(1.25 if args.mode == "retry-125" else 1)
    if args.mode == "full-rank":
        first["max_rank"] = 2016
    if args.mode == "expanded":
        first = backup

    def run(t):
        if args.mode == "expanded":
            y, g, o = evaluate(t, first)
            return y, g, o, o.sum()
        return retry(t, first, backup)

    start = time.perf_counter()
    compiled = jax.jit(run).lower(calib).compile()
    report = dict(mode=args.mode, limits=first, backup=backup, compile_s=time.perf_counter() - start,
                  temporary_bytes=compiled.memory_analysis().temp_size_in_bytes)
    for _ in range(5):
        jax.block_until_ready(compiled(calib))
    for name, batches in [("stream", stream * 3), ("holdout", holdout)]:
        samples = []
        checks = []
        for t in batches:
            start = time.perf_counter()
            y, g, o, count = jax.block_until_ready(compiled(t))
            samples.append(1000 * (time.perf_counter() - start))
            checks.append((count, o.sum(), jnp.isfinite(y).all() & jnp.isfinite(g).all()))
        flags = np.asarray(checks, dtype=int)
        report[name] = dict(samples_ms=samples, median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)),
                            initial_overflow=flags[:, 0].tolist(), remaining=int(flags[:, 1].sum()),
                            nonfinite=int((flags[:, 2] == 0).sum()))
        if name == "stream" and args.save and not (report[name]["remaining"] or report[name]["nonfinite"]):
            np.savez(args.save, values=np.asarray(y), grad=np.asarray(g, dtype=np.float32))
    print(json.dumps(report, allow_nan=False))
    if any(report[k]["remaining"] or report[k]["nonfinite"] for k in ("stream", "holdout")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
