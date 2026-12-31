"""BF16 feature batch, total persistence forward and backward through the input coordinates.

Time the complete loss on the same features for each route, including required host
transfers. Exclude initial data placement, calibration, compilation and warmup.
Use a quiet machine for performance claims. Pass --features for a (B, n, d) .npy
array, for example the matrix benchmark's cached MNIST activations.
"""
import argparse
import json
import os
import statistics
import time
from importlib import metadata

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def torch_step(data, dim, route, threads, direct):
    import torch

    x = torch.tensor(data, device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16)
    info = dict(torch=torch.__version__, device=str(x.device))

    def distances(z):
        mode = "donot_use_mm_for_euclid_dist" if direct else "use_mm_for_euclid_dist_if_necessary"
        return torch.cdist(z, z, compute_mode=mode)

    if route == "torch-topological":
        from torch_topological.nn import VietorisRipsComplex
        layer = VietorisRipsComplex(dim=dim, n_threads=threads)
        info.update(baseline=metadata.version("torch-topological"), gph=metadata.version("giotto-ph"))

        def loss(y):
            # torch-topological sends the distance matrix to giotto-ph via NumPy.
            batch = layer(distances(y.float()), treat_as_distances=True) if direct else layer(y.float())
            diagrams = [cloud[dim].diagram for cloud in batch]
            return torch.stack([(b[:, 1] - b[:, 0]).sum() for b in diagrams])

    elif route == "giotto-ph":
        from gph import ripser_parallel
        info.update(gph=metadata.version("giotto-ph"))

        def loss(y):
            # Batch the distance computation and transfers. Only the CPU pairings
            # run one cloud at a time. Gather all endpoints in a single backward graph.
            z = y.float()
            D = distances(z)
            rows = []
            for i, d in enumerate(D.detach().cpu().numpy()):
                gens = ripser_parallel(d, metric="precomputed", maxdim=dim, return_generators=True, n_threads=threads)["gens"]
                edges = np.asarray(gens[0] if dim == 0 else gens[1][dim - 1]).reshape(-1, 3 if dim == 0 else 4)
                rows.append(np.column_stack((np.full(len(edges), i, dtype=np.int64), edges)))
            idx = torch.as_tensor(np.concatenate(rows), dtype=torch.long, device=y.device)
            values = D[idx[:, 0], idx[:, -2], idx[:, -1]]
            if dim:
                values = values - D[idx[:, 0], idx[:, 1], idx[:, 2]]
            return D.new_zeros(len(y)).scatter_add(0, idx[:, 0], values)
    else:
        from flashtda.torch import bars

        def loss(y):
            b, m = bars.cloud_bars(y, dim, kernel="jax" if route == "torch-jax" else "torch")
            return torch.where(m, b[..., 1] - b[..., 0], 0.).sum(-1)

    def step(features=x):
        y = features.detach().requires_grad_()
        values = loss(y)
        g, = torch.autograd.grad(values.sum(), y)
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        return values.detach(), g

    return step, lambda t: t.float().cpu().numpy(), info


def jax_step(data, dim, compiled, capacity_factor=1.0, *, adaptive_mode=False, kernel="jax"):
    import jax
    import jax.numpy as jnp
    from flashtda.jax import bars, bounds, distances, static

    x = jnp.asarray(data, dtype=jnp.bfloat16)
    info = dict(jax=jax.__version__, device=str(x.device))
    if adaptive_mode:
        from flashtda.jax import adaptive
        if dim != 1:
            raise ValueError("adaptive mode requires H1")
        plan = adaptive.calibrate(x, factor=capacity_factor)
        info.update(first=plan.first._asdict(), retry=plan.retry._asdict(), retry_size=plan.retry_size)

        def loss(y):
            b, m, failed = adaptive.cloud_bars(y, plan)
            totals = jnp.where(m, b[..., 1] - b[..., 0], 0.).sum(-1)
            totals = jnp.where(failed, jnp.nan, totals)
            return totals.sum(), totals

        def evaluate(y):
            (_, totals), g = jax.value_and_grad(loss, has_aux=True)(y)
            return totals, g

        run = jax.jit(evaluate).lower(x).compile()
        stats = run.memory_analysis()
        if stats is not None:
            info["temporary_bytes"] = stats.temp_size_in_bytes
    elif compiled:
        limits = bounds.calibrate(jax.vmap(distances.pairwise_distances)(x), dim) if dim else {}
        if capacity_factor != 1.0:
            if dim != 1 or capacity_factor < 1.0:
                raise ValueError("capacity scaling requires H1 and a factor of at least one")
            limits = {k: int(np.ceil(v * capacity_factor)) for k, v in limits.items()}
            n = data.shape[1]
            limits["max_rank"] = min(limits["max_rank"], n * (n - 1) // 2)
        info["limits"] = {k: int(v) for k, v in limits.items()}

        def loss(c):
            b, m, overflow = static.cloud_bars(c, dim, **limits)
            total = jnp.where(m, b[:, 1] - b[:, 0], 0.).sum()
            return jnp.where(overflow, jnp.nan, total)

        run = jax.jit(jax.vmap(jax.value_and_grad(loss))).lower(x).compile()
        stats = run.memory_analysis()
        if stats is not None:
            info["temporary_bytes"] = stats.temp_size_in_bytes
    else:
        def loss(y):
            b, m = bars.cloud_bars(y, dim, kernel=kernel)
            totals = jnp.where(m, b[..., 1] - b[..., 0], 0.).sum(-1)
            return totals.sum(), totals

        def run(y):
            (_, totals), g = jax.value_and_grad(loss, has_aux=True)(y)
            return totals, g

    return lambda features=x: jax.block_until_ready(run(features)), lambda t: np.asarray(t, dtype=np.float32), info


def measure(data, dim, route, threads, direct, warmup, runs, save=None):
    started = time.perf_counter()
    if route.startswith("jax"):
        step, array, info = jax_step(data, dim, route == "jax-jit", 1.25 if route == "jax-adaptive" else 1.,
                                     adaptive_mode=route == "jax-adaptive", kernel="torch" if route == "jax-torch" else "jax")
    else:
        step, array, info = torch_step(data, dim, route, threads, direct)
    info.update(direct=direct, route=route, shape=data.shape, dim=dim, runs=runs, threads=threads)
    step()
    info.update(warmup=warmup, setup_and_first_ms=1000 * (time.perf_counter() - started))
    for _ in range(warmup - 1):
        step()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        result = step()
        samples.append(1000 * (time.perf_counter() - start))
    values, grad = map(array, result)
    if not np.isfinite(values).all() or not np.isfinite(grad).all():
        raise ValueError("nonfinite loss or gradient, or static overflow")
    if save:
        np.savez(save, values=values, grad=grad)
    info.update(total=float(values.sum()), gradient_norm=float(np.linalg.norm(grad)),
                median_ms=statistics.median(samples), p95_ms=float(np.percentile(samples, 95)), samples_ms=samples)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("torch", "torch-jax", "jax", "jax-torch", "jax-jit", "jax-adaptive", "torch-topological", "giotto-ph"), required=True)
    parser.add_argument("--features")
    parser.add_argument("--save", help="save per-cloud losses and all gradients as an npz file")
    parser.add_argument("--dim", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1, help="giotto-ph threads per cloud")
    parser.add_argument("--direct", action="store_true", help="use batched direct distances for CPU-pairing baselines")
    args = parser.parse_args()
    if min(args.runs, args.threads, args.warmup) < 1:
        parser.error("runs, threads and warmup must be positive")
    if args.direct and args.route not in ("giotto-ph", "torch-topological"):
        parser.error("--direct applies to giotto-ph and torch-topological")
    data = np.load(args.features) if args.features else np.random.default_rng(43).standard_normal((64, 64, 16), dtype=np.float32)
    if data.ndim != 3 or not all(data.shape) or not np.isfinite(data).all():
        parser.error("expected a nonempty finite feature array of shape (B, n, d)")
    print(json.dumps(measure(data, args.dim, args.route, args.threads, args.direct, args.warmup, args.runs, args.save)))


if __name__ == "__main__":
    main()
