"""Matched BF16 geometry loss and student gradient. Run with installed CUDA wheels."""
import argparse
from importlib import metadata
import json
import multiprocessing as mp
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

CPU = ("giotto-ph", "GUDHI", "torch-topological")


def init(distances, weights, ready):
    global shared, counts, ripser, gudhi, layers, tensor, triangle
    from gph import ripser_parallel
    from gudhi.sklearn.rips_persistence import RipsPersistence
    from torch import from_numpy
    from torch_topological.nn import VietorisRipsComplex

    shared, counts, ripser, tensor = distances, weights, ripser_parallel, from_numpy
    gudhi = {d: RipsPersistence(d, input_type="full distance matrix", num_collapses=0,
                               homology_coeff_field=2, n_jobs=1).fit([]) for d in (1, 2)}
    layers = {d: VietorisRipsComplex(dim=d, n_threads=1) for d in (1, 2)}
    triangle = {d: np.triu_indices(64//d, 1) for d in (1, 2)}
    ready.put(True)


def ripserpp_diagrams(ranked, dim):
    """Run the GPU binding once per cloud, using its packed input format."""
    import ripserplusplus

    lower = np.tril_indices(ranked.shape[-1], -1)
    for matrix in ranked:
        bars = ripserplusplus.run(f"--format lower-distance --dim {dim}", matrix[lower])[dim]
        # The binding returns a structured array, or an unstructured empty array.
        if len(bars):
            yield np.column_stack((bars["birth"], bars["death"]))
        else:
            yield np.empty((0, 2))


def ranked_endpoint_counts(matrices, triangle, diagram_fn, counts):
    """Map diagram levels to filtration edges with a common stable tie order."""
    u, v = triangle
    order = np.argsort(matrices[:, u, v], axis=1, kind="stable")
    ranked = np.zeros_like(matrices)
    cloud = np.arange(len(matrices))[:, None]
    ranked[cloud, u[order], v[order]] = ranked[cloud, v[order], u[order]] = np.arange(1, len(u) + 1)
    for weights, indices, diagram in zip(counts, order, diagram_fn(ranked), strict=True):
        if not ((diagram >= 1) & (diagram <= len(u)) & (diagram == np.floor(diagram))).all():
            raise ValueError("Invalid persistence endpoint ranks")
        edge = indices[diagram.ravel().astype(np.intp) - 1]
        np.add.at(weights, (u[edge], v[edge]), 1)


def pair(job):
    method, dim, start, end = job
    n = 64//dim
    matrices = np.frombuffer(shared, np.float32, count=end*n*n).reshape(-1, n, n)[start:]
    hist = np.frombuffer(counts, np.float32, count=end*n*n).reshape(-1, n, n)[start:]
    hist.fill(0)
    if method == "GUDHI":
        ranked_endpoint_counts(matrices, triangle[dim], gudhi[dim].transform, hist)
        return
    if method == "Ripser++":
        ranked_endpoint_counts(matrices, triangle[dim], lambda ranked: ripserpp_diagrams(ranked, dim), hist)
        return
    if method == "giotto-ph":
        edges = (ripser(d, metric="precomputed", maxdim=dim, coeff=2, n_threads=1,
                        return_generators=True)["gens"][1][dim-1] for d in matrices)
    elif method == "torch-topological":
        batch = layers[dim](tensor(matrices), treat_as_distances=True)
        edges = (persistence[dim].pairing for persistence in batch)
    else:
        raise ValueError(method)
    for w, pairs in zip(hist, edges, strict=True):
        i, j = np.asarray(pairs).reshape(-1, 2).T
        np.add.at(w, (np.minimum(i, j), np.maximum(i, j)), 1)


def compare(pool, distances, weights, features, dim, groups, args):
    import torch
    import jax
    import jax.numpy as jnp
    from flashtda import _endpoint
    from flashtda.torch import geometry as pt
    from flashtda.jax import geometry as jx

    n = 64//dim
    split = np.linspace(0, 2*groups, args.workers+1, dtype=int)
    size = 2*groups*n*n
    host_d = torch.frombuffer(distances, dtype=torch.float32, count=size).view(-1, n, n)
    host_w = torch.frombuffer(weights, dtype=torch.float32, count=size).view(-1, n, n)
    module = (pt.H1Loss if dim == 1 else pt.H2Loss)(cuda_graph=True)
    fn = jx.h1_loss if dim == 1 else jx.h2_loss
    jitted = jax.jit(jax.value_and_grad(lambda x, y: fn(x, y, kernel="cuda"), argnums=1))

    def step(method, x, y, a, b):
        if method == "JAX":
            return jax.block_until_ready(jitted(a, b))
        if method == "PyTorch":
            loss = module(x, y)
        else:
            z = y.float()
            left, right = pt._normalized(x), pt._normalized(z.detach())
            host_d.copy_(torch.cat((left, right)))
            pool.map(pair, [(method, dim, int(i), int(j)) for i, j in zip(split, split[1:])],
                     chunksize=1)
            w = (host_w[:groups]+host_w[groups:]).to(y.device)
            loss = _endpoint._penalty(torch, z, left, right, None, w)
        grad, = torch.autograd.grad(loss, y)
        torch.cuda.synchronize()
        return loss.detach(), grad

    methods = (*CPU, "PyTorch", "JAX")
    if args.ripserpp:
        methods += ("Ripser++",)
    samples = {m: [] for m in methods}
    checks = {m: [] for m in methods}
    for k in range(-args.warmup, args.runs):
        rng = np.random.default_rng(1425+k)
        length = len(features[0])
        assert length % n == 0
        ids = np.concatenate([rng.permutation(length) for _ in range((groups*n+length-1)//length)])
        inputs = [data[ids[:groups*n]].reshape(groups, n, -1) for data in features]
        x, y = (torch.tensor(t, device="cuda", dtype=torch.bfloat16) for t in inputs)
        y.requires_grad_()
        a, b = jax.block_until_ready(tuple(jnp.asarray(t, dtype=jnp.bfloat16) for t in inputs))
        torch.cuda.synchronize()
        results = {}
        offset = k % len(methods)
        for method in methods[offset:]+methods[:offset]:
            start = perf_counter()
            results[method] = step(method, x, y, a, b)
            elapsed = 1000*(perf_counter()-start)
            if k >= 0:
                samples[method].append(elapsed)
        assert module.has_graph
        if args.ripserpp:
            # Compare the loss and every student gradient entry outside the timers.
            for actual, expected in zip(results["Ripser++"], results["GUDHI"], strict=True):
                if not torch.equal(actual, expected):
                    raise ValueError(f"Ripser++ and GUDHI disagree at batch {k}")
        ref, g = results["giotto-ph"]
        ref, g = float(ref), g.float().cpu().numpy()
        norm = np.linalg.norm(g)
        if norm == 0:
            raise ValueError("empty gradient")
        for method, (value, grad) in results.items():
            actual = np.asarray(grad, dtype="f") if method == "JAX" else grad.float().cpu().numpy()
            err = dict(loss=float(value), loss_abs=abs(float(value)-ref),
                       grad_rel=float(np.linalg.norm(actual-g)/norm))
            if not np.isfinite(list(err.values())).all():
                raise ValueError((method, err))
            if k >= 0:
                checks[method].append(err)
    print(dim, groups, {m: (round(median(samples[m]), 3),
                           round(max(e["grad_rel"] for e in checks[m]), 6)) for m in methods}, flush=True)
    return dict(dim=dim, groups=groups, points=n, samples_ms=samples, vs_giotto=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--groups", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--dims", type=int, choices=[1, 2], nargs="+", default=[1, 2])
    parser.add_argument("--ripserpp", action="store_true",
                        help="also use GPU Ripser++ and require exact agreement with GUDHI")
    args = parser.parse_args()
    if args.ripserpp:
        metadata.version("ripserplusplus")  # fail before spawning workers if missing
    if min(args.workers, args.runs, args.warmup) < 1 or args.workers > 2*min(args.groups):
        parser.error("positive counts and at most two workers per group required")
    ctx = mp.get_context("spawn")
    distances, weights = (ctx.RawArray("f", 2*max(args.groups)*64**2) for _ in range(2))
    ready = ctx.Queue()
    with ctx.Pool(args.workers, initializer=init, initargs=(distances, weights, ready)) as pool:
        for _ in range(args.workers):
            ready.get(timeout=300)
        import torch
        import jax
        from flashtda._histogram import packaged
        from flashtda.build_histogram import library_path

        assert jax.default_backend() == "gpu"
        for d in args.dims:
            assert packaged(torch.device("cuda"), d)
            assert library_path(True, d).parent.name == "flashtda_jax_cuda"
        report = dict(versions={m: metadata.version(m) for m in (*CPU, "flashtda", "flashtda-jax-cuda",
                                                                "torch", "jax", "numpy")},
                      gpu=torch.cuda.get_device_name(), workers=args.workers, runs=args.runs,
                      warmup=args.warmup, cases=[])
        if args.ripserpp:
            report["versions"]["ripserplusplus"] = metadata.version("ripserplusplus")
            report["ripserpp_reference"] = "GUDHI: exact loss and elementwise gradient"
        for file in args.features:
            with np.load(file) as data:
                print("features", file.name, flush=True)
                features = data["x"], data["y"]
                for dim in args.dims:
                    for groups in args.groups:
                        case = compare(pool, distances, weights, features, dim, groups, args)
                        report["cases"].append(dict(dataset=str(data["dataset"]), shapes=[t.shape for t in features], **case))
                        args.out.write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
