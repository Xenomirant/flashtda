"""Compare geometry penalties in a BF16 image classifier with matched initialization and batches.

The final 4096 training examples are held out. Timed windows include forward,
backward, gradient norm and momentum SGD. All branches start each seed from
the same parameters and see the same sequence of minibatches.
"""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from gradient_surrogates import jitter_pattern, reduce_pairs
import matrix_updates

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
N = 64
MODES = ("plain", "dense", "h1", "h1_every_8")


def read_mnist(folder):
    def read(name, offset):
        with gzip.open(folder / ("train-" + name + ".gz")) as f:
            return np.frombuffer(f.read(), np.uint8, offset=offset)
    x = read("images-idx3-ubyte", 16).reshape(-1, 784).astype(np.float32) / 255.
    y = read("labels-idx1-ubyte", 8).astype(np.int32)
    return x[:-4096], y[:-4096], x[-4096:], y[-4096:]


def read_dataset(folder, dataset):
    if dataset == "mnist":
        x, y, val, labels = read_mnist(folder)
    else:
        pixels = np.load(folder / "train_x.npy").reshape(-1, 3072).astype(np.float32) / 127.5 - 1.
        classes = np.load(folder / "train_y.npy").reshape(-1).astype(np.int32)
        x, y, val, labels = pixels[:-4096], classes[:-4096], pixels[-4096:], classes[-4096:]
    return x, y, val, labels


def init(rng, inputs=784):
    params = []
    for a, b in [(inputs, 256), (256, 128), (128, 10)]:
        params.extend([rng.standard_normal((a, b)).astype(np.float32) * np.float32(np.sqrt(2./a)),
                       np.zeros(b, np.float32)])
    return tuple(params)


def normalized_squared(z):
    z = z.reshape(-1, N, z.shape[-1])
    z = z - z.mean(axis=1, keepdims=True)
    gram = matrix_updates.matmul(z, z.swapaxes(1, 2))
    diag = (z*z).sum(axis=2)
    return (diag[:, :, None]+diag[:, None, :]-2*gram).clip(min=0) / (2*diag.mean(axis=1)[:, None, None] + 1e-8)


def geometry(x, z, mode, pairing, xp, weights, noise=None):
    if mode in ("h2_counts", "h2_native"):
        if xp.__name__ == "torch":
            from flashtda.torch.geometry import h2_loss
        else:
            from flashtda.jax.geometry import h2_loss
        value = h2_loss(x.reshape(-1, 32, x.shape[-1]), z.reshape(-1, 32, z.shape[-1]),
                        kernel="native" if mode == "h2_native" else "cuda")
        return value, xp.zeros_like(value)
    if mode in matrix_updates.PROMOTION and mode != "plain":
        value = matrix_updates.promoted(xp, x.reshape(-1, N, x.shape[-1]),
                                        z.reshape(-1, N, z.shape[-1]), mode, weights)
        return value, xp.zeros_like(value)
    if mode == "lune":
        if xp.__name__ == "torch":
            from flashtda.torch.geometry import lune_loss
        else:
            from flashtda.jax.geometry import lune_loss
        return lune_loss(x.reshape(-1, N, x.shape[-1]), z.reshape(-1, N, z.shape[-1])), xp.zeros_like(z[0, 0])
    # Squared lengths divided by each cloud's mean squared length.
    # Squaring preserves edge order, removes the square-root derivative at zero.
    a, b = normalized_squared(x), normalized_squared(z)
    if mode in matrix_updates.MODES:
        return matrix_updates.penalty(xp, z, a, b, mode, pairing)
    if mode in ("cycles", "softnn"):
        from soft_cycles import penalty
        return penalty(a, b, xp, mode), xp.zeros_like(b[0, 0, 0])
    error = (a-b)**2
    if weights is not None:
        return (weights*error).sum()/weights.sum().clip(min=1), xp.zeros_like(error[0, 0, 0])
    if mode == "dense":
        return error.mean(), xp.zeros_like(error[0, 0, 0])
    # Select all H1 birth and death edges in both spaces with one batched call.
    d = xp.concatenate((a, b), axis=0)
    width = {"jitter_tiny": 1.e-5, "jitter_small": .0005}.get(mode, .002)
    rule = "jitter" if mode.startswith("jitter") else mode
    return reduce_pairs(xp, d, error, pairing, rule, width, noise)


def cache_reference(batches, name, wait):
    """Precompute fixed reference counts on the training backend, eight steps per call."""
    from flashtda._endpoint import _histograms
    if name == "torch":
        import torch as xp
        from flashtda.torch.geometry import _normalized
    else:
        import jax
        import jax.numpy as xp
        from flashtda.jax.geometry import _normalized

    def build(inputs):
        x = xp.concatenate(inputs, axis=0)
        x = x.bfloat16().float() if name == "torch" else x.astype(xp.bfloat16).astype(xp.float32)
        hist = _histograms(xp, _normalized(x.reshape(-1, N, x.shape[-1])), "cuda")
        return tuple(hist.reshape(8, -1, N, N))
    if name == "jax":
        build = jax.jit(build)
    chunks = [tuple(x for x, _ in batches[i:i+8]) for i in range(0, len(batches), 8)]
    wait(build(chunks[0]))
    tic = time.perf_counter()
    cached = [w for chunk in chunks for w in build(chunk)]
    wait(cached)
    elapsed = 1000*(time.perf_counter()-tic)/len(batches)
    return {mode: cached for mode in matrix_updates.CACHED}, elapsed


def cache_edges(x, indices, seed, name):
    """Build fixed input-side H1 weights once for a known sequence of batches.

    Use the same Torch CUDA preprocessor for both trainers. The random
    control samples as many off-diagonal edges per cloud, with replacement.
    """
    import torch
    from flashtda.torch import bars
    if name == "jax":
        import jax
        to_training = jax.dlpack.from_dlpack
        x = torch.from_dlpack(x)
    else:
        to_training = lambda z: z
    gen = torch.Generator(device="cuda").manual_seed(seed + 1234)
    idx = torch.as_tensor(indices, device="cuda")
    u, v = torch.triu_indices(N, N, offset=1, device="cuda")
    ncloud = indices.shape[1] // N

    def weights(edges, valid):
        out = torch.zeros((len(valid), N*N), device="cuda")
        out.scatter_add_(1, edges, valid.float())
        return out.reshape(-1, ncloud, N, N)

    def build(ids):
        d = normalized_squared(x[ids].bfloat16().float())
        birth, death, mask, _ = bars.rips_pairs(d)
        edges = torch.cat((birth, death), dim=1)
        valid = mask.repeat(1, 2)
        return weights(N*edges[..., 0] + edges[..., 1], valid), valid

    build(idx[:16])
    torch.cuda.synchronize()
    cache = {"anchors": [], "random": []}
    elapsed = 0.
    for ids in idx.split(16):
        torch.cuda.synchronize()
        tic = time.perf_counter()
        selected, valid = build(ids)
        cache["anchors"].extend(to_training(t) for t in selected.unbind())
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - tic
        rid = torch.randint(len(u), valid.shape, generator=gen, device="cuda")
        control = weights(N*u[rid] + v[rid], valid)
        cache["random"].extend(to_training(t) for t in control.unbind())
    torch.cuda.synchronize()
    return cache, elapsed*1000/len(indices)


def backend(name, weight):
    if name == "torch":
        import torch as xp
        from flashtda.torch import bars, _compiled
        assert _compiled.available(xp.device("cuda"))

        def pairing(d):
            birth, death, mask, _ = bars.rips_pairs(d.detach())
            return birth, death, mask, d.new_zeros(())

        def cast(x, dtype):
            return x.to(dtype)

        def array(a):
            return xp.as_tensor(a, device="cuda")

        def wait(result):
            xp.cuda.synchronize()
            return result

        def host(x):
            return x.detach().cpu().numpy()

        info = dict(version=xp.__version__, device=xp.cuda.get_device_name())
    else:
        import jax
        import jax.numpy as xp
        from flashtda.jax import adaptive
        assert jax.default_backend() == "gpu"
        plan = adaptive.Plan(N, adaptive.Limits(64, 2048, 2016, 2048, 2016),
                             adaptive.Limits(128, 4096, 2016, 4096, 4096))

        def pairing(d):
            birth, death, mask, failed = adaptive._pairs(d, plan)
            return birth, death, mask, failed.sum()

        def cast(x, dtype):
            return x.astype(dtype)

        array, wait, host = xp.asarray, jax.block_until_ready, np.asarray
        info = dict(version=jax.__version__, device=jax.devices()[0].device_kind)

    noise = array(jitter_pattern(N))

    def forward(params, x):
        h = cast(x, xp.bfloat16)
        for w, bias in zip(params[::2], params[1::2]):
            out = cast(h @ cast(w, xp.bfloat16), xp.float32) + bias
            if w.shape[1] == 10:
                return out, cast(h, xp.float32)
            h = cast(out.clip(min=0.), xp.bfloat16)

    def objective(params, x, y, mode, weights):
        logits, hidden = forward(params, x)
        if name == "torch":
            ce = xp.nn.functional.cross_entropy(logits, y.long())
        else:
            ce = -jax.nn.log_softmax(logits)[xp.arange(len(y)), y].mean()
        aux, failed = xp.zeros_like(ce), xp.zeros_like(ce)
        if mode != "plain":
            aux, failed = geometry(cast(cast(x, xp.bfloat16), xp.float32), hidden, mode, pairing, xp, weights, noise)
        return ce + weight*aux, (ce, aux, failed)

    def step(state, x, y, mode, weights=None):
        p, velocity = state
        if name == "torch":
            for w in p:
                w.requires_grad_(True)
            loss, (ce, aux, failed) = objective(p, x, y, mode, weights)
            grads = xp.autograd.grad(loss, p)
            p = tuple(w.detach() for w in p)
            ce, aux = ce.detach(), aux.detach()
        else:
            (_, (ce, aux, failed)), grads = jax.value_and_grad(objective, has_aux=True)(p, x, y, mode, weights)
        norm = xp.sqrt(sum((g*g).sum() for g in grads))
        v = tuple(0.9*m + g for m, g in zip(velocity, grads))
        updated = tuple(w - .04*m for w, m in zip(p, v))
        return (updated, v), xp.stack((ce, aux, norm, cast(failed, xp.float32)))

    if name == "jax":
        step = jax.jit(step, static_argnums=3)
        forward = jax.jit(forward)
    return array, wait, host, step, forward, info


def metrics(features):
    from gph import ripser_parallel
    from scipy.spatial.distance import pdist, squareform
    knn, dists, lifetimes = [], [], []
    for cloud in features.reshape(-1, N, features.shape[1]):
        d = pdist(cloud)
        d /= np.sqrt(np.mean(d**2) * (N-1)/N + 1e-12)
        dists.append(d)
        matrix = squareform(d)
        bars = ripser_parallel(matrix, metric="precomputed", maxdim=1, n_threads=1)["dgms"][1]
        lifetimes.append(np.sort(np.pad(bars[:, 1]-bars[:, 0], (0, 8)))[-8:])
        np.fill_diagonal(matrix, np.inf)
        knn.append(matrix.argsort(kind="stable")[:, :5])
    return np.array(knn), np.array(dists), np.array(lifetimes)


def validate(target, logits, labels, features):
    knn, dist, lengths = metrics(features)
    overlap = (knn[..., :, None] == target[0][..., None, :]).any(-1).mean()
    return dict(accuracy=float((logits.argmax(1) == labels).mean()), knn5_overlap=float(overlap),
                distance_corr=float(np.corrcoef(dist.ravel(), target[1].ravel())[0, 1]),
                top8_h1_rmse=float(np.sqrt(np.mean((lengths-target[2])**2))))


def capture(step, initial, batch, mode, weights=None, shared=None):
    """Capture a complete optimizer step for GPU-only methods, including velocity."""
    import torch
    x, y = (v.clone() for v in batch)
    state = shared or tuple(tuple(v.detach().clone() for v in part) for part in initial)
    weights = weights.clone() if weights is not None else None
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step(state, x, y, mode, weights)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream):
        updated, row = step(state, x, y, mode, weights)
        with torch.no_grad():
            for old, new in zip(state, updated):
                for target, source in zip(old, new):
                    target.copy_(source)

    def replay(inputs, labels, cached=None):
        if cached is not None:
            weights.copy_(cached)
        x.copy_(inputs)
        y.copy_(labels)
        graph.replay()
        return state, row.clone()
    replay.state = state
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--backend", choices=("torch", "jax"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--weight", type=float, default=.5)
    parser.add_argument("--out", type=Path, required=True)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--matrix", choices=("reference", "condition", "packed", "fast", "promotion", "window"))
    study.add_argument("--local", action="store_true", help="control for proximity with soft nearest neighbours")
    study.add_argument("--cycles", action="store_true", help="compare soft edge and cycle weights to H1 and dense losses")
    study.add_argument("--regularize", action="store_true", help="compare fixed forward losses with experimental gradients")
    study.add_argument("--jitter-sweep", action="store_true", help="compare three widths of the opposite perturbations")
    study.add_argument("--cached", action="store_true", help="compare fixed input H1 edges to matched random edges")
    args = parser.parse_args()
    modes = ("plain", "dense", "anchors", "random") if args.cached else MODES
    if args.matrix:
        modes = getattr(matrix_updates, args.matrix.upper())
    if args.matrix == "promotion" and args.batch % (8*N):
        parser.error("promotion requires batches of a multiple of eight clouds")
    if args.local:
        modes = ("plain", "dense", "softnn", "lune")
    if args.cycles:
        modes = ("h1", "jitter_small", "dense", "lune", "cycles")
    if args.regularize:
        modes = ("h1", "damp", "spread", "jitter")
    if args.jitter_sweep:
        modes = ("h1", "jitter_tiny", "jitter_small", "jitter")
    if args.steps <= 0 or args.steps % 8 or args.batch <= 0 or args.batch % N:
        parser.error("steps must be a positive multiple of 8 and batch a positive multiple of 64")
    array, wait, host, step, forward, info = backend(args.backend, args.weight)
    x, y, val, labels = read_dataset(args.data, args.dataset)
    info["dataset"] = args.dataset
    target = metrics(val)
    x, y, val = map(array, (x, y, val))
    info.update(backend=args.backend, batch=args.batch, steps=args.steps, weight=args.weight, runs=[])
    info["cache_ms_per_step"] = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        p = init(rng, x.shape[-1])
        indices = np.stack([rng.choice(len(x), args.batch, replace=False) for _ in range(args.steps)])
        batches = [(x[idx], y[idx]) for idx in map(array, indices)]
        initial = (tuple(map(array, p)), tuple(array(np.zeros_like(w)) for w in p))
        cache = {}
        if args.matrix in ("promotion", "window"):
            cache, ms = cache_reference(batches, args.backend, wait)
            info["cache_ms_per_step"].append(ms)
        elif args.cached or "anchors" in modes:
            cache, ms = cache_edges(x, indices, seed, args.backend)
            info["cache_ms_per_step"].append(ms)
        active = dict.fromkeys("plain" if m == "h1_every_8" else m for m in modes if m not in ("refresh", "periodic", "drift"))
        for mode in active:
            warm = initial
            for j in range(3):
                warm, _ = wait(step(warm, *batches[j], mode, cache[mode][j] if mode in cache else None))
        graphs = {}
        if args.matrix in ("fast", "promotion", "window") and args.backend == "torch":
            graphs = {m: capture(step, initial, batches[0], m, cache[m][0] if m in cache else None)
                      for m in active}
            for schedule in ("periodic", "drift"):
                if schedule not in modes:
                    continue
                # Each schedule owns its optimizer state, even when two
                # schedules evaluate the same loss on a particular step.
                graphs[schedule] = capture(step, initial, batches[0], "fixed", cache["fixed"][0])
                graphs[schedule+"_all"] = capture(step, initial, batches[0], "all_student",
                                                 cache["fixed"][0], shared=graphs[schedule].state)
            wait(initial)
        states = {mode: initial for mode in modes}
        samples = {mode: [] for mode in modes}
        history = {mode: [] for mode in modes}
        previous = []
        for start in range(0, args.steps, 8):
            shift = (start//8) % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                state, stats = states[mode], []
                tic = time.perf_counter()
                if mode == "drift":
                    previous.append(matrix_updates.refresh_count(history[mode], previous, start+8 == args.steps))
                for j in range(8):
                    term = ("plain" if j else "h1") if mode == "h1_every_8" else mode
                    if mode == "refresh":
                        term = "anchors" if j else "h1"
                    if mode == "drift":
                        term = "all_student" if j in (0, 4)[:previous[-1]] else "fixed"
                    if mode == "periodic":
                        term = "fixed" if j else "all_student"
                    weights = cache[term][start+j] if term in cache else None
                    if graphs:
                        key = mode+"_all" if mode in ("periodic", "drift") and term == "all_student" else mode
                        state, row = graphs[key](*batches[start+j], weights)
                    else:
                        state, row = step(state, *batches[start+j], term, weights)
                    stats.append(row)
                wait((state, stats))
                samples[mode].append(1000*(time.perf_counter()-tic)/8)
                block = np.stack(list(map(host, stats)))
                if not np.isfinite(block).all() or block[:, 3].any():
                    raise ValueError(f"bad step in {mode}, seed {seed}, window {start}: {block}")
                history[mode].extend(block.tolist())
                states[mode] = state
        for mode in modes:
            logits, hidden = forward(states[mode][0], val)
            row = validate(target, host(logits), labels, host(hidden))
            grad = np.asarray(history[mode])[:, 2]
            row.update(seed=seed, mode=mode, median_ms=float(np.median(samples[mode])),
                       mean_ms=float(np.mean(samples[mode])), p95_ms=float(np.percentile(samples[mode], 95)),
                       grad_norm_p95=float(np.percentile(grad, 95)), grad_norm_max=float(grad.max()))
            if mode == "drift":
                assert sum(previous) == args.steps//8
                row["refresh_counts"] = previous
            print(row, flush=True)
            row.update(window_ms=samples[mode], history=history[mode])
            info["runs"].append(row)
        args.out.write_text(json.dumps(info, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
