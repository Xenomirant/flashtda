'''
The kernels and their switches on real data (the other benchmarks use Gaussian points, a sphere, a
square and synthetic fields; every switch of `_tuning` was set on those).

    python benchmarks/bench_real.py            results in benchmarks/results/real.json

Data (all from disk, see `DATA`): CIFAR-10 images as points in pixel space; the hidden activations
of a small network trained here on MNIST (latent codes, also in mini-batches); an attention head
of Qwen2.5-7B as a dissimilarity matrix; MNIST and CIFAR-10 images as images; as volumes, video
clips (17 frames of UCF101 and Kinetics at 128 x 128, grey, time as the third axis; also reduced
to 64 x 64 and 32 x 32) and, when present, the MedMNIST 3-D sets (28^3 medical volumes).

Per cloud: the time of PyTorch (pairs, as shipped), of the eager JAX path and of the compiled JAX
step where it applies; and for every switch the time with the switch forced either way, with a
check that the pairs are the same. A cell is the best of 3 runs after a warm-up. Run it on a GPU
without other processes (`scripts/gpu_queue.sh`, step `real`).
'''
import gzip
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "real.json")
DATA = os.environ.get("FLASHTDA_DATA", os.path.join(os.path.dirname(HERE), "data"))
MAPS = os.environ.get("VECTORS_MAPS", os.path.join(DATA, "maps"))
dev = torch.device("cuda")


def best(f, runs=3):
    f()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        out = f()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        if sum(times) > 60:
            break
    return out, round(1e3 * min(times), 2)


def mnist(part):
    read = lambda name, offset: np.frombuffer(gzip.open(f"{DATA}/mnist/{name}").read(), np.uint8, offset=offset)
    x = read(f"{part}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28).astype(np.float32) / 255
    return x, read(f"{part}-labels-idx1-ubyte.gz", 8).astype(np.int64)


def activations():
    '''Hidden activations (200 numbers) of the test images in a 5-layer network trained here on MNIST for 3 epochs.'''
    torch.manual_seed(0)
    x, y = mnist("train")
    x, y = torch.tensor(x, device=dev).reshape(-1, 784), torch.tensor(y, device=dev)
    sizes = [784, 200, 200, 200, 200, 10]
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    net = torch.nn.Sequential(*layers[:-1]).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    for _ in range(3):
        perm = torch.randperm(len(x), device=dev)
        for i in range(0, len(x), 100):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(x[perm[i:i + 100]]), y[perm[i:i + 100]]).backward()
            opt.step()
    test = torch.tensor(mnist("t10k")[0], device=dev).reshape(-1, 784)
    with torch.no_grad():
        return net[:-1](test)                                     # (10000, 200), after the last ReLU


def clouds():
    '''name -> (B, n, d) float32 tensors of real points.'''
    acts = activations()
    cifar = torch.tensor(np.load(f"{DATA}/cifar10/test_x.npy", mmap_mode="r")[:8192].astype(np.float32).reshape(8192, -1) / 255, device=dev)
    out = {}
    for n in (1024, 4096, 8192):
        out[f"MNIST activations, one cloud of {n}"] = acts[None, :n]
    for n in (1024, 4096):
        out[f"CIFAR-10 pixels, one cloud of {n}"] = cifar[None, :n]
    for B, n in ((128, 64), (64, 128)):                            # 8,192 points each: the test set has 10,000
        out[f"MNIST activations, {B} batches of {n}"] = acts[:B * n].reshape(B, n, -1)
        out[f"CIFAR-10 pixels, {B} batches of {n}"] = cifar[:B * n].reshape(B, n, -1)
    return out


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def switch(tuning, name, values, f):
    '''The time of f with `_tuning.name` at each of the values, and whether the pairs agree.'''
    saved, cell, outs = getattr(tuning, name), {}, []
    try:
        for label, value in values:
            setattr(tuning, name, value)
            try:
                out, ms = best(f)
                cell[label] = ms
                outs.append(out)
            except torch.OutOfMemoryError:
                cell[label] = "out of memory"
                torch.cuda.empty_cache()
    finally:
        setattr(tuning, name, saved)
    if len(outs) == 2:
        cell["same pairs"] = same(outs[0], outs[1])
    return cell


def cloud_cells(results, save):
    import jax
    import jax.numpy as jnp
    from flashtda.jax import bars as jbars, bounds, static
    from flashtda.torch import _tuning, bars, clique, h1, h2, mst, sparse, sparse_rips
    from flashtda.torch.distances import pairwise_distances
    for name, x in clouds().items():
        B, n = x.shape[:2]
        D = pairwise_distances(x) if B > 1 else torch.cdist(x, x)
        xj = jnp.asarray(x.cpu().numpy())
        for dim in (0, 1, 2):
            key = f"{name}, H{dim}"
            if key in results or (dim == 2 and n > 1024) or (dim == 2 and B > 1 and n > 64):
                continue
            cell = {}
            (b, m), cell["torch ms"] = best(lambda: bars.cloud_bars(x, dim))
            cell["bars"] = int(m.sum())
            try:
                if n > 4096:                                       # the eager JAX kernels of one cloud of 8,192 points compile for tens of minutes
                    raise RuntimeError("not run: compile time (measured on commit ceb7c36, benchmarks/results/real_ceb7c36.json)")
                (bj, mj), cell["jax eager ms"] = best(lambda: tuple(np.asarray(t) for t in jbars.cloud_bars(xj, dim)))
                cell["jax bars"] = int(mj.sum())
                # the compiled programs of large clouds take 23 minutes each to compile (4,096 points in H1, 1,024 in H2)
                if n <= 1024 and not (dim == 2 and n > 256):
                    limits = bounds.calibrate(jnp.asarray(D.cpu().numpy()), dim) if dim else {}
                    step = jax.jit(jax.vmap(lambda c: static.cloud_bars(c, dim, **limits)))
                    out, cell["jax compiled ms"] = best(lambda: tuple(np.asarray(t) for t in step(xj)))
                    cell["jax compiled bars"], cell["jax compiled overflow"] = int(out[1].sum()), bool(out[2].any())
            except Exception as error:                              # a size limit or memory of the JAX kernels is a result
                cell["jax"] = f"{type(error).__name__}: {str(error)[:120]}"
            # the switches that act on this degree
            if dim == 0:
                cell["Boruvka stop check"] = switch(_tuning, "BORUVKA_CHECK_WORK", (("always (default)", 0), ("never", 1 << 62)), lambda: (mst.mst_edges(D, "boruvka"),))
            if dim == 1:
                cell["dense H1 algebra"] = switch(_tuning, "H1_ALIVE", (("packed bits", False), ("rows modulo the dead", True)), lambda: h1.rips_h1_pairs(D))
                cell["births per cloud"] = int(h1.rips_h1_pairs(D)[2].sum(dim=1).max())
            if dim == 2 and B == 1:
                cell["H2 early stop"] = switch(_tuning, "H2_STOP_MIN", (("whole", 1 << 62), ("early", 0)), lambda: h2.rips_h2_pairs(D))
            results[key] = cell
            save()
            print(key, cell, flush=True)
        if B == 1:
            # the graph routes on the same points: a radius with about 20 edges per point, and the sparse filtration
            key = f"{name}, graph routes"
            if key in results:
                continue
            cell = {}
            r = float(torch.sort(D[0], dim=1).values[:, 20].median())  # the median distance to the 20th neighbour
            edges, values = sparse.radius_graph(x[0], r)
            cell["radius"], cell["edges per point"] = round(r, 4), round(edges.shape[0] / n, 1)
            cell["clique algebra"] = switch(_tuning, "CLIQUE_ALIVE", (("packed bits", False), ("rows modulo the dead", True)),
                                            lambda: clique.h1_pairs(edges[None], values[None], n))
            for eps in (0.5,):
                sparse_edges, complete = sparse_rips.edges_per_point(x[0], eps, sample=min(n, 4096))
                cell[f"sparse Rips edges per point, eps {eps}"] = (round(sparse_edges, 1), complete)
            results[key] = cell
            save()
            print(key, cell, flush=True)


def image_cells(results, save):
    import jax
    import jax.numpy as jnp
    from flashtda.jax import cubical as jc
    from flashtda.torch import cubical as tc
    digits = mnist("t10k")[0][:256]
    cifar = np.load(f"{DATA}/cifar10/test_x.npy", mmap_mode="r")[:256].astype(np.float32).mean(axis=-1) / 255
    tiny = np.load(f"{DATA}/tiny-imagenet/test_x.npy", mmap_mode="r")[:64].astype(np.float32).mean(axis=-1) / 255
    for name, images in (("MNIST digits, 256 images of 28 x 28", digits), ("CIFAR-10 grey, 256 images of 32 x 32", cifar),
                         ("Tiny-ImageNet grey, 64 images of 64 x 64", tiny)):
        if images.ndim != 3:
            continue
        for dim in (0, 1):
            key = f"{name}, H{dim}"
            if key in results:
                continue
            x = torch.tensor(images, device=dev)
            (b, d, m, _), ms = best(lambda: tc.cubical_pairs(x, dim))
            f = jax.jit(jax.vmap(lambda im: jc.cubical_pairs(im, dim)))
            xj = jnp.asarray(images)
            out, jms = best(lambda: np.asarray(f(xj)[2]))
            results[key] = {"torch ms": ms, "jax compiled ms": jms, "bars": int(m.sum()), "jax bars": int(out.sum())}
            save()
            print(key, results[key], flush=True)


def pool(x, k):
    '''Volumes (B, T, H, W) with H and W reduced k times by averaging.'''
    B, T, H, W = x.shape
    return x.reshape(B, T, H // k, k, W // k, k).mean(axis=(3, 5))


def volumes():
    out = {}
    clips = np.load(f"{DATA}/video/cache/test.npy", mmap_mode="r")
    grey = np.asarray(clips[:64]).astype(np.float32).mean(axis=-1) / 255          # (64, 17, 128, 128)
    out["video clips, 64 of 16 x 32 x 32"] = pool(grey[:, :16], 4)
    out["video clips, 16 of 17 x 64 x 64"] = pool(grey[:16], 2)
    out["video clips, 4 of 17 x 128 x 128"] = grey[:4]
    for name in ("organmnist3d", "nodulemnist3d", "vesselmnist3d", "synapsemnist3d"):
        path = f"{DATA}/medmnist3d/{name}.npz"
        if os.path.exists(path):
            out[f"MedMNIST {name}, 64 of 28^3"] = np.load(path)["test_images"][:64].astype(np.float32) / 255
    return out


def volume_cells(results, save):
    import jax
    import jax.numpy as jnp
    import _quiet
    import tcripser
    from flashtda.jax import bounds, cubical as jc, static
    from flashtda.torch import _tuning, cubical as tc
    for name, vols in volumes().items():
        x, xj = torch.tensor(vols, device=dev), jnp.asarray(vols)
        for dim in (0, 1, 2):
            key = f"{name}, H{dim}"
            if key in results:
                continue
            cell = {}
            (b, d, m, _), cell["torch ms"] = best(lambda: tc.cubical_pairs(x, dim))
            cell["bars"] = int(m.sum())
            if dim != 1:
                f = jax.jit(jax.vmap(lambda v: jc.cubical_pairs(v, dim)))
                out, cell["jax compiled ms"] = best(lambda: np.asarray(f(xj)[2]))
                cell["jax bars"] = int(out.sum())
            else:
                if vols[0].size <= 40000:                          # the compiled program is for small volumes
                    limits = bounds.calibrate_volumes(xj)
                    f = jax.jit(jax.vmap(lambda v: static.volume_h1_bars(v, **limits)))
                    out, cell["jax compiled ms"] = best(lambda: tuple(np.asarray(t) for t in f(xj)))
                    cell["jax bars"], cell["jax overflow"] = int(out[1].sum()), bool(out[2].any())
                    cell["jax bounds"] = {k: v for k, v in limits.items() if k != "construction"}
            with _quiet.Others(1) as load:                          # Cubical Ripser on the CPU, every degree up to this one
                start, ref = time.perf_counter(), 0
                for v in vols:
                    bars = tcripser.computePH(v.astype(np.float64), maxdim=dim)
                    bars = bars[bars[:, 0] == dim]
                    ref += int(((bars[:, 2] > bars[:, 1]) & (bars[:, 2] < 1e300)).sum())
                ms = 1e3 * (time.perf_counter() - start)
            cell["cripser bars"] = ref
            if not load.busy:
                cell["cripser ms"], cell["cripser others cpus"] = round(ms, 1), round(load.cpus or 0, 2)
            results[key] = cell
            save()
            print(key, cell, flush=True)


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}

    def save():
        json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(OUT + ".tmp", OUT)

    volume_cells(results, save)
    image_cells(results, save)
    cloud_cells(results, save)
