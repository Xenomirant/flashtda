'''
The benchmark matrix: degrees 0, 1, 2 on PyTorch and JAX, on synthetic and real data, as the one
yardstick for design choices and defaults (agreed 2026-11-22: no default changes and no speed
claims without a comparison on this matrix between two commits, `benchmarks/compare.py`).

    python benchmarks/matrix.py            results in benchmarks/results/matrix/<commit>.json
    python benchmarks/compare.py A B       the cells of commit B against those of commit A

Inputs (`DATA`): point clouds (Gaussian in 16-D, a noisy sphere, a uniform square, clusters of
2-D patches in 16-D; MNIST activations of a small network trained here, CIFAR-10 images as points),
as batches of 128 clouds of 64 points, one cloud of 1,024 and one of 4,096 (degrees 0 and 1); images
(a synthetic field, two smooth 1,024 x 1,024 fields, MNIST, CIFAR-10, Tiny-ImageNet); volumes (a synthetic field,
two smooth 64^3 fields, video clips of UCF101
and Kinetics, MedMNIST organ and nodule CT scans). Real data come from `FLASHTDA_DATA` (default `data/` in the
repository) and are cached once as .npy files (`FLASHTDA_CACHE`).

Methods: a whole step with the gradient of the total persistence,
- torch: `bars.cloud_bars` / `cubical.cubical_bars` and `backward`;
- jax: the eager JAX path under `jax.grad` (clouds), `vmap` of the cubical functions without `jit`
  (images and volumes: slow by construction, every operation dispatched on its own; the middle
  degree of volumes one volume after the other);
- jax-jit: the step compiled as a whole with static bounds (`bounds.calibrate`,
  `bounds.calibrate_volumes`, not timed); the compile time is recorded on its own.
A cell records the first call and the best, median and p95 of 1 to 20 warm runs.
Every (input, method) runs in a child process stopped after LIMIT seconds. Missing
results record a timeout or a crash and the exit code. Every cell stores the number of
bars and the sum of their lengths, and `compare.py` checks that all methods agree on them.
Run it on a GPU without other processes. Use a new MATRIX_NAME for each revision.
'''
import gzip
from importlib.metadata import version
import json
import math
import multiprocessing
import os
from queue import Empty
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.environ.get("FLASHTDA_DATA", os.path.join(ROOT, "data"))          # the real data sets
CACHE = os.environ.get("FLASHTDA_CACHE", os.path.join(DATA_DIR, "matrix_cache"))   # inputs saved once as .npy
LIMIT = float(os.environ.get("MATRIX_LIMIT", "600"))           # seconds per (input, method), compiling included
METHODS = ("torch", "jax", "jax-jit")

# input -> (structure, shape, degrees)
CLOUD_KINDS = ("gaussian", "sphere", "square", "patches", "mnist-activations", "cifar-pixels")
CLOUD_SHAPES = (("batch 128 x 64", (128, 64), (0, 1, 2)), ("one cloud of 1024", (1, 1024), (0, 1, 2)), ("one cloud of 4096", (1, 4096), (0, 1)))
# the same clouds in bf16, as a model trained in mixed precision hands them over (the cast is not timed; the
# default route uses the same pairing precision as float32 on the quantized coordinates)
HALF_KINDS = ("gaussian", "mnist-activations", "cifar-pixels")
IMAGE_KINDS = ("field", "smooth", "mnist", "cifar", "tiny-imagenet")
VOLUME_KINDS = ("field", "smooth", "video", "medmnist-organ", "medmnist-nodule")


def inputs():
    out = []
    for kind in CLOUD_KINDS + tuple(k + "@bf16" for k in HALF_KINDS):
        for label, shape, dims in CLOUD_SHAPES:
            out.append((f"cloud/{kind}/{label}", "cloud", kind, shape, dims))
    for kind in IMAGE_KINDS:
        out.append((f"image/{kind}", "image", kind, None, (0, 1)))
    for kind in VOLUME_KINDS:
        out.append((f"volume/{kind}", "volume", kind, None, (0, 1, 2)))
    return out


# ---------------------------------------------------------------- data

def _mnist(part):
    read = lambda name, offset: np.frombuffer(gzip.open(f"{DATA_DIR}/mnist/{name}").read(), np.uint8, offset=offset)
    return read(f"{part}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28).astype(np.float32) / 255, read(f"{part}-labels-idx1-ubyte.gz", 8).astype(np.int64)


def _activations():
    import torch
    torch.manual_seed(0)
    dev = torch.device("cuda")
    x, y = _mnist("train")
    x, y = torch.tensor(x, device=dev).reshape(-1, 784), torch.tensor(y, device=dev)
    layers = []
    for a, b in zip([784, 200, 200, 200, 200], [200, 200, 200, 200, 10]):
        layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    net = torch.nn.Sequential(*layers[:-1]).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    for _ in range(3):
        perm = torch.randperm(len(x), device=dev)
        for i in range(0, len(x), 100):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(x[perm[i:i + 100]]), y[perm[i:i + 100]]).backward()
            opt.step()
    with torch.no_grad():
        return net[:-1](torch.tensor(_mnist("t10k")[0], device=dev).reshape(-1, 784)).cpu().numpy()


def _field(shape, seed):
    rng = np.random.default_rng(seed)
    grids = np.meshgrid(*[np.linspace(0, 8, n) for n in shape], indexing="ij")
    return (np.prod([np.sin(g + p) for g, p in zip(grids, rng.random(len(shape)) * 6)], axis=0) + 0.2 * rng.random(shape)).astype(np.float32)


def _smooth(shape, seed, sigma):
    # noise smoothed over sigma pixels: few critical points per pixel (297 minima in 64^3 at sigma 3), as signed-distance
    # and density fields have; `_field` is rough at the scale of a pixel (its 0.2 of noise)
    from scipy.ndimage import gaussian_filter
    y = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), sigma)
    return (y / y.std()).astype(np.float32)


def _cloud(kind, B, n):
    rng = np.random.default_rng(n * 7 + B)
    if kind == "gaussian":
        return rng.normal(size=(B, n, 16)).astype(np.float32)
    if kind == "sphere":
        x = rng.normal(size=(B, n, 3))
        return (x / np.linalg.norm(x, axis=-1, keepdims=True) + 0.05 * rng.normal(size=x.shape)).astype(np.float32)
    if kind == "square":
        return rng.uniform(size=(B, n, 2)).astype(np.float32)
    if kind == "patches":
        centres = rng.normal(size=(B, 16, 16)) * 10
        pick = rng.integers(0, 16, (B, n))
        return (centres[np.arange(B)[:, None], pick] + rng.random((B, n, 2)) @ rng.normal(size=(2, 16))).astype(np.float32)
    source = _cached("mnist-activations", _activations) if kind == "mnist-activations" else \
        _cached("cifar-pixels", lambda: np.load(f"{DATA_DIR}/cifar10/test_x.npy", mmap_mode="r")[:8192].astype(np.float32).reshape(8192, -1) / 255)
    return np.ascontiguousarray(source[:B * n].reshape(B, n, -1))


def _image(kind):
    if kind == "field":
        return np.stack([_field((64, 64), s) for s in range(256)])
    if kind == "smooth":                                           # two large smooth images
        return np.stack([_smooth((1024, 1024), s, 4.0) for s in range(2)])
    if kind == "mnist":
        return _mnist("t10k")[0][:256]
    if kind == "cifar":
        return np.load(f"{DATA_DIR}/cifar10/test_x.npy", mmap_mode="r")[:256].astype(np.float32).mean(axis=-1) / 255
    return np.load(f"{DATA_DIR}/tiny-imagenet/test_x.npy", mmap_mode="r")[:64].astype(np.float32).mean(axis=-1) / 255


def _volume(kind):
    if kind == "field":
        return np.stack([_field((32, 32, 32), s) for s in range(16)])
    if kind == "smooth":                                           # two smooth volumes of the size of GINN's grid
        return np.stack([_smooth((64, 64, 64), s, 3.0) for s in range(2)])
    if kind == "video":
        clips = np.asarray(np.load(f"{DATA_DIR}/video/cache/test.npy", mmap_mode="r")[:64, :16]).astype(np.float32).mean(axis=-1) / 255
        return clips.reshape(64, 16, 32, 4, 32, 4).mean(axis=(3, 5))  # 64 clips of 16 x 32 x 32
    name = {"medmnist-organ": "organmnist3d", "medmnist-nodule": "nodulemnist3d"}[kind]
    return np.load(f"{DATA_DIR}/medmnist3d/{name}.npz")["test_images"][:64].astype(np.float32) / 255


def _cached(name, make):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name + ".npy")
    if not os.path.exists(path):
        np.save(path + ".tmp.npy", make())
        os.replace(path + ".tmp.npy", path)
    return np.load(path, mmap_mode="r")


def data(key, structure, kind, shape):
    name = key.replace("@bf16", "").replace("/", "_").replace(" ", "_")   # bf16 cells read the float32 data of their kind
    if structure == "cloud":
        return np.asarray(_cached(name, lambda: _cloud(kind.split("@")[0], *shape)))
    return np.asarray(_cached(name, lambda: _image(kind) if structure == "image" else _volume(kind)))


# ---------------------------------------------------------------- one (input, method) in a child

# Share of the fastest repetition during which the cell's main thread waited for a CPU (run-queue wait,
# /proc/thread-self/schedstat): recorded as "cpu wait". Neither a foreign process on
# the GPU nor throttling of the box showed the contention that made cells 2 to 16 times slower for 16 minutes on
# 2026-11-24 (other containers on the host's cores). Recorded with every cell, not used to reject: on an idle box the
# cell's own default thread pools compete for the quota, which is part of what is measured.
_LAST = {}


def _waited():
    '''Seconds the main thread (the one that issues the work: the critical path of a launch-bound cell) has waited
    for a CPU. All threads together overstate it: JAX's helper threads waking up add 4 to 6 % on a quiet box.'''
    try:
        return int(open("/proc/thread-self/schedstat").read().split()[1]) / 1e9
    except (OSError, IndexError, ValueError):
        return 0.0


def _best(f, sync, runs=3):
    # at least `runs` repetitions, and short cells repeated for a second (at most 20 times): the best of 3 moved
    # by 15 to 60 % between runs of the same code on cells of a few ms (2026-11-22)
    start = time.perf_counter()
    out = f()
    sync()
    first = time.perf_counter() - start
    times, waits = [], []
    while (len(times) < runs and sum(times) < 30) or (len(times) < 20 and sum(times) < 1):
        w, start = _waited(), time.perf_counter()
        out = f()
        sync()
        times.append(time.perf_counter() - start)
        waits.append((_waited() - w) / times[-1])
    _LAST.update({"cpu wait": waits[int(np.argmin(times))], "runs": len(times),
                  "median ms": round(1000 * float(np.median(times)), 3),
                  "p95 ms": round(1000 * float(np.percentile(times, 95)), 3)})
    return out, round(1e3 * min(times), 3), round(first, 2)


def _summary(lengths):
    lengths = np.asarray(lengths, dtype=np.float64)
    if not np.isfinite(lengths).all():
        raise ValueError("nonfinite lengths in a finite-input benchmark")
    lengths = lengths[lengths > 0]
    return {"bars": int(lengths.size), "total": float(lengths.sum())}


def _torch_cell(structure, x, dim, half=False):
    import torch
    from flashtda.torch import bars, cubical
    xt = torch.tensor(x, device="cuda")
    xt = xt.bfloat16() if half else xt

    def step():
        y = xt.clone().requires_grad_()
        b, m = bars.cloud_bars(y, dim) if structure == "cloud" else cubical.cubical_bars(y, dim)
        length = torch.where(m, b[..., 1] - b[..., 0], torch.zeros_like(b[..., 0]))
        length.sum().backward()
        return length.detach(), y.grad

    torch.cuda.reset_peak_memory_stats()
    (length, grad), ms, first = _best(step, torch.cuda.synchronize)
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    if not torch.isfinite(grad).all():
        raise ValueError("nonfinite gradient")
    return {"ms": ms, "first s": first, "peak GB": round(peak / 2 ** 30, 3),
            "reserved GB": round(reserved / 2 ** 30, 3), **_summary(length.cpu().numpy())}


def _jax_cell(structure, x, dim, compiled, half=False):
    import jax
    import jax.numpy as jnp
    from flashtda.jax import bars, bounds, cubical, distances, static
    if jax.default_backend() != "gpu":
        raise RuntimeError("matrix requires a JAX GPU backend")
    xj = jnp.asarray(x)
    xj = xj.astype(jnp.bfloat16) if half else xj
    sync = lambda: None
    middle = structure == "volume" and dim == 1
    cell = {}
    if structure == "cloud":
        if compiled:
            start = time.perf_counter()
            limits = bounds.calibrate(jax.vmap(distances.pairwise_distances)(xj), dim) if dim else {}
            cell["calibrate s"] = round(time.perf_counter() - start, 2)

            def total(c):
                b, m, overflow = static.cloud_bars(c, dim, **limits)
                length = jnp.where(m, b[:, 1] - b[:, 0], 0.0)
                return jnp.sum(length), (length, overflow)

            g = jax.jit(jax.vmap(jax.grad(total, has_aux=True)))
            run = lambda: jax.block_until_ready(g(xj))
            (grad, (length, overflow)), ms, first = _best(run, sync)
            cell["overflow"] = bool(np.asarray(overflow).any())
        else:
            def total(y):
                b, m = bars.cloud_bars(y, dim)
                length = jnp.where(m, b[..., 1] - b[..., 0], 0.0)
                return jnp.sum(length), length

            run = lambda: jax.block_until_ready(jax.grad(total, has_aux=True)(xj))
            (grad, length), ms, first = _best(run, sync)
    elif middle and compiled:
        start = time.perf_counter()
        limits = bounds.calibrate_volumes(xj)
        cell["calibrate s"] = round(time.perf_counter() - start, 2)

        def total(v):
            b, m, overflow = static.volume_h1_bars(v, **limits)
            length = jnp.where(m, b[:, 1] - b[:, 0], 0.0)
            return jnp.sum(length), (length, overflow)

        g = jax.jit(jax.vmap(jax.grad(total, has_aux=True)))
        (grad, (length, overflow)), ms, first = _best(lambda: jax.block_until_ready(g(xj)), sync)
        cell["overflow"] = bool(np.asarray(overflow).any())
    elif middle:                                                   # eager: one volume after the other, pairs outside jit
        def run():
            out = []
            for v in xj:
                pairs = cubical.cubical_pairs(v, 1)
                f = lambda w: jnp.sum(jnp.where(pairs[2], w.reshape(-1)[pairs[1]] - w.reshape(-1)[pairs[0]], 0.0))
                out.append((jax.grad(f)(v), jnp.where(pairs[2], v.reshape(-1)[pairs[1]] - v.reshape(-1)[pairs[0]], 0.0)))
            return jax.block_until_ready(out)
        out, ms, first = _best(run, sync, runs=1)
        grad = [t[0] for t in out]
        length = np.concatenate([np.asarray(t[1]) for t in out])
    else:
        def total(v):
            b, m = cubical.cubical_bars(v, dim)
            length = jnp.where(m, b[:, 1] - b[:, 0], 0.0)
            return jnp.sum(length), length

        g = jax.vmap(jax.grad(total, has_aux=True))
        g = jax.jit(g) if compiled else g
        (grad, length), ms, first = _best(lambda: jax.block_until_ready(g(xj)), sync)
    if not all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(grad)):
        raise ValueError("nonfinite gradient")
    # The JAX allocator exposes a lifetime high-water mark. An earlier degree
    # in this process can set it. Use MATRIX_ISOLATE to measure a single cell.
    stats = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        cell["jax process peak GB"] = round(stats["peak_bytes_in_use"] / 2 ** 30, 3)
    return {**cell, "ms": ms, "first s": first, **_summary(np.asarray(length))}


def _child(key, structure, kind, shape, dims, method, queue):
    sys.path.insert(0, ROOT)
    x = data(key, structure, kind, shape)
    for dim in dims:
        at = int(time.time())                                       # when the cell ran: the queue drops cells measured beside another process
        try:
            if method == "torch":
                cell = _torch_cell(structure, x, dim, kind.endswith("@bf16"))
            else:
                cell = _jax_cell(structure, x, dim, method == "jax-jit", kind.endswith("@bf16"))
        except Exception as error:                                 # out of memory, size limits: results
            text = f"{type(error).__name__}: {str(error)[:160]}"
            cell = {"status": "out of memory" if "RESOURCE_EXHAUSTED" in text or "OutOfMemory" in text or "out of memory" in text else "error: " + text}
        if "ms" in cell:
            cell.update(_LAST)
        queue.put((dim, {**cell, "at": [at, int(time.time())]}))


def run(key, structure, kind, shape, dims, method):
    '''The cells of one (input, method), each as soon as it is done; "timeout" for those not reached in LIMIT seconds.'''
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    child = ctx.Process(target=_child, args=(key, structure, kind, shape, dims, method, queue))
    child.start()
    start, done = time.time(), {}
    while len(done) < len(dims) and time.time() - start < LIMIT and (child.is_alive() or not queue.empty()):
        try:
            dim, cell = queue.get(timeout=1)
            done[dim] = cell
            yield dim, cell
        except Empty:
            pass
    if child.is_alive() and len(done) != len(dims):
        child.kill()
    child.join(timeout=5)
    if child.is_alive():
        child.kill()
    child.join()
    for dim in dims:
        if dim not in done:
            yield dim, {"status": "timeout" if time.time() - start >= LIMIT else "crashed",
                        "exitcode": child.exitcode, "unfinished": [d for d in dims if d not in done]}


def commit():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    out_dir = os.path.join(HERE, "results", "matrix")
    os.makedirs(out_dir, exist_ok=True)
    revision = commit()
    if not revision and not os.environ.get("MATRIX_NAME"):
        sys.exit("cannot identify the revision, set MATRIX_NAME to a unique run name")
    path = os.path.join(out_dir, (os.environ.get("MATRIX_NAME") or revision + os.environ.get("MATRIX_SUFFIX", "")) + ".json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    import torch
    env = {"commit": revision, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "python": sys.version.split()[0], "jax": version("jax"), "jaxlib": version("jaxlib"),
           "time": time.strftime("%Y-%m-%d %H:%M"), "limit s": LIMIT,
           "cpu affinity": len(os.sched_getaffinity(0)), "torch threads": torch.get_num_threads(),
           "gpu index": os.environ.get("CUDA_VISIBLE_DEVICES")}
    previous = results.get("environment", {})
    for field in ("commit", "gpu", "python", "torch", "jax", "jaxlib", "cpu affinity", "torch threads"):
        if field in previous and previous[field] != env[field]:
            sys.exit(f"{field} has changed, use a new MATRIX_NAME")
    results["environment"] = env
    # A part of the matrix, when only a part of the code changed: MATRIX_ONLY, substrings of the inputs to run (any of
    # them, separated by commas); MATRIX_METHODS, the methods to run; MATRIX_FROM, the run of an earlier commit from which
    # the cells not run here are copied (marked "from": their code must be the same in both commits).
    only = [x for x in os.environ.get("MATRIX_ONLY", "").split(",") if x]
    methods = [m for m in os.environ.get("MATRIX_METHODS", "").split(",") if m] or METHODS
    for key, structure, kind, shape, dims in inputs():
        if only and not any(x in key for x in only):
            continue
        data(key, structure, kind, shape)                          # cache in the parent: the children only read
        for method in methods:
            todo = tuple(d for d in dims if f"{key}/H{d}/{method}" not in results)
            if not todo:
                continue
            groups = [(d,) for d in todo] if os.environ.get("MATRIX_ISOLATE") else [todo]
            for dim, cell in (item for group in groups for item in run(key, structure, kind, shape, group, method)):
                results[f"{key}/H{dim}/{method}"] = cell
                json.dump(results, open(path + ".tmp", "w"), indent=1, sort_keys=True)
                os.replace(path + ".tmp", path)
                print(f"{key}/H{dim}/{method}", cell, flush=True)
    if os.environ.get("MATRIX_FROM"):
        earlier = json.load(open(os.path.join(out_dir, os.environ["MATRIX_FROM"] + ".json")))
        for key, cell in earlier.items():
            if key != "environment" and key not in results and isinstance(cell, dict):
                results[key] = {**cell, "from": cell.get("from", os.environ["MATRIX_FROM"])}
        json.dump(results, open(path + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(path + ".tmp", path)
