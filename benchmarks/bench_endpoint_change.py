"""Interleave two generations of CUDA selectors in the same BF16 training loss.

Pass the original promotion preview's compiled JAX-enabled .so files. The old
H2 ABI has no scratch argument. Its invalid results must never enter a timing.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from flashtda._endpoint import _penalty
from flashtda._histogram import counts


def old_selector(dim, path):
    import jax
    dll = ct.CDLL(str(path.resolve()))
    fn = dll.run_histogram if dim == 1 else dll.h2_counts
    fn.argtypes = [ct.c_void_p]*(5 if dim == 1 else 4)+[ct.c_int]*(2 if dim == 1 else 1)
    fn.restype = ct.c_int
    target = f"previous_histogram_{dim}"
    jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(dll, f"h{dim}_counts_ffi")),
                                platform="CUDA")

    def old(xp, d):
        if xp.__name__ == "torch":
            d = d.contiguous()
            out = xp.empty_like(d)
            status = xp.empty(len(d), device=d.device, dtype=xp.int32)
            args = [xp.cuda.current_stream().cuda_stream, d.data_ptr(), out.data_ptr(), status.data_ptr()]
            if dim == 1:
                scratch = xp.empty((len(d)+64, 2016), device=d.device, dtype=xp.int64)
                args.extend((scratch.data_ptr(), len(d), 1))
            else:
                args.append(len(d))
            if fn(*args):
                raise RuntimeError("previous CUDA kernel failed")
            return out, status
        shape = jax.ShapeDtypeStruct
        outputs = (shape(d.shape, xp.float32), shape((len(d),), xp.int32))
        if dim == 1:
            outputs += (shape((len(d)+64, 4032), xp.int32),)
        attrs = dict(components=np.int32(1)) if dim == 1 else {}
        return jax.ffi.ffi_call(target, outputs)(d, **attrs)[:2]

    return old


def prepare(backend, dim, old, x, y):
    """Identical FP32 geometry and signed Laplacian backward around either selector."""
    if backend == "torch":
        import torch as xp
        from flashtda.torch.geometry import _normalized
    else:
        import jax
        import jax.numpy as xp
        from flashtda.jax.geometry import _normalized

    def loss(a, z, previous):
        if backend == "torch":
            z = z.float()
            a, b = _normalized(a.float()), _normalized(z.detach())
        else:
            z = z.astype(xp.float32)
            a, b = _normalized(a), _normalized(jax.lax.stop_gradient(z))
        d = xp.concatenate((a, b), axis=0)
        h, status = old(xp, d) if previous else counts(xp, d, True, dim=dim)
        h = xp.where((status == 0)[:, None, None], h, xp.nan)
        left = h[:len(a)]
        return _penalty(xp, z, a, b, left, left+h[len(a):])

    if backend == "jax":
        fn = jax.jit(jax.value_and_grad(loss, 1), static_argnums=2)
        return lambda a, b, previous: jax.block_until_ready(fn(a, b, previous))

    def capture(previous):
        a, b = x.clone(), y.clone().requires_grad_()
        graph = xp.cuda.CUDAGraph()
        stream = xp.cuda.Stream()

        def step():
            value = loss(a, b, previous)
            return value.detach(), xp.autograd.grad(value, b)[0]

        stream.wait_stream(xp.cuda.current_stream())
        with xp.cuda.stream(stream):
            for _ in range(3):
                step()
        xp.cuda.current_stream().wait_stream(stream)
        with xp.cuda.graph(graph, stream=stream):
            result = step()

        def replay(u, v):
            with xp.no_grad():
                a.copy_(u)
                b.copy_(v)
            graph.replay()
            xp.cuda.synchronize()
            return result
        return replay

    graphs = [capture(False), capture(True)]
    return lambda a, b, previous: graphs[previous](a, b)


def compare(data, dim, clouds, old, runs):
    import torch
    import jax
    import jax.numpy as jnp
    n = 64//dim
    size = n*clouds
    x, y = data["x"], data["y"]
    methods = [("torch", True), ("jax", False), ("torch", False), ("jax", True)]
    times = {name: {"before": [], "after": []} for name in ("torch", "jax")}
    for i in range(-4, runs):
        rng = np.random.default_rng(1425+i)
        idx = np.concatenate([rng.permutation(len(y)) for _ in range(1+size//len(y))])[:size]
        inputs = [v[idx].reshape(clouds, n, -1) for v in (x, y)]
        batch = {"torch": [torch.tensor(v, dtype=torch.bfloat16, device="cuda") for v in inputs],
                 "jax": [jnp.asarray(v, dtype=jnp.bfloat16) for v in inputs]}
        torch.cuda.synchronize()
        jax.block_until_ready(batch["jax"])
        if i == -4:
            steps = {name: prepare(name, dim, old, *batch[name]) for name in times}
        shift = i % 4
        results = {}
        for name, previous in methods[shift:] + methods[:shift]:
            start = time.perf_counter()
            results[name, previous] = steps[name](*batch[name], previous)
            duration = 1000*(time.perf_counter()-start)
            if i >= 0:
                times[name]["before" if previous else "after"].append(duration)
        for name in times:
            for a, b in zip(results[name, True], results[name, False]):
                if name == "torch":
                    a, b = a.float().cpu().numpy(), b.float().cpu().numpy()
                else:
                    a, b = np.asarray(a, dtype="f"), np.asarray(b, dtype="f")
                if not np.isfinite(a).all() or not np.array_equal(a, b):
                    raise ValueError(f"invalid or changed {name} H{dim} result for {clouds} clouds at {i}")
    return dict(dataset=str(data["dataset"]), dim=dim, clouds=clouds, samples_ms=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--previous", nargs=2, type=Path, required=True, metavar=("H1", "H2"))
    parser.add_argument("--runs", type=int, default=32)
    parser.add_argument("--clouds", type=int, nargs="+", default=[8, 16, 128])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = dict(runs=args.runs, cases=[], previous_sha256=[])
    for dim, path in enumerate(args.previous, start=1):
        report["previous_sha256"].append(hashlib.sha256(path.read_bytes()).hexdigest())
        old = old_selector(dim, path)
        for source in args.inputs:
            with np.load(source) as data:
                for clouds in args.clouds:
                    case = compare(data, dim, clouds, old, args.runs)
                    report["cases"].append(case)
                    print(dim, source.stem, clouds, {k:[round(float(np.median(t)), 4) for t in v.values()]
                                                    for k,v in case["samples_ms"].items()}, flush=True)
                    args.out.write_text(json.dumps(report, allow_nan=False)+"\n")
