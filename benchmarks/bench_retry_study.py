"""Paired CUDA endpoint experiments. Use build_retry_study.py first.

All versions have the same framework integration. Timing includes synchronization.
Torch training uses CUDA Graph replay, JAX training uses JIT. A separate diagnostic
kernel returns the number of coordinates needed before elimination.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import torch

from bench_endpoint_stress import fixtures
from test_endpoint_cuda import ranked
from flashtda._endpoint import _penalty
from flashtda.torch.geometry import _normalized as torch_normalized
from flashtda.jax.geometry import _normalized as jax_normalized


class Kernel:
    def __init__(self, directory, dim, name):
        self.name, self.dim = name, dim
        if name == "library":
            from flashtda._histogram import counts
            self.torch_call = lambda d: counts(torch, d, components=True, dim=dim)
            self.jax_call = lambda d: counts(jnp, d, components=True, dim=dim)
            self.jitted = jax.jit(self.jax_call)
            return
        self.dll = ct.CDLL(str((directory/f"h{dim}_{name}.so").resolve()))
        self.fn = self.dll.run_histogram if dim == 1 else self.dll.h2_counts_v2
        self.fn.argtypes = [ct.c_void_p]*5 + [ct.c_int]*(2 if dim == 1 else 1)
        self.fn.restype = ct.c_int
        self.rows = 2016 if dim == 1 else 4960
        self.slots = self.dll.study_slots()
        self.target = f"study_h{dim}_{name}"
        target = getattr(self.dll, f"h{dim}_counts_ffi")
        jax.ffi.register_ffi_target(self.target, jax.ffi.pycapsule(target), platform="CUDA")
        self.jitted = jax.jit(self.jax_call)

    def torch_call(self, d):
        assert d.is_contiguous() and d.is_cuda and d.dtype == torch.float32
        assert d.shape[1:] == (64//self.dim,)*2
        h = torch.empty_like(d)
        status = torch.empty(len(d), device=d.device, dtype=torch.int32)
        tmp = torch.empty((len(d)+self.slots, self.rows), device=d.device, dtype=torch.int64)
        args = (1,) if self.dim == 1 else ()
        code = self.fn(torch.cuda.current_stream().cuda_stream, d.data_ptr(), h.data_ptr(),
                       status.data_ptr(), tmp.data_ptr(), len(d), *args)
        if code:
            raise RuntimeError(code)
        return h, status

    def jax_call(self, d):
        shape = jax.ShapeDtypeStruct
        result = (shape(d.shape, jnp.float32), shape((len(d),), jnp.int32),
                  shape((len(d)+self.slots, 2*self.rows), jnp.int32))
        attrs = dict(components=np.int32(1)) if self.dim == 1 else {}
        return jax.ffi.ffi_call(self.target, result, vmap_method="sequential")(d, **attrs)[:2]

    def select(self, d):
        if isinstance(d, torch.Tensor):
            result = self.torch_call(d)
            torch.cuda.synchronize()
            return result
        return jax.block_until_ready(self.jitted(d))

    def step(self, x, y):
        def loss(a, z):
            if isinstance(a, torch.Tensor):
                xp = torch
                z = z.float()
                a, b = torch_normalized(a.float()), torch_normalized(z.detach())
                h, status = self.torch_call(torch.cat((a, b)))
            else:
                xp = jnp
                z = z.astype(jnp.float32)
                a, b = jax_normalized(a.astype(jnp.float32)), jax_normalized(jax.lax.stop_gradient(z))
                h, status = self.jax_call(jnp.concatenate((a, b), axis=0))
            h = xp.where((status == 0)[:, None, None], h, xp.nan)
            left = h[:len(a)]
            return _penalty(xp, z, a, b, left, left+h[len(a):])

        if not isinstance(x, torch.Tensor):
            fn = jax.jit(jax.value_and_grad(loss, 1))
            return lambda a, b: jax.block_until_ready(fn(a, b))

        a, b = x.clone(), y.clone().requires_grad_()
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()

        def run():
            value = loss(a, b)
            return value.detach(), torch.autograd.grad(value, b)[0]

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream):
            result = run()

        @torch.no_grad()
        def replay(u, v):
            a.copy_(u)
            b.copy_(v)
            graph.replay()
            torch.cuda.synchronize()
            return result
        return replay


def host(x):
    return x.float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, dtype="f")


def array(backend, a, train=False):
    if backend == "torch":
        return torch.tensor(a, device="cuda", dtype=torch.bfloat16 if train else torch.float32)
    return jnp.asarray(a, dtype=jnp.bfloat16 if train else jnp.float32)


def widths(kernel, x, y):
    if isinstance(x, torch.Tensor):
        d = torch.cat((torch_normalized(x.float()), torch_normalized(y.float())))
    else:
        d = jnp.concatenate((jax_normalized(x.astype(jnp.float32)),
                             jax_normalized(y.astype(jnp.float32))), axis=0)
    return host(kernel.select(d)[1]).astype(int).tolist()


def record(steps, inputs, i, times, expected=None):
    keys = list(steps)
    shift = i % len(keys)
    outputs = {}
    for key in keys[shift:]+keys[:shift]:
        start = perf_counter()
        outputs[key] = steps[key](*inputs)
        if i >= 0:
            times[key].append(1000*(perf_counter()-start))
    target = expected if expected is not None else tuple(map(host, outputs["base"]))
    for result in outputs.values():
        for got, want in zip(result, target):
            assert np.isfinite(want).all()
            np.testing.assert_array_equal(host(got), want)


def save(report, args, row):
    report["cases"].append(row)
    med = {k:round(float(np.median(v)), 5) for k, v in row["ms"].items()}
    print(row["backend"], row["dim"], row["case"], med, "max coordinates", max(row["coordinates"]), flush=True)
    args.out.write_text(json.dumps(report, allow_nan=False)+"\n")


def stress_inputs(dim, groups, count, rng):
    n = 64//dim
    sizes = [32, 32] if dim == 1 else [8, 8, 16]
    g = np.repeat(np.arange(len(sizes)), sizes)
    same = (g[:, None] == g[None, :]).astype("f")
    wide = np.eye(n, dtype="f") - same/same.sum(-1)
    x, y = rng.normal(size=(2, groups, n, n)).astype("f")
    for idx in rng.permutation(groups)[:count]:
        x[idx] = wide
        y[idx] = wide[rng.permutation(n)]
    return x, y


def train(report, args, dim, kernels, diag, backend, name, samples):
    coords = []
    times = {k: [] for k in kernels}
    for i in range(-4, args.runs):
        u, v = samples(np.random.default_rng(1425+i))
        a, b = (array(backend, x, True) for x in (u, v))
        if i == -4:
            steps = {k: kernel.step(a, b) for k, kernel in kernels.items()}
        if i >= 0:
            coords.extend(widths(diag, a, b))
        if backend == "torch":
            torch.cuda.synchronize()
        else:
            jax.block_until_ready((a,b))
        record(steps, (a,b), i, times)
    save(report, args, dict(backend=backend, dim=dim, case=name, groups=len(a), ms=times, coordinates=coords))


def study(report, args, dim):
    n = 64//dim
    kernels = {v: Kernel(args.directory, dim, v) for v in args.versions}
    diag = Kernel(args.directory, dim, "width")
    d = fixtures(n)
    oracle = ranked(d, dim)
    g = np.arange(n)//(32 if dim == 1 else 11)
    wide = (1.+(g[:, None] == g[None, :])-2*np.eye(n)).astype("f")
    hard = ranked(wide[None], dim)
    for backend in args.backends:
        steps = {k:v.select for k,v in kernels.items()}
        record(steps, (array(backend,d),), -1, {}, (oracle, np.zeros(len(d))))
        for count in [0,1,4,16]:
            inputs, target = d[:16].copy(), oracle[:16].copy()
            inputs[:count], target[:count] = wide, hard
            a = array(backend,inputs)
            coords = host(diag.select(a)[1]).astype(int).tolist()
            times = {k:[] for k in steps}
            for i in range(-4, args.runs):
                record(steps, (a,), i, times, (target,np.zeros(16)))
            save(report, args, dict(backend=backend, dim=dim, case=f"selector-{count}",
                                    groups=16, ms=times, coordinates=coords))
        for path in args.features:
            with np.load(path) as data:
                x,y = data["x"],data["y"]
            for groups in args.groups:
                def sample(rng):
                    size = n*groups
                    idx = np.concatenate([rng.permutation(len(y)) for _ in range(1+size//len(y))])[:size]
                    return [f[idx].reshape(groups,n,-1) for f in (x,y)]
                train(report,args,dim,kernels,diag,backend,f"{path.stem}-{groups}",sample)
        for count in [1,4,16]:
            train(report, args, dim, kernels, diag, backend, f"stress-{count}",
                  lambda rng: stress_inputs(dim,16,count,rng))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--versions", nargs="+", default=["base","adaptive"])
    parser.add_argument("--backends", nargs="+", default=["torch","jax"])
    parser.add_argument("--dims", type=int, nargs="+", default=[1,2])
    parser.add_argument("--features", type=Path, nargs="+", default=[])
    parser.add_argument("--groups", type=int, nargs="+", default=[16,128])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert "base" in args.versions
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, jax=jax.__version__,
                  runs=args.runs, cases=[])
    for dim in args.dims:
        study(report, args, dim)
