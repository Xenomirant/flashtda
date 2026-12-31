"""Compare the public PyTorch BF16 endpoint loss with staged CUDA fusion.

Research benchmark only. See docs/endpoint-fusion.md for build instructions.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from flashtda._histogram import counts
from flashtda.torch.geometry import _normalized, h1_loss, h2_loss


def load(path):
    dll = ct.CDLL(str(path.resolve()))
    ptr, integer = ct.c_void_p, ct.c_int
    dll.forward.argtypes = [ptr, integer, integer] + [ptr]*8
    dll.backward.argtypes = [ptr, integer, integer, integer] + [ptr]*6
    dll.forward.restype = dll.backward.restype = integer
    return dll


def check(code):
    if code:
        raise RuntimeError(f"CUDA error {code}")


def normalized_student(y):
    # Keep Torch's original reduction order. Rounding can change edge ranks.
    y = y - y.mean(dim=1, keepdim=True)
    sq = (y*y).sum(dim=-1)
    d = sq[:, :, None] + sq[:, None, :] - 2 * (y @ y.transpose(1, 2))
    scale = 2 * sq.mean(dim=1)[:, None, None] + 1.e-8
    return d.clamp_min(0) / scale, y, scale


class Staged(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, dll):
        batch, n, width = z.shape
        assert x.shape[:2] == (batch, n) and n in (32, 64) and 0 < batch < 2**30
        assert x.is_cuda and x.device == z.device and x.dtype == z.dtype == torch.bfloat16
        assert 0 < width < 2**31 and z.numel() <= (2**31-1)*256
        ctx.dll = dll
        with torch.cuda.device(z.device), torch.autocast("cuda", enabled=False):
            a = _normalized(x.float())
            b, y, scale = normalized_student(z.contiguous().float())
            d = torch.cat((a, b))
            h, status = counts(torch, d, True, dim=64//n)
            sym = torch.empty_like(b)
            diag = y.new_empty((batch, n))
            stats = y.new_empty((batch, 2))
            value, mass = y.new_empty(()), y.new_empty(())
            check(dll.forward(torch.cuda.current_stream().cuda_stream, batch, n,
                              d.data_ptr(), h.data_ptr(), status.data_ptr(), sym.data_ptr(),
                              diag.data_ptr(), stats.data_ptr(), value.data_ptr(), mass.data_ptr()))
            ctx.save_for_backward(y, sym, diag, scale, mass)
            return value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        y, sym, diag, scale, mass = ctx.saved_tensors
        with torch.cuda.device(y.device), torch.autocast("cuda", enabled=False):
            product = torch.bmm(sym, y)
            check(ctx.dll.backward(torch.cuda.current_stream().cuda_stream, *y.shape,
                                   y.data_ptr(), diag.data_ptr(), scale.data_ptr(), mass.data_ptr(),
                                   upstream.data_ptr(), product.data_ptr()))
            return None, product.bfloat16(), None


class Replay(torch.autograd.Function):
    """Keep one graph on one stream. Outputs must outlive later replays."""

    @staticmethod
    def forward(ctx, x, y, replay):
        value, grad = replay(x, y)
        ctx.save_for_backward(grad.clone())
        return value.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        grad, = ctx.saved_tensors
        return None, (grad * upstream).bfloat16(), None


def step(fn, x, y):
    value = fn(x, y)
    return value.detach(), torch.autograd.grad(value, y)[0]


def capture(fn, x, y, *, keep_fp32=False):
    a, b = x.clone(), y.detach().clone().requires_grad_()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    def run():
        # For eager callers the upstream scalar is unknown until backward.
        # Save a full-precision gradient to scale before BF16 rounding.
        return step(fn, a, b.float() if keep_fp32 else b)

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
        return result
    return replay


def compare(data, dim, groups, dll, runs):
    x, y = data["x"], data["y"]
    n = 64//dim
    size = groups*n
    ref = h1_loss if dim == 1 else h2_loss
    methods = {"public": lambda a, b: ref(a, b, kernel="cuda"),
               "staged": lambda a, b: Staged.apply(a, b, dll)}
    elapsed = {}
    errors = []
    for i in range(-4, runs):
        rng = np.random.default_rng(1425+i)
        idx = np.concatenate([rng.permutation(len(y)) for _ in range(1+size//len(y))])[:size]
        u, v = (torch.tensor(f[idx].reshape(groups, n, -1), device="cuda", dtype=torch.bfloat16)
                for f in (x, y))
        v.requires_grad_()
        if i == -4:
            steps = {key: (lambda a, b, fn=fn: step(fn, a, b)) for key, fn in methods.items()}
            steps.update({key+"_graph": capture(fn, u, v) for key, fn in methods.items()})
            replay = capture(methods["public"], u, v, keep_fp32=True)
            steps["wrapped"] = lambda a, b: step(lambda x, y: Replay.apply(x, y, replay), a, b)
            elapsed = {key: [] for key in steps}
        torch.cuda.synchronize()
        results = {}
        order = list(steps)
        shift = i % len(order)
        for key in order[shift:] + order[:shift]:
            start = perf_counter()
            results[key] = steps[key](u, v)
            torch.cuda.synchronize()
            if i >= 0:
                elapsed[key].append(1000*(perf_counter()-start))
        refval, refgrad = results["public"]
        assert torch.equal(refval, results["wrapped"][0])
        assert torch.equal(refgrad, results["wrapped"][1])
        for key, (val, grad) in results.items():
            if key.endswith("_graph"):
                eager = results[key.removesuffix("_graph")]
                assert torch.equal(val, eager[0]) and torch.equal(grad, eager[1])
        value, grad = results["staged"]
        rel = (grad.float()-refgrad.float()).norm()/refgrad.float().norm().clamp_min(1e-20)
        torch.testing.assert_close(value, refval, atol=1e-8, rtol=2e-6)
        assert rel.item() < .004
        if i >= 0:
            errors.append([abs(float(value-refval)), float(rel)])
    return dict(dataset=str(data["dataset"]), dim=dim, groups=groups, samples_ms=elapsed,
                max_loss_abs=max(e[0] for e in errors), max_gradient_relative_l2=max(e[1] for e in errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=32)
    parser.add_argument("--groups", nargs="+", type=int, default=[8, 16, 128])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dll = load(args.library)
    report = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), runs=args.runs, cases=[])
    for dim in (1, 2):
        for path in args.inputs:
            with np.load(path) as data:
                for groups in args.groups:
                    case = compare(data, dim, groups, dll, args.runs)
                    report["cases"].append(case)
                    print(dim, path.stem, groups, {k:round(float(np.median(t)), 4)
                                                  for k,t in case["samples_ms"].items()},
                          case["max_gradient_relative_l2"], flush=True)
                    args.out.write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
