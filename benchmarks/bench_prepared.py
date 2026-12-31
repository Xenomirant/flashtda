"""Compare the public eager execution and CUDA Graph replay on shuffled BF16 feature batches."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from flashtda.torch.geometry import H1Loss, H2Loss


def compare(data, dim, groups, runs):
    cls = H1Loss if dim == 1 else H2Loss
    modules = {"eager": cls(), "prepared": cls(cuda_graph=True)}
    times = {k: [] for k in modules}
    n = 64//dim
    size = n*groups
    x, y = data["x"], data["y"]

    def step(module, a, b):
        loss = module(a, b)
        return loss.detach(), torch.autograd.grad(.037*loss, b)[0]

    for i in range(-4, runs):
        rng = np.random.default_rng(1425+i)
        idx = np.concatenate([rng.permutation(len(y)) for _ in range(1+size//len(y))])[:size]
        a, b = (torch.tensor(f[idx].reshape(groups, n, -1), device="cuda", dtype=torch.bfloat16)
                for f in (x, y))
        b.requires_grad_()
        torch.cuda.synchronize()
        if i == -4:
            step(modules["eager"], a, b)  # exclude context, library and cuBLAS startup
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            reserved = torch.cuda.memory_reserved()
            start = perf_counter()
            modules["prepared"].capture(a, b)
            torch.cuda.synchronize()
            setup = 1000*(perf_counter()-start)
            torch.cuda.empty_cache()
            extra = torch.cuda.memory_reserved()-reserved
        results = {}
        for name in (reversed(modules) if i % 2 else modules):
            start = perf_counter()
            results[name] = step(modules[name], a, b)
            torch.cuda.synchronize()
            if i >= 0:
                times[name].append(1000*(perf_counter()-start))
        for old, new in zip(*results.values()):
            if not torch.equal(old, new) or not old.isfinite().all():
                raise ValueError(f"mismatch at H{dim}, {groups} groups, shuffle {i}")
        del results
    return dict(dataset=str(data["dataset"]), dim=dim, groups=groups, widths=[x.shape[1], y.shape[1]],
                prepare_ms=setup, extra_reserved_bytes=extra, samples_ms=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--groups", nargs="+", type=int, default=[8, 16, 128])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), runs=args.runs, cases=[])
    for dim in (1, 2):
        for path in args.inputs:
            with np.load(path) as data:
                for groups in args.groups:
                    case = compare(data, dim, groups, args.runs)
                    report["cases"].append(case)
                    print(dim, path.stem, groups, round(case["prepare_ms"], 2),
                          case["extra_reserved_bytes"]//2**20,
                          {k:round(float(np.median(t)), 4) for k,t in case["samples_ms"].items()}, flush=True)
                    args.out.write_text(json.dumps(report, allow_nan=False)+"\n")
