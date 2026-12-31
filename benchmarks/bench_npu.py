"""Benchmark FlashTDA on Ascend against its PyTorch tensor path on the same NPU.

Run from the repository root with a compatible CANN, torch_npu and Triton-Ascend stack.
    python -m benchmarks.bench_npu --cann 8.3.RC1 --output /tmp/ascend-910c.json
"""
import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import statistics
import time
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401 - register the NPU backend

from flashtda.torch import _npu, bars, distances


def timed(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
        "peak_extra_mib": (torch.npu.max_memory_allocated() - before) / 2**20,
    }


def compare(rows, shape, kind, operation, native, accelerated, check, args):
    check(native(), accelerated())
    base = timed(native, args.warmup, args.repeats)
    custom = timed(accelerated, args.warmup, args.repeats)
    rows.append({
        "operation": operation,
        "shape": shape,
        "data": kind,
        "native": base,
        "accelerated": custom,
        "speedup": base["median_ms"] / custom["median_ms"],
    })
    print(operation, kind, shape, f'{rows[-1]["speedup"]:.2f}x', flush=True)


def h1_step(points, triton):
    x = points.detach().requires_grad_()
    with patch.object(_npu, "available", return_value=triton):
        diagram, mask = bars.cloud_bars(x)
    lifetime = torch.where(mask, diagram[..., 1] - diagram[..., 0], 0.).sum()
    grad, = torch.autograd.grad(lifetime, x)
    return diagram, mask, grad


def check_step(expected, actual):
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left.cpu(), right.cpu(), atol=2e-5, rtol=2e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--cann", required=True, help="Installed CANN version to record with the measurements")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    if not torch.npu.is_available() or not _npu.available(torch.device("npu:0")):
        parser.error("a physical Ascend NPU and Triton-Ascend are required")

    result = {
        "device": torch.npu.get_device_name(0),
        "cann": args.cann,
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "versions": {p: metadata.version(p) for p in ("torch", "torch-npu", "triton-ascend")},
        "seed": 29,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "results": [],
    }
    rng = torch.Generator().manual_seed(result["seed"])
    for shape in ((32, 32, 16), (128, 64, 16), (32, 128, 16), (1, 512, 16), (1, 1024, 64)):
        x = torch.randn(shape, generator=rng).npu()
        compare(result["results"], shape, "gaussian", "distance_order",
                lambda: distances._differences(x), lambda: _npu.distances(x),
                lambda a, b: torch.testing.assert_close(a.cpu(), b.cpu()), args)

    for shape in ((8, 32, 3), (32, 64, 3), (1, 128, 3), (1, 256, 3)):
        clouds, points, width = shape
        phi = torch.arange(points) * (2 * torch.pi / points)
        circle = torch.stack((phi.cos(), phi.sin(), torch.zeros_like(phi)), dim=1)
        x = (circle + 0.025 * torch.randn((clouds, points, width), generator=rng)).npu()
        compare(result["results"], shape, "noisy_circle", "h1_forward_backward",
                lambda: h1_step(x, False), lambda: h1_step(x, True), check_step, args)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
