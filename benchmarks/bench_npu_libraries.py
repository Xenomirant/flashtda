"""Compare the BF16 H1 endpoint loss on Ascend with Ripser CPU pairing."""
import argparse
from functools import partial
from importlib import metadata
import json
from pathlib import Path
import platform
import random
import statistics
import time

from ripser import ripser
import numpy as np
import torch
import torch_npu  # noqa: F401 - register the NPU backend

from benchmarks.bench_library_wall import ranked_endpoint_counts
from flashtda import _endpoint
from flashtda.torch import _npu, geometry


def endpoint_step(reference, features, pairing=None):
    features = features.detach().requires_grad_()
    if pairing is None:
        loss = geometry.h1_loss(reference, features)
    else:
        student = features.float()
        left = geometry._normalized(reference.float())
        right = geometry._normalized(student.detach())
        matrices = torch.cat((left, right)).cpu().numpy()
        counts = np.zeros_like(matrices)
        triangle = np.triu_indices(matrices.shape[-1], k=1)
        ranked_endpoint_counts(matrices, triangle, pairing, counts)
        batch = len(reference)
        weights = torch.from_numpy(counts[:batch] + counts[batch:]).to(student.device)
        loss = _endpoint._penalty(torch, student, left, right, None, weights)
    grad, = torch.autograd.grad(loss, features)
    return loss.detach(), grad


def ripser_diagrams(ranked):
    for matrix in ranked:
        yield ripser(matrix, distance_matrix=True, maxdim=1, coeff=2)["dgms"][1]


def compare(steps, warmup, repeats):
    expected = steps["ripser_cpu_pairing"]()
    actual = steps["flashtda_910c"]()
    for baseline, npu in zip(expected, actual, strict=True):
        torch.testing.assert_close(baseline.cpu(), npu.cpu(), rtol=0.01, atol=1e-7)
    samples = {method: [] for method in steps}
    order = list(steps)
    random.Random(31).shuffle(order)
    for index in range(warmup + repeats):
        for method in order if index % 2 == 0 else order[::-1]:
            torch.npu.synchronize()
            start = time.perf_counter()
            steps[method]()
            torch.npu.synchronize()
            if index >= warmup:
                samples[method].append((time.perf_counter() - start) * 1000)
    medians = {method: statistics.median(values) for method, values in samples.items()}
    return {
        "median_ms": medians,
        "samples_ms": samples,
        "ripser_time_over_flashtda": medians["ripser_cpu_pairing"] / medians["flashtda_910c"],
        "loss_abs_delta": (expected[0] - actual[0]).abs().item(),
        "gradient_max_abs_delta": (expected[1] - actual[1]).abs().max().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cann", required=True)
    parser.add_argument("--cpu", required=True, help="Host CPU model")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("warmups and repeats must be positive")
    if not torch.npu.is_available() or not _npu.available(torch.device("npu:0")):
        parser.error("a physical Ascend NPU and Triton-Ascend are required")

    torch.set_num_threads(1)
    report = {
        "operation": "bf16_h1_endpoint_loss_and_student_gradient",
        "data": "paired perturbations of synthetic circles",
        "device": torch.npu.get_device_name(0),
        "cpu": args.cpu,
        "cann": args.cann,
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ("ripser", "torch", "torch-npu", "triton-ascend")},
        "ripser_workers": 1,
        "seed": 31,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": [],
    }
    rng = torch.Generator().manual_seed(report["seed"])
    phi = torch.arange(64) * (2 * torch.pi / 64)
    circle = torch.stack((phi.cos(), phi.sin()), dim=1) @ torch.randn((2, 16), generator=rng)
    for batch in (8, 32, 128):
        reference = circle + 0.08 * torch.randn((batch, 64, 16), generator=rng)
        student = reference + 0.04 * torch.randn(reference.shape, generator=rng)
        reference, student = (x.to(device="npu", dtype=torch.bfloat16) for x in (reference, student))
        measures = compare({
            "ripser_cpu_pairing": partial(endpoint_step, reference, student, ripser_diagrams),
            "flashtda_910c": partial(endpoint_step, reference, student),
        }, args.warmup, args.repeats)
        report["cases"].append({"shape": list(reference.shape), **measures})
        print(batch, measures["median_ms"], flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
