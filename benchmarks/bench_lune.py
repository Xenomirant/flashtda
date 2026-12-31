"""Compare local geometry weights and H1 on identical BF16 classification features.

Train a plain classifier once per dataset with --prepare. Reuse its held-out
features on both backends. Time only the loss and the feature gradient.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from bench_bf16_classifier import N, backend, geometry, init, read_dataset
from gradient_surrogates import jitter_pattern

MODES = ("h1", "jitter_small", "dense", "lune", "cycles", "softnn")


def prepare(folder, dataset, out):
    # The reference training run uses the same seed and split as the classifier study.
    array, wait, host, step, forward, _ = backend("torch", .5)
    x, y, val, _ = read_dataset(folder, dataset)
    rng = np.random.default_rng(11)
    p = init(rng, x.shape[1])
    state = tuple(map(array, p)), tuple(array(np.zeros_like(t)) for t in p)
    x, y = array(x), array(y)
    for _ in range(320):
        idx = array(rng.choice(len(x), 1024, replace=False))
        state, _ = step(state, x[idx], y[idx], "plain")
    _, hidden = forward(wait(state)[0], array(val))
    np.savez(out, x=val, y=host(hidden), dataset=dataset)


def runner(name):
    if name == "torch":
        import torch as xp
        from flashtda.torch import bars, _compiled
        assert _compiled.available(xp.device("cuda"))

        def pair(d):
            b, e, valid, _ = bars.rips_pairs(d.detach())
            return b, e, valid, False

        def array(x):
            return xp.tensor(x, device="cuda", dtype=xp.bfloat16)

        def host(x):
            return x.float().cpu().numpy()

        noise = xp.tensor(jitter_pattern(N), device="cuda")

        def evaluate(x, y, mode):
            z = y.detach().requires_grad_()
            val, failed = geometry(x.float(), z.float(), mode, pair, xp, None, noise)
            grad, = xp.autograd.grad(val, z)
            xp.cuda.synchronize()
            if bool(failed):
                raise ValueError(f'unresolved status in {mode}')
            return val.detach(), grad
    else:
        import jax
        import jax.numpy as xp
        from flashtda.jax import adaptive

        assert jax.default_backend() == "gpu"
        plan = adaptive.Plan(N, adaptive.Limits(64, 2048, 2016, 2048, 2016),
                             adaptive.Limits(128, 4096, 2016, 4096, 4096))

        def array(x):
            return jax.block_until_ready(xp.asarray(x, dtype=xp.bfloat16))

        def host(x):
            return np.asarray(x, dtype=np.float32)

        def pair(d):
            b, e, valid, failed = adaptive._pairs(d, plan)
            return b, e, valid, failed.sum()

        def loss(x, y, mode):
            val, failed = geometry(x.astype(xp.float32), y.astype(xp.float32), mode, pair, xp,
                                   None, xp.asarray(jitter_pattern(N)))
            return xp.where(failed > 0, xp.nan, val)
        step = jax.jit(jax.value_and_grad(loss, argnums=1), static_argnums=2)

        def evaluate(x, y, mode):
            return jax.block_until_ready(step(x, y, mode))
    return array, host, evaluate


def compare(dataset, backend_name, runs, modes=MODES):
    array, host, evaluate = runner(backend_name)
    features, hidden = dataset["x"], dataset["y"]
    samples = {mode: [] for mode in modes}
    errors = {mode: [] for mode in modes}
    norm = np.linalg.norm
    # 16 aligned clouds in each minibatch. Same perturbation for each method.
    for i in range(-5, runs):
        rng = np.random.default_rng(519 + i)
        ids = rng.choice(len(features), 16*N, replace=False)
        x, y = array(features[ids]), array(hidden[ids])
        perturbed = array(hidden[ids]*(1.+rng.normal(0., .002, hidden[ids].shape)))
        shift = i % len(modes)
        original = {}
        for mode in modes[shift:] + modes[:shift]:
            start = time.perf_counter()
            original[mode] = evaluate(x, y, mode)
            elapsed = 1000*(time.perf_counter()-start)
            if i >= 0:
                samples[mode].append(elapsed)
        if i < 0:
            continue
        ref = host(original["h1"][1])
        for mode in modes:
            value, grad = map(host, original[mode])
            other, noisy = map(host, evaluate(x, perturbed, mode))
            if not np.isfinite(value+other+norm(grad)+norm(noisy)) or min(norm(ref), norm(grad), norm(noisy)) == 0:
                raise ValueError(f"invalid values or gradient for {mode} in batch {i}")
            errors[mode].append(dict(relative_change=float(norm(grad-noisy)/norm(grad)),
                                     relative_to_h1=float(norm(grad-ref)/norm(ref)),
                                     cosine=float(np.vdot(grad,noisy)/(norm(grad)*norm(noisy))),
                                     norm_ratio=float(norm(grad)/norm(ref)),
                                     alignment_h1=float(np.vdot(grad,ref)/(norm(grad)*norm(ref))),
                                     value=float(value), noisy_value=float(other)))
    return dict(dataset=str(dataset["dataset"]), backend=backend_name, runs=runs, shape=[16,N],
                samples_ms=samples, metrics=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare", choices=["mnist","cifar10"])
    parser.add_argument("--backend", choices=["torch","jax"], default="torch")
    parser.add_argument("--promotion", action="store_true")
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--runs", type=int, default=60)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.source, args.prepare, args.out)
    else:
        modes = MODES
        if args.matrix:
            from matrix_updates import MODES as rules
            modes = ("h1", *sorted(rules))
        if args.promotion:
            from matrix_updates import PROJECTIONS
            modes = ("h1", *PROJECTIONS)
        report = compare(np.load(args.source), args.backend, args.runs, modes)
        args.out.write_text(json.dumps(report, allow_nan=False) + "\n")
