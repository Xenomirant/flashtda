"""Measure the bias and sensitivity of experimental H1 backward rules."""
import argparse
import json
from pathlib import Path

import ml_dtypes
import numpy as np
from scipy.spatial.distance import pdist, squareform

from check_bf16_training import reference
from gradient_surrogates import jitter_pattern, reduce_pairs


def bf16(x):
    return x.astype(ml_dtypes.bfloat16).astype(np.float32)


def matrix(x):
    return np.stack([squareform(pdist(c)) for c in x])


def inputs(features, count, seed):
    # Fresh clouds and a perturbation comparable to BF16 rounding. Zero activations stay zero.
    rng = np.random.default_rng(seed)
    x = bf16(features[np.stack([rng.choice(len(features), 64, replace=False) for _ in range(count)])])
    y = bf16(x*(1. + rng.normal(0., .002, x.shape)))
    # Reconstruct the three flagged seed-118 cases. Change only the order
    # of the closest pair of relevant edges by one float32 ULP each way.
    indices = {(11, 503): 8.32370548, (67, 180): 8.39329992, (88, 9): 3.33572464}
    rng = np.random.default_rng(118)
    rare = []
    for i in range(89):
        for j in range(512):
            idx = rng.choice(len(features), 64, replace=False)
            if (i, j) in indices:
                rare.append(bf16(features[idx]))
    rare = np.stack(rare)
    full = matrix(rare)
    minus = full.astype("f")
    plus = minus.copy()
    for i, target in enumerate(indices.values()):
        a, b = np.triu_indices(64, 1)
        nearest = np.argsort(abs(full[i, a, b]-target))[:2]
        if np.max(abs(full[i, a[nearest], b[nearest]]-target)) > 2.e-6:
            raise ValueError("Expected the MNIST activation cache used for the paired study")
        for j, k in enumerate(nearest):
            u, v = a[k], b[k]
            lo = np.float32(target)
            hi = np.nextafter(lo, np.float32(np.inf))
            minus[i,u,v] = minus[i,v,u] = (lo,hi)[j]
            plus[i,u,v] = plus[i,v,u] = (hi,lo)[j]
    all_x = np.concatenate([x, y, rare, rare])
    distances = np.concatenate([matrix(x), matrix(y), minus, plus]).astype("f")
    return all_x, distances, reference(x)[1]


def propagator(backend, seed):
    if backend == "torch":
        import torch as xp
        from flashtda.torch import bars

        def pairing(d):
            birth, death, valid, _ = bars.rips_pairs(d.detach())
            return birth, death, valid, False

        def array(x):
            return xp.tensor(x, device="cuda")

        def run(x, width, mode):
            d = array(x).requires_grad_()
            val, _ = reduce_pairs(xp, d, d, pairing, mode, array(width), array(jitter_pattern(64, seed+108)), lifetimes=True)
            grad, = xp.autograd.grad(val.sum(), d)
            return val.detach().cpu().numpy(), grad.cpu().numpy()
    else:
        import jax
        import jax.numpy as xp
        from flashtda.jax import adaptive
        plan = adaptive.Plan(64, adaptive.Limits(64, 2048, 2016, 2048, 2016),
                             adaptive.Limits(128, 4096, 2016, 4096, 4096))

        def loss(d, width, mode):
            noise = xp.asarray(jitter_pattern(64, seed+108))
            val, failed = reduce_pairs(xp, d, d, lambda a: adaptive._pairs(a, plan), mode, width, noise, lifetimes=True)
            return val.sum(), (val, failed.any())

        step = jax.jit(jax.value_and_grad(loss, has_aux=True), static_argnums=2)
        def run(x, width, mode):
            (_, (val, failed)), grad = step(xp.asarray(x), xp.asarray(width), mode)
            if bool(failed):
                raise ValueError("overflow")
            return np.asarray(val), np.asarray(grad)
    return run


def feature_gradient(x, edge_grad):
    # Chain rule for Euclidean edges, accumulated in FP64, then rounded once to BF16.
    lengths = matrix(x)
    signed = edge_grad + edge_grad.swapaxes(1, 2)
    w = np.divide(signed, lengths, out=np.zeros_like(lengths), where=lengths > 0)
    return bf16(w.sum(axis=-1, keepdims=True)*x - w @ x)


def measure(features, count, backend, seed=519):
    coords, distances, ref = inputs(features, count, seed)
    run = propagator(backend, seed)
    scale = np.sqrt((distances**2).mean(axis=(1,2), keepdims=True))
    norm = np.linalg.norm
    rows = []
    for mode in ["h1", "damp", "spread", "jitter"]:
        for eps in ([0.] if mode == "h1" else [1.e-5, .0005, .002, .005]):
            value, grad = run(distances, scale*eps, mode)
            if mode == "h1":
                original = value
            gap = float(abs(value-original).max())
            if gap > 1.e-5 or not np.isfinite(grad).all() or not np.isfinite(value).all():
                raise ValueError((mode, eps, gap))
            g = feature_gradient(coords, grad)
            x, y, r, s = np.split(g, [count, 2*count, 2*count+3])
            row = dict(rule=mode, width=eps, max_forward_gap=gap,
                       bias_l2=float(norm(x-ref)/norm(ref)), norm_ratio=float(norm(x)/norm(ref)),
                       relative_change=float(norm(y-x)/norm(x)),
                       cosine=float((x*y).sum()/(norm(x)*norm(y))),
                       tie_max_jump=abs(r-s).max(axis=(1, 2)).tolist())
            rows.append(row)
    return dict(backend=backend, clouds=count, seed=seed, noise_sd=.002,
                feature_change=float(norm(coords[count:2*count]-coords[:count])/norm(coords[:count])), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--backend", choices=["torch", "jax"], required=True)
    parser.add_argument("--clouds", type=int, default=128)
    parser.add_argument("--seed", type=int, default=519)
    args = parser.parse_args()
    print(json.dumps(measure(np.load(args.features), args.clouds, args.backend, args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
