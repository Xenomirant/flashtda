"""CPU experiment for conditioning H1 edge matching. Uses bench_lune.py --prepare NPZs.

The forward H1 objective is fixed. Anchor-only is a one-sided control.
'fixed' reuses the original selections on perturbed features as a diagnostic.
All filtering is performed before rounding the resulting feature gradient to BF16.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def bf(x):
    from ml_dtypes import bfloat16
    return x.astype(bfloat16).astype(np.float32)


def normalized(y):
    y = y - y.mean(axis=1, keepdims=True)
    norms = (y*y).sum(-1)
    s = 2*norms.mean(axis=1)[:, None, None] + 1.e-8
    b = (norms[:, :, None] + norms[:, None, :] - 2*y@y.swapaxes(1, 2)).clip(min=0)/s
    return y, b, s


def counts(b):
    from gph import ripser_parallel
    w = np.zeros_like(b)
    for out, matrix in zip(w, b):
        result = ripser_parallel(matrix, metric="precomputed", maxdim=1,
                                 n_threads=1, return_generators=True)
        edges = result["gens"][1][0].reshape(-1, 2)
        if len(edges):
            i, j = edges.T
            np.add.at(out, (np.minimum(i, j), np.maximum(i, j)), 1.)
    return w


def pullback(y, b, s, u):
    # u is an edge cotangent, with each undirected edge stored once.
    sym = u + u.swapaxes(1, 2)
    radial = 2*(u*b).sum((1, 2), keepdims=True)/y.shape[1]
    return (2/s)*((sym.sum(-1, keepdims=True)-radial)*y - sym@y)


def lm(y, b, s, a, w, factors, diagnostics=None):
    """Generate damped Gauss-Newton directions in residual space.

    Use the analytic Gram matrix of the normalized squared-distance Jacobian,
    including centering and normalization. Never materialize an (edges,n,d) array.
    """
    terms = {t: np.zeros_like(w) for t in factors}
    for h, weights in enumerate(w):
        i, j = np.nonzero(weights)
        if not len(i):
            continue
        n = len(b[h])
        root = np.sqrt(weights[i, j])
        incidence = np.eye(n, dtype=y.dtype)[i] - np.eye(n, dtype=y.dtype)[j]
        delta = y[h, i] - y[h, j]
        gram = (incidence@incidence.T)*(delta@delta.T)
        # Rows of J before scaling by 2/s and sqrt(multiplicity) are
        # incidence_e * delta_e^T - (2/n) b_e Y.
        d = b[h, i, j]
        gram += np.outer(d, d)*(4*(y[h]**2).sum()/n**2 - 4*s[h, 0, 0]/n)
        gram *= np.outer(root, root)*(2/s[h, 0, 0])**2
        if diagnostics is not None:
            spec = np.linalg.eigvalsh(gram.astype(float))
            lam = spec.mean()
            # The isotropic model requires the centered Gram to be nearly
            # scalar on the n-1 dimensional subspace orthogonal to ones.
            features = y[h].astype(float)
            eigen = np.linalg.eigvalsh(features@features.T)[1:]
            diagnostics.append(dict(edges=len(i), low=float(spec[0]), high=float(spec[-1]),
                                    mean=float(lam), anisotropy=float((eigen[-1]-eigen[0])/(eigen[-1]+eigen[0]))))
        r = root*(d-a[h, i, j])
        for t in factors:
            lam = t*gram.trace()/len(i)
            if lam > 0:
                p = np.linalg.solve(gram + lam*np.eye(len(i), dtype=y.dtype), lam*r)
                terms[t][h, i, j] = root*p
    for t in factors:
        yield f"lm_{t}", pullback(y, b, s, terms[t])*2/max(1., w.sum())


def project(g, anchor):
    """Orthogonal projection using one Frobenius inner product per cloud.

    Keep g when the reference direction is missing.
    """
    norm2 = (anchor*anchor).sum((1, 2), keepdims=True)
    inner = (g*anchor).sum((1, 2), keepdims=True)
    return np.where(norm2 > 0, anchor*(inner/np.where(norm2 > 0, norm2, 1.)), g)


def updates(y, b, s, a, w, left, diagnostics=None):
    n = y.shape[1]
    g = pullback(y, b, s, w*(b-a))*2/max(1., w.sum())
    yield "raw", g
    # Orthogonal projection of each matrix onto its reference-edge gradient.
    # This needs no extra pairings for the symmetric H1 objective.
    anchor = pullback(y, b, s, left*(b-a))*2/max(1., left.sum())
    shared = project(g, anchor)
    yield "anchor_only", anchor
    for t in (.1, 1., 10.):
        yield f"project_{t}", shared+(g-shared)/(1+t)
        yield f"blend_{t}", (g+t*anchor)/(1+t)
    # Positive graph Laplacian on the reference, independent of noisy features.
    eye = np.eye(n, dtype=y.dtype)
    affinity = np.exp(-a/.1)*(1-eye)
    graph = affinity.sum(-1, keepdims=True)*eye - affinity
    graph /= np.maximum(np.trace(graph, axis1=1, axis2=2)[:, None, None]/n, 1.e-12)
    k = g@g.swapaxes(1, 2)
    vals, vec = np.linalg.eigh(k)
    vals = vals.clip(min=0)
    power = vals.mean(-1, keepdims=True).clip(min=1.e-30)
    for t in (.1, 1., 10.):
        yield f"graph_{t}", np.linalg.solve(eye+t*graph, g)
        for name, scale in [("whiten", np.sqrt(t*power/(vals+t*power))),
                            ("shrink", vals/(vals+t*power))]:
            yield f"{name}_{t}", (vec*scale[:, None, :])@(vec.swapaxes(1, 2)@g)
    yield from lm(y, b, s, a, w, (.1, 1., 10.), diagnostics)


def compare(data, runs):
    rows = []
    norm = np.linalg.norm
    inputs = data["x"]
    hidden = data["y"]
    for seed in range(519, 519+runs):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(inputs), 1024, replace=False)
        a = normalized(bf(inputs[idx]).reshape(16, 64, -1))[1]
        y = hidden[idx]
        noisy = bf(y*(1.+rng.normal(0., .002, y.shape)))
        base = normalized(bf(y).reshape(16, 64, -1))
        other = normalized(noisy.reshape(16, 64, -1))
        left = counts(a)
        w = left + counts(base[1])
        wp = left + counts(other[1])
        diagnostics = []
        g = dict(updates(*base, a, w, left, diagnostics))
        perturbed = dict(updates(*other, a, wp, left))
        fixed = pullback(*other, w*(other[1]-a))*2/w.sum()
        ref = bf(g["raw"])
        metrics = {}
        for key in g:
            d, dp = bf(g[key]), bf(perturbed[key])
            metrics[key] = dict(change=float(norm(dp-d)/norm(d)), ratio=float(norm(d)/norm(ref)),
                                alignment=float(np.vdot(d, ref)/(norm(d)*norm(ref))))
        rows.append(dict(seed=seed, spectra=diagnostics, fixed_change=float(norm(bf(fixed)-ref)/norm(ref)),
                         changed_clouds=int((w != wp).any(axis=(1, 2)).sum()), metrics=metrics))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = {}
    for path in args.inputs:
        with np.load(path) as data:
            name = str(data["dataset"])
            rows = compare(data, args.runs)
        result[name] = rows
        spectra = [d for r in rows for d in r["spectra"]]
        for t in (0., .1, 1., 10.):
            cond = [(d["high"]+t*d["mean"])/(d["low"]+t*d["mean"])
                    if d["low"]+t*d["mean"] > 0 else np.inf for d in spectra]
            print(name, t, "condition number", np.percentile(cond, [25, 50, 75]))
        print(name, "changed clouds", sum(r["changed_clouds"] for r in rows), "out of", len(rows)*16)
        print(name, "anisotropy", np.percentile([d["anisotropy"] for d in spectra], [0, 50, 100]))
        print(name, "fixed", np.median([r["fixed_change"] for r in rows]), flush=True)
        for key in rows[0]["metrics"]:
            print(key, np.median([list(r["metrics"][key].values()) for r in rows], axis=0), flush=True)
        args.out.write_text(json.dumps(result, allow_nan=False)+"\n")
