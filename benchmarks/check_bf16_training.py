"""Compare training outputs with float64 GUDHI pairings and analytical gradients.

Use small clouds with distinct edge weights. Tied filtrations can have multiple
valid gradients. Use the same --dim as in bench_bf16_training.py.
"""
import argparse
import hashlib
import json
from pathlib import Path

import gudhi
import ml_dtypes
import numpy as np
from scipy.spatial.distance import pdist, squareform


def reference(data, dim=1, *, fp32_order=False):
    x = data.astype(ml_dtypes.bfloat16).astype(np.float64)
    grad = np.zeros_like(x)
    values = np.zeros(len(x))
    pairs = ties = 0
    for row, cloud in enumerate(x):
        weights = pdist(cloud)
        D = squareform(weights)
        if fp32_order:
            # Break ties in rounded distances by upper triangle order. Keep the
            # original float64 lengths for the value and the derivative.
            weights = weights.astype(np.float32)
            ranks = np.empty(len(weights), dtype=np.int64)
            ranks[np.argsort(weights, kind="stable")] = np.arange(1, len(weights) + 1)
            filtration = squareform(ranks)
        else:
            filtration = D
        ties += int(len(np.unique(weights)) < len(weights))
        tree = gudhi.RipsComplex(distance_matrix=filtration).create_simplex_tree(max_dimension=dim + 1)
        tree.compute_persistence(homology_coeff_field=2)
        components, generators, _, _ = tree.flag_persistence_generators()
        if dim == 0:
            _, i, j = components.T
            terms = [(i, j, 1)]
        elif len(generators) < dim:
            continue
        else:
            a, b, i, j = generators[dim - 1].T
            terms = [(i, j, 1), (a, b, -1)]
        pairs += len(i)
        for u, v, sign in terms:
            values[row] += sign * D[u, v].sum()
            delta = sign * (cloud[u] - cloud[v])
            lengths = D[u, v, None]
            g = np.divide(delta, lengths, out=np.zeros_like(delta), where=lengths > 0)
            np.add.at(grad[row], u, g)
            np.add.at(grad[row], v, -g)
    return values, grad.astype(ml_dtypes.bfloat16).astype(np.float32), pairs, ties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--dim", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--fp32-order", action="store_true", help="diagnose near ties using stable float32 ranks")
    parser.add_argument("outputs", type=Path, nargs="+")
    args = parser.parse_args()
    features = np.load(args.features)
    values, grad, pairs, ties = reference(features, args.dim, fp32_order=args.fp32_order)
    norm = np.linalg.norm(grad)
    errors = {}
    for path in args.outputs:
        with np.load(path) as sample:
            y, g = sample["values"], sample["grad"]
        if y.shape != values.shape or g.shape != grad.shape:
            raise ValueError(f"Shape mismatch in {path}")
        errors[path.stem] = dict(max_cloud_loss_error=float(np.max(np.abs(y - values))),
                                 max_grad_error=float(np.max(np.abs(g - grad))),
                                 relative_grad_l2=float(np.linalg.norm(g - grad) / norm) if norm else None)
    report = dict(gudhi=gudhi.__version__, features_sha256=hashlib.sha256(args.features.read_bytes()).hexdigest(),
                  dim=args.dim, fp32_order=args.fp32_order, shape=features.shape, total=float(values.sum()),
                  pairs=pairs, clouds_with_ties=ties, errors=errors)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
