"""Localize H1 gradient disagreements on seed-118 MNIST batches and check against GUDHI."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bench_bf16_training import torch_step
from check_bf16_training import reference
from flashtda.torch import distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--runs", type=int, default=105)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--points", type=int, default=64)
    args = parser.parse_args()
    features = np.load(args.features)
    rng = np.random.default_rng(118)
    flagged = []
    for i in range(args.runs):
        data = features[np.stack([rng.choice(len(features), args.points, replace=False) for _ in range(args.batch)])]
        x = torch.as_tensor(data, device="cuda", dtype=torch.bfloat16)
        native, _, _ = torch_step(data, 1, "torch", 1, False)
        baseline, _, _ = torch_step(data, 1, "giotto-ph", 1, True)
        _, ga = native()
        _, gb = baseline()
        delta = (ga.float()-gb.float()).abs().amax((1, 2))
        for row in (delta > .005).nonzero().flatten().tolist():
            cloud = data[row:row+1]
            truth = reference(cloud)
            ranked = reference(cloud, fp32_order=True)
            errors = {}
            for route in ["torch", "giotto-ph"]:
                step, array, _ = torch_step(cloud, 1, route, 1, True)
                y, g = map(array, step())
                errors[route] = dict(max_grad_vs_gudhi=float(abs(g-truth[1]).max()),
                                     max_grad_vs_ranked=float(abs(g-ranked[1]).max()),
                                     value_error=float(abs(y-truth[0]).max()))
            from gph import ripser_parallel
            from flashtda.torch import bars
            inp = x[row:row+1]
            z = inp.float()
            d = distances.pairwise_distances(inp)
            direct = torch.cdist(z, z, compute_mode="donot_use_mm_for_euclid_dist")
            mult = []
            for mat in (d, direct):
                p = bars.rips_pairs(mat)
                a = np.zeros(mat.shape[-2:])
                for sign, edges in [(-1, p.birth), (1, p.death)]:
                    np.add.at(a, tuple(edges[p.mask].cpu().numpy().T), sign)
                mult.append(a)
            gens = ripser_parallel(direct[0].cpu().numpy(), metric="precomputed", maxdim=1,
                                   return_generators=True, n_threads=1)["gens"][1][0]
            gph = np.zeros_like(mult[0])
            for u, v, w, t in gens:
                gph[min(u,v), max(u,v)] -= 1
                gph[min(w,t), max(w,t)] += 1
            u, v = np.where(mult[0] != gph)
            coords = z[0].double().cpu().numpy()
            lengths = np.linalg.norm(coords[u]-coords[v], axis=1)
            flagged.append(dict(batch=i, cloud=row, distances_fp64=lengths.tolist(), max_grad_gap=float(delta[row]),
                                ordered=d[0,u,v].tolist(), direct=direct[0,u,v].tolist(), errors=errors,
                                direct_matches_native=bool(np.array_equal(*mult))))
    print(json.dumps(dict(runs=args.runs, batch=args.batch, points=args.points, flagged=flagged), indent=2))


if __name__ == "__main__":
    main()
