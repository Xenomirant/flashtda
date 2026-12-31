'''
Random validation of the PyTorch or native JAX kernels against Ripser at sizes beyond the unit tests.

    python benchmarks/validate_against_ripser.py [cpu|cuda] [torch|jax]

H1 on clouds of 40 to 600 points and H2 on 24 to 160 points: Gaussian points, a noisy sphere,
integer grids (equal distances, repeated points) and uniform points in the square, single
clouds and batches, without and with a threshold. The bars of positive length must be equal
as multisets (bars that do not die included). Prints the number of clouds and of failures.
'''
import sys

import numpy as np
import torch
from ripser import ripser


dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"


def cloud(kind, B, n, gen):
    if kind == "grid":
        return torch.randint(0, 6, (B, n, 3), generator=gen).double()
    if kind == "square":
        return torch.rand(B, n, 2, dtype=torch.float64, generator=gen)
    x = torch.randn(B, n, 16 if kind == "gauss16" else 3, dtype=torch.float64, generator=gen)
    return x / x.norm(dim=2, keepdim=True) + 0.05 * torch.randn(x.shape, dtype=torch.float64, generator=gen) if kind == "sphere" else x


def main():
    backend = sys.argv[2] if len(sys.argv) > 2 else "torch"
    if backend == "jax":
        import jax
        jax.config.update("jax_enable_x64", True)
        from flashtda.jax import bars
        device = jax.devices("gpu" if dev == "cuda" else "cpu")[0]
    elif backend == "torch":
        from flashtda.torch import bars
    else:
        raise SystemExit("backend should be torch or jax")
    gen = torch.Generator().manual_seed(0)
    clouds = failures = 0
    for dim, shapes in ((1, [(8, 40), (4, 90), (2, 200), (1, 400), (1, 600)]), (2, [(8, 24), (4, 48), (2, 80), (1, 128), (1, 160)])):
        for B, n in shapes:
            for kind in ("gauss16", "gauss3", "sphere", "grid", "square"):
                for cut in (False, True):
                    x = cloud(kind, B, n, gen)
                    D = torch.cdist(x, x)
                    threshold = float(D.quantile(0.4)) if cut else None
                    if backend == "jax":
                        matrix = jax.device_put(D.numpy(), device)
                        values, mask = bars.rips_bars(matrix, dim, threshold=threshold, essential=np.inf, kernel="jax")
                        values, mask = np.asarray(values), np.asarray(mask)
                    else:
                        values, mask = bars.rips_bars(D.to(dev), dim, threshold=threshold, essential=np.inf)
                        values, mask = values.cpu().numpy(), mask.cpu().numpy()
                    for i in range(B):
                        ours = values[i][mask[i]]
                        ours = ours[ours[:, 1] > ours[:, 0]]
                        ref = ripser(D[i].numpy(), maxdim=dim, distance_matrix=True, **({"thresh": threshold} if cut else {}))["dgms"][dim]
                        ref = ref[ref[:, 1] > ref[:, 0]]
                        ours, ref = ours[np.lexsort((ours[:, 1], ours[:, 0]))], ref[np.lexsort((ref[:, 1], ref[:, 0]))]
                        good = ours.shape == ref.shape and np.allclose(ours, ref, atol=1e-5)
                        clouds += 1
                        failures += not good
                        if not good:
                            print("FAIL H%d %s %dx%d cloud %d threshold %s: %d bars against %d" % (dim, kind, B, n, i, threshold, len(ours), len(ref)), flush=True)
    print(backend, dev, "clouds", clouds, "failures", failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
