'''
A structural sweep of the kernels: one axis of the input's structure at a time around a base input, to find regimes
where a kernel is slow, wrong or out of memory before an application does. It detects; nothing is tuned against it
(the benchmark matrix had only inputs that are rough at the scale of a pixel, and smooth volumes went unnoticed until
2026-11-25).

Axes. Images and volumes: size, batch, smoothness (noise smoothed over sigma pixels: the density of critical points),
equal values (quantisation levels), shape (the same number of pixels, thinner), the share at +inf (outside a ball), mixed
batches (rough and smooth inputs together). Clouds: points, batch, ambient dimension, kind (Gaussian, circle, clusters,
duplicated points, a grid with equal distances).

Per cell and degree: the time of the pairs in PyTorch (best of 3), the number of bars, peak memory; the reference on
one CPU core (Cubical Ripser in the V-construction, all degrees in one pass; Ripser for clouds) with its time, and
whether the bars agree (number and total length). Then, per axis of size, the exponent of the time against the size
(the last three points). Flags: bars that differ, an error, an exponent above 1.3 for images and volumes, a time above
the reference's.

    python benchmarks/sweep.py [images] [volumes] [clouds]      results in benchmarks/results/sweep.json
    python benchmarks/sweep.py coverage                         results in benchmarks/results/coverage.json

`coverage` (plan R0, 2026-12-07) adds what the first sweep left out: images to 8,192^2 and rough
volumes to 256^3 in both constructions, pixels at -inf, bf16 and fp16 input, clouds of 1,024 to 4,096 points in H1
with and without a cutoff, H2 of a batch; and in its cells JAX's default route against PyTorch's ("jax equal"; JAX
takes the first input of a batch of images or volumes, the whole batch of clouds).
'''
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sweep.json")


def grid(shape, B, sigma=1.0, levels=None, inf=0.0, ninf=0.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal((B,) + tuple(shape))
    sigmas = np.broadcast_to(np.asarray(sigma, dtype=float), (B,))        # one per input: mixed batches
    for i in range(B):
        if sigmas[i] > 0:
            y[i] = gaussian_filter(y[i], sigmas[i])
        y[i] /= y[i].std()
    if levels:
        y = np.round(y * levels / 4)
    if inf:
        g = np.linalg.norm(np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")), axis=0)
        y[:, g > np.quantile(g, 1 - inf)] = np.inf
    if ninf:                                                       # scattered pixels at -inf: bars of infinite length
        y[rng.random(y.shape) < ninf] = -np.inf
    return y.astype(np.float32)


def cloud(n, B, d=8, kind="gaussian", seed=0):
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        x = rng.standard_normal((B, n, d))
    elif kind == "circle":
        t = rng.uniform(0, 2 * np.pi, (B, n))
        x = np.zeros((B, n, d))
        x[..., 0], x[..., 1] = np.cos(t), np.sin(t)
        x += 0.05 * rng.standard_normal(x.shape)
    elif kind == "clusters":
        x = rng.standard_normal((B, 8, d))[:, rng.integers(0, 8, n)] * 4 + 0.3 * rng.standard_normal((B, n, d))
    elif kind == "duplicates":
        x = rng.standard_normal((B, n, d))
        x[:, n // 2:] = x[:, :n - n // 2]
    else:                                                          # a grid in the plane: many equal distances
        side = int(np.ceil(np.sqrt(n)))
        p = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), -1).reshape(-1, 2)[:n]
        x = np.zeros((B, n, d))
        x[..., :2] = p
    return x.astype(np.float32)


def best(f, runs=3):
    f()
    out = []
    for _ in range(runs):
        start = time.perf_counter()
        f()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - start)
    return 1e3 * min(out)


def grid_cell(y, reference=True, construction="V", dtype=torch.float32, jax=False):
    import cripser
    import tcripser
    from flashtda.torch import cubical
    d = y.ndim - 1
    x = torch.from_numpy(y).cuda().to(dtype)
    y = x.float().cpu().numpy()                                    # the values the kernels see (bf16 and fp16 round them)
    flat = y.reshape(len(y), -1)
    start = time.perf_counter()
    ph = cripser if construction == "V" else tcripser
    ref = [ph.computePH(v.astype(np.float64), maxdim=d - 1) for v in y] if reference else None
    cell = {"voxels": int(y[0].size), "batch": len(y), "degrees": {}}
    if reference:
        cell["reference ms"] = 1e3 * (time.perf_counter() - start)
    torch.cuda.reset_peak_memory_stats()

    def finite(b, e, m, i):
        length = flat[i][e[m]] - flat[i][b[m]]
        return length[np.isfinite(length)]

    for dim in range(d):
        ms = best(lambda: cubical.cubical_pairs(x, dim, construction))
        b, e, m, _ = (t.cpu().numpy() for t in cubical.cubical_pairs(x, dim, construction))
        bars = total = want = want_total = 0
        for i in range(len(y)):
            length = finite(b[i], e[i], m[i], i)
            bars, total = bars + len(length), total + float(length.sum())
            if reference:
                r = ref[i][ref[i][:, 0] == dim]
                r = (r[:, 2] - r[:, 1])[(r[:, 2] < 1e300) & np.isfinite(r[:, 2]) & (r[:, 2] > r[:, 1])]
                r = r[np.isfinite(r)]                              # births at -inf
                want, want_total = want + len(r), want_total + float(r.sum())
        cell["degrees"][f"H{dim}"] = {"ms": ms, "bars": bars}
        if reference:
            cell["degrees"][f"H{dim}"]["equal"] = bars == want and abs(total - want_total) <= 1e-4 * max(1.0, abs(want_total))
        if jax:                                                    # JAX's default route on the first input, against PyTorch's
            from flashtda.jax import cubical as jc
            jb, je, jm, _ = (np.asarray(t) for t in jc.cubical_pairs(jnp_of(x[0]), dim, construction))
            mine, theirs = np.sort(finite(jb, je, jm, 0)), np.sort(finite(b[0], e[0], m[0], 0))
            cell["degrees"][f"H{dim}"]["jax equal"] = len(mine) == len(theirs) and bool(np.allclose(mine, theirs))
    cell["ms"] = sum(c["ms"] for c in cell["degrees"].values())
    cell["peak GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return cell


def jnp_of(t):
    '''A JAX copy of a tensor, bf16 included (NumPy has no bf16).'''
    import jax.numpy as jnp
    return jnp.asarray(t.float().cpu().numpy()).astype({torch.bfloat16: jnp.bfloat16, torch.float16: jnp.float16}.get(t.dtype, jnp.float32))


def cloud_cell(x, dims, threshold=None, jax=False):
    from ripser import ripser
    from flashtda.torch import bars as tb
    xt = torch.from_numpy(x).cuda()
    start = time.perf_counter()
    ref = [ripser(v, maxdim=max(dims), thresh=np.inf if threshold is None else threshold)["dgms"] for v in x]
    cell = {"points": x.shape[1], "batch": len(x), "reference ms": 1e3 * (time.perf_counter() - start), "degrees": {}}
    torch.cuda.reset_peak_memory_stats()
    for dim in dims:
        ms = best(lambda: tb.cloud_bars(xt, dim, threshold=threshold))
        b, m = tb.cloud_bars(xt, dim, threshold=threshold)
        # bars shorter than a thousandth of the longest are not counted: Ripser's own distances give duplicated points
        # a tiny distance (45 such bars for 4 clouds of 256 points, half of them duplicates, where this library has 0)
        length = (b[..., 1] - b[..., 0])[m]
        r = np.concatenate([g[dim][:, 1] - g[dim][:, 0] for g in ref])
        r = r[np.isfinite(r)]
        floor = 1e-3 * max(float(r.max()) if len(r) else 0.0, float(length.max()) if length.numel() else 0.0)
        length, r = length[length > floor], r[r > floor]
        cell["degrees"][f"H{dim}"] = {"ms": ms, "bars": int(length.numel()),
                                      "equal": int(length.numel()) == len(r) and abs(float(length.sum()) - float(r.sum())) <= 1e-3 * max(1.0, float(r.sum()))}
        if jax:                                                    # JAX's default route on the batch, against PyTorch's
            from flashtda.jax import bars as jbars
            jb, jm = jbars.cloud_bars(jnp_of(xt), dim, threshold=threshold)
            mine = np.sort(np.asarray(jb[..., 1] - jb[..., 0])[np.asarray(jm)])
            theirs = np.sort((b[..., 1] - b[..., 0])[m].cpu().numpy())
            cell["degrees"][f"H{dim}"]["jax equal"] = len(mine) == len(theirs) and bool(np.allclose(mine, theirs, atol=1e-5))
    cell["ms"] = sum(c["ms"] for c in cell["degrees"].values())
    cell["peak GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return cell


def cutoff_cell(x):
    '''H0 and H1 of one cloud with the cutoff at the 5 % quantile of its distances.'''
    from scipy.spatial.distance import pdist
    return cloud_cell(x, (0, 1), threshold=float(np.quantile(pdist(x[0]), 0.05)), jax=x.shape[1] <= 2048)


def cells(which):
    if "images" in which:
        base = dict(shape=(256, 256), B=8)
        for n in (32, 64, 128, 256, 512, 1024, 2048):
            yield f"images/size/{n}^2 x 4", "size", lambda n=n: grid_cell(grid((n, n), 4))
        for B in (1, 4, 16, 64, 256):
            yield f"images/batch/{B} x 64^2", None, lambda B=B: grid_cell(grid((64, 64), B))
        for s in (0, 0.5, 1, 2, 4, 8, 16):
            yield f"images/smoothness/sigma {s}", None, lambda s=s: grid_cell(grid(sigma=s, **base))
        for q in (2, 4, 16, 256):
            yield f"images/equal values/{q} levels", None, lambda q=q: grid_cell(grid(levels=q, **base))
        for shape in ((256, 256), (64, 1024), (16, 4096), (4, 16384), (2, 32768)):
            yield f"images/shape/{shape[0]} x {shape[1]}", None, lambda shape=shape: grid_cell(grid(shape, 8))
        for f in (0.25, 0.5, 0.9):
            yield f"images/inf/{f}", None, lambda f=f: grid_cell(grid(inf=f, **base))
        for name, s in (("one rough of 16", [0] + [4] * 15), ("one smooth of 16", [4] + [0] * 15)):
            yield f"images/mixed/{name}", None, lambda s=s: grid_cell(grid((256, 256), 16, sigma=s))
    if "volumes" in which:
        base = dict(shape=(48, 48, 48), B=4)
        for n in (16, 24, 32, 48, 64, 96, 128):
            yield f"volumes/size/{n}^3 x 2", "size", lambda n=n: grid_cell(grid((n, n, n), 2))
        for n in (32, 64, 128, 192):
            yield f"volumes/size, rough/{n}^3 x 1", "size, rough", lambda n=n: grid_cell(grid((n, n, n), 1, sigma=0))
        for B in (1, 4, 16, 64):
            yield f"volumes/batch/{B} x 32^3", None, lambda B=B: grid_cell(grid((32, 32, 32), B))
        for s in (0, 0.5, 1, 2, 4, 8):
            yield f"volumes/smoothness/sigma {s}", None, lambda s=s: grid_cell(grid(sigma=s, **base))
        for q in (2, 4, 16, 256):
            yield f"volumes/equal values/{q} levels", None, lambda q=q: grid_cell(grid(levels=q, **base))
        for shape in ((48, 48, 48), (12, 96, 96), (3, 192, 192), (2, 235, 235), (2, 2, 27648)):
            yield f"volumes/shape/{' x '.join(map(str, shape))}", None, lambda shape=shape: grid_cell(grid(shape, 4))
        for f in (0.25, 0.5, 0.9):
            yield f"volumes/inf/{f}", None, lambda f=f: grid_cell(grid(inf=f, **base))
        for name, s in (("one rough of 8", [0] + [3] * 7), ("one smooth of 8", [3] + [0] * 7)):
            yield f"volumes/mixed/{name}", None, lambda s=s: grid_cell(grid((48, 48, 48), 8, sigma=s))
    if "clouds" in which:
        for n in (32, 64, 128, 256, 512, 1024):
            yield f"clouds/points/{n}", "points", lambda n=n: cloud_cell(cloud(n, 1), (0, 1))
        for n in (2048, 4096):
            yield f"clouds/points, H0/{n}", None, lambda n=n: cloud_cell(cloud(n, 1), (0,))
        for B in (1, 16, 128):
            yield f"clouds/batch/{B} x 64", None, lambda B=B: cloud_cell(cloud(64, B), (0, 1, 2))
        for d in (2, 3, 8, 64, 512):
            yield f"clouds/dimension/{d}", None, lambda d=d: cloud_cell(cloud(256, 4, d), (0, 1))
        for kind in ("gaussian", "circle", "clusters", "duplicates", "grid"):
            yield f"clouds/kind/{kind}", None, lambda kind=kind: cloud_cell(cloud(256, 4, 8, kind), (0, 1))
    if "coverage" in which:
        for c in "TV":
            for n in (256, 2048, 4096, 8192):
                yield f"coverage/images {c}/{n}^2 x 1", None, lambda n=n, c=c: grid_cell(grid((n, n), 1), construction=c, jax=n <= 4096)
            for n in (64, 128, 192, 256):
                yield f"coverage/volumes {c}, rough/{n}^3 x 1", None, lambda n=n, c=c: grid_cell(grid((n, n, n), 1, sigma=0), construction=c, jax=n <= 128)
            yield f"coverage/images {c}/-inf 1%", None, lambda c=c: grid_cell(grid((256, 256), 4, ninf=0.01), construction=c, jax=True)
            yield f"coverage/volumes {c}/-inf 1%", None, lambda c=c: grid_cell(grid((48, 48, 48), 2, ninf=0.01), construction=c, jax=True)
            for name, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
                yield f"coverage/images {c}/{name}", None, lambda c=c, dtype=dtype: grid_cell(grid((256, 256), 4), construction=c, dtype=dtype, jax=True)
                yield f"coverage/volumes {c}/{name}", None, lambda c=c, dtype=dtype: grid_cell(grid((48, 48, 48), 2), construction=c, dtype=dtype, jax=True)
        for n in (1024, 2048, 4096):
            yield f"coverage/clouds H1/{n}", None, lambda n=n: cloud_cell(cloud(n, 1), (0, 1), jax=n <= 2048)
            for kind in ("gaussian", "circle"):
                yield f"coverage/clouds H1, cutoff/{kind} {n}", None, lambda n=n, kind=kind: cutoff_cell(cloud(n, 1, kind=kind))
        yield "coverage/clouds H2/256 x 4", None, lambda: cloud_cell(cloud(256, 4), (0, 1, 2), jax=True)


def main():
    which = sys.argv[1:] or ["images", "volumes", "clouds"]
    out = OUT.replace("sweep.json", "coverage.json") if "coverage" in which else OUT
    results = json.load(open(out)) if os.path.exists(out) else {}
    series = {}
    for key, axis, run in cells(which):
        try:
            cell = run()
        except torch.OutOfMemoryError:
            cell = {"error": "out of memory"}
        except Exception as error:                                 # a cell that fails is a finding, not the end of the sweep
            cell = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        torch.cuda.empty_cache()
        results[key] = cell
        json.dump(results, open(out + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(out + ".tmp", out)
        flags = []
        if "error" in cell:
            flags.append(cell["error"])
        else:
            flags += [f"{d} DIFFERS" for d, c in cell["degrees"].items() if not c["equal"]]
            flags += [f"{d} JAX DIFFERS" for d, c in cell["degrees"].items() if c.get("jax equal") is False]
            if cell["ms"] > cell["reference ms"]:
                flags.append("behind the reference on one core")
            if axis:
                series.setdefault((key.split("/")[0], axis), []).append((cell.get("voxels", cell.get("points")), cell["ms"]))
            times = ", ".join(f"{d} {c['ms']:.1f}" for d, c in cell["degrees"].items())
            print(f"{key:44} {times:36} ms | reference {cell['reference ms']:9.1f} ms | {cell['peak GB']:.2f} GB | {'; '.join(flags) or 'ok'}", flush=True)
            continue
        print(f"{key:44} {'; '.join(flags)}", flush=True)
    for (family, axis), points in series.items():
        if len(points) >= 3:
            (n0, t0), (n1, t1) = points[-3], points[-1]
            slope = np.log(t1 / t0) / np.log(n1 / n0)
            limit = 1.3 if family != "clouds" else 3.3              # clouds: the distances alone are quadratic in the points
            print(f"{family} along {axis}: time grows as size^{slope:.2f} over the last three points{' (ABOVE %.1f)' % limit if slope > limit else ''}")


if __name__ == "__main__":
    main()
