'''
Times of cubical persistence (degree 0 and the top degree, T-construction) for batches of images
and volumes: FlashTDA on the GPU (PyTorch, JAX) against Gudhi's CubicalComplex and Cubical Ripser
(`tcripser`, the T-construction; it computes every degree up to the one asked for) in a loop on the CPU.
The Cubical Ripser column is kept only when other processes left the CPUs alone (`_quiet`).

    python benchmarks/bench_cubical.py            what is missing in benchmarks/results/cubical.json
    python benchmarks/bench_cubical.py torch      the PyTorch column again (after a change of its kernels); also `jax`
    python benchmarks/bench_cubical.py references the missing columns of the other tools, and PyTorch on cells it has not run

Cells are in the T-construction (pixels are top cells: `tcripser`, Gudhi's `top_dimensional_cells`) unless their kind ends
in "V" (pixels are vertices: `cripser`, Gudhi's `vertices`). Cubical Ripser is several times faster in V, its native
form and the one GINN uses, so the smooth volumes are measured in both.

The columns of Gudhi and Cubical Ripser do not depend on this library: they are measured once per cell and kept.
A column measured while other processes used the CPUs is not kept (`_quiet`; QUEUE_CPU_OTHERS=2 for an idle box:
on 2026-11-26 another project's pool of 12 processes started during a run, and the rule of 2 free CPUs per tool kept
the cells of single processes) and the run exits with 3: the queue repeats it when the box is quiet.
Cubical Ripser has two columns. "cripser ms": the images one after the other in this process (one core; one pass).
"cripser pool ms": as a training loop on the CPU runs it, a pool of processes that lives across steps, one image per
process and at most 16 at once (GINN, Berzins et al. 2025, `ph_max_num_workers: 16`); a step sends the images and
waits for the diagrams; best of 3 after a warm-up. A batch is to be compared with the pool, on the 16 cores the
queue pins every tool to; the device-to-host copy that a CPU tool needs inside a GPU training step is not charged.

Images are smooth random fields plus noise (many local minima at small scales, few large
features), float32; the "smooth" cells are noise smoothed over 4 pixels (images) or 3 voxels (volumes),
with few critical points per pixel, as signed-distance and density fields have. Time: best of 3 after
a warm-up; Gudhi: one pass (it computes every degree). Every cell also checks that the number of
bars of positive length equals Gudhi's.
'''
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "cubical.json")
CELLS = [((256, 64, 64), "2-D"), ((64, 128, 128), "2-D"), ((16, 256, 256), "2-D"), ((2, 1024, 1024), "2-D"),
         ((16, 32, 32, 32), "3-D"), ((2, 96, 96, 96), "3-D"),
         ((2, 1024, 1024), "2-D smooth"), ((1, 64, 64, 64), "3-D smooth"), ((8, 64, 64, 64), "3-D smooth"),
         ((1, 128, 128, 128), "3-D smooth"), ((1, 256, 256, 256), "3-D smooth"),
         ((1, 64, 64, 64), "3-D smooth V"), ((8, 64, 64, 64), "3-D smooth V"), ((16, 64, 64, 64), "3-D smooth V"),
         ((1, 128, 128, 128), "3-D smooth V"), ((1, 256, 256, 256), "3-D smooth V")]


def field(shape, rng):
    grids = np.meshgrid(*[np.linspace(0, 8, n) for n in shape], indexing="ij")
    phases = rng.random(len(shape)) * 6
    return (np.prod([np.sin(g + p) for g, p in zip(grids, phases)], axis=0) + 0.2 * rng.random(shape)).astype(np.float32)


def smooth(shape, rng):
    from scipy.ndimage import gaussian_filter
    y = gaussian_filter(rng.standard_normal(shape), 4.0 if len(shape) == 2 else 3.0)
    return (y / y.std()).astype(np.float32)


def best(f, sync, runs=3):
    f()
    sync()
    out = []
    for _ in range(runs):
        start = time.perf_counter()
        f()
        sync()
        out.append(time.perf_counter() - start)
    return 1e3 * min(out)


POOL = 16                                                          # processes of the Cubical Ripser pool


def _cripser_bars(job):
    import cripser
    import tcripser
    image, dim, construction = job
    b = (cripser if construction == "V" else tcripser).computePH(image, maxdim=dim)
    b = b[b[:, 0] == dim]
    return int(((b[:, 2] > b[:, 1]) & (b[:, 2] < 1e300)).sum())


def cripser_pool_cell(pool, images, dim, construction):
    import _quiet
    workers = min(len(images), POOL)
    jobs = [(im.astype(np.float64), dim, construction) for im in images]
    ref = sum(pool.map(_cripser_bars, jobs, chunksize=1))          # warm-up
    with _quiet.Others(workers, [p.pid for p in pool._pool]) as load:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            pool.map(_cripser_bars, jobs, chunksize=1)
            times.append(time.perf_counter() - start)
    if load.busy:
        return None
    return {"cripser pool ms": 1e3 * min(times), "cripser pool workers": workers, "cripser pool bars": ref, "cripser pool others cpus": round(load.cpus or 0, 2)}


def cripser_cell(images, dim, construction):
    import _quiet
    import cripser
    import tcripser
    tcripser = cripser if construction == "V" else tcripser
    with _quiet.Others(1) as load:
        start = time.perf_counter()
        ref = 0
        for im in images:
            b = tcripser.computePH(im.astype(np.float64), maxdim=dim)
            b = b[b[:, 0] == dim]
            ref += int(((b[:, 2] > b[:, 1]) & (b[:, 2] < 1e300)).sum())
        ms = 1e3 * (time.perf_counter() - start)
    if load.busy:
        return None
    return {"cripser ms": ms, "cripser bars": ref, "cripser others cpus": round(load.cpus or 0, 2)}


def main():
    import multiprocessing
    import _quiet
    # the pool before anything touches the GPU (forked processes must not inherit a CUDA context), as GINN makes its own
    pool = multiprocessing.get_context("fork").Pool(POOL)
    pool.map(_cripser_bars, [(np.zeros((4, 4)), 0, "T"), (np.zeros((4, 4)), 0, "V")] * (4 * POOL), chunksize=1)
    import gudhi
    import jax
    import jax.numpy as jnp
    from flashtda.jax import cubical as jc
    from flashtda.torch import cubical as tc
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    assert set(sys.argv[1:]) <= {"torch", "jax", "references"}
    again = set(sys.argv[1:]) - {"references"}                     # columns of this library to measure again
    missing = not sys.argv[1:]                                     # no argument: the columns of this library that are missing

    def save(key, cell):
        results[key] = cell
        json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(OUT + ".tmp", OUT)
        print(key, cell, flush=True)

    left = []                                                      # cells with a column that was not kept (the box was busy)
    rng = np.random.default_rng(0)
    for shape, kind in CELLS:
        construction = "V" if kind.endswith(" V") else "T"
        if "smooth" in kind:
            images = np.stack([smooth(shape[1:], np.random.default_rng(1000 * len(shape) + shape[1] + i)) for i in range(shape[0])])
        else:
            images = np.stack([field(shape[1:], rng) for _ in range(shape[0])])
        gudhi_ms = gudhi_bars = None
        for dim in range(len(shape) - 1):                          # every degree: 0, 1 of images; 0, 1, 2 of volumes
            key = f"{kind}/{'x'.join(map(str, shape))}/H{dim}"
            cell = dict(results.get(key, {}))
            if "torch" in again or "torch ms" not in cell:
                x = torch.tensor(images, device="cuda")
                with _quiet.Others(1) as load:                     # small inputs are bound by launches, which a busy CPU slows
                    ms = best(lambda: tc.cubical_pairs(x, dim, construction), torch.cuda.synchronize)
                if not load.busy:
                    cell["torch ms"], cell["torch commit"] = ms, commit()
                    cell["bars"] = int(tc.cubical_pairs(x, dim, construction)[2].sum())
                del x
            if "bars" not in cell:                                 # not kept: the other columns wait for it
                left.append(key)
                continue
            # See matrix.py for JAX volume H1, including static bounds and calibration.
            if dim in (0, len(shape) - 2) and ("jax" in again or ("jax ms" not in cell and missing)):
                xj = jnp.asarray(images)
                f = jax.jit(jax.vmap(lambda im: jc.cubical_pairs(im, dim, construction)))
                cell["jax ms"] = best(lambda: f(xj)[2].block_until_ready(), lambda: None)
            if "gudhi ms" not in cell:
                if gudhi_ms is None:                               # one pass gives every degree
                    start = time.perf_counter()
                    gudhi_bars = [0] * (len(shape) - 1)
                    for im in images:
                        cc = gudhi.CubicalComplex(**({"vertices": im} if construction == "V" else {"top_dimensional_cells": im}))
                        cc.compute_persistence(homology_coeff_field=2)
                        for d in range(len(shape) - 1):
                            b = np.array(cc.persistence_intervals_in_dimension(d)).reshape(-1, 2)
                            gudhi_bars[d] += int(((b[:, 1] > b[:, 0]) & np.isfinite(b[:, 1])).sum())
                    gudhi_ms = 1e3 * (time.perf_counter() - start)
                cell["gudhi ms"], cell["gudhi bars"] = gudhi_ms, gudhi_bars[dim]
            if "gudhi bars" in cell:
                cell["bars equal gudhi"] = cell["bars"] == cell["gudhi bars"]
            if "cripser ms" not in cell:
                cell.update(cripser_cell(images, dim, construction) or {})
            if "cripser bars" in cell:
                cell["bars equal cripser"] = cell["bars"] == cell["cripser bars"]
            if "cripser pool ms" not in cell:
                cell.update(cripser_pool_cell(pool, images, dim, construction) or {})
            if "cripser ms" not in cell or "cripser pool ms" not in cell:
                left.append(key)
            save(key, cell)
    pool.close()
    if left:
        print(f"{len(left)} cells have a column that was not kept (other processes used the CPUs): run again", flush=True)
        sys.exit(_quiet.BUSY)


def commit():
    import subprocess
    return subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    main()
