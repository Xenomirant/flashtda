'''
The cubical kernels on real data that no kernel was designed or tuned on: shapes (Thingi10K meshes as signed distances,
truncated signed distances and occupancy on grids of 64^3 to 512^3) and video (clips as volumes of frames: the cached
17 x 128 x 128 clips of UCF101 and Kinetics, DAVIS sequences at 480p). Validation only: a weakness found here is fixed
in the algorithm and checked on `sweep.py`, never by a rule for this data.

Per cell and degree as in `sweep.py` (V-construction, pairs, best of 3; Cubical Ripser on one core as the reference up
to 256^3, with the bars compared); 512^3 without the reference, for time and memory.

    python benchmarks/heldout.py [shapes] [video] [large]       results in benchmarks/results/heldout.json

Voxelisation: the surface from points sampled on the triangles, the outside by a flood from a corner, distances by the
Euclidean distance transform, in voxels. A mesh that is not closed gives a shell; that is still a valid input.
'''
import glob
import io
import json
import os
import sys
import zipfile

import numpy as np
import torch
from scipy import ndimage

import sweep

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "heldout.json")
DATA = os.environ.get("FLASHTDA_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))


def meshes(count):
    '''The first meshes of Thingi10K (by file name) with 2,000 to 200,000 triangles.'''
    out = []
    for path in sorted(glob.glob(f"{DATA}/thingi10k/npz/*.npz")):
        d = np.load(path)
        if 2000 <= len(d["facets"]) <= 200000:
            out.append((d["vertices"].astype(np.float64), d["facets"]))
            if len(out) == count:
                return out


def voxelise(vertices, facets, n, kind, rng):
    lo, hi = vertices.min(0), vertices.max(0)
    v = (vertices - (lo + hi) / 2) / (hi - lo).max() * (n * 0.8) + n / 2          # the mesh in 80 % of the grid
    a, b, c = (v[facets[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    per = np.maximum(1, np.ceil(8 * area)).astype(int)                           # 8 points per voxel face of area
    tri = np.repeat(np.arange(len(facets)), per)
    u, w = rng.random(len(tri)), rng.random(len(tri))
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    p = a[tri] + u[:, None] * (b - a)[tri] + w[:, None] * (c - a)[tri]
    surface = np.zeros((n, n, n), bool)
    i = np.clip(p.astype(int), 0, n - 1)
    surface[i[:, 0], i[:, 1], i[:, 2]] = True
    labels, _ = ndimage.label(~surface)
    outside = labels == labels[0, 0, 0]
    solid = ~outside
    if kind == "occupancy":
        return solid.astype(np.float32)
    sdf = ndimage.distance_transform_edt(outside) - ndimage.distance_transform_edt(solid)
    return (np.clip(sdf, -4, 4) if kind == "truncated" else sdf).astype(np.float32)


def davis(frames, scale):
    '''The first sequences of DAVIS 2017 (480p) as grey volumes of `frames` frames, every `scale`-th pixel.'''
    from PIL import Image
    z = zipfile.ZipFile(f"{DATA}/video/raw/davis/DAVIS-2017-trainval-480p.zip")
    names = sorted(n for n in z.namelist() if "/JPEGImages/480p/" in n and n.endswith(".jpg"))
    by_seq = {}
    for name in names:
        by_seq.setdefault(name.split("/")[-2], []).append(name)
    for seq in sorted(by_seq):
        if len(by_seq[seq]) >= frames:
            clip = np.stack([np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L"), np.float32)[::scale, ::scale] for n in by_seq[seq][:frames]])
            if clip.shape[1:] == (480 // scale + (480 % scale > 0), 854 // scale + (854 % scale > 0)):
                yield seq, clip / 255


def cells(which):
    rng = np.random.default_rng(0)
    if "shapes" in which:
        found = meshes(8)
        for n, count in ((64, 8), (128, 8), (256, 2)):
            for kind in ("distance", "truncated", "occupancy"):
                yield f"shapes/{kind}/{count} x {n}^3", lambda n=n, count=count, kind=kind: sweep.grid_cell(np.stack([voxelise(v, f, n, kind, rng) for v, f in found[:count]]))
    if "video" in which:
        clips = np.load(f"{DATA}/video/cache/test.npy", mmap_mode="r")
        for count in (1, 16):
            yield f"video/cached clips/{count} x 17 x 128 x 128", lambda count=count: sweep.grid_cell(np.asarray(clips[:count]).astype(np.float32).mean(-1) / 255)
        yield "video/DAVIS/4 x 16 x 240 x 427", lambda: sweep.grid_cell(np.stack([c for _, c in zip(range(4), (c for _, c in davis(16, 2)))]))
        yield "video/DAVIS/1 x 32 x 480 x 854", lambda: sweep.grid_cell(next(davis(32, 1))[1][None])
    if "large" in which:
        found = meshes(1)
        for kind in ("distance", "truncated", "occupancy"):
            yield f"large/shape, {kind}/1 x 512^3", lambda kind=kind: sweep.grid_cell(voxelise(*found[0], 512, kind, rng)[None], reference=False)
        yield "large/smooth noise/1 x 512^3", lambda: sweep.grid_cell(sweep.grid((512, 512, 512), 1, sigma=3), reference=False)
        yield "large/noise/1 x 512^3", lambda: sweep.grid_cell(sweep.grid((512, 512, 512), 1, sigma=0), reference=False)


def main():
    which = sys.argv[1:] or ["shapes", "video", "large"]
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for key, run in cells(which):
        try:
            cell = run()
        except torch.OutOfMemoryError:
            cell = {"error": "out of memory"}
        except Exception as error:
            cell = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        torch.cuda.empty_cache()
        results[key] = cell
        json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(OUT + ".tmp", OUT)
        if "error" in cell:
            print(f"{key:40} {cell['error']}", flush=True)
            continue
        times = ", ".join(f"{d} {c['ms']:.1f} ms ({c['bars']} bars{'' if c.get('equal', True) else ', DIFFERS'})" for d, c in cell["degrees"].items())
        ref = f"reference {cell['reference ms']:.0f} ms" if "reference ms" in cell else "no reference"
        print(f"{key:40} {times} | {ref} | {cell['peak GB']:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
