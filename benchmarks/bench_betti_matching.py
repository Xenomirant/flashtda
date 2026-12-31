'''
Betti matching (`flashtda.torch.betti_matching`) against the official C++ code (Betti-Matching-3D, Stucki et al. 2024),
on the batches of the training settings: TopoMortar's 80 patches of 48^2 and 10 whole 512^2 images (2-D), the paper's
96 x 96 x 48 patch, two 32 x 192 x 192 crops (the CREMI study), whole 128^3 and 192 x 192 x 96 volumes (3-D);
predictions like a trained network's (smoothed, near the label) and like a fresh one's (noise), binary labels.

Both get the same float64 arrays, sublevel sets, no frame. Compare the official loss with ours without the
essential class (which the official code leaves out). Inspect "same loss" for each completed comparison.
The 2-D tie convention can give different matches on noisy inputs (see docs/review.md).
Ours: pairs, loss and backward pass on the GPU ("ms"; "pairs ms":
`betti_matching_pairs` alone, in the same run), best of a few runs after a warm-up; the peaks of allocated and
reserved memory ("peak GB", "reserved GB") over the cell's runs, the warm-up included, which starts from an empty
allocator cache and no cached tables (`_CELLS`; in the results of 6394a20 "peak GB" is that of the timed runs, with
the tables of the cells before it still cached). Official: `compute_matching` on the list of the batch, as its
users call it (one task per input, five barcodes in parallel in each: every core), one run (best of 3 under a second),
in a child process with a time limit; its cells are kept only when other processes left the CPUs alone (`_quiet`).

Ours alone, with no official cell to check the loss against ("torch default": superlevel sets and the frame, the
library's default setting): the same batches; structural volumes (STRUCTURAL) on which the reduction of degree 1 was
slow or the allocator reserved several times the allocated peak on 2026-12-13; and the trained-like 128^3 prediction
in bf16 ("torch default bf16").

    BM3D_MODULE=<directory of the compiled betti_matching module> python benchmarks/bench_betti_matching.py [torch] [official]
    results in benchmarks/results/betti_matching.json (BM_OUT: another file; 6394a20: betti_matching_6394a20.json);
    without BM3D_MODULE the official cells are skipped; `... table` prints the cells of the file
'''
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "betti_matching.json")
OUT = os.environ.get("BM_OUT", OUT)                                # (another file: a trial run, an older table)
LIMIT = 300.0                                                      # seconds for one official cell

# name: (batch, shape)
CELLS = {
    "2-D TopoMortar patches 80 x 48^2": (80, (48, 48)),
    "2-D whole images 10 x 512^2": (10, (512, 512)),
    "3-D paper patch 96 x 96 x 48": (1, (96, 96, 48)),
    "3-D CREMI crops 2 x 32 x 192 x 192": (2, (32, 192, 192)),
    "3-D whole 128^3": (1, (128, 128, 128)),
    "3-D whole 192 x 192 x 96": (1, (192, 192, 96)),
}
KINDS = ("trained", "fresh")
# (name, kind): shape of the one volume; `structural`
STRUCTURAL = {
    ("3-D 96^3", "label + 1e-3 noise, clipped"): (96, 96, 96),
    ("3-D 96^3", "noise 60 % clamped, label of ones"): (96, 96, 96),
    ("3-D 96^3", "constant 0.5, noise label"): (96, 96, 96),
    ("3-D 96^3", "binary noise, binary noise label"): (96, 96, 96),
    ("3-D 4 x 4 x 1800", "ramp, label of ones"): (4, 4, 1800),
    ("3-D 64^3", "index ramp, blobs label"): (64, 64, 64),
}
# our cells, variant: (filtration, relative, dtype of the prediction); "torch" is the setting of the official cells
OURS = {"torch": ("sublevel", False, "float64"), "torch default": ("superlevel", True, "float64"),
        "torch default bf16": ("superlevel", True, "bfloat16")}
# argument: its cells (name, kind, variant); the key of a cell is "{name}/{kind}/{variant}"
RUNS = {"torch": [(name, kind, variant) for variant in ("torch", "torch default") for name in CELLS for kind in KINDS]
        + [(*cell, "torch default") for cell in STRUCTURAL] + [("3-D whole 128^3", "trained", "torch default bf16")],
        "official": [(name, kind, "official") for name in CELLS for kind in KINDS]}


def data(name, kind):
    '''Prediction and label (B, *shape), float64, the same for every method.'''
    from scipy.ndimage import gaussian_filter
    if (name, kind) in STRUCTURAL:
        return structural(name, kind)
    B, shape = CELLS[name]
    rng = np.random.default_rng(sum(map(ord, name + kind)))         # the same arrays in every process
    sigma = (0,) + (3,) * len(shape)
    label = (gaussian_filter(rng.standard_normal((B,) + shape), sigma) > 0.05).astype(np.float64)
    if kind == "fresh":
        pred = rng.random((B,) + shape)
    else:
        z = gaussian_filter(rng.standard_normal((B,) + shape), (0,) + (2,) * len(shape))
        pred = 1 / (1 + np.exp(-(6 * (label - 0.5) + 2.4 * z / z.std())))   # near the label, with smooth errors
    return pred, label


def structural(name, kind):
    '''Prediction and label (1, *shape), float64, of a structural cell.'''
    from scipy.ndimage import gaussian_filter
    shape = STRUCTURAL[name, kind]
    n = int(np.prod(shape))
    rng = np.random.default_rng(sum(map(ord, name + kind)))
    blobs = lambda: (gaussian_filter(rng.standard_normal(shape), 3) > 0.05).astype(np.float64)
    if kind == "label + 1e-3 noise, clipped":                      # salt and pepper inside a binary label's 0 and 1
        label = blobs()
        pred = np.clip(label + 1e-3 * rng.standard_normal(shape), 0, 1)
    elif kind == "noise 60 % clamped, label of ones":              # 30 % of the voxels exactly 0, 30 % exactly 1
        pred, label = np.clip(2.5 * rng.random(shape) - 0.75, 0, 1), np.ones(shape)
    elif kind == "constant 0.5, noise label":
        pred, label = np.full(shape, 0.5), rng.random(shape)
    elif kind == "binary noise, binary noise label":
        pred, label = (rng.random(shape) > 0.5).astype(np.float64), (rng.random(shape) > 0.5).astype(np.float64)
    elif kind == "ramp, label of ones":                            # pred[x, y, z] = (x + X (y + Y z)) / n
        pred, label = np.arange(n, dtype=np.float64).reshape(shape[::-1]).transpose(2, 1, 0) / n, np.ones(shape)
    else:                                                          # pred[x, y, z] = ((x Y + y) Z + z) / n
        pred, label = np.arange(n, dtype=np.float64).reshape(shape) / n, blobs()
    return pred[None], label[None]


def official_loss(result, pred, label):
    '''The Betti matching loss from the official result (matched and unmatched pairs as voxel coordinates).'''
    at = lambda X, c: X[tuple(c.T)] if len(c) else np.zeros(0)
    loss = 0.0
    for d in range(len(result.input1_matched_birth_coordinates)):
        bI, bJ = at(pred, result.input1_matched_birth_coordinates[d]), at(label, result.input2_matched_birth_coordinates[d])
        dI, dJ = at(pred, result.input1_matched_death_coordinates[d]), at(label, result.input2_matched_death_coordinates[d])
        loss += 2 * np.sum((bI - bJ) ** 2 + (dI - dJ) ** 2)
        for X, b, e in ((pred, result.input1_unmatched_birth_coordinates[d], result.input1_unmatched_death_coordinates[d]),
                        (label, result.input2_unmatched_birth_coordinates[d], result.input2_unmatched_death_coordinates[d])):
            loss += np.sum((at(X, b) - at(X, e)) ** 2)
    return loss


def _official_child(name, kind, module, queue):
    sys.path.insert(0, module)
    import betti_matching
    pred, label = data(name, kind)
    preds, labels = [np.ascontiguousarray(p) for p in pred], [np.ascontiguousarray(q) for q in label]
    times = []
    for _ in range(3):
        start = time.perf_counter()
        results = betti_matching.compute_matching(preds, labels)
        times.append(time.perf_counter() - start)
        if times[-1] > 1.0:
            break
    queue.put({"ms": 1e3 * min(times), "losses": [official_loss(r, p, q) for r, p, q in zip(results, pred, label)]})


def official(name, kind, module):
    queue = mp.get_context("spawn").Queue()
    child = mp.get_context("spawn").Process(target=_official_child, args=(name, kind, module, queue))
    child.start()
    try:
        return queue.get(timeout=LIMIT + 60)
    except Exception:
        return {"status": f"over {LIMIT:.0f} s"}
    finally:
        child.kill()
        child.join()


def ours(name, kind, variant):
    import torch
    from flashtda.torch import betti_matching as bm
    filtration, relative, dtype = OURS[variant]
    pred, label = data(name, kind)
    x, y = torch.tensor(pred, device="cuda", dtype=getattr(torch, dtype)), torch.tensor(label, device="cuda")
    def step():                                                    # seconds of all and of the pairs alone, the losses
        start = time.perf_counter()
        p = x.clone().requires_grad_()
        begin = time.perf_counter()
        pairs = bm.betti_matching_pairs(p, y, filtration, relative)
        torch.cuda.synchronize()
        alone = time.perf_counter() - begin
        loss = bm.betti_matching_loss(p, y, filtration, relative, pairs=pairs)
        loss.sum().backward()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if variant == "torch":                                     # without the essential class, as the official code
            flat = lambda t: t.flatten(1)
            loss = loss - 2 * (flat(x).gather(1, pairs[3][:, :1]) - flat(y).gather(1, pairs[3][:, 1:]))[:, 0] ** 2
        return seconds, alone, loss.tolist()
    bm._CELLS.clear()                                              # the peaks include the tables, and what the
    torch.cuda.empty_cache()                                       # allocator reserves is this cell's
    torch.cuda.reset_peak_memory_stats()
    step()                                                         # (builds the tables)
    times = []
    while len(times) < 5 and sum(t[0] for t in times) < 10.0:
        times.append(step())
    peak, reserved = torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30
    seconds, alone, losses = min(times)
    return {"ms": 1e3 * seconds, "pairs ms": 1e3 * alone, "runs": len(times), "peak GB": round(peak, 3),
            "reserved GB": round(reserved, 3), "losses": losses,
            "commit": os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip()}


def table(results):
    '''One line per cell of ours: ms (the pairs alone), peaks of allocated / reserved GB; the official cell, if any.'''
    for name, kind, variant in RUNS["torch"]:
        a = results.get(f"{name}/{kind}/{variant}")
        b = results.get(f"{name}/{kind}/official") if variant == "torch" else None
        line = f"{name}/{kind}/{variant}: "
        if a:
            line += f"{a['ms']:.1f} ms" + (f" (pairs {a['pairs ms']:.1f}), {a['peak GB']} / {a['reserved GB']} GB"
                                           if "pairs ms" in a else f", {a['peak GB']} GB")   # (a cell of 6394a20)
        if b:
            line += f" | official {b['ms']:.0f} ms" if "ms" in b else f" | official {b['status']}"
        if a and b and "ms" in b:
            same = np.allclose(a["losses"], b["losses"], rtol=1e-9, atol=1e-9)
            line += f", {b['ms'] / a['ms']:.1f}x, " + ("same loss" if same else "LOSS DIFFERS")
        print(line)


def main():
    import _quiet
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if sys.argv[1:] == ["table"]:
        table(results)
        return
    methods = sys.argv[1:] or ["torch", "official"]
    module = os.environ.get("BM3D_MODULE")
    busy = 0
    for method in methods:
        if method == "official":                                   # the official cells run on the CPU for minutes: give
            import torch                                           # back the cache of the GPU cells (64 GB, 2026-12-13)
            torch.cuda.empty_cache()
        if method == "official" and not module:
            print("BM3D_MODULE not set: official cells skipped", flush=True)
            continue
        for name, kind, variant in RUNS[method]:
            key = f"{name}/{kind}/{variant}"
            if key in results:
                continue
            with _quiet.Others(int(_quiet.quota()) if method == "official" else 1) as load:
                out = ours(name, kind, variant) if method == "torch" else official(name, kind, module)
            if load.busy:
                busy += 1
                print(key, f"not kept: other processes used {load.cpus:.1f} CPUs meanwhile", flush=True)
                continue
            if load.cpus is not None:
                out["others cpus"] = round(load.cpus, 2)
            out["at"] = load.at
            other = results.get(f"{name}/{kind}/{'official' if method == 'torch' else 'torch'}")
            if variant in ("torch", "official") and other and "losses" in other and "losses" in out:
                out["same loss"] = bool(np.allclose(out["losses"], other["losses"], rtol=1e-9, atol=1e-9))
            results[key] = out
            json.dump(results, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
            os.replace(OUT + ".tmp", OUT)
            print(key, {k: v for k, v in out.items() if k != "losses"}, flush=True)
    if busy:
        print(f"{busy} cells not kept (other processes used the CPUs): run again", flush=True)
        sys.exit(_quiet.BUSY)


if __name__ == "__main__":
    main()
