"""Aggregate the paired BF16 training and feature perturbation experiments."""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def training(record, modes):
    rows = record["runs"]
    if sorted((r["mode"], r["seed"]) for r in rows) != sorted(
            (m, s) for m in modes for s in (11, 29, 47)):
        raise ValueError("Expected all modes for seeds 11, 29, 47")
    for r in rows:
        if (len(r["history"]) != 320 or len(r["window_ms"]) != 40
                or any(len(h) != 4 or h[3] for h in r["history"])):
            raise ValueError("Incomplete run or unresolved H1 overflow")
    keys = ("accuracy", "knn5_overlap", "distance_corr", "top8_h1_rmse",
            "grad_norm_p95", "grad_norm_max", "mean_ms", "median_ms", "p95_ms")
    return {m: {k: mean(r[k] for r in rows if r["mode"] == m) for k in keys} for m in modes}


def sensitivity(record):
    out = {}
    for m, rows in record["metrics"].items():
        times = record["samples_ms"][m]
        if len(rows) != 60 or len(times) != 60:
            raise ValueError("Expected 60 paired batches")
        out[m] = {k: median(r[k] for r in rows) for k in rows[0]}
        out[m]["ms"] = median(times)
    return out


def collect(folder):
    history = ["cross_entropy", "unweighted_penalty", "parameter_grad_l2", "unresolved_overflows"]
    result = dict(history_columns=history, summary={}, raw={})
    for dataset in ("mnist", "cifar10"):
        for backend in ("torch", "jax"):
            key = f"{dataset}-{backend}"
            records = {}
            for group, prefix in (("training", ""), ("control", "control-"), ("sensitivity", "sens-")):
                r = json.loads((folder / f"{prefix}{key}.json").read_text())
                if (r["dataset"], r["backend"]) != (dataset, backend):
                    raise ValueError(key)
                records[group] = r
            result["raw"][key] = records
            main = training(records["training"], ("h1", "jitter_small", "dense", "lune", "cycles"))
            controls = training(records["control"], ("plain", "dense", "lune", "softnn"))
            feature = sensitivity(records["sensitivity"])
            result["summary"][key] = dict(mean_seed=main, mean_seed_control=controls,
                                          median_batch=feature,
                                          step_ratio=main["h1"]["median_ms"]/main["lune"]["median_ms"],
                                          sensitivity_ratio=feature["h1"]["relative_change"]/feature["lune"]["relative_change"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(collect(args.folder), allow_nan=False) + "\n")
