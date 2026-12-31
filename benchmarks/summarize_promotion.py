"""Combine the two training studies, sensitivity samples and CPU comparisons."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def summarize(folder):
    train, noise, pools, rows = {}, {}, {}, []

    def read(name):
        return json.loads((folder / (name+".json")).read_text())

    for data in ("mnist", "cifar10"):
        for backend in ("torch", "jax"):
            name = f"{data}-{backend}"
            for study in ("promotion", "window"):
                source = read(("window-" if study == "window" else "")+name)
                train[study+"-"+name] = source
                for mode in dict.fromkeys(r["mode"] for r in source["runs"]):
                    runs = [r for r in source["runs"] if r["mode"] == mode]
                    row = dict(study=study, dataset=data, backend=backend, mode=mode)
                    for key in ("median_ms", "mean_ms", "p95_ms", "accuracy", "top8_h1_rmse",
                                "knn5_overlap", "distance_corr", "grad_norm_p95"):
                        row[key] = mean(r[key] for r in runs)
                    cached = mode in ("fixed", "periodic", "drift", "adaptive", "uniform", "all_student")
                    row["cache_ms"] = mean(source["cache_ms_per_step"]) if cached else 0.
                    row["mean_plus_cache_ms"] = row["mean_ms"] + row["cache_ms"]
                    rows.append(row)
            sample = noise[name] = read("noise-"+name)
            for mode, metrics in sample["metrics"].items():
                rows.append(dict(study="noise", dataset=data, backend=backend, mode=mode,
                                 **{k: median(v[k] for v in metrics)
                                    for k in ("relative_change", "norm_ratio", "alignment_h1")}))
    for dim, name in [(1, "shipped"), (2, "pool2")]:
        pool = pools[dim] = read(name)
        for case in pool["cases"]:
            times = case["samples_ms"]
            for method, values in times.items():
                checks = case["vs_pool"][method]
                rows.append(dict(study=f"H{dim}", dataset=case["dataset"], backend=method,
                                 clouds=case["clouds"], median_ms=median(values),
                                 speedup=median(times["pool"])/median(values),
                                 max_gradient_error=max(v["grad_rel"] for v in checks),
                                 max_value_error=max(v["abs_error"] for v in checks)))
    return dict(training=train, noise=noise, comparison=pools, summary=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.folder)
    args.out.with_suffix(".json").write_text(json.dumps(report, allow_nan=False)+"\n")
    with args.out.with_suffix(".csv").open("w", newline="") as stream:
        rows = report["summary"]
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)
