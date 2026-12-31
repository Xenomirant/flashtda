"""Validate the BF16 matrix study and produce a compact CSV plus complete JSON."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median, mean

import matrix_updates as methods


def collect(folder):
    def read(stem):
        return json.loads((folder / (stem+".json")).read_text())

    document = dict(history_columns=["cross_entropy", "auxiliary", "total_gradient_norm", "failures"],
                    hardware="shared H100, concurrent user workloads", training={}, sensitivity={},
                    summary=[], baselines=read("pool"), jax_replay=read("jaxpool"))
    rows = document["summary"]
    for dataset in ["mnist", "cifar10"]:
        for backend in ["torch", "jax"]:
            key = f"{dataset}-{backend}"
            sens = read("sens-"+key)
            assert sens["runs"] == 60 and sens["dataset"] == dataset and sens["backend"] == backend
            assert set(sens["metrics"]) == methods.MODES | {"h1"}
            for method, samples in sens["metrics"].items():
                assert len(samples) == len(sens["samples_ms"][method]) == 60
            document["sensitivity"][key] = sens
            for study in ("reference", "condition", "packed", "fast"):
                record = read(study+"-"+key)
                modes = getattr(methods, study.upper())
                assert record["dataset"] == dataset and record["backend"] == backend
                assert record["steps"] == 320 and record["batch"] == 1024 and record["weight"] == .5
                runs = record["runs"]
                assert len(runs) == 3*len(modes)
                assert all(len(r["window_ms"]) == 40 and len(r["history"]) == 320 and
                           all(len(h) == 4 and h[3] == 0 for h in r["history"]) for r in runs)
                document["training"][study+"-"+key] = record
                for method in modes:
                    trials = [r for r in runs if r["mode"] == method]
                    assert [r["seed"] for r in trials] == [11, 29, 47]
                    row = dict(study=study, dataset=dataset, backend=backend, method=method)
                    for k in ["median_ms", "mean_ms", "p95_ms", "accuracy", "top8_h1_rmse", "knn5_overlap",
                              "distance_corr", "grad_norm_p95", "grad_norm_max"]:
                        row[k] = mean(r[k] for r in trials)
                    row["precompute_ms"] = mean(record["cache_ms_per_step"]) if method in ("anchors", "refresh") else 0.
                    row["mean_plus_precompute_ms"] = row["mean_ms"] + row["precompute_ms"]
                    if method in sens["metrics"]:
                        for k in ["relative_change", "norm_ratio", "alignment_h1", "relative_to_h1"]:
                            row[k] = median(v[k] for v in sens["metrics"][method])
                        row["loss_gradient_ms"] = median(sens["samples_ms"][method])
                    rows.append(row)
    pool = document["baselines"]
    assert len(pool["cases"]) == 4 and pool["workers"] == 12 and pool["runs"] == 20
    assert {(c["dataset"], c["clouds"]) for c in pool["cases"]} == {
        (d, n) for d in ("mnist", "cifar10") for n in (16, 128)}
    for c in pool["cases"]:
        assert all(len(v) == pool["runs"] for v in (*c["samples_ms"].values(), *c["vs_pool"].values()))
    audit = document["jax_replay"]
    assert len(audit["cases"]) == 4 and audit["workers"] == 12
    for case in audit["cases"]:
        assert len(case["rows"]) == audit["runs"] == 20
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    doc = collect(args.folder)
    args.out.with_suffix(".json").write_text(json.dumps(doc, allow_nan=False)+"\n")
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in doc["summary"] for k in r)))
        table.writeheader()
        table.writerows(doc["summary"])
