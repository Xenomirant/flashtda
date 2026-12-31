"""Combine endpoint timing studies without pooling different contention conditions."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def summarize(folder):
    def read(name):
        return json.loads((folder / (name+".json")).read_text())

    report = dict(paired=read("paired"), stress=read("str"), pool={}, summary=[])
    report["jax_replay"] = [read(f"jax{dim}") for dim in (1, 2) if (folder/f"jax{dim}.json").exists()]
    rows = report["summary"]
    for study in ("isolated", "final"):
        comparison = report["pool"][study] = []
        for dim in (1, 2):
            path = folder / f"{study}{dim}.json"
            if study == "final" and not path.exists():
                continue
            pool = read(path.stem)
            comparison.append(pool)
            for case in pool["cases"]:
                times = case["samples_ms"]
                for method, samples in times.items():
                    checks = case["vs_pool"][method]
                    rows.append(dict(study=study, dataset=case["dataset"], dim=dim, clouds=case["clouds"],
                                     method=method, median_ms=median(samples), baseline_ms=median(times["pool"]),
                                     speedup=median(times["pool"])/median(samples),
                                     max_gradient_error=max(r["grad_rel"] for r in checks),
                                     max_value_error=max(r["abs_error"] for r in checks)))
    for case in report["paired"]["cases"]:
        for name, times in case["samples_ms"].items():
            old, new = median(times["before"]), median(times["after"])
            rows.append(dict(study="paired", dataset=case["dataset"], dim=case["dim"], clouds=case["clouds"],
                             method=name, median_ms=new, baseline_ms=old, speedup=old/new,
                             latency_reduction=1-new/old))
    for case in report["stress"]:
        rows.append(dict(study="stress", dim=case["dim"], clouds=case["clouds"], wide=case["wide"],
                         method=case["backend"], median_ms=median(case["ms"])))
    return report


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
