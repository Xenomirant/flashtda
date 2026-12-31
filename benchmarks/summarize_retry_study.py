"""Combine the adaptive, padded control, parallel and compact experiments."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def summarize(root, out, replay=False):
    combined = {}
    rows = []
    stages = ["replay1", "replay2"] if replay else ["first1","first2","pad","second1","second2","compact1","compact2"]
    for stage in stages:
        report = json.loads((root/(stage+".json")).read_text())
        assert len(report["cases"]) == (14 if stage=="pad" else 22), stage
        combined[stage] = report
        for c in report["cases"]:
            name = c["case"]
            kind = "selector" if name.startswith("selector") else "stress" if name.startswith("stress") else "features"
            base = "pad3" if stage=="pad" else "base"
            for version, samples in c["ms"].items():
                assert len(samples) == report["runs"]
                if stage=="pad" and version=="base":
                    continue
                coord = c["coordinates"]
                threshold = 128 if c["dim"]==1 else 64
                rows.append(dict(stage=stage.rstrip("12"), dim=c["dim"], backend=c["backend"], case=name,
                                 kind=kind, version=version, runs=len(samples), median_ms=median(samples),
                                 baseline=base, speedup=median(c["ms"][base])/median(samples),
                                 max_coordinates=max(coord), matrices=len(coord),
                                 retried=sum(v>threshold for v in coord)))
    out.with_suffix(".json").write_text(json.dumps(combined,allow_nan=False)+"\n")
    with out.with_suffix(".csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for stage, variants in [("first",["adaptive"]),("pad",["pad2"]),("second",["p4","p8","p16"]),
                            ("compact",["adaptive","p16","compact"]), ("replay",["library"])]:
        for v in variants:
            subset = [r for r in rows if r["stage"]==stage and r["version"]==v]
            for case in ["features","stress-1","stress-4","stress-16","selector-16"]:
                ratios = [r["speedup"] for r in subset if case in (r["kind"],r["case"])]
                if ratios:
                    print(stage,v,case,*(f"{x:.3f}" for x in (min(ratios),median(ratios),max(ratios))))
    for r in rows:
        if r["stage"] in ("compact", "replay") and r["case"].startswith("stress") and r["version"] in ("base","compact","library"):
            print(r["dim"],r["backend"],r["case"],r["version"],round(r["median_ms"],3),round(r["speedup"],2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", action="store_true", help="summarize the library versus serial runs")
    args = parser.parse_args()
    summarize(args.root, args.out, args.replay)
