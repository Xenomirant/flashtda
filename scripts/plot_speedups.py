"""Regenerate the GitHub figures from synchronized timings, using only stdlib."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/results/assessment"
WHITE, MUTED, LINE = "#f1f5ff", "#b2c3dd", "#304360"
COLORS = ("#59e1c1", "#aaa3ff")


def speedup(times, base, method):
    a, b = times[base], times[method]
    if len(a) != 20 or len(b) != 20 or not all(0 < x < float("inf") for x in a+b):
        raise ValueError("expected 20 finite positive times per method")
    return median(a) / median(b)


def features():
    raw = json.loads((DATA / "endpoints.json").read_text())
    for run in raw["pool"]["isolated"]:
        assert run["workers"] == 12
        for case in run["cases"]:
            label = {"mnist": "MNIST", "cifar10": "CIFAR-10"}[case["dataset"]]
            row = f'H{run["dim"]}   {label}'
            for i, key in enumerate(("graph", "jax")):
                yield (case["clouds"], row, i), speedup(case["samples_ms"], "pool", key)


def retries():
    raw = json.loads((DATA / "parallel-replay.json").read_text())
    for run in raw.values():
        for case in run["cases"]:
            if case["case"].startswith("stress-"):
                count = int(case["case"].split("-")[1])
                row = f'H{case["dim"]}   {count} of 16'
                i = ("torch", "jax").index(case["backend"])
                yield ("Recovery", row, i), speedup(case["ms"], "base", "library")


def chart(title, subtitle, panels, rows, data, ticks, footer):
    parts = []
    width = 1080
    height = 182 + len(rows)*70
    def rect(x, y, w, h, color, radius=0):
        parts.append(f'<rect x="{x:g}" y="{y}" width="{w:g}" height="{h}" rx="{radius}" fill="{color}"/>')

    def text(x, y, value, size=17, color=WHITE, weight=400, anchor="start"):
        parts.append(f'<text x="{x:g}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}">{escape(str(value))}</text>')

    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans,Arial,sans-serif" role="img">')
    parts.append(f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>')
    rect(0, 0, width, height, "#0d192d", 16)
    text(30, 43, title, 28, weight=700)
    text(30, 76, subtitle, 18, MUTED)
    for i, label in enumerate(("PyTorch · CUDA Graph", "JAX · JIT")):
        x = 718 + 225*i
        rect(x, 29, 14, 14, COLORS[i], 3)
        text(x+22, 42, label, 16)
    for index, row in enumerate(rows):
        y = 151 + 70*index
        text(30, y+9, row, 18, weight=700)
        if index == len(rows)//2:
            rect(26, y-32, 1020, 1, LINE)
    span = 870/len(panels)
    for col, (key, heading) in enumerate(panels):
        x = 186 + span*col
        scale = (span-88)/ticks[-1]
        text(x, 111, heading, 17, WHITE, 700)
        for tick in ticks:
            pos = x+tick*scale
            rect(pos, 122, 1, len(rows)*70-6, LINE)
            text(pos, height-42, f"{tick}×", 14, MUTED, anchor="middle")
        for index, row in enumerate(rows):
            for i, color in enumerate(COLORS):
                value = data[key, row, i]
                if value > ticks[-1]:
                    raise ValueError("extend the plot scale")
                y = 134+index*70+i*23
                rect(x, y, value*scale, 16, color, 3)
                text(x+value*scale+8, y+14, f"{value:.1f}×", 16, color, 700)
    text(30, height-13, footer, 15, MUTED)
    return "\n".join(parts+["</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    plots = {
        "feature-speedups": chart(
            "BF16 feature loss and gradient", "Speedup over 12 giotto-ph CPU workers with GPU normalization and backward pass",
            [(16, "16 groups"), (128, "128 groups")],
            [f"H{d}   {name}" for d in (1, 2) for name in ("MNIST", "CIFAR-10")],
            dict(features()), [0, 10, 20, 30, 40, 50, 60],
            "Shared NVIDIA H100   /   20 shuffled batches per case   /   Ratio of median times   /   Model step excluded"),
        "recovery-speedups": chart(
            "Parallel overflow recovery", "Speedup over serial GPU recovery as more groups exceed the fast solver’s capacity",
            [("Recovery", "Stress groups per batch")],
            [f"H{d}   {n} of 16" for d in (1, 2) for n in (1, 4, 16)],
            dict(retries()), [0, 5, 10, 15, 20],
            "Shared NVIDIA H100   /   20 batches per case   /   BF16 loss and gradient   /   Two retries per stressed group"),
    }
    for name, content in plots.items():
        dest = ROOT / "docs/figures" / (name+".svg")
        if args.check:
            if dest.read_bytes() != content.encode():
                raise SystemExit(f"Stale {dest.name}. Run python scripts/plot_speedups.py")
        else:
            dest.write_bytes(content.encode())


if __name__ == "__main__":
    main()
