"""Regenerate the GitHub figures from synchronized timings, using only stdlib."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/results/assessment"


def speedup(times, base, method):
    a, b = times[base], times[method]
    if len(a) != 20 or len(b) != 20 or not all(0 < x < float("inf") for x in a+b):
        raise ValueError("expected 20 finite positive times per method")
    return median(a) / median(b)


def feature_cases():
    raw = json.loads((DATA / "endpoints.json").read_text())
    cases = {}
    for run in raw["pool"]["isolated"]:
        assert run["workers"] == 12
        for case in run["cases"]:
            label = {"mnist": "MNIST", "cifar10": "CIFAR-10"}[case["dataset"]]
            cases[case["clouds"], run["dim"], label] = case["samples_ms"]
    assert len(cases) == 12
    return cases


def overview_table(cases):
    # The quick-start shape is 16 groups of 64 points.
    times = cases[16, 1, "MNIST"]
    rows = [
        "| Execution | giotto-ph | FlashTDA | Time saved | Speedup | Throughput gain |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for label, method in [("PyTorch eager", "torch"), ("PyTorch CUDA Graph", "graph"), ("JAX JIT", "jax")]:
        ratio = speedup(times, "pool", method)
        rows.append(f'| {label} | {median(times["pool"]):.3f} ms | **{median(times[method]):.3f} ms** | '
                    f'{100-100/ratio:.1f}% | **{ratio:.1f}×** | {100*(ratio-1):+,.0f}% |')
    return "\n".join(rows)


def report(cases):
    rows = [
        "# Wall time and speedup",
        "",
        "**One batch includes the BF16 feature loss and student gradient.** Times are synchronized wall-clock medians after four warmups, with 20 measured batches per case on shared NVIDIA H100s. Model training and compilation are excluded.",
        "",
        "We divide baseline time by FlashTDA time for the speedup factor. **Time saved** is the percentage of baseline time removed. **Throughput gain** is the percentage increase in batches per second implied by the same timings. Halving the time saves 50% and increases throughput by 100%. We compute ratios before rounding.",
        "",
        "[128 groups](#128-groups) · [16 groups](#16-groups) · [8 groups](#8-groups) · [Overflow stress test](#overflow-stress-test)",
        "",
        "The [baseline](endpoint-kernels.md#comparison-with-prior-software) uses a resident pool of 12 giotto-ph workers for pairing, including transfers. Both routes use GPU normalization and backward computation. H1 uses 64 points per group and H2 uses 32. These measurements predate the parallel retry change. [Raw samples](../benchmarks/results/assessment/endpoints.json).",
    ]

    def add(label, t, base, method):
        ratio = speedup(t, base, method)
        rows.append(f"| {label} | {median(t[base]):.3f} | **{median(t[method]):.3f}** | "
                    f"{100-100/ratio:.1f}% | **{ratio:.1f}×** | {100*(ratio-1):+,.0f}% |")

    def header(label, base, method):
        rows.extend(["", f"| {label} | {base} (ms) | {method} (ms) | Time saved | Speedup | Throughput gain |",
                     "|:--|--:|--:|--:|--:|--:|"])

    for groups in (128, 16, 8):
        rows.extend(["", f"## {groups} groups"])
        for mode, method in [("PyTorch CUDA Graph", "graph"), ("JAX JIT", "jax"), ("PyTorch eager", "torch")]:
            rows.extend(["", f"### {mode}"])
            header("Loss and features", "giotto-ph", "FlashTDA")
            for dim in (1, 2):
                for name in ("MNIST", "CIFAR-10"):
                    add(f"H{dim} · {name}", cases[groups, dim, name], "pool", method)
    rows.extend(["", "## Overflow stress test", "",
                 "The baseline changes here to the previous **serial GPU retry** on the same synthetic inputs. Each stressed group triggers two retries. These gains apply to [recovery-heavy batches](retry-study.md) and cannot be multiplied by the giotto-ph speedups. [Raw samples](../benchmarks/results/assessment/parallel-replay.json)."])
    raw = json.loads((DATA / "parallel-replay.json").read_text())
    for mode, backend in [("PyTorch CUDA Graph", "torch"), ("JAX JIT", "jax")]:
        rows.extend(["", f"### {mode}"])
        header("Loss and stressed groups", "Serial", "Parallel")
        for run in raw.values():
            for c in run["cases"]:
                if c["backend"] == backend and c["case"].startswith("stress-"):
                    add(f'H{c["dim"]} · {c["case"][7:]} of 16', c["ms"], "base", "library")
    return "\n".join(rows)+"\n"


def chart(title, baseline, groups, maximum, tick):
    """One shared zero-based axis, with PyTorch first in every pair."""
    width, left, right, bottom = 960, 68, 938, 326
    colors = ("#245886", "#80b5dc")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="376" viewBox="0 0 {width} 376" '
        'font-family="DejaVu Sans,Arial,sans-serif" fill="#222" role="img">',
        f'<title>{escape(title)}</title><desc>Speedup over {escape(baseline)} on a shared NVIDIA H100.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, label, size=17, anchor="middle"):
        parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}">{escape(label)}</text>')

    def bar(x, y, w, h, color):
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w}" height="{h:.2f}" fill="{color}"/>')

    text(width/2, 30, title, 22)
    text(left, 66, f"Speedup over {baseline}", 17, "start")
    for x, color, label in zip((602, 835), colors, ("PyTorch CUDA Graph", "JAX JIT")):
        bar(x, 52, 16, 14, color)
        text(x+24, 65, label, 17, "start")

    scale = (bottom-88)/maximum
    for n in range(0, maximum+1, tick):
        y = bottom-n*scale
        text(left-12, y+6, f"{n}×", 16, "end")
        bar(left, y, right-left, 1, "#ddd" if n else "#777")

    step = (right-left)/len(groups)
    w = min(64, int(step*.34))
    for i, (label, ratios) in enumerate(groups):
        center = left+(i+.5)*step
        text(center, bottom+31, label, 17)
        for offset, color, ratio in zip((-w-2, 2), colors, ratios, strict=True):
            if not 0 < ratio <= maximum:
                raise ValueError(f"Check axis scale for {label}")
            y = bottom-ratio*scale
            bar(center+offset, y, w, bottom-y, color)
            bar(center+offset, y-21, w, 20, "white")
            text(center+offset+w/2, y-7, f"{ratio:.1f}", 16)
    return "\n".join(parts+["</svg>", ""])


def feature_chart(cases):
    groups = []
    for dim in (1, 2):
        for name in ("MNIST", "CIFAR-10"):
            times = cases[128, dim, name]
            ratios = [speedup(times, "pool", key) for key in ("graph", "jax")]
            groups.append((f"H{dim} · {name}", ratios))
    return chart("BF16 loss and gradient on H100 · 128 groups", "giotto-ph (12 workers)", groups, 60, 10)


def recovery_chart():
    raw = json.loads((DATA / "parallel-replay.json").read_text())
    timings = {(c["dim"], c["case"], c["backend"]): c["ms"]
               for run in raw.values() for c in run["cases"]}
    groups = []
    for dim in (1, 2):
        for n in (1, 4, 16):
            ratios = [speedup(timings[dim, f"stress-{n}", backend], "base", "library")
                      for backend in ("torch", "jax")]
            groups.append((f"H{dim} · {n}/16", ratios))
    return chart("BF16 loss and gradient on H100 · groups requiring recovery", "serial GPU recovery", groups, 20, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cases = feature_cases()
    plots = {
        "timings.md": report(cases),
        "figures/feature-speedups.svg": feature_chart(cases),
        "figures/recovery-speedups.svg": recovery_chart(),
    }
    readme = ROOT / "README.md"
    before, tables = readme.read_text(encoding="utf-8").split("<!-- timing-table -->")
    _, after = tables.split("<!-- /timing-table -->")
    outputs = {ROOT / "docs" / name: content for name, content in plots.items()}
    outputs[readme] = before+"<!-- timing-table -->\n"+overview_table(cases)+"\n<!-- /timing-table -->"+after
    for dest, content in outputs.items():
        if args.check:
            if dest.read_bytes() != content.encode():
                raise SystemExit(f"Stale {dest.name}. Run python scripts/plot_speedups.py")
        else:
            dest.write_bytes(content.encode())


if __name__ == "__main__":
    main()
