"""Regenerate the GitHub figures from synchronized timings, using only stdlib."""
import argparse
from html import escape
import json
from math import isfinite
from pathlib import Path
from statistics import median
from typing import NamedTuple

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


CPU = ("giotto-ph", "GUDHI", "torch-topological")
GPU = ("PyTorch", "JAX")
METHODS = (*CPU, *GPU)
BATCHES = (128, 256, 512, 1024, 2048, 4096)


def library_cases(data):
    assert data["runs"] == 20 and data["workers"] == 12 and data["warmup"] == 5
    cases = {}
    for case in data["cases"]:
        assert case["points"] == 64 // case["dim"]
        samples = case["samples_ms"]
        assert set(samples) == set(METHODS)
        for method in METHODS:
            speedup(samples, "giotto-ph", method)
            checks = case["vs_giotto"][method]
            assert len(checks) == data["runs"]
            assert all(isfinite(q[k]) for q in checks for k in ("loss", "loss_abs", "grad_rel"))
        cases[case["dataset"], case["dim"], case["groups"]] = {
            k: median(samples[k]) for k in METHODS}
    assert len(cases) == len(data["cases"]) == 12
    return cases


def library_table(cases, dataset, dims=(1, 2), batches=(128, 256, 512)):
    lines = [
        "| Loss | Clouds | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for dim in dims:
        for n in batches:
            t = cases[dataset, dim, n]
            baseline = t["GUDHI"]
            row = [f"H{dim}", f"{n:,}"] + [f"{t[k]:.2f}" for k in CPU]
            row += [f"**{t[k]:.2f}** ({baseline/t[k]:.1f}×)" for k in GPU]
            lines.append("| "+" | ".join(row)+" |")
    return "\n".join(lines)


def library_csv(cases):
    lines = ["dataset,dim,groups,baseline,baseline_ms,flashtda_backend,flashtda_ms,time_saved_pct,speedup,throughput_gain_pct"]
    for (dataset, dim, n), t in sorted(cases.items()):
        for baseline in CPU:
            for backend in GPU:
                old, new = t[baseline], t[backend]
                lines.append(f"{dataset},{dim},{n},{baseline},{old:.6f},{backend},{new:.6f},"
                             f"{100*(1-new/old):.4f},{old/new:.4f},{100*(old/new-1):.4f}")
    return "\n".join(lines)+"\n"


class Palette(NamedTuple):
    background: str
    foreground: str
    accent: str
    muted: str
    border: str


# GitHub default background, foreground, success, muted text and border.
LIGHT = Palette("#ffffff", "#1f2328", "#1a7f37", "#59636e", "#d1d9e0")
DARK = Palette("#0d1117", "#f0f6fc", "#3fb950", "#9198a1", "#3d444d")


def picture(stem, alt):
    return (f'<picture>\n'
            f'  <source media="(prefers-color-scheme: dark)" srcset="{stem}-dark.svg">\n'
            f'  <source media="(prefers-color-scheme: light)" srcset="{stem}.svg">\n'
            f'  <img alt="{escape(alt)}" src="{stem}.svg">\n'
            '</picture>')


def highlight(sweep):
    peaks = {backend: max(t["GUDHI"] / t[backend] for t in sweep.values()) for backend in GPU}
    link = "docs/library-comparison.md#batch-scaling"
    alt = (f"Speedup and time per batch for {min(sweep):,} to {max(sweep):,} point clouds. "
           "See the benchmark table for all five methods.")
    return (f"Compute the topological loss **up to {peaks['JAX']:.0f}× faster in JAX and "
            f"{peaks['PyTorch']:.0f}× faster in PyTorch** compared with "
            f"[GUDHI CPU pairing]({link}).\n\n"
            f'<a href="{link}">\n' + picture("docs/figures/h1-benchmark", alt) + "\n</a>")


def scaling_chart(sweep, heading, peak, palette):
    """Linear speedups above the measured times, all aligned by batch."""
    columns = [(f"{n:,}", t) for n, t in sweep.items()]
    ink = palette.foreground
    colors = {"PyTorch": ink, "JAX": palette.accent}
    height = 486
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="{height}" '
        f'viewBox="0 0 1020 {height}" font-family="DejaVu Sans,Arial,sans-serif" role="img">',
        f'<title>{escape(heading)}</title>',
        '<desc>Each pair shows GUDHI median batch time divided by FlashTDA median batch time. Higher is better.</desc>',
        f'<rect width="100%" height="100%" fill="{palette.background}"/>',
    ]

    def text(x, y, label, size=17, color=ink, bold=False, anchor="middle"):
        parts.append(f'<text x="{x:g}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                     f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(label)}</text>')

    text(22, 34, heading, 22, bold=True, anchor="start")
    for x, key in zip((603, 837), GPU):
        parts.append(f'<rect x="{x}" y="19" width="16" height="16" fill="{colors[key]}"/>')
        text(x+24, 33, f"FlashTDA {key}", 17, bold=True, anchor="start")

    centers = [202 + (i+0.5)*804/len(columns) for i in range(len(columns))]
    tick = max(5, 5 * round(peak/20))
    scale = 212 / peak
    for i in range(0, int(peak)+1, tick):
        y = 281 - i*scale
        style = f'stroke="{palette.border}" stroke-dasharray="5 5"' if i else f'stroke="{palette.muted}"'
        parts.append(f'<path d="M202 {y:.2f}H1006" {style}/>')
        text(187, y+6, f"{i}×", 16, anchor="end")

    text(24, 165, "Speedup", 19, bold=True, anchor="start")
    text(24, 189, "vs GUDHI", 18, anchor="start")
    text(24, 311, "Clouds per batch", 17, bold=True, anchor="start")
    for x, (label, t) in zip(centers, columns):
        text(x, 311, label, 18, bold=True)
        for key, offset in zip(GPU, (-28, 28)):
            ratio = t["GUDHI"]/t[key]
            h = ratio*scale
            parts.append(f'<rect x="{x+offset-24:g}" y="{281-h:.2f}" width="48" height="{h:.2f}" fill="{colors[key]}"/>')
            parts.append(f'<rect x="{x+offset-26:g}" y="{257-h:.2f}" width="52" height="19" fill="{palette.background}"/>')
            text(x+offset, 272-h, f"{ratio:.0f}×", 16, colors[key], True)

    parts.append(f'<path d="M22 325H1006" stroke="{palette.border}"/>')
    for i, key in enumerate(("torch-topological", "giotto-ph", "GUDHI", *GPU)):
        y = 353 + 28*i
        label = f"FlashTDA {key}" if key in GPU else key
        color = colors.get(key, ink)
        text(24, y, label, 17, color, key in GPU, "start")
        for x, (_, t) in zip(centers, columns):
            text(x, y, f"{t[key]:.2f} ms", 16, color, key in GPU)
    return "\n".join(parts+["</svg>", ""])


def numerical_table(data):
    count = len(data["cases"]) * data["runs"]
    rows = [f"Maximum differences from giotto-ph across {count} timed batches per method.", "",
            "| Method | Absolute loss difference | Relative gradient L2 difference |",
            "|:--|--:|--:|"]
    for method in (*CPU[1:], *GPU):
        checks = [q for c in data["cases"] for q in c["vs_giotto"][method]]
        absolute = max(q["loss_abs"] for q in checks)
        relative = max(q["grad_rel"] for q in checks)
        rows.append(f"| {method} | {absolute:.3g} | {100*relative:.4g}% |")
    return rows


def library_report(cases, scaling, original, extended):
    rows = [
        "# Topological loss benchmarks", "",
        "We report median wall time in **milliseconds per batch** for the BF16 loss and student gradient. "
        "Speedups divide GUDHI time by FlashTDA time before rounding. We keep GUDHI as the baseline even when giotto-ph is faster.", "",
        "## Batch scaling", "",
        "Each cloud contains 64 aligned points. We vary the number of clouds processed together, "
        "from 128 to 4,096 (8,192 to 262,144 point positions). The README shows the MNIST run. "
        "Both runs use the loop loss (H1). The two datasets were timed separately.", "",
        "### MNIST features", "", picture("figures/h1-benchmark", "MNIST batch scaling"), "",
        "<details><summary>Show table and speedups to one decimal place</summary>", "",
        library_table(scaling, "mnist", (1,), BATCHES), "", "</details>", "",
        "### CIFAR-10 features", "", picture("figures/library-wall", "CIFAR-10 batch scaling"), "",
        "<details><summary>Show table and speedups to one decimal place</summary>", "",
        library_table(scaling, "cifar10", (1,), BATCHES), "", "</details>", "",
        "[Scaling comparisons](../benchmarks/results/assessment/library-scaling.csv) · [Raw scaling runs](../benchmarks/results/assessment/library-scaling.json)", "",
        "## H1 and H2 comparison", "",
        "These earlier runs compare loops (H1, 64 points per cloud) and cavities (H2, 32 points per cloud). "
        "Shared GPU load varies between runs. Compare methods within each row.", "",
        "### CIFAR-10", "", library_table(cases, "cifar10"), "",
        "### MNIST", "", library_table(cases, "mnist"), "",
        "[All pairwise comparisons](../benchmarks/results/assessment/library-wall.csv) · [Raw times and numerical checks](../benchmarks/results/assessment/library-wall.json)",
        "",
        "## Method",
        "",
        "All five routes compute the same feature loss and BF16 student gradient. Each external route uses 12 persistent single-threaded CPU workers for persistence pairing. PyTorch runs the same GPU normalization and backward calculation for all three. The timers include CPU transfers, endpoint mapping and synchronization.",
        "",
        "- **giotto-ph 0.2.4** returns the generators directly.",
        "- **GUDHI 3.13.0** runs RipsPersistence over F₂. A stable rank for each edge identifies its endpoints even when lengths tie. The original distances determine the loss.",
        "- **torch-topological 0.1.9** uses its VietorisRipsComplex layer, which calls giotto-ph internally.",
        "- **FlashTDA 0.1.0** uses its released CUDA wheels with PyTorch 2.16.0 CUDA Graph replay or JAX 0.12.2 JIT.",
        "",
        "The [benchmark](../benchmarks/bench_library_wall.py) rotates method order over 20 timed batches after five warmups on a shared H100. It excludes model execution, input preparation, compilation and graph capture. Each dataset has 4,096 aligned examples. Independent shuffles reuse examples across groups to reach larger batch sizes. The larger batches measure computational cost with repeated examples.",
        "",
        "## Numerical checks",
        "",
    ]
    rows += ["### Batch scaling", ""] + numerical_table(extended)
    if all(c["vs_giotto"]["PyTorch"] == c["vs_giotto"]["GUDHI"] for c in extended["cases"]):
        rows += ["", "PyTorch and GUDHI recorded identical losses and identical gradient error norms "
                 "relative to giotto-ph on every timed batch. Matching norms alone do not establish elementwise equality."]
    rows += ["", "### Earlier H1 and H2 runs", ""] + numerical_table(original)
    rows += ["", "Two 512-group MNIST batches had exact ties where giotto-ph chose a different edge from FlashTDA PyTorch. Replaying giotto-ph with stable ranks matched the CUDA endpoints on both affected matrices. The largest JAX difference occurred on MNIST H2 at 256 groups. FP32 rounding near ties can change the selected edges. See [numerical limits](endpoint-kernels.md#one-near-tie-changed-a-gradient).",
             "", "## Reproduce", "",
             "Use the [released wheels](deployment.md#install-from-github) with Python 3.12 and the [plain classifier feature files](promotion.md#reproduction). Run from the checkout with GPU-enabled PyTorch and JAX.",
             "", "```sh",
             "python -m pip install giotto-ph==0.2.4 gudhi==3.13.0 torch-topological==0.1.9 scikit-learn",
             "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
             "export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0",
             "python -I benchmarks/bench_library_wall.py results/cifar10.npz results/mnist.npz --out results/library-wall.json",
             "python -I benchmarks/bench_library_wall.py results/mnist.npz results/cifar10.npz --dims 1 --groups 128 256 512 1024 2048 4096 --out results/library-scaling.json",
             "```"]
    return "\n".join(rows)+"\n"


def report(cases):
    rows = [
        "# Wall time and speedup", "",
        "For the current release, see the [large-batch library comparison](library-comparison.md). The tables below cover earlier kernel benchmarks.",
        "", picture("figures/feature-speedups", "Feature loss and gradient speedups at 128 groups"),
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


def chart(title, baseline, groups, maximum, tick, palette):
    """One shared zero-based axis, with PyTorch first in every pair."""
    width, left, right, bottom = 960, 68, 938, 326
    colors = (palette.foreground, palette.accent)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="376" viewBox="0 0 {width} 376" '
        f'font-family="DejaVu Sans,Arial,sans-serif" fill="{palette.foreground}" role="img">',
        f'<title>{escape(title)}</title><desc>Speedup over {escape(baseline)} on a shared NVIDIA H100.</desc>',
        f'<rect width="100%" height="100%" fill="{palette.background}"/>',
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
        bar(left, y, right-left, 1, palette.border if n else palette.muted)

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
            bar(center+offset, y-21, w, 20, palette.background)
            text(center+offset+w/2, y-7, f"{ratio:.1f}", 16)
    return "\n".join(parts+["</svg>", ""])


def feature_chart(cases, palette):
    groups = []
    for dim in (1, 2):
        for name in ("MNIST", "CIFAR-10"):
            times = cases[128, dim, name]
            ratios = [speedup(times, "pool", key) for key in ("graph", "jax")]
            groups.append((f"H{dim} · {name}", ratios))
    return chart("BF16 loss and gradient on H100 · 128 groups", "giotto-ph (12 workers)", groups, 60, 10, palette)


def recovery_chart(palette):
    raw = json.loads((DATA / "parallel-replay.json").read_text())
    timings = {(c["dim"], c["case"], c["backend"]): c["ms"]
               for run in raw.values() for c in run["cases"]}
    groups = []
    for dim in (1, 2):
        for n in (1, 4, 16):
            ratios = [speedup(timings[dim, f"stress-{n}", backend], "base", "library")
                      for backend in ("torch", "jax")]
            groups.append((f"H{dim} · {n}/16", ratios))
    return chart("BF16 loss and gradient on H100 · groups requiring recovery", "serial GPU recovery", groups, 20, 5, palette)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cases = feature_cases()
    original = json.loads((DATA / "library-wall.json").read_text())
    extended = json.loads((DATA / "library-scaling.json").read_text())
    wall = library_cases(original)
    scaling = library_cases(extended)
    mnist = {n: scaling["mnist", 1, n] for n in BATCHES}
    cifar = {n: scaling["cifar10", 1, n] for n in BATCHES}
    # Use the same linear axis for the two datasets.
    peak = max(t["GUDHI"]/t[k] for t in scaling.values() for k in GPU)
    plots = {
        "library-comparison.md": library_report(wall, scaling, original, extended),
        "timings.md": report(cases),
    }
    for suffix, palette in (("", LIGHT), ("-dark", DARK)):
        plots[f"figures/h1-benchmark{suffix}.svg"] = scaling_chart(
            mnist, "Topological loss in BF16 training", peak, palette)
        plots[f"figures/library-wall{suffix}.svg"] = scaling_chart(
            cifar, "Topological loss on CIFAR-10 features", peak, palette)
        plots[f"figures/feature-speedups{suffix}.svg"] = feature_chart(cases, palette)
        plots[f"figures/recovery-speedups{suffix}.svg"] = recovery_chart(palette)
    readme = ROOT / "README.md"
    before, section = readme.read_text(encoding="utf-8").split("<!-- highlight -->")
    _, after = section.split("<!-- /highlight -->")
    outputs = {ROOT / "docs" / name: content for name, content in plots.items()}
    outputs[DATA / "library-wall.csv"] = library_csv(wall)
    outputs[DATA / "library-scaling.csv"] = library_csv(scaling)
    outputs[readme] = before+"<!-- highlight -->\n"+highlight(mnist)+"\n<!-- /highlight -->"+after
    for dest, content in outputs.items():
        if args.check:
            if dest.read_bytes() != content.encode():
                raise SystemExit(f"Stale {dest.name}. Run python scripts/plot_speedups.py")
        else:
            dest.write_bytes(content.encode())


if __name__ == "__main__":
    main()
