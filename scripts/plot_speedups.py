"""Regenerate the GitHub figures from synchronized timings, using only stdlib."""
import argparse
from html import escape
import json
from math import isfinite, log10
from pathlib import Path
from statistics import median
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/results/assessment"


def speedup(times, base, method, runs=20):
    a, b = times[base], times[method]
    if len(a) != runs or len(b) != runs or not all(0 < x < float("inf") for x in a+b):
        raise ValueError(f"expected {runs} finite positive times per method")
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
RPP_BATCHES = (8, 32, 128, 512, 1024, 4096)


def library_cases(data, *, ripserpp=False):
    methods = (*METHODS, "Ripser++") if ripserpp else METHODS
    runs = 4 * len(methods)
    assert data["runs"] == runs and data["workers"] == 12 and data["warmup"] == len(methods)
    if ripserpp:
        assert data["versions"]["ripserplusplus"] == "1.1.3"
        assert data["ripserpp_reference"] == "GUDHI: exact loss and elementwise gradient"
    cases = {}
    for case in data["cases"]:
        assert case["points"] == 64 // case["dim"]
        samples = case["samples_ms"]
        assert set(samples) == set(methods)
        if ripserpp:
            assert case["vs_giotto"]["GUDHI"] == case["vs_giotto"]["Ripser++"]
        for method in methods:
            speedup(samples, "giotto-ph", method, runs)
            checks = case["vs_giotto"][method]
            assert len(checks) == data["runs"]
            assert all(isfinite(q[k]) for q in checks for k in ("loss", "loss_abs", "grad_rel"))
        cases[case["dataset"], case["dim"], case["groups"]] = {
            k: median(samples[k]) for k in methods}
    assert len(cases) == len(data["cases"]) == (len(RPP_BATCHES) if ripserpp else 12)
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


def library_csv(cases, baselines=CPU):
    lines = ["dataset,dim,groups,baseline,baseline_ms,flashtda_backend,flashtda_ms,time_saved_pct,speedup,throughput_gain_pct"]
    for (dataset, dim, n), t in sorted(cases.items()):
        for baseline in baselines:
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
    link = "docs/library-comparison.md#gpu-comparison"
    t = sweep[max(sweep)]
    alt = (f"Median wall time for {min(sweep):,} to {max(sweep):,} point clouds on a log scale. "
           f"At {max(sweep):,} clouds Ripser++ took {t['Ripser++']:,.2f} ms, GUDHI {t['GUDHI']:.2f} ms, "
           f"FlashTDA PyTorch {t['PyTorch']:.2f} ms and FlashTDA JAX {t['JAX']:.2f} ms.")
    chart = picture("docs/figures/gpu-comparison", alt)
    return (f"On batches of 64-point clouds, the loop loss and gradient ran "
            f"**up to {peaks['JAX']:.0f}× faster in JAX and {peaks['PyTorch']:.0f}× in PyTorch** "
            f"than the same loss with [GUDHI CPU pairing]({link}).\n\n"
            f'<a href="{link}">\n{chart}\n</a>\n\n'
            f"On an NVIDIA H100, a batch of {max(sweep):,} BF16 clouds took "
            f"**{t['JAX']:.2f} ms in JAX** and **{t['PyTorch']:.2f} ms in PyTorch**, "
            f"compared with {t['GUDHI']:.2f} ms using GUDHI. "
            f"[Full benchmark results]({link})")


def scaling_chart(sweep, heading, palette):
    """Wall time on a common log scale within each comparison."""
    ink, muted = palette.foreground, palette.muted
    columns = list(sweep.items())
    with_rpp = "Ripser++" in columns[0][1]
    width = 1180 if with_rpp else 1100
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="426" '
        f'viewBox="0 0 {width} 426" font-family="Georgia,Times New Roman,DejaVu Serif,serif" '
        f'fill="{ink}" role="img">',
        f'<title>{escape(heading)} · milliseconds per batch</title>',
        '<desc>Median time per batch. Logarithmic time scale. Lower is better.</desc>',
        f'<rect width="100%" height="100%" fill="{palette.background}"/>',
    ]

    def text(x, y, label, size=17, color=ink, anchor="middle"):
        parts.append(f'<text x="{x:g}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                     f'text-anchor="{anchor}">{escape(label)}</text>')

    def rect(x, y, w, h, color, outline=False):
        paint = (f'fill="{palette.background}" stroke="{color}" stroke-width="1.5"'
                 if outline else f'fill="{color}"')
        parts.append(f'<rect x="{x:g}" y="{y:.2f}" width="{w}" height="{h:.2f}" {paint}/>')

    left, right, bottom = (94 if with_rpp else 78), width-12, 358
    centers = [left+(i+.5)*(right-left)/len(columns) for i in range(len(columns))]
    text(16, 29, "Wall time per batch (ms)", 22, anchor="start")
    text(16, 54, "Log scale · lower is better", 16, muted, "start")
    ticks = ["0.1", "1", "10", "100", "1,000"]
    if with_rpp:
        ticks.extend(["10,000", "100,000"])
    scale = 272 / (len(ticks) - 1)
    for j, tick in enumerate(ticks):
        y = bottom - j*scale
        text(left-12, y+6, tick, 17, muted, "end")
        style = ' stroke-dasharray="4 6"' if j else ""
        parts.append(f'<path d="M{left} {y:g}H{right}" stroke="{palette.border}"{style}/>')
    series = [("GUDHI", muted, width-548), ("PyTorch", ink, width-412), ("JAX", palette.accent, width-186)]
    if with_rpp:
        series.insert(0, ("Ripser++", muted, width-820))
    spacing = 50
    for index, (key, color, lx) in enumerate(series):
        label = f"FlashTDA {key}" if key in GPU else key
        if key == "Ripser++":
            label += " (GPU + CPU)"
        dx = spacing * (index - (len(series)-1)/2)
        rect(lx, 20, 12, 12, color, key == "Ripser++")
        text(lx+20, 32, label, 18, anchor="start")
        for x, (_, t) in zip(centers, columns):
            h = scale * (1 + log10(t[key]))
            if not 0 < h <= 272:
                raise ValueError(f"Wall time outside plotted range for {key}")
            rect(x+dx-11, bottom-h, 22, h, color, key == "Ripser++")
            pad = 44 if key == "Ripser++" else 31
            rect(x+dx-pad, bottom-h-24, 2*pad, 18, palette.background)
            text(x+dx, bottom-h-9, f"{t[key]:,.2f}", 16, color)
    for x, (n, _) in zip(centers, columns):
        text(x, 384, f"{n:,}", 18)
    text((left+right)/2, 416, "Point clouds per batch", 18)
    return "\n".join(parts+["</svg>", ""])


def numerical_table(data):
    count = len(data["cases"]) * data["runs"]
    rows = [f"Maximum differences from giotto-ph across {count} timed batches per method.", "",
            "| Method | Absolute loss difference | Relative gradient L2 difference |",
            "|:--|--:|--:|"]
    for method in data["cases"][0]["samples_ms"]:
        if method == "giotto-ph":
            continue
        checks = [q for c in data["cases"] for q in c["vs_giotto"][method]]
        absolute = max(q["loss_abs"] for q in checks)
        relative = max(q["grad_rel"] for q in checks)
        rows.append(f"| {method} | {absolute:.3g} | {100*relative:.4g}% |")
    return rows


def single_cloud_report():
    """Keep the historical diagram benchmark separate from training timings."""
    raw = json.loads((DATA.parent / "kernels.json").read_text())
    rows = [
        "## One cloud at a time", "",
        "A batch of 4,096 clouds with 64 points each keeps the 4,096 groups independent. "
        "A single cloud with 4,096 points lets every point connect to every other point. "
        "Use [`bars.cloud_bars`](api-guide.md#choosing-a-filtration) for the latter. "
        "The specialized H1 training loss accepts up to 64 points per cloud.", "",
        "These [archived measurements](../benchmarks/results/kernels.json) time H1 diagrams on "
        "individual FP32 clouds without gradients. Each number is the best wall time in **milliseconds** "
        "after warmup, with up to three runs. The [driver](../benchmarks/bench_kernels.py) starts "
        "with device tensors for FlashTDA and host arrays for Ripser++. The positive bar counts "
        "agreed across all three methods. These measurements predate the current release.", "",
        "<details><summary>Compare 256 to 8,192 points per cloud</summary>", "",
        "| Input | Points | Ripser++ | FlashTDA PyTorch | FlashTDA JAX | Positive bars |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for kind, label in (("gauss16", "16D Gaussian"), ("sphere", "Noisy sphere"), ("square", "Unit square")):
        for n in (256, 512, 1024, 2048, 4096, 8192):
            cells = [raw[f"single/{kind}/H1/1x{n}/{method}"] for method in ("ripser++", "torch", "jax")]
            assert all(c["status"] == "ok" and c["bars"] == cells[0]["bars"] for c in cells)
            times = " | ".join(f"{c['ms']:,.2f}" for c in cells)
            rows.append(f"| {label} | {n:,} | {times} | {cells[0]['bars']:,} |")
    return rows + ["", "</details>", ""]


def gpu_report(sweep):
    rows = [
        "For Ascend 910C timings against Ripser CPU pairing and the PyTorch tensor path on the NPU, see the [Ascend benchmark report](ascend.md#modelmate-results).",
        "",
        "## GPU comparison", "",
        "We compared FlashTDA with [Ripser++](https://github.com/simonzhang00/ripser-plusplus) on the same H100. "
        "All methods compute the loop loss and gradient on the same BF16 MNIST features, with 64 points per cloud. "
        "The graph shows five batch sizes. The table includes the 32-cloud run as well. The 4,096-cloud case ran separately after an interruption, with the same inputs, settings and warmup count.", "",
        picture("figures/gpu-comparison", "Median batch times with Ripser++, GUDHI and FlashTDA"), "",
        "The times below are in milliseconds. Multiples in this table use **Ripser++** as the baseline. "
        "The README headline uses **GUDHI**.", "",
        "| Clouds | Ripser++ | GUDHI | giotto-ph | torch-topological | FlashTDA PyTorch | FlashTDA JAX |",
        "|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for n, t in sweep.items():
        values = [f"{t[k]:,.2f}" for k in ("Ripser++", "GUDHI", "giotto-ph", "torch-topological")]
        values += [f"**{t[k]:.2f}** ({t['Ripser++']/t[k]:,.0f}×)" for k in GPU]
        rows.append(f"| {n:,} | " + " | ".join(values) + " |")
    rows += [
        "", "**Why the gap?** Ripser++ uses both GPU and CPU computation. Its Python API processes "
        "one distance matrix per call. We run 12 persistent workers on one GPU. With a teacher and student, "
        "a batch of 128 clouds requires 256 calls. FlashTDA processes both sets in a batch and counts "
        "the selected edges directly. The results apply to 64-point clouds. [Increasing points per cloud](#one-cloud-at-a-time) changes the workload.", "",
        "We pass packed lower triangles of stable edge ranks to Ripser++ and map returned barcodes "
        "to edges before applying the same differentiable PyTorch loss as GUDHI. The timer includes transfers, "
        "API calls, mapping, backward computation and synchronization. The adapter supplies the gradient. "
        "Ripser++ itself returns barcodes.", "",
        "We rotated six methods over 24 timed batches per size after six warmups, so each ran in every position four times. "
        "We checked exact agreement between Ripser++ and GUDHI for the loss and every student gradient entry "
        "outside the timer, including warmups.", "",
        "[Pairwise speedups](../benchmarks/results/assessment/library-gpu.csv) · "
        "[Timings and gradient checks](../benchmarks/results/assessment/library-gpu.json)", "",
    ]
    return rows


def library_report(cases, scaling, original, extended, sweep, gpu_data):
    rows = [
        "# Topological loss benchmarks", "",
        "We report median wall time in **milliseconds per batch** for the BF16 loss and student gradient. "
        "Speedups divide the indicated baseline time by FlashTDA time before rounding.", "",
        *gpu_report(sweep),
        *single_cloud_report(),
        "## Batch scaling", "",
        "Each cloud contains 64 aligned points. We vary the number of clouds processed together, "
        "from 128 to 4,096 (8,192 to 262,144 point positions). These earlier runs exclude Ripser++. "
        "Both runs use the loop loss (H1). Each step on the vertical axis represents a tenfold increase in time. "
        "All remaining tables use **GUDHI** as the baseline.", "",
        "### MNIST features", "", picture("figures/h1-benchmark", "MNIST batch scaling"), "",
        "<details><summary>Show all five methods, wall times and speedups</summary>", "",
        library_table(scaling, "mnist", (1,), BATCHES), "", "</details>", "",
        "### CIFAR-10 features", "", picture("figures/library-wall", "CIFAR-10 batch scaling"), "",
        "<details><summary>Show all five methods, wall times and speedups</summary>", "",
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
        "All methods compute the same feature loss and BF16 student gradient. The three CPU baselines use 12 persistent single-threaded workers for persistence pairing. PyTorch runs the same GPU normalization and backward calculation for all three. The timers include CPU transfers, endpoint mapping and synchronization.",
        "",
        "- **giotto-ph 0.2.4** returns the generators directly.",
        "- **GUDHI 3.13.0** runs RipsPersistence over F₂. A stable rank for each edge identifies its endpoints even when lengths tie. The original distances determine the loss.",
        "- **torch-topological 0.1.9** uses its VietorisRipsComplex layer, which calls giotto-ph internally.",
        "- **FlashTDA 0.1.0** uses its released CUDA wheels with PyTorch 2.16.0 CUDA Graph replay or JAX 0.12.2 JIT.",
        "",
        "The [benchmark](../benchmarks/bench_library_wall.py) rotates method order on a shared H100. Runs without Ripser++ use 20 timed batches after five warmups. It excludes model execution, input preparation, compilation and graph capture. Each dataset has 4,096 aligned examples. Independent shuffles reuse examples across groups to reach larger batch sizes. The larger batches measure computational cost with repeated examples.",
        "",
        "## Numerical checks",
        "",
    ]
    rows += ["### GPU comparison", ""] + numerical_table(gpu_data)
    rows += ["", "### Batch scaling", ""] + numerical_table(extended)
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
             "```", "",
             "For the GPU comparison, also install [Ripser++ 1.1.3](https://github.com/simonzhang00/ripser-plusplus/tree/30243c0c752de26d7fdf6e41f08bf7b840ca4744). "
             "We built the Python binding from that revision with CMake below 3.27 and set "
             "`CUDA_ARCH_LIST` to `9.0` for the H100. Restrict the workers to the same GPU.", "",
             "```sh",
             "CUDA_VISIBLE_DEVICES=0 python -I benchmarks/bench_library_wall.py results/mnist.npz --dims 1 --groups 8 32 128 512 1024 4096 --ripserpp --warmup 6 --runs 24 --out results/library-gpu.json",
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
        f'font-family="Georgia,Times New Roman,DejaVu Serif,serif" fill="{palette.foreground}" role="img">',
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
    w = min(32, int(step*.20))
    for i, (label, ratios) in enumerate(groups):
        center = left+(i+.5)*step
        text(center, bottom+31, label, 17)
        for offset, color, ratio in zip((-w-8, 8), colors, ratios, strict=True):
            if not 0 < ratio <= maximum:
                raise ValueError(f"Check axis scale for {label}")
            y = bottom-ratio*scale
            bar(center+offset, y, w, bottom-y, color)
            bar(center+offset+w/2-23, y-21, 46, 20, palette.background)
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
    gpu_data = json.loads((DATA / "library-gpu.json").read_text())
    gpu_cases = library_cases(gpu_data, ripserpp=True)
    sweep = {n: gpu_cases["mnist", 1, n] for n in RPP_BATCHES}
    wall = library_cases(original)
    scaling = library_cases(extended)
    mnist = {n: scaling["mnist", 1, n] for n in BATCHES}
    cifar = {n: scaling["cifar10", 1, n] for n in BATCHES}
    plots = {
        "library-comparison.md": library_report(wall, scaling, original, extended, sweep, gpu_data),
        "timings.md": report(cases),
    }
    for suffix, palette in (("", LIGHT), ("-dark", DARK)):
        plots[f"figures/gpu-comparison{suffix}.svg"] = scaling_chart(
            {n: t for n, t in sweep.items() if n != 32}, "Topological loss on MNIST features", palette)
        plots[f"figures/h1-benchmark{suffix}.svg"] = scaling_chart(
            mnist, "Topological loss on MNIST features", palette)
        plots[f"figures/library-wall{suffix}.svg"] = scaling_chart(
            cifar, "Topological loss on CIFAR-10 features", palette)
        plots[f"figures/feature-speedups{suffix}.svg"] = feature_chart(cases, palette)
        plots[f"figures/recovery-speedups{suffix}.svg"] = recovery_chart(palette)
    readme = ROOT / "README.md"
    before, section = readme.read_text(encoding="utf-8").split("<!-- highlight -->")
    _, after = section.split("<!-- /highlight -->")
    outputs = {ROOT / "docs" / name: content for name, content in plots.items()}
    outputs[DATA / "library-wall.csv"] = library_csv(wall)
    outputs[DATA / "library-scaling.csv"] = library_csv(scaling)
    outputs[DATA / "library-gpu.csv"] = library_csv(gpu_cases, (*CPU, "Ripser++"))
    outputs[readme] = before+"<!-- highlight -->\n"+highlight(sweep)+"\n<!-- /highlight -->"+after
    for dest, content in outputs.items():
        if args.check:
            if dest.read_bytes() != content.encode():
                raise SystemExit(f"Stale {dest.name}. Run python scripts/plot_speedups.py")
        else:
            dest.write_bytes(content.encode())


if __name__ == "__main__":
    main()
