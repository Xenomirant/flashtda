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


CPU = ("giotto-ph", "GUDHI", "torch-topological")
GPU = ("PyTorch", "JAX")
METHODS = (*CPU, *GPU)


def library_cases():
    data = json.loads((DATA / "library-wall.json").read_text())
    assert data["runs"] == 20 and data["workers"] == 12 and data["warmup"] == 5
    cases = {}
    for case in data["cases"]:
        samples = case["samples_ms"]
        assert set(samples) == set(METHODS)
        for method in METHODS:
            speedup(samples, "giotto-ph", method)
            assert len(case["vs_giotto"][method]) == data["runs"]
        cases[case["dataset"], case["dim"], case["groups"]] = {
            k: median(samples[k]) for k in METHODS}
    assert len(cases) == len(data["cases"]) == 12
    return cases


def library_table(cases, dataset):
    lines = [
        "| Loss | Groups | giotto-ph | GUDHI | torch-topological | FlashTDA PyTorch | FlashTDA JAX |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for dim in (1, 2):
        for n in (128, 256, 512):
            t = cases[dataset, dim, n]
            best = min(t[k] for k in CPU)
            assert t["GUDHI"] == best
            row = [f"H{dim}", str(n)] + [f"{t[k]:.2f}" for k in CPU]
            row += [f"**{t[k]:.2f}** ({100*(t[k]/best-1):+.1f}%)" for k in GPU]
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


def highlight(cases):
    """Show the best measured H1 speedup over the fastest external pairing."""
    times = cases["mnist", 1, 512]
    peaks = {}
    for backend in GPU:
        peaks[backend] = max(min(t[m] for m in CPU) / t[backend]
                             for (_, dim, _), t in cases.items() if dim == 1)
        assert peaks[backend] == times["GUDHI"] / times[backend]
    return (f"**Up to {peaks['JAX']:.0f}× faster in JAX and {peaks['PyTorch']:.0f}× faster in PyTorch** "
            "for batched BF16 H1 loss and gradients compared with "
            "[GUDHI CPU pairing](docs/library-comparison.md#mnist).\n\n"
            f"[![BF16 H1 loss and gradient for 512 groups. GUDHI took {times['GUDHI']:.2f} ms, "
            f"FlashTDA PyTorch {times['PyTorch']:.2f} ms and FlashTDA JAX {times['JAX']:.2f} ms.]"
            "(docs/figures/h1-benchmark.svg)](docs/library-comparison.md#mnist)")


def highlight_chart(cases):
    times = cases["mnist", 1, 512]
    scale = 415 / max(times.values())
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="244" viewBox="0 0 860 244" '
        'font-family="DejaVu Sans,Arial,sans-serif" fill="#24292f" role="img">',
        '<title>BF16 H1 loss and gradient on MNIST features, 512 groups</title>',
        '<desc>Median wall time per batch. Percentages show time saved relative to GUDHI.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-size="17" font-weight="bold">',
        '<text x="20" y="31">H1 loss + gradient · 512 groups</text>',
        '<text x="728" y="31" text-anchor="end">Time</text>',
        '<text x="838" y="31" text-anchor="end">vs GUDHI</text></g>',
        '<path d="M20 45H840" stroke="#d0d7de"/>',
    ]
    for i, key in enumerate(sorted(times, key=times.get, reverse=True)):
        y = 68 + i*38
        label = f"FlashTDA ({key})" if key in GPU else key
        color = "#245886" if key in GPU else "#929ca6"
        parts.append(f'<g font-size="17" fill="{color if key in GPU else "#24292f"}">')
        parts.append(f'<text x="20" y="{y+6}">{escape(label)}</text>')
        parts.append(f'<rect x="205" y="{y-10}" width="{times[key]*scale:.3f}" height="20" fill="{color}"/>')
        parts.append(f'<text x="728" y="{y+6}" text-anchor="end">{times[key]:.2f} ms</text>')
        if key in GPU:
            saved = 100 * (1 - times[key] / times["GUDHI"])
            parts.append(f'<text x="838" y="{y+6}" text-anchor="end">−{saved:.1f}%</text>')
        parts.append("</g>")
    return "\n".join(parts+["</svg>", ""])


def library_chart(cases):
    """Measured wall times, with the same zero and scale in both panels."""
    values = [cases["cifar10", dim, 512] for dim in (1, 2)]
    scale = 265 / max(t[k] for t in values for k in METHODS)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="308" viewBox="0 0 980 308" '
        'font-family="DejaVu Sans,Arial,sans-serif" fill="#222" role="img">',
        '<title>BF16 loss and gradient on CIFAR-10 features, 512 groups</title>',
        '<desc>Median wall time in milliseconds. Lower is better. Shared NVIDIA H100.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, label, size=17, anchor="start"):
        parts.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" text-anchor="{anchor}">{escape(label)}</text>')

    text(490, 30, "BF16 loss and gradient · CIFAR-10 features · 512 groups", 22, "middle")
    text(14, 68, "Wall time (ms)", 17)
    for x, label in [(230, "H1 · 64 points"), (612, "H2 · 32 points")]:
        text(x, 68, label)
        parts.append(f'<path d="M{x} 80v190" stroke="#888"/>')
    for i, key in enumerate(METHODS):
        y = 100 + i*38
        label = {"PyTorch": "FlashTDA (PyTorch)", "JAX": "FlashTDA (JAX)"}.get(key, key)
        text(14, y+6, label)
        color = "#245886" if key in GPU else "#94a0ab"
        for x, t in zip((230, 612), values):
            width = t[key]*scale
            parts.append(f'<rect x="{x}" y="{y-11}" width="{width:.3f}" height="22" fill="{color}"/>')
            label = f"{t[key]:.2f}"
            if key in GPU:
                label += f'  ({100*(t[key]/t["GUDHI"]-1):+.1f}%)'
            text(x+width+8, y+6, label, 16)
    text(14, 295, "Shared H100 · 12 workers per CPU baseline · Median of 20 batches · Percent change vs GUDHI", 15)
    return "\n".join(parts+["</svg>", ""])


def library_report(cases):
    rows = [
        "# BF16 loss and gradient by library",
        "",
        "Median wall time in **milliseconds per batch**. Percentages compare FlashTDA with GUDHI, the fastest external route in every row. H1 uses 64 points per group and H2 uses 32.",
        "",
        "## CIFAR-10", "", "![H1 and H2 wall times for 512 groups](figures/library-wall.svg)", "",
        library_table(cases, "cifar10"), "",
        "## MNIST", "", library_table(cases, "mnist"), "",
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
    raw = json.loads((DATA / "library-wall.json").read_text())
    rows += ["Maximum differences from giotto-ph across 240 timed batches per method.", "",
             "| Method | Absolute loss difference | Relative gradient L2 difference |",
             "|:--|--:|--:|"]
    for method in (*CPU[1:], *GPU):
        checks = [q for c in raw["cases"] for q in c["vs_giotto"][method]]
        absolute = max(q["loss_abs"] for q in checks)
        relative = max(q["grad_rel"] for q in checks)
        rows.append(f"| {method} | {absolute:.3g} | {100*relative:.4g}% |")
    rows += ["", "Two 512-group MNIST batches had exact ties where giotto-ph chose a different edge from FlashTDA PyTorch. Replaying giotto-ph with stable ranks matched the CUDA endpoints on both affected matrices. The largest JAX difference occurred on MNIST H2 at 256 groups. FP32 rounding near ties can change the selected edges. See [numerical limits](endpoint-kernels.md#one-near-tie-changed-a-gradient).",
             "", "## Reproduce", "",
             "Use the [released wheels](deployment.md#install-from-github) with Python 3.12 and the [plain classifier feature files](promotion.md#reproduction). Run from the checkout with GPU-enabled PyTorch and JAX.",
             "", "```sh",
             "python -m pip install giotto-ph==0.2.4 gudhi==3.13.0 torch-topological==0.1.9 scikit-learn",
             "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
             "export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0",
             "python -I benchmarks/bench_library_wall.py results/cifar10.npz results/mnist.npz --out results/library-wall.json",
             "```"]
    return "\n".join(rows)+"\n"


def report(cases):
    rows = [
        "# Wall time and speedup", "",
        "For the current release, see the [large-batch library comparison](library-comparison.md). The tables below cover earlier kernel benchmarks.",
        "", "![Feature loss and gradient speedups at 128 groups](figures/feature-speedups.svg)",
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
    wall = library_cases()
    plots = {
        "figures/h1-benchmark.svg": highlight_chart(wall),
        "figures/library-wall.svg": library_chart(wall),
        "library-comparison.md": library_report(wall),
        "timings.md": report(cases),
        "figures/feature-speedups.svg": feature_chart(cases),
        "figures/recovery-speedups.svg": recovery_chart(),
    }
    readme = ROOT / "README.md"
    before, section = readme.read_text(encoding="utf-8").split("<!-- highlight -->")
    _, after = section.split("<!-- /highlight -->")
    outputs = {ROOT / "docs" / name: content for name, content in plots.items()}
    outputs[DATA / "library-wall.csv"] = library_csv(wall)
    outputs[readme] = before+"<!-- highlight -->\n"+highlight(wall)+"\n<!-- /highlight -->"+after
    for dest, content in outputs.items():
        if args.check:
            if dest.read_bytes() != content.encode():
                raise SystemExit(f"Stale {dest.name}. Run python scripts/plot_speedups.py")
        else:
            dest.write_bytes(content.encode())


if __name__ == "__main__":
    main()
