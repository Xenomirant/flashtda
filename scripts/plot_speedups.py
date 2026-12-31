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


def torus():
    """Project an illustrative point cloud and its mesh onto the header."""
    from math import cos, sin, tau
    cols, rows = 44, 14

    def project(i, j):
        a, b = tau*i/cols, tau*(j/rows + i/cols/2)
        r = 140 + 46*cos(b)
        x, y, z = r*cos(a), r*sin(a), 46*sin(b)
        v = y*.49 + z*.872
        return 914+.88*(x*.979+v*.204), 123+.88*(-x*.204+v*.979), y*.872-z*.49

    parts = ['<g fill="none" stroke-width="1.05">']
    for i in range(cols):
        for j in range(rows):
            x, y, z = project(i, j)
            for di, dj in [(1, 0), (0, 1), (1, 1)]:
                u, v, _ = project(i+di, j+dj)
                color = COLORS[0] if i < cols//2 else COLORS[1]
                alpha = (.55 + z/490) * (.44 if di and dj else 1)
                parts.append(f'<path d="M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" stroke="{color}" opacity="{alpha:.2f}"/>')
            if (i+j) % 3 == 0:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{1.7+z/220:.1f}" fill="#ddfaff"/>')
    return "\n".join(parts+["</g>"])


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


def hero(cases):
    selected = [(dim, name, cases[128, dim, name]) for dim in (1, 2) for name in ("MNIST", "CIFAR-10")]
    ratios = [speedup(t, "pool", key) for _, _, t in selected for key in ("graph", "jax")]
    low, high = min(ratios), max(ratios)
    title = f"{low:.1f}–{high:.1f}×"
    savings = f"{100-100/low:.1f}–{100-100/high:.1f}%"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="606" viewBox="0 0 1160 606" '
        'role="img" font-family="DejaVu Sans,Arial,sans-serif">',
        f'<title>{title} speedup for BF16 feature loss and gradient at 128 groups</title>',
        f'<desc>{savings} less wall time than giotto-ph with 12 CPU workers. Median of 20 timed batches.</desc>',
        '<defs><linearGradient id="bg" x2="1" y2=".42"><stop stop-color="#071224"/>'
        '<stop offset="1" stop-color="#162845"/></linearGradient>'
        '<linearGradient id="ink"><stop stop-color="#a3fce7"/><stop offset="1" stop-color="#68dbff"/>'
        '</linearGradient><clipPath id="top"><rect x="0" y="0" width="1160" height="232" rx="20"/></clipPath></defs>',
        '<rect width="1160" height="606" rx="20" fill="url(#bg)"/>',
        '<g clip-path="url(#top)">', torus(), '</g>',
    ]

    def text(x, y, value, size, color=WHITE, bold=False, anchor="start", spacing=0):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" '
                     f'text-anchor="{anchor}" letter-spacing="{spacing}">{escape(value)}</text>')

    text(39, 43, "BF16 FEATURE LOSS + GRADIENT     /     128 GROUPS", 18, MUTED, True, spacing=1.6)
    text(34, 132, title, 90, "url(#ink)", True, spacing=-3)
    text(40, 179, savings+" less wall time", 30, WHITE, True)
    text(40, 212, "Compared with 12 giotto-ph workers on the same features", 20, MUTED)
    parts.append('<rect x="24" y="247" width="1112" height="292" rx="12" fill="#081729"/>')
    text(44, 285, "Loss", 18, MUTED, True)
    text(126, 285, "Features", 18, MUTED, True)
    for x, label, color in [(428, "giotto-ph", MUTED), (650, "PyTorch graph", COLORS[0]),
                            (785, "Time saved", COLORS[0]), (969, "JAX JIT", COLORS[1]), (1100, "Time saved", COLORS[1])]:
        text(x, 285, label, 17, color, True, "end")
    for y in (304, 362, 420, 478):
        parts.append(f'<path d="M43 {y}H1111" stroke="{LINE if y in (304,420) else "#192b40"}"/>')
    for x in (464, 814):
        parts.append(f'<path d="M{x} 267V519" stroke="{LINE}"/>')
    for i, (dim, name, t) in enumerate(selected):
        y = 341+58*i
        text(44, y, f"H{dim}", 22, WHITE, True)
        text(126, y, name, 21)
        text(428, y, f'{median(t["pool"]):.2f} ms', 21, MUTED, anchor="end")
        for method, x, right, color in [("graph", 650, 785, COLORS[0]), ("jax", 969, 1100, COLORS[1])]:
            ratio = speedup(t, "pool", method)
            text(x, y, f"{median(t[method]):.2f} ms", 22, WHITE, True, "end")
            text(right, y, f"{100-100/ratio:.1f}%", 21, color, True, "end")
    text(39, 578, "Shared NVIDIA H100    /    Median of 20 batches    /    GPU normalization and backward pass    /    Model excluded", 17, MUTED)
    return "\n".join(parts+["</svg>", ""])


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



def features(cases):
    for (groups, dim, name), times in cases.items():
        for i, key in enumerate(("graph", "jax")):
            yield (groups, f"H{dim}   {name}", i), speedup(times, "pool", key)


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
    cases = feature_cases()
    plots = {
        "figures/overview.svg": hero(cases),
        "timings.md": report(cases),
        "figures/feature-speedups.svg": chart(
            "BF16 feature loss and gradient", "Speedup over 12 giotto-ph CPU workers with GPU normalization and backward pass",
            [(16, "16 groups"), (128, "128 groups")],
            [f"H{d}   {name}" for d in (1, 2) for name in ("MNIST", "CIFAR-10")],
            dict(features(cases)), [0, 10, 20, 30, 40, 50, 60],
            "Shared NVIDIA H100   /   20 shuffled batches per case   /   Ratio of median times   /   Model step excluded"),
        "figures/recovery-speedups.svg": chart(
            "Parallel overflow recovery", "Speedup over serial GPU recovery as more groups exceed the fast solver’s capacity",
            [("Recovery", "Stress groups per batch")],
            [f"H{d}   {n} of 16" for d in (1, 2) for n in (1, 4, 16)],
            dict(retries()), [0, 5, 10, 15, 20],
            "Shared NVIDIA H100   /   20 batches per case   /   BF16 loss and gradient   /   Two retries per stressed group"),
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
