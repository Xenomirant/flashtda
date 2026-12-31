'''
Two runs of the benchmark matrix against each other, and the agreement of the methods within a run.

    python benchmarks/compare.py A B        A, B: commits (files in benchmarks/results/matrix) or paths
    python benchmarks/compare.py B          only the checks within B
    python benchmarks/compare.py --strict A B   also require the full current matrix in B

Reports, for B: every cell where the methods disagree on the number of bars or on their total
length (relative 1e-4); and against A: cells that got slower or faster by more than `threshold` (from run-to-run noise),
cells that newly fail or newly run, changes of the number of bars. Exit code 1 when B has a
disagreement between methods, a change of the bars against A, or a cell that ran in A and fails
in B; slowdowns are reported, not fatal (they are for the author to judge, with the numbers).
'''
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 0.15


def threshold(ms):
    '''The change of time that is reported, from one commit run twice on two GPUs (2a4023a against 89e504b,
    the same kernels, 2026-11-22): between 1 ms and 1 s, 90 % of the cells within 7 to 8.5 % and none beyond
    17 %; below 1 ms (launches) and above 1 s (cells run only a few times) up to 26 and 30 %.'''
    return THRESHOLD if 1 <= ms <= 1000 else 2 * THRESHOLD


def load(name):
    path = name if os.path.exists(name) else os.path.join(HERE, "results", "matrix", name + ".json")
    out = json.load(open(path))
    out.pop("environment", None)
    return out


def ok(cell):
    return isinstance(cell, dict) and "ms" in cell


def invalid_cells(run, expected):
    """Require fresh results, including cases that failed in the previous run."""
    issues = {}
    for key in sorted(expected | run.keys()):
        cell = run.get(key)
        if key not in expected:
            issues[key] = "unexpected cell"
        elif not isinstance(cell, dict):
            issues[key] = "missing or malformed"
        elif "status" in cell or "from" in cell:
            issues[key] = cell.get("status", "copied from an earlier run")
        elif cell.get("overflow") or (key.endswith("/jax-jit") and
                (key.startswith("cloud/") or (key.startswith("volume/") and "/H1/" in key))
                and cell.get("overflow") is not False):
            issues[key] = "overflow or missing overflow check"
        elif not all(type(cell.get(k)) in (float, int) and math.isfinite(cell[k]) and cell[k] >= 0
                     for k in ("ms", "bars", "total")) or type(cell["bars"]) is not int:
            issues[key] = "invalid metrics"
    return issues


def agreement(run):
    '''Cells whose methods disagree on the bars: {input/degree: {method: (bars, total)}}.'''
    groups = {}
    for key, cell in run.items():
        if ok(cell):
            base, method = key.rsplit("/", 1)
            groups.setdefault(base, {})[method] = (cell["bars"], cell["total"])
    bad = {}
    for base, by in groups.items():
        counts = {v[0] for v in by.values()}
        totals = [v[1] for v in by.values()]
        if len(counts) > 1 or (max(totals) - min(totals)) > 1e-4 * max(1.0, max(abs(t) for t in totals)):
            bad[base] = by
    return bad


def main(argv):
    strict = "--strict" in argv
    argv = [a for a in argv if a != "--strict"]
    if len(argv) not in (2, 3):
        sys.exit("usage: compare.py [--strict] [BASE] CANDIDATE")
    B = load(argv[-1])
    fatal = False
    if strict:
        from matrix import inputs, METHODS
        expected = {f"{key}/H{dim}/{method}" for key, _, _, _, dims in inputs()
                    for dim in dims for method in METHODS}
        issues = invalid_cells(B, expected)
        for key, problem in issues.items():
            print("INVALID", key, problem)
        fatal = bool(issues)
        B.update({k: {"status": problem} for k, problem in issues.items()})
    bad = agreement(B)
    print(f"{len([k for k in B if ok(B[k])])} cells ran, {len([k for k in B if not ok(B[k])])} did not (timeout, memory, errors)")
    for base, by in sorted(bad.items()):
        fatal = True
        print("DISAGREE", base, by)
    if len(argv) == 3:
        A = load(argv[1])
        slower, faster, broke, fixed, changed, totals = [], [], [], [], [], []
        for key in sorted(set(A) | set(B)):
            a, b = A.get(key), B.get(key)
            if ok(a) and ok(b):
                ratio, t = b["ms"] / max(a["ms"], 1e-9), threshold(max(a["ms"], b["ms"]))
                if ratio > 1 + t:
                    slower.append((ratio, key, a["ms"], b["ms"]))
                elif ratio < 1 / (1 + t):
                    faster.append((ratio, key, a["ms"], b["ms"]))
                if a["bars"] != b["bars"]:
                    changed.append((key, a["bars"], b["bars"]))
                if strict and abs(a["total"] - b["total"]) > 1e-4 * max(1., abs(a["total"]), abs(b["total"])):
                    totals.append((key, a["total"], b["total"]))
            elif ok(a) and b is not None:
                broke.append((key, b.get("status")))
            elif ok(b) and a is not None:
                fixed.append((key, a.get("status")))
        for title, rows in (("SLOWER", sorted(slower, reverse=True)), ("FASTER", sorted(faster))):
            print(f"\n{title} by more than {THRESHOLD:.0%} (between 1 ms and 1 s; {2 * THRESHOLD:.0%} outside): {len(rows)}")
            for ratio, key, x, y in rows:
                print(f"  {key:60s} {x:10.2f} -> {y:10.2f} ms  x{ratio:.2f}")
        for title, rows in (("NEWLY FAILING", broke), ("NEWLY RUNNING", fixed), ("BARS CHANGED", changed)):
            print(f"\n{title}: {len(rows)}")
            for row in rows:
                print("  ", *row)
        for key, before, after in totals:
            print("TOTAL CHANGED", key, before, after)
        fatal |= bool(broke or changed or totals)
    return 1 if fatal else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
