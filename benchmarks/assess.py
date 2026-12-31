"""Run the portable FlashTDA correctness checks. Timings here are diagnostic."""
import argparse
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]


def checks(profile, device, seed):
    python = sys.executable
    pytest = [python, "-m", "pytest", "-q", "-rs", "--tb=short"]
    if profile == "smoke":
        yield "smoke", 600, pytest + ["tests/test_assessment.py", "tests/test_parity.py",
                                      "tests/test_contract.py::test_all_four_vertex_filtrations",
                                      "tests/test_adversarial.py", "tests/test_missing_edges.py"]
    else:
        yield "suite", 10800, pytest + ["tests"]
        for backend in ("torch", "jax"):
            yield "ripser-" + backend, 3600, [python, "benchmarks/validate_against_ripser.py", device, backend]
        seconds = 3600 if profile == "overnight" else 90
        yield "cubical", seconds + 300, [python, "tests/stress_cubical.py", str(seed), str(seconds), "--device", device]
    if device == "cuda":
        if profile != "smoke":
            for tool in ("memcheck", "racecheck", "initcheck", "synccheck"):
                yield tool, 600, ["compute-sanitizer", "--tool", tool, "--error-exitcode", "88",
                                  *pytest, "tests/test_cuda_smoke.py"]
            for dtype in ("bfloat16", "float16"):
                yield "wide-" + dtype, 2400, [python, "benchmarks/check_wide_jax.py", "--dtype", dtype]
        else:
            yield "compiled", 300, pytest + ["tests/test_cuda_smoke.py"]
    yield "workflows", 1800, [python, "benchmarks/workflows.py", "--device", device, "--seed", str(seed)]
    if profile == "overnight":
        yield "large", 3600, [python, "benchmarks/workflows.py", "--device", device, "--seed", str(seed),
                              "--large", "--runs", "100", "--steps", "500"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["smoke", "extended", "overnight"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, required=True, help="new directory for JSON and logs")
    args = parser.parse_args()
    os.environ.update(PYTHONPATH=str(ROOT), PYTHONFAULTHANDLER="1", FLASH_SEED=str(args.seed),
                      FLASH_SEEDS=str({"smoke": 2, "extended": 32, "overnight": 512}[args.profile]))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.device == "cpu":
        os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    args.out.mkdir(parents=True, exist_ok=False)
    packages = ["torch", "jax", "jaxlib", "pytest", "ripser", "gudhi", "numpy"]
    if args.profile != "smoke":
        packages.append("cripser")
    report = dict(profile=args.profile, device=args.device, seed=args.seed, python=platform.python_version(),
                  packages={p: version(p) for p in packages}, results={}, complete=False)
    report["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip() or None
    if args.device == "cuda":
        # Release both frameworks' device contexts before the measurement processes start.
        probe = subprocess.run([sys.executable, "-c", """
import json, jax, torch
from flashtda.torch import _compiled
if not torch.cuda.is_available() or not _compiled.available(torch.device("cuda")) or jax.default_backend() != "gpu":
    raise RuntimeError("CUDA mode requires both GPU backends and the built kernels")
print(json.dumps(dict(gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                      torch_cuda=torch.version.cuda)))
"""], cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True, timeout=120)
        report.update(json.loads(probe.stdout))
    failed = False
    for name, limit, command in checks(args.profile, args.device, args.seed):
        print(name, flush=True)
        log = args.out / (name + ".log")
        start = time.monotonic()
        with log.open("w") as output:
            try:
                proc = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    status = proc.wait(timeout=limit)
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    if isinstance(exc, KeyboardInterrupt):
                        raise
                    status = "timeout"
            except OSError as exc:
                status = str(exc)
        skipped = [line for line in log.read_text(errors="replace").splitlines() if line.startswith("SKIPPED ")]
        failed |= status != 0 or bool(skipped and name not in ("suite", "smoke"))
        report["results"][name] = dict(command=command, status=status, skipped=skipped,
                                        seconds=round(time.monotonic() - start, 2))
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    report.update(complete=True, passed=not failed)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
