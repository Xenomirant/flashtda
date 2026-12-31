'''
Builds the compiled CUDA kernels (`flashtda.torch._compiled.MODULES`) into fatbins under flashtda/torch/kernels/, with a
manifest of the hashes of their sources: machine code for sm_75 to sm_120 and PTX for later GPUs. Run after changing a
kernel source (the loader refuses a fatbin built from another source; tests/test_compiled.py checks the manifest).

    python scripts/build_kernels.py            NVCC=/path/to/nvcc to choose the compiler (a CUDA 12 toolkit, 12.8 or
                                               later for sm_100 and sm_120). See docs/deployment.md for tested
                                               configurations.
'''
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


ARCHS = ["75", "80", "86", "89", "90", "100", "120"]


def cuda_targets():
    return [f"-gencode=arch=compute_{a},code=sm_{a}" for a in ARCHS] + [
        f"-gencode=arch=compute_{ARCHS[-1]},code=compute_{ARCHS[-1]}"]


def main():
    from flashtda.torch._compiled import MODULES
    from flashtda.torch._driver import KERNELS, digest

    nvcc = os.environ.get("NVCC", "nvcc")
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    if "cuda_12." not in version:
        sys.exit(f"{version}: build with a CUDA 12 toolkit (12.8 or later), whose code every driver from CUDA 12.0 on runs")
    targets = cuda_targets()
    os.makedirs(KERNELS, exist_ok=True)
    manifest = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (source, options) in MODULES.items():
            src = os.path.join(tmp, name + ".cu")
            with open(src, "w") as f:
                f.write(source)
            out = os.path.join(KERNELS, name + ".fatbin")
            run = subprocess.run([nvcc, "-fatbin", "-O3", "-diag-suppress", "177", *targets, *options, "-o", out, src],
                                 capture_output=True, text=True)
            if run.returncode:
                sys.exit(f"{name}:\n{run.stdout}{run.stderr}")
            manifest[name] = digest(source, options)
            print(f"{name}: {os.path.getsize(out) / 1024:.0f} KB")
    manifest["_built_with"] = version
    with open(os.path.join(KERNELS, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
