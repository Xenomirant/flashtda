"""Build a Linux CUDA add-on for the current jaxlib. Needs nvcc, C++17 and wheel."""
import argparse
import ctypes
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import jaxlib

from build_kernels import cuda_targets
from flashtda import __version__
from flashtda.build_histogram import SOURCE, _cache_path


def build(output):
    nvcc = shutil.which(os.getenv("NVCC", "nvcc"))
    if not nvcc or sys.platform != "linux":
        sys.exit("This add-on builder requires Linux and nvcc")
    output.mkdir(parents=True, exist_ok=True)
    cuda = Path(nvcc).resolve().parents[1] / "include"
    headers = Path(jaxlib.__file__).parent / "include"
    version = f"{__version__}+jaxlib.{jaxlib.__version__}"
    name = "flashtda_jax_cuda"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "wheel"
        package = root / name
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        for dim in (1, 2):
            kernel, ffi = Path(tmp) / "kernel.o", Path(tmp) / "ffi.o"
            dest = package / _cache_path(True, dim).name
            subprocess.run([nvcc, "-std=c++17", "-O3", "-Xcompiler=-fPIC", *cuda_targets(),
                            "-c", SOURCE / f"h{dim}_counts.cu", "-o", kernel], check=True)
            subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-O2", "-fPIC",
                            f"-I{cuda}", f"-I{headers}", "-c", SOURCE / f"h{dim}_counts_ffi.cc",
                            "-o", ffi], check=True)
            subprocess.run([nvcc, "-shared", kernel, ffi, "-o", dest], check=True)
            getattr(ctypes.CDLL(str(dest)), f"h{dim}_counts_ffi")
        info = root / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: flashtda-jax-cuda\nVersion: {version}\n"
            f"Summary: CUDA endpoint kernels for FlashTDA JAX\nRequires-Python: >=3.10\n"
            f"Requires-Dist: flashtda=={__version__}\nRequires-Dist: jaxlib=={jaxlib.__version__}\n")
        (info / "WHEEL").write_text(
            "Wheel-Version: 1.0\nGenerator: flashtda\nRoot-Is-Purelib: false\n"
            f"Tag: py3-none-linux_{platform.machine()}\n")
        shutil.copyfile(SOURCE.parents[1] / "LICENSE", info / "LICENSE")
        subprocess.run(["wheel", "pack", str(root), "--dest-dir", str(output)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    build(parser.parse_args().out)
