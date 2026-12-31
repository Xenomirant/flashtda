"""Build the optional CUDA histogram accelerator with nvcc for this environment."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache

SOURCE = Path(__file__).with_name("cuda")


@lru_cache(None)
def _cache_path(jax=False, dim=1):
    digest = hashlib.sha256((SOURCE / f"h{dim}_counts.cu").read_bytes())
    if jax:
        import jaxlib
        digest.update(jaxlib.__version__.encode())
        digest.update((SOURCE / f"h{dim}_counts_ffi.cc").read_bytes())
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "flashtda" / f"histogram-{digest.hexdigest()[:20]}.so"


@lru_cache(None)
def _addon_path(name):
    from importlib.util import find_spec
    spec = find_spec("flashtda_jax_cuda")
    if spec and spec.origin:
        return Path(spec.origin).with_name(name)


def library_path(jax=False, dim=1):
    """Prefer an explicit local build. Add-on names include jaxlib and both source hashes."""
    path = _cache_path(jax, dim)
    if jax and not path.is_file():
        addon = _addon_path(path.name)
        if addon is not None and addon.is_file():
            return addon
    return path


def build():
    for dim in (1, 2):
        _build(dim)


def _build(dim):
    nvcc = shutil.which(os.getenv("NVCC", "nvcc"))
    if not nvcc:
        sys.exit("Set NVCC or install the CUDA toolkit to build the histogram accelerator.")
    with tempfile.TemporaryDirectory() as tmp:
        def install(objects, jax=False):
            dest = _cache_path(jax, dim)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as work:
                lib = Path(work) / "histogram.so"
                subprocess.run([nvcc, "-shared", *objects, "-o", lib], check=True)
                lib.replace(dest)
            print(dest)

        kernel = Path(tmp) / "kernel.o"
        ffi = Path(tmp) / "ffi.o"
        subprocess.run([nvcc, "-std=c++17", "-arch=" + os.getenv("ARCH", "native"),
                        "-O3", "-Xcompiler=-fPIC", "-c", SOURCE / f"h{dim}_counts.cu", "-o", kernel], check=True)
        install([kernel])
        try:
            import jaxlib
        except ImportError:
            return
        cuda = Path(nvcc).resolve().parents[1] / "include"
        headers = Path(jaxlib.__file__).parent / "include"
        subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", f"-I{cuda}", f"-I{headers}",
                        "-O2", "-fPIC", "-c", SOURCE / f"h{dim}_counts_ffi.cc", "-o", ffi], check=True)
        install([kernel, ffi], jax=True)


if __name__ == "__main__":
    build()
