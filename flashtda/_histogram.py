"""CUDA endpoint histograms for complete finite FP32 dissimilarities."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

from .build_histogram import library_path

_MODULE = {1: "histogram", 2: "histogram2"}
_TARGET = {1: "flashtda_histogram64_v2", 2: "flashtda_h2_histogram32_v3"}
_MAX_WORKERS = 16


def _workspace(batch, dim):
    """Return retry block count and total scratch capacity in 64-bit words."""
    workers = min(batch, _MAX_WORKERS)
    if dim == 1:
        # One mask per edge, then 16 words per edge and possible pivot.
        words = 2016*batch + workers*(2016+1024)*16
    else:
        # The serial spill launch reuses the parallel workers' storage.
        parallel = workers*(4960+64*20)*20
        words = 4960*batch + max(parallel, 2*4960*78)
    return workers, words


def nvidia_backend(xp):
    """ROCm also reports torch CUDA tensors and a JAX 'gpu' backend."""
    if xp.__name__ == "torch":
        return xp.version.cuda is not None and not xp.version.hip
    import jax
    if jax.default_backend() != "gpu":
        return False
    # Fail closed on unknown PJRT implementations. A cached .so or a
    # matching jaxlib version alone does not identify the device vendor.
    client = jax.devices()[0].client
    return getattr(client, "platform_version", "").lower().startswith("cuda")


def packaged(device, dim=1):
    from .torch import _compiled, _driver
    return (_compiled.available(device)
            and (Path(_driver.KERNELS) / (_MODULE[dim]+".fatbin")).is_file())


@lru_cache(None)
def _launch(dim):
    dll = ct.CDLL(str(library_path(dim=dim)))
    fn = dll.h1_counts_v2 if dim == 1 else dll.h2_counts_v3
    fn.argtypes = [ct.c_void_p]*5 + [ct.c_int, ct.c_int64] + ([ct.c_int] if dim == 1 else [])
    fn.restype = ct.c_int
    return fn


@lru_cache(None)
def register(dim):
    import jax
    dll = ct.CDLL(str(library_path(True, dim)))
    target = getattr(dll, f"h{dim}_counts_ffi")
    jax.ffi.register_ffi_target(_TARGET[dim], jax.ffi.pycapsule(target), platform="CUDA")
    return dll  # keep the shared object loaded


def counts(xp, d, components=False, *, dim=1):
    n = {1: 64, 2: 32}[dim]
    if d.ndim != 3 or d.shape[1:] != (n, n) or not 0 < len(d) < 2**31 or d.dtype != xp.float32:
        raise ValueError(f"expected (B,{n},{n}) float32 distances")
    if not nvidia_backend(xp):
        raise ValueError("CUDA histograms require an NVIDIA backend")
    workers, words = _workspace(len(d), dim)
    if xp.__name__ == "torch":
        if not d.is_cuda:
            raise ValueError("CUDA only")
        with xp.cuda.device(d.device):
            d = d.contiguous()
            out = xp.empty_like(d)
            status = xp.empty(len(d), device=d.device, dtype=xp.int32)
            scratch = xp.empty(words, device=d.device, dtype=xp.int64)
            if packaged(d.device, dim):
                from .torch._driver import Function, i32
                name = ("components64" if components else "direct64") if dim == 1 else "histogram32"
                Function(_MODULE[dim], name)((len(d),), (128,), (d, out, status, scratch))
                retry = (out, status, scratch, i32(len(d)))
                if dim == 2:
                    retry = (d, *retry)
                Function(_MODULE[dim], f"retry{n}")((workers,), (128,), retry)
                if dim == 2:
                    Function(_MODULE[dim], "spill32")((1,), (128,), retry)
            else:
                options = (int(components),) if dim == 1 else ()
                code = _launch(dim)(xp.cuda.current_stream().cuda_stream, d.data_ptr(),
                                    out.data_ptr(), status.data_ptr(), scratch.data_ptr(), len(d), words, *options)
                if code:
                    raise RuntimeError(f"CUDA failure {code}")
            return out, status
    import jax
    import numpy as np
    register(dim)
    shape = jax.ShapeDtypeStruct
    result = (shape(d.shape, xp.float32), shape((len(d),), xp.int32), shape((words, 2), xp.int32))
    options = dict(components=np.int32(components)) if dim == 1 else {}
    out, status, _ = jax.ffi.ffi_call(_TARGET[dim], result, vmap_method="sequential")(d, **options)
    return out, status
