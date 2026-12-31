'''
The hand-over between JAX and the PyTorch kernels, for the routes whose work follows the data (graphs, sparse Rips, the
middle degree of volumes, the dense kernels on large inputs): they exist once, in PyTorch, and JAX takes their pairs.
Pairs carry no gradient, so values and gradients stay in JAX.

Arrays cross by DLPack in both directions, on the device where they are, without a copy and in stream order (the
consumer waits for the producer's stream). JAX takes 75 % of the GPU memory when it starts, so PyTorch can run out of
memory next to it: XLA_PYTHON_CLIENT_PREALLOCATE=false, or XLA_PYTHON_CLIENT_MEM_FRACTION, leaves it room.
'''
import contextlib
import os

import jax
import jax.numpy as jnp


def to_torch(x, call: str):
    '''A PyTorch view of the concrete array x (no copy; PyTorch must not write to it). `call` names the function for
    the message when x is traced.'''
    import torch
    if isinstance(x, jax.core.Tracer):
        raise TypeError(f"{call} finds the pairs with the PyTorch kernels on concrete arrays: call it outside jit and grad")
    x = jnp.asarray(x)
    # JAX's export waits for computations but not for a transfer in flight: an array just moved by device_put to
    # another GPU was read before it arrived (22 of 40 hand-overs, jax 0.12). Waiting costs nothing once it is there.
    return torch.from_dlpack(x.block_until_ready())


def to_jax(t, like=None):
    '''A JAX array of the PyTorch tensor t (no copy), on the device of the array `like` if given (PyTorch may have
    computed elsewhere, e.g. on the GPU for a cloud on the CPU). Integers are indices: int32 unless JAX has x64.'''
    import torch
    if t.dtype == torch.int64 and not jax.config.jax_enable_x64:
        t = t.int()
    with torch.cuda.device(t.device) if t.is_cuda else contextlib.nullcontext():   # PyTorch exports from the current GPU only
        out = jnp.from_dlpack(t.contiguous())
    if like is not None and out.devices() != like.devices():
        out = jax.device_put(out, like.sharding)
    return out


KERNELS = ("jax", "torch", "auto")


def route(kernel: str, *arrays):
    '''The kernel to run: "jax", "torch", or for "auto" the PyTorch kernels whenever they can run (PyTorch installed
    and every array concrete, outside `jit` and `grad`), JAX otherwise. The PyTorch kernels follow the data (compiled
    and Morse kernels, sparse graphs) where the JAX ones have bounds fixed in advance: degree 1 of one rough 128^3
    volume needs 0.8 GB there and asked JAX's clique kernel for 80 GB (2026-12-07).'''
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}, not {kernel!r}")
    if kernel != "auto":
        return kernel
    if any(isinstance(a, jax.core.Tracer) for a in arrays):
        return "jax"
    try:
        import torch  # noqa: F401
    except ImportError:
        return "jax"
    return "torch"


@contextlib.contextmanager
def room():
    '''Says what to do when PyTorch runs out of GPU memory because JAX holds it.'''
    import torch
    try:
        yield
    except torch.OutOfMemoryError as e:
        if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "true").lower() in ("false", "0"):
            raise
        raise torch.OutOfMemoryError(f"{e}\nJAX holds 75 % of the GPU memory by default; set XLA_PYTHON_CLIENT_PREALLOCATE="
                                     "false (or XLA_PYTHON_CLIENT_MEM_FRACTION) before JAX starts to leave room for "
                                     "the PyTorch kernels.") from e
