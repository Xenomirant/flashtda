"""Optional Triton-Ascend kernels for the PyTorch Vietoris–Rips pipeline."""
from functools import lru_cache
from importlib.util import find_spec

import torch


@lru_cache(maxsize=1)
def _has_triton():
    try:
        return find_spec("triton.backends.ascend") is not None
    except ModuleNotFoundError:
        return False


@lru_cache(maxsize=None)
def _supported_device(device):
    name = torch.npu.get_device_name(device)
    # The first-generation Ascend910 identifiers (for example Ascend910A)
    # are outside the Triton-Ascend hardware matrix.
    return name.startswith(("Ascend910B", "Ascend910_93", "Ascend910_95", "Ascend950"))


def available(device):
    return device.type == "npu" and _has_triton() and _supported_device(device)


def distances(x):
    """Forward-only float32 Euclidean distances for filtration ordering."""
    from ._npu_kernels import distance_tile, launch

    batch, points, width = x.shape
    out = torch.empty((batch, points, points), device=x.device, dtype=torch.float32)
    tile = 128 if width <= 32 else 64
    tiles_per_row = (points + tile - 1) // tile
    launch(distance_tile, batch * points * tiles_per_row, x.contiguous(), out, points, width,
           tile, tiles_per_row, 1 << (width - 1).bit_length())
    return out


def lunes(ranks, eu, ev, lo, hi, count, done):
    """Lune minimum and witness per edge, plus batches of candidate generators."""
    from . import _tuning
    from ._npu_kernels import launch, lune_tile

    batch, points, _ = ranks.shape
    span = hi - lo
    size = eu.shape[1]
    left, right = eu.to(torch.int32).contiguous(), ev.to(torch.int32).contiguous()
    count = count.to(torch.int32).contiguous()
    done = done.contiguous()
    minima = torch.empty((batch, span), device=ranks.device, dtype=torch.int32)
    witnesses = torch.empty_like(minima)
    vertex_tile = 1 << (points - 1).bit_length()
    # The witness and candidate temporaries share the vector core buffer.
    edge_tile = min(16, 4096 // vertex_tile)
    block = max(1, _tuning.CHUNK // (batch * points))
    candidates = [[], [], []]
    for start in range(lo, hi, block):
        width = min(block, hi - start)
        flags = torch.empty((batch, width, points), device=ranks.device, dtype=torch.bool)
        launch(lune_tile, (batch * width + edge_tile - 1) // edge_tile, ranks, left, right, count, done,
               minima, witnesses, flags, points, size, width, span, start, start - lo,
               batch * width, edge_tile, vertex_tile)
        b, e, v = torch.nonzero(flags, as_tuple=True)
        for dst, part in zip(candidates, (b, e + start, v)):
            dst.append(part)
    return minima, witnesses.long(), tuple(torch.cat(parts) for parts in candidates)
