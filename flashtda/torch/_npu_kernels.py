"""Triton-Ascend implementation details, imported only for NPU execution."""
import torch
import triton
import triton.language as tl


def launch(kernel, blocks, first, *args):
    with torch.npu.device(first.device):
        kernel[(min(40, blocks),)](first, *args, blocks)


@triton.jit
def distance_tile(x, out, points: tl.constexpr, width: tl.constexpr,
                  tile: tl.constexpr, tiles_per_row: tl.constexpr, coordinate_tile: tl.constexpr,
                  blocks):
    coord = tl.arange(0, coordinate_tile)
    offsets = tl.arange(0, tile)
    for block in range(tl.program_id(0), blocks, tl.num_programs(0)):
        row = block // tiles_per_row
        cloud = row // points
        j = block % tiles_per_row * tile + offsets
        a = tl.load(x + row * width + coord, coord < width, other=0)
        b = tl.load(x + (cloud * points + j)[:, None] * width + coord[None, :],
                    (j[:, None] < points) & (coord[None, :] < width), other=0)
        delta = a[None, :] - b
        distance = tl.sqrt(tl.sum(delta * delta, axis=1))
        tl.store(out + row * points + j, distance, j < points)


@triton.jit
def lune_tile(ranks, eu, ev, count, done, minima, witnesses, flags,
              points: tl.constexpr, edges: tl.constexpr, width, span, start, offset,
              total, tile: tl.constexpr, vertex_tile: tl.constexpr, blocks):
    vertices = tl.arange(0, vertex_tile)
    for block in range(tl.program_id(0), blocks, tl.num_programs(0)):
        pair = block * tile + tl.arange(0, tile)
        cloud = pair // width
        edge = start + pair % width
        u = tl.load(eu + cloud * edges + edge, pair < total, other=0)
        v = tl.load(ev + cloud * edges + edge, pair < total, other=0)
        valid = (pair[:, None] < total) & (vertices[None, :] < points)
        first = tl.load(ranks + (cloud * points + u)[:, None] * points + vertices[None, :],
                        valid, other=2147483647)
        second = tl.load(ranks + (cloud * points + v)[:, None] * points + vertices[None, :],
                         valid, other=2147483647)
        score = tl.maximum(first, second)
        best = tl.min(score, axis=1)
        witness = tl.min(tl.where(score == best[:, None], vertices[None, :], vertex_tile), axis=1)
        target = cloud * span + offset + pair % width
        tl.store(minima + target, best, pair < total)
        tl.store(witnesses + target, witness, pair < total)
        limit = tl.load(count + cloud, pair < total, other=0)
        finished = tl.load(done + cloud, pair < total, other=1)
        joined = tl.load(ranks + (cloud * points + witness)[:, None] * points + vertices[None, :],
                         valid, other=0)
        rank = edge[:, None] + 1
        candidate = (score < rank) & (joined >= rank) & ((edge < limit) & ~finished)[:, None]
        tl.store(flags + pair[:, None] * points + vertices[None, :], candidate, valid)
