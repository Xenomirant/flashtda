'''
Compiled CUDA kernels (PyTorch backend), the first route on CUDA; the tensor kernels are the reference and the
fallback (CPU, `_tuning.COMPILED = False`), and tests/test_compiled.py checks that both give the same pairs.

Why: the tensor kernels of small problems are bound by launches, not by work. The elder rule on the graph of basins
of a smooth 64^3 volume (300 nodes) took 780 launches as Boruvka rounds and the Kruskal reconstruction tree
(`sparse.h0_pairs`); here it is one launch. Likewise the descent of every pixel to its basin and the edges between
basins: the tensor kernel goes over the directions of the grid as shifted views (13 for a volume with corners, each
with its own sorts), a kernel with one thread per pixel looks at the neighbours itself. Pairing kernels work on ranks and indices. The soft lune kernel computes detached float32 weights.

The sources below are built ahead of time into fatbins (`scripts/build_kernels.py`, the modules of MODULES) and
launched through the CUDA driver (`_driver`): no compilation at the first call, no CuPy, no wheel per CUDA major (until
2026-12-09 CuPy compiled them at the first use, 2.5-3 s once per machine). Tensors are passed without a copy, on
PyTorch's current stream. `_tuning.COMPILED = False` turns the kernels off.
'''
from pathlib import Path

import torch

from . import _driver, _tuning
from ._driver import i32, i64, u64
from .._checks import require

_KRUSKAL = r'''
extern "C" __global__ void kruskal(const long long* start, const long long* u, const long long* v, const long long* age,
                                   long long* parent, long long* dies, long long nodes, int graphs) {
    // One thread per graph: its edges, in the order of the filtration, are start[g] .. start[g + 1]; its nodes are
    // g * nodes .. (g + 1) * nodes, and parent is the identity on entry. The root of a component is its oldest node
    // (least age), so the root that an edge retires is the oldest node of the younger component: the elder rule.
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= graphs) return;
    long long base = g * nodes;
    for (long long e = start[g]; e < start[g + 1]; ++e) {
        long long a = base + u[e], b = base + v[e];
        while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; }
        while (parent[b] != b) { parent[b] = parent[parent[b]]; b = parent[b]; }
        if (a == b) { dies[e] = -1; continue; }
        if (age[a] < age[b]) { long long t = a; a = b; b = t; }    // a is the younger root
        parent[a] = b;
        dies[e] = a - base;
    }
}
'''
_GRID = r"""
// Grids of X x Y x Z pixels (an image has X = 1), `total` pixels over all volumes of the batch, one thread per pixel.
// Neighbours: the 6 (4) along the axes, or with `corners` the 26 (8) that touch.
#define PIXEL PIXEL_FROM(0)
#define PIXEL_FROM(start) \
    long long g = (start) + blockIdx.x * (long long)blockDim.x + threadIdx.x; \
    if (g >= total) return; \
    long long n = (long long)X * Y * Z, first = g - g % n, i = g % n; \
    int z = i % Z, y = (i / Z) % Y, x = i / ((long long)Y * Z);
#define NEIGHBOURS(from) \
    for (int dx = from; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) { \
        if (!(dx | dy | dz) || (!corners && abs(dx) + abs(dy) + abs(dz) != 1)) continue; \
        if (x + dx < 0 || x + dx >= X || y + dy < 0 || y + dy >= Y || z + dz < 0 || z + dz >= Z) continue; \
        long long j = ((long long)(x + dx) * Y + (y + dy)) * Z + (z + dz);

extern "C" __global__ void descend(const long long* rank, long long* lowest, int X, int Y, int Z, int corners, long long total) {
    // the pixel of least rank among a pixel and its neighbours (numbered within the volume)
    PIXEL
    long long best = i, least = rank[g];
    NEIGHBOURS(-1)
        if (rank[first + j] < least) { least = rank[first + j]; best = j; }
    }
    lowest[g] = best;
}

extern "C" __global__ void follow(long long* lowest, long long n, long long total, unsigned long long* open) {
    // Pointer jumping in place: a pixel moves its pointer up to 8 pointers further (others move theirs meanwhile, always
    // along the same chain, so every value read is on the pixel's way down). `open` counts the pixels not yet at a
    // minimum. A chain of length L closes in about log(L) launches; walking it pixel by pixel took 9 ms on images
    // 2 pixels wide, whose padded border is one chain of 65,000 pixels.
    long long g = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (g >= total) return;
    long long first = g - g % n, p = lowest[g];
    for (int hop = 0; hop < 8; ++hop) {
        long long q = lowest[first + p];
        if (q == p) { lowest[g] = p; return; }
        p = q;
    }
    lowest[g] = p;
    atomicAdd(open, 1ULL);
}

extern "C" __global__ void between(const long long* rank, const long long* basin, const long long* offset, long long* count,
                                   long long* later, long long* earlier, int X, int Y, int Z, int corners, long long total, int write,
                                   long long start, long long base) {
    // The edges between two basins, every pair of adjacent pixels once (from its end of smaller index): counted, or
    // written from offset[g] - base on as (later pixel, earlier pixel) in the order of the ranks, for the pixels from
    // start to total. Of the edges of a pixel to one other basin only the lowest is kept (only the lowest edge between
    // two basins can join them): a smooth 256^3 volume has 65M edges between basins with corners.
    PIXEL_FROM(start)
    long long other[13], high[13], low[13], end[13];
    int c = 0;
    NEIGHBOURS(0)
        if (j <= i || basin[g] == basin[first + j]) continue;
        long long o = basin[first + j], p = rank[g], q = rank[first + j];
        long long h = p > q ? p : q, l = p > q ? q : p;            // the ranks of its later and of its earlier pixel order the edges
        int k = 0;
        while (k < c && other[k] != o) ++k;
        if (k == c) { other[c] = o; high[c] = h; low[c] = l; end[c] = j; ++c; }
        else if (h < high[k] || (h == high[k] && l < low[k])) { high[k] = h; low[k] = l; end[k] = j; }
    }
    if (!write) { count[g] = c; return; }
    for (int k = 0; k < c; ++k) {
        bool mine = rank[g] > rank[first + end[k]];
        later[offset[g] - base + k] = mine ? i : end[k];
        earlier[offset[g] - base + k] = mine ? end[k] : i;
    }
}
"""
_PATHS = r"""
#include <cooperative_groups.h>

__device__ __forceinline__ long long arrive(unsigned long long key, const int* next, const bool* critical, long long span,
                                            unsigned long long* keys, int* parity, unsigned long long mask, long long* ends,
                                            unsigned long long* ended, long long base) {
    // the (up to 3) arrivals of one entry of the front, as in `advance`; the ends at base + their number in the step.
    // Returns the change of the number of odd keys of the table
    long long odd = 0, column = key / span, edge = key % span;
    for (int k = 0; k < 3; ++k) {
        long long to = next[3 * edge + k];
        if (to < 0) continue;
        unsigned long long arrival = column * span + to, h = arrival;
        if (critical[to]) { ends[base + atomicAdd(ended, 1ULL)] = arrival; continue; }
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33;
        for (unsigned long long slot = h & mask;; slot = (slot + 1) & mask) {
            unsigned long long seen = atomicCAS(keys + slot, ~0ULL, arrival);
            if (seen == ~0ULL || seen == arrival) { odd += (atomicXor(parity + slot, 1) & 1) ? -1 : 1; break; }
        }
    }
    return odd;
}

extern "C" __global__ void walk(unsigned long long* keys0, int* parity0, unsigned long long* keys1, int* parity1,
                                long long capacity, const long long* first, long long entries, const int* next,
                                const bool* critical, long long span, long long* ends, long long room,
                                unsigned long long* state) {
    // All the remaining steps of `advance` and `collect` in one cooperative launch, one grid barrier a step: the front of a
    // step is the keys of odd parity in the table of the step before (the first front: `first`, `entries` keys), read and
    // cleared slot by slot while their arrivals go into the other table, of the size the host loop gives the step (a power
    // of two at least 4 F, at least 1024). A step starts only when its table fits in `capacity` slots and its ends in
    // `room` (counted before the step, from the values of the step before: every thread decides the same); otherwise the
    // walk stops with nothing of that step done. state: [0, 3) odd keys and [3, 6) ends of a step (modulo 3: one slot is
    // written, one read and one cleared in a step); in: [6] the ends so far, [8] and [9] the slots and the table of the
    // front when a table holds it (`entries` then its size; [8] 0: the front is `first`); out: [6] the ends, [7] the
    // front F, [8] the slots of the table holding it (0: still `first`), [9] which table, [10] 1 if it stopped short
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    unsigned long long t = grid.thread_rank(), threads = grid.size();
    long long F = entries, base = (long long)state[6], slots_in = (long long)state[8];
    int s = slots_in ? (int)(state[9] ^ 1) : 0;                    // from the table state[9] when it holds the front
    bool stopped = false;
    while (F > 0) {
        long long slots = 1024;
        while (slots < 4 * F) slots <<= 1;
        if (slots > capacity || base + 3 * F > room) { stopped = true; break; }
        unsigned long long* keys_out = (s & 1) ? keys1 : keys0;
        int* parity_out = (s & 1) ? parity1 : parity0;
        unsigned long long* keys_in = (s & 1) ? keys0 : keys1;
        int* parity_in = (s & 1) ? parity0 : parity1;
        if (t == 0) { state[(s + 1) % 3] = 0; state[3 + (s + 1) % 3] = 0; }
        unsigned long long* ended = state + 3 + s % 3;
        long long n = slots_in ? slots_in : F, odd = 0;
        for (long long i = t; i < n; i += threads) {
            unsigned long long key;
            if (slots_in) {
                int p = parity_in[i];
                key = keys_in[i];
                keys_in[i] = ~0ULL;
                parity_in[i] = 0;
                if (!(p & 1)) continue;
            } else {
                key = first[i];
            }
            odd += arrive(key, next, critical, span, keys_out, parity_out, slots - 1, ends, ended, base);
        }
        for (int d = 16; d; d >>= 1) odd += __shfl_down_sync(0xffffffff, odd, d);   // one atomic a warp: one per arrival on
        if ((threadIdx.x & 31) == 0 && odd) atomicAdd(state + s % 3, (unsigned long long)odd);   // one counter was the cost
        grid.sync();
        F = (long long)state[s % 3];
        base += (long long)state[3 + s % 3];
        slots_in = slots;
        ++s;
    }
    if (t == 0) {
        state[6] = base; state[7] = F; state[8] = slots_in; state[9] = (s & 1) ? 0 : 1; state[10] = stopped;
    }
}

extern "C" __global__ void advance(const long long* front, long long entries, const int* next, const bool* critical, long long span,
                                   unsigned long long* keys, int* parity, unsigned long long mask, long long* ends, unsigned long long* counts) {
    // One step of the gradient paths of all columns at once. An entry of the front is column * span + edge, the edge not
    // critical; it goes on to its (up to 3) next edges. An arrival at a critical edge is the end of a path and is
    // appended to `ends` (counts[0] of them so far); any other arrival toggles its key in an open-addressing table, so
    // the keys left with odd parity are the next front (arrivals in pairs cancel: the paths are counted modulo 2).
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (t >= entries) return;
    long long column = front[t] / span, edge = front[t] % span;
    for (int k = 0; k < 3; ++k) {
        long long to = next[3 * edge + k];
        if (to < 0) continue;
        unsigned long long key = column * span + to, h = key;
        if (critical[to]) { ends[atomicAdd(counts, 1ULL)] = key; continue; }
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33;
        for (unsigned long long slot = h & mask;; slot = (slot + 1) & mask) {
            unsigned long long seen = atomicCAS(keys + slot, ~0ULL, key);
            if (seen == ~0ULL || seen == key) { atomicXor(parity + slot, 1); break; }
        }
    }
}

extern "C" __global__ void collect(unsigned long long* keys, int* parity, long long slots, long long* front, unsigned long long* counts) {
    // the keys of odd parity become the next front (counts[1] of them), and the table is cleared for the step after
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (t >= slots) return;
    if (parity[t] & 1) front[atomicAdd(counts + 1, 1ULL)] = keys[t];
    keys[t] = ~0ULL;
    parity[t] = 0;
}
"""
_MST = r"""
// Boruvka's algorithm on a batch of complete graphs with weights D (clouds x n x n), one thread per vertex; the same
// rounds and the same order of the edges (weight, smaller end, larger end) as `mst._mst_boruvka`.
#define VERTEX \
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; \
    if (t >= total) return; \
    long long first = t - t % n, i = t % n;

__device__ inline KEY ordered(WEIGHT w) {                                 // an unsigned integer in the order of the weights
    KEY u; memcpy(&u, &w, sizeof(WEIGHT));
    return (u >> (8 * sizeof(KEY) - 1)) ? ~u : (u | ((KEY)1 << (8 * sizeof(KEY) - 1)));
}

extern "C" __global__ void lightest(const WEIGHT* D, const long long* comp, KEY* weight, long long* code, KEY* low, long long n, long long total) {
    // the lightest edge of every vertex to another component, and the least weight over each component (at its label):
    // a warp per vertex, its lanes along the row (reads in order; one thread per row read it 7-8 times slower than
    // the bandwidth, 2026-12-09), the least weight with ties to the first column, as a scan of the row
    long long t = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (t >= total) return;                                        // a whole warp: t is the same in its lanes
    long long first = t - t % n, i = t % n;
    const WEIGHT* row = D + t * n;
    long long c = comp[t], best = -1;
    WEIGHT w = 0;
    for (long long j = lane; j < n; j += 32)
        if (comp[first + j] != c && (best < 0 || row[j] < w)) { w = row[j]; best = j; }
    for (int off = 16; off; off >>= 1) {
        WEIGHT ow = __shfl_down_sync(0xffffffff, w, off);
        long long ob = __shfl_down_sync(0xffffffff, best, off);
        if (ob >= 0 && (best < 0 || ow < w || (!(w < ow) && ob < best))) { w = ow; best = ob; }
    }
    if (lane) return;
    code[t] = best < 0 ? -1 : (i < best ? i * n + best : best * n + i);
    if (best < 0) return;
    weight[t] = ordered(w);
    atomicMin(low + first + c, weight[t]);
}

#ifdef DOUBLE
#define SUB __dsub_rn
#define MUL __dmul_rn
#define ADD __dadd_rn
#define ROOT __dsqrt_rn
#else
#define SUB __fsub_rn
#define MUL __fmul_rn
#define ADD __fadd_rn
#define ROOT __fsqrt_rn
#endif

#define TILE 64                                                     // vertices (rows) and partners (columns) of a tile
#define TK 16                                                       // coordinates of a tile in shared memory

extern "C" __global__ void lightest_points(const WEIGHT* x, const bool* absent, const long long* comp, KEY* weight, long long* code,
                                           KEY* low, long long n, long long total, int d) {
    // `lightest` on the distances of a batch of clouds (clouds x n x d) computed where they are needed, without the n x n
    // matrix: the differences squared and added in the order of the coordinates, without fused multiply-adds, and a
    // rounded square root (the formula of `distances.pairwise_distances`). A point with a NaN coordinate is absent, and a
    // NaN distance (infinite coordinates) too: such edges weigh +inf, above every other, as the one weight that
    // `mst_edges` gives them. Ties go to the smaller vertex, as in `lightest`.
    // A block of 256 threads takes 64 vertices of one cloud against all its points, 64 at a time, as the tiles of a
    // matrix product: each thread holds 4 x 4 distances, and the coordinates of both tiles come from shared memory
    // (8 loads for 16 differences; with one load per difference the kernel was bound by them).
    __shared__ WEIGHT xi[TK][TILE + 1], xj[TK][TILE + 1];
    const WEIGHT inf = (WEIGHT)(1.0 / 0.0);
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    long long tiles = (n + TILE - 1) / TILE, first = blockIdx.x / tiles * n, i0 = blockIdx.x % tiles * TILE;
    long long ci[4], bj[4];
    bool ai[4];
    WEIGHT bw[4];
    for (int a = 0; a < 4; ++a) {
        long long i = i0 + ty * 4 + a;
        ci[a] = i < n ? comp[first + i] : -1;
        ai[a] = i < n && absent[first + i];
        bj[a] = -1;
        bw[a] = inf;
    }
    for (long long j0 = 0; j0 < n; j0 += TILE) {
        WEIGHT sq[4][4];
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) sq[a][b] = 0;
        for (int k0 = 0; k0 < d; k0 += TK) {
            for (int q = threadIdx.x; q < TILE * TK; q += 256) {
                int r = q / TK, k = q % TK;
                bool in = k0 + k < d;
                xi[k][r] = in && i0 + r < n ? x[(first + i0 + r) * d + k0 + k] : 0;
                xj[k][r] = in && j0 + r < n ? x[(first + j0 + r) * d + k0 + k] : 0;
            }
            __syncthreads();
            int kmax = min(TK, d - k0);
            for (int k = 0; k < kmax; ++k) {
                WEIGHT p[4], q[4];
                for (int a = 0; a < 4; ++a) p[a] = xi[k][ty * 4 + a];
                for (int b = 0; b < 4; ++b) q[b] = xj[k][tx * 4 + b];
                for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
                    WEIGHT diff = SUB(p[a], q[b]);
                    sq[a][b] = ADD(sq[a][b], MUL(diff, diff));
                }
            }
            __syncthreads();
        }
        for (int b = 0; b < 4; ++b) {                              // partners in increasing order: the first least stays
            long long j = j0 + tx * 4 + b;
            if (j >= n) break;
            long long cj = comp[first + j];
            bool aj = absent[first + j];
            for (int a = 0; a < 4; ++a) {
                if (ci[a] < 0 || cj == ci[a]) continue;
                WEIGHT dist = inf;
                if (!ai[a] && !aj) {
                    dist = sq[a][b] <= 0 ? 0 : ROOT(sq[a][b]);
                    if (dist != dist) dist = inf;
                }
                if (bj[a] < 0 || dist < bw[a]) { bw[a] = dist; bj[a] = j; }
            }
        }
    }
    for (int a = 0; a < 4; ++a) {                                  // the 16 threads of a row of the tile
        for (int off = 8; off; off >>= 1) {
            WEIGHT w2 = __shfl_down_sync(0xffffffff, bw[a], off, 16);
            long long j2 = __shfl_down_sync(0xffffffff, bj[a], off, 16);
            if (j2 >= 0 && (bj[a] < 0 || w2 < bw[a] || (w2 == bw[a] && j2 < bj[a]))) { bw[a] = w2; bj[a] = j2; }
        }
        long long i = i0 + ty * 4 + a;
        if (tx || i >= n) continue;
        long long t = first + i;
        code[t] = bj[a] < 0 ? -1 : (i < bj[a] ? i * n + bj[a] : bj[a] * n + i);
        if (bj[a] < 0) continue;
        weight[t] = ordered(bw[a]);
        atomicMin(low + first + ci[a], weight[t]);
    }
}

extern "C" __global__ void choose(const long long* comp, const KEY* weight, const long long* code, const KEY* low, unsigned long long* pick,
                                  long long n, long long total) {
    // the edge of every component: among its vertices with the least weight, the least edge
    VERTEX
    if (code[t] >= 0 && weight[t] == low[first + comp[t]]) atomicMin(pick + first + comp[t], (unsigned long long)code[t]);
}

extern "C" __global__ void hook(const long long* comp, const unsigned long long* pick, long long* pointer, long long n, long long total) {
    // a component points to the component at the other end of its edge
    VERTEX
    unsigned long long e = pick[t];
    if (comp[t] != i || e == ~0ULL) { pointer[t] = i; return; }
    long long a = comp[first + e / n], b = comp[first + e % n];
    pointer[t] = a == i ? b : a;
}

extern "C" __global__ void settle(const unsigned long long* pick, const long long* pointer, long long* root, long long* kept,
                                  unsigned long long* found, long long n, long long total) {
    // an edge chosen from both sides is kept once, and the smaller of its two components becomes the root
    VERTEX
    long long p = pointer[t];
    bool has = pick[t] != ~0ULL, twice = has && p != i && pointer[first + p] == i;
    root[t] = twice && i < p ? i : p;
    bool keep = has && !(twice && i > p);
    kept[t] = keep ? (long long)pick[t] : -1;
    if (keep) atomicAdd(found, 1ULL);
}

extern "C" __global__ void relabel(const long long* root, const long long* comp, long long* next, long long n, long long total) {
    VERTEX
    long long c = comp[t];
    while (root[first + c] != c) c = root[first + c];
    next[t] = c;
}
"""
_REDUCE = r"""
// The rounds of `_f2.reduce_compacting` on packed bits (coordinate k is bit k % bits of word k / bits), one thread per
// column. `claim`: the earliest column with each pivot owns it. `add`: every other column with that pivot gets the owner
// added (an owner is not changed in the round, so reading it is safe) and its pivot falls. SpecSeq++ (Chen et al. 2025)
// runs the same round as three kernels on sparse columns.
__device__ inline long long top(const long long* v, int word, int bits) {
    for (; word >= 0; --word)
        if (v[word]) return (long long)word * bits + 63 - __clzll(v[word]);
    return -1;
}

extern "C" __global__ void claim(const long long* vecs, const long long* cloud, long long* pivot, long long* owner,
                                 long long columns, int words, int bits, long long K, int first) {
    long long j = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (j >= columns) return;
    if (first) pivot[j] = top(vecs + j * words, words - 1, bits);
    if (pivot[j] >= 0) atomicMin(owner + cloud[j] * K + pivot[j], j);
}

extern "C" __global__ void add(long long* vecs, const long long* cloud, long long* pivot, const long long* owner,
                               long long columns, int words, int bits, long long K, unsigned long long* changed) {
    long long j = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (j >= columns || pivot[j] < 0) return;
    long long o = owner[cloud[j] * K + pivot[j]];
    if (o == j) return;
    long long* mine = vecs + j * words;
    const long long* other = vecs + o * words;
    int last = pivot[j] / bits;                                    // both columns are empty above their common pivot
    for (int w = 0; w <= last; ++w) mine[w] ^= other[w];
    pivot[j] = top(mine, last, bits);
    atomicAdd(changed, 1ULL);
}
"""
_ELDER = r"""
// The elder rule on large graphs, in rounds; one thread per edge or per node. Edges are in the order of the filtration
// (their index is their time), nodes have distinct ages. In a round every node points along its lowest edge; the older
// node of a pair that point at each other is a root. Going up from a node, the pointers' edges only get lower, so when
// its own edge enters, everything above is already one component: a node with an older node above it dies at its edge,
// and joins the nearest node above that does not die (which is the oldest of what joins it). The other nodes wait.
#define NONE 0x7fffffffffffffffLL

extern "C" __global__ void lowest(const long long* u, const long long* v, long long* low, long long edges) {
    long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (e >= edges || u[e] == v[e]) return;
    atomicMin(low + u[e], e);
    atomicMin(low + v[e], e);
}

extern "C" __global__ void point(const long long* u, const long long* v, const long long* low, const long long* age, long long* parent,
                                 long long nodes) {
    long long m = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (m >= nodes) return;
    long long e = low[m];
    if (e == NONE) { parent[m] = m; return; }
    long long o = u[e] == m ? v[e] : u[e];
    parent[m] = low[o] == e && age[m] < age[o] ? m : o;
}

extern "C" __global__ void judge(const long long* parent, const long long* age, const long long* low, long long* dies, bool* dead,
                                 long long per_graph, long long nodes) {
    long long m = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (m >= nodes) return;
    dead[m] = false;
    for (long long x = m; parent[x] != x;) {
        x = parent[x];
        if (age[x] < age[m]) { dead[m] = true; dies[low[m]] = per_graph ? m % per_graph : m; return; }
    }
}

extern "C" __global__ void join(long long* u, long long* v, const long long* parent, const bool* dead, long long edges, unsigned long long* left) {
    long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (e >= edges || u[e] == v[e]) return;
    long long a = u[e], b = v[e];
    while (dead[a]) a = parent[a];
    while (dead[b]) b = parent[b];
    u[e] = a; v[e] = b;
    if (a != b) atomicAdd(left, 1ULL);
}
"""
_SPARSE = r"""
#include <cooperative_groups.h>
// The rounds of `_REDUCE` on sparse columns: a column is a sorted run arena[start .. start + length) of its coordinates,
// its pivot the last of them. A column that does not own its pivot gets the owner added: the two runs are merged by its
// thread (equal coordinates cancel) into fresh room at the end of the arena, taken with one atomic addition. An owner
// is not changed in the round, and nobody reads a column that is not an owner, so the new run is put in place at once.
// Without room the column is left as it is (`full` is set; the host makes room and the next round takes it again).
__device__ __forceinline__ bool merge(long long* arena, long long* start, long long* length, long long j, long long o,
                                      long long room, unsigned long long* state) {
    // column j + column o into fresh room at the end of the arena (equal coordinates cancel); false without room
    long long na = length[j], nb = length[o];
    long long at = atomicAdd(state, (unsigned long long)(na + nb - 2));      // the common pivot cancels
    if (at + na + nb - 2 > room) return false;
    const long long* a = arena + start[j];
    const long long* b = arena + start[o];
    long long* out = arena + at;
    long long i = 0, k = 0, n = 0;
    while (i < na && k < nb) {
        if (a[i] < b[k]) out[n++] = a[i++];
        else if (a[i] > b[k]) out[n++] = b[k++];
        else { ++i; ++k; }
    }
    while (i < na) out[n++] = a[i++];
    while (k < nb) out[n++] = b[k++];
    start[j] = at;
    length[j] = n;
    return true;
}

extern "C" __global__ void claim(const long long* arena, const long long* start, const long long* length, const long long* cloud,
                                 long long* pivot, long long* owner, long long columns, long long K) {
    long long j = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (j >= columns) return;
    pivot[j] = length[j] ? arena[start[j] + length[j] - 1] : -1;
    if (pivot[j] >= 0) atomicMin(owner + cloud[j] * K + pivot[j], j);
}

extern "C" __global__ void add(long long* arena, long long* start, long long* length, const long long* cloud, const long long* pivot,
                               const long long* owner, long long columns, long long K, long long room, unsigned long long* state) {
    // state: [0] the end of the arena, [1] columns changed, [2] full
    long long j = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (j >= columns || pivot[j] < 0) return;
    long long o = owner[cloud[j] * K + pivot[j]];
    if (o == j) return;
    atomicAdd(state + 1, 1ULL);
    if (!merge(arena, start, length, j, o, room, state)) state[2] = 1;
}

__device__ __forceinline__ void push(long long j, long long round, long long* stamp, long long* next, unsigned long long* count) {
    // j into the list of the next round, once
    if (atomicMax(stamp + j, round + 1) < round + 1)
        next[atomicAdd(count, 1ULL)] = j;
}

__device__ __forceinline__ long long lower(const long long* x, long long n, long long v) {
    long long lo = 0, hi = n;                                      // the first place in x[0, n) not below v
    while (lo < hi) { long long mid = (lo + hi) >> 1; if (x[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
}

__device__ __forceinline__ int block_scan(int f, int* warps, int* total) {
    // exclusive prefix sum of f over the block (whole warps, at most 1024 threads); the sum in total
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5, x = f;
    for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffff, x, d); if (lane >= d) x += y; }
    if (lane == 31) warps[w] = x;
    __syncthreads();
    if (w == 0) {
        int v = lane < nw ? warps[lane] : 0;
        for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffff, v, d); if (lane >= d) v += y; }
        if (lane < nw) warps[lane] = v;
    }
    __syncthreads();
    int excl = x - f + (w ? warps[w - 1] : 0);
    *total = warps[nw - 1];
    __syncthreads();
    return excl;
}

__device__ void block_merge(long long* arena, long long* start, long long* length, long long j, long long o, long long room,
                            unsigned long long* state) {
    // `merge` by the whole block (every thread, the same j and o): an entry x of one column has r entries of the other
    // below it, c of them in both columns; it is kept unless the other holds it, at place (its place) + r - 2 c. The
    // places of all entries at once, from a binary search each and a prefix sum of "in both" (not one thread's walk
    // through both columns: 7,800 steps at about 60 ns each, the last 2,800 rounds of a rough 256^3)
    __shared__ long long at_shared;
    __shared__ int warps[32];
    long long na = length[j], nb = length[o];
    if (threadIdx.x == 0) at_shared = (long long)atomicAdd(state, (unsigned long long)(na + nb - 2));
    __syncthreads();
    long long at = at_shared;
    __syncthreads();
    if (at + na + nb - 2 > room) { if (threadIdx.x == 0) state[2] = 1; return; }
    const long long* col[2] = {arena + start[j], arena + start[o]};
    long long n[2] = {na, nb}, both = 0;
    for (int side = 0; side < 2; ++side) {
        const long long* x = col[side]; const long long* y = col[side ^ 1];
        long long nx = n[side], ny = n[side ^ 1], before = 0;
        for (long long base = 0; base < nx; base += blockDim.x) {
            long long i = base + threadIdx.x, r = 0, v = 0;
            int f = 0, total;
            if (i < nx) { v = x[i]; r = lower(y, ny, v); f = r < ny && y[r] == v; }
            long long c = before + block_scan(f, warps, &total);
            if (i < nx && !f) arena[at + i + r - 2 * c] = v;
            before += total;
        }
        both = before;
    }
    if (threadIdx.x == 0) { start[j] = at; length[j] = na + nb - 2 * both; }
    __syncthreads();
}

extern "C" __global__ void rounds(long long* arena, long long* start, long long* length, const long long* cloud,
                                  long long* pivot, long long* owner, long long G, long long K, long long room,
                                  long long* lists, long long* stamp, unsigned long long* state) {
    // The rounds of `claim` and `add` in one cooperative launch, two grid barriers a round, on a list of the columns that
    // can change: those changed in the round and the owners a smaller column displaced in it (a column not listed owns
    // its pivot or has none: it would only claim it again). A displaced owner is added a round later than in `add`; the
    // owners are the same (the pivots of a reduced matrix do not depend on the order of additions). Stops when the arena is
    // full, the list of the next round kept (the host makes room and launches again). state: [0] the end of the arena,
    // [2] full; [3] the size of the list, [4] which of the two lists (lists: 3 G, the third for the long merges), [5] the
    // round (in and out); [6, 9) the sizes of the lists made in a round and [9, 12) of the long merges, modulo 3 (one
    // written, one read, one cleared in a round)
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    unsigned long long t = grid.thread_rank(), threads = grid.size();
    long long n = (long long)state[3], round = (long long)state[5];
    int which = (int)state[4];
    while (n > 0) {
        const long long* list = lists + which * G;
        long long* next = lists + (which ^ 1) * G;
        unsigned long long* count = state + 6 + round % 3;
        if (t == 0) state[6 + (round + 1) % 3] = 0;
        for (long long i = t; i < n; i += threads) {
            long long j = list[i];
            long long p = length[j] ? arena[start[j] + length[j] - 1] : -1;
            pivot[j] = p;
            if (p < 0) continue;
            long long was = atomicMin(owner + cloud[j] * K + p, j);
            if (was > j && was < G) push(was, round, stamp, next, count);
        }
        grid.sync();
        long long* longs = lists + 2 * G;                          // the merges longer than a warp, by a block each: one
        // thread's merge of 256 entries (~15 us) set the round's time once the long ones went to blocks (rough 256^3
        // degree 1: 313 -> 262 ms; rough 128^3 72 -> 42); the many short merges of the first rounds stay a thread's
        unsigned long long* many = state + 9 + round % 3;
        if (t == 0) state[9 + (round + 1) % 3] = 0;
        for (long long i = t; i < n; i += threads) {
            long long j = list[i], p = pivot[j];
            if (p < 0) continue;
            long long o = owner[cloud[j] * K + p];
            if (o == j) continue;
            if (length[j] + length[o] > 32) { longs[atomicAdd(many, 1ULL)] = j; continue; }
            if (!merge(arena, start, length, j, o, room, state)) state[2] = 1;
            push(j, round, stamp, next, count);                    // changed, or to be taken again after the room is made
        }
        grid.sync();
        for (long long i = blockIdx.x, m = (long long)*many; i < m; i += gridDim.x) {
            long long j = longs[i];
            block_merge(arena, start, length, j, owner[cloud[j] * K + pivot[j]], room, state);
            if (threadIdx.x == 0) push(j, round, stamp, next, count);
        }
        grid.sync();
        n = (long long)state[6 + round % 3];
        which ^= 1;
        ++round;
        if (state[2]) break;
    }
    if (t == 0) { state[3] = n; state[4] = which; state[5] = round; }
}
"""

_LUNES = r"""
// The lunes of edges of a batch of clouds (`h1.rips_h1_pairs`), one warp per edge. The lune of uv lies among the
// vertices nearer to u than v and among those nearer to v than u, so the warp scans the nearest list of the end a with
// fewer such vertices, up to the other end o (included): X(w) = max(rank aw, rank ow). The least X is the rank of uv
// itself when the lune is empty (a and o give it), otherwise it is taken by one vertex, the minimax witness w0. The
// candidates are the lune vertices w (X(w) < rank) not joined to w0 by an edge shorter than uv.
#define LUNE(b, e) \
    long long rank = (e) + 1, cloud = (b) * (long long)n; \
    long long u = eu[(b) * m + (e)], v = ev[(b) * m + (e)]; \
    int pu = place[(cloud + u) * n + v], pv = place[(cloud + v) * n + u]; \
    long long a = pu <= pv ? u : v, o = pu <= pv ? v : u; \
    int width = (pu <= pv ? pu : pv) + 1; \
    const long long* near = nearest + (cloud + a) * n; \
    const int* near_rank = nearest_rank + (cloud + a) * n; \
    const int* row_o = R + (cloud + o) * n;
#define WARP \
    long long t = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / 32; \
    int lane = threadIdx.x % 32;

extern "C" __global__ void lune_min(const int* R, const long long* nearest, const int* nearest_rank, const int* place,
                                    const long long* eu, const long long* ev, const long long* count, const bool* done,
                                    long long m, long long lo, long long span, int n, int B,
                                    int* small, long long* witness, long long* found) {
    // the edges of ranks lo + 1 .. lo + span: the least X and its vertex, and the number of candidates (0 where the
    // edge is not live)
    WARP
    if (t >= (long long)B * span) return;
    long long b = t / span;
    LUNE(b, lo + t % span)
    int best = 2147483647;
    long long best_w = a;
    for (int j = lane; j < width; j += 32) {
        long long w = near[j];
        int x = max(near_rank[j], row_o[w]);
        if (x < best) { best = x; best_w = w; }
    }
    for (int k = 16; k; k >>= 1) {
        int x = __shfl_down_sync(0xffffffff, best, k);
        long long w = __shfl_down_sync(0xffffffff, best_w, k);
        if (x < best) { best = x; best_w = w; }
    }
    best = __shfl_sync(0xffffffff, best, 0);
    best_w = __shfl_sync(0xffffffff, best_w, 0);
    if (lane == 0) { small[t] = best; witness[t] = best_w; }
    long long hits = 0;
    if (best < rank && rank <= count[b] && !done[b]) {
        const int* row_w0 = R + (cloud + best_w) * n;
        for (int j = lane; j < width; j += 32) {
            long long w = near[j];
            hits += max(near_rank[j], row_o[w]) < rank && row_w0[w] >= rank;
        }
    }
    for (int k = 16; k; k >>= 1) hits += __shfl_down_sync(0xffffffff, hits, k);
    if (lane == 0) found[t] = hits;
}

extern "C" __global__ void lune_list(const int* R, const long long* nearest, const int* nearest_rank, const int* place,
                                     const long long* eu, const long long* ev, const long long* found, const long long* offset,
                                     const long long* witness, long long m, long long lo, long long span, int n, int B,
                                     long long* candidate) {
    // the candidates of every edge, in the order of the nearest list, from offset[t] on
    WARP
    if (t >= (long long)B * span || found[t] == 0) return;
    LUNE(t / span, lo + t % span)
    const int* row_w0 = R + (cloud + witness[t]) * n;
    long long at = offset[t];
    for (int j0 = 0; j0 < width; j0 += 32) {
        int j = j0 + lane;
        bool hit = false;
        long long w = 0;
        if (j < width) {
            w = near[j];
            hit = max(near_rank[j], row_o[w]) < rank && row_w0[w] >= rank;
        }
        unsigned mask = __ballot_sync(0xffffffff, hit);
        if (hit) candidate[at + __popc(mask & ((1u << lane) - 1))] = w;
        at += __popc(mask);
    }
}

extern "C" __global__ void lune_keep(const int* R, const long long* nearest, const int* nearest_rank, const int* place,
                                     const long long* eu, const long long* ev, const long long* cb, const long long* ce,
                                     const long long* cw, const long long* cw0, long long m, int n, long long total, bool* keep) {
    // the component rule for every candidate w of an edge with witness w0: w is dropped when a lune vertex x joined to
    // w (by an edge shorter than uv) is joined to w0 or smaller than w; the lune is scanned until one is found
    WARP
    if (t >= total) return;
    LUNE(cb[t], ce[t])
    long long w = cw[t];
    const int* row_w = R + (cloud + w) * n;
    const int* row_w0 = R + (cloud + cw0[t]) * n;
    bool drop = false;
    for (int j0 = 0; j0 < width && !drop; j0 += 32) {
        int j = j0 + lane;
        bool d = false;
        if (j < width) {
            long long x = near[j];
            d = x != w && max(near_rank[j], row_o[x]) < rank && row_w[x] < rank && (row_w0[x] < rank || x < w);
        }
        drop = __any_sync(0xffffffff, d);
    }
    if (lane == 0) keep[t] = !drop;
}
"""
_SMALL_H1 = r'''
using Bits = unsigned long long;
// The low 64 bits stay in shared memory. Larger cycle spaces use
// two additional words per label, accessed only by the affected blocks.
struct alignas(16) Extra {
    Bits mid, top;
    __device__ Extra operator^(Extra b) const { return {mid ^ b.mid, top ^ b.top}; }
    __device__ explicit operator bool() const { return (mid | top) != 0; }
    __device__ int highest() const { return top ? 191-__clzll(top) : 127-__clzll(mid); }
};

// One block per cloud. An edge is encoded as 64*u+v, u<v. The host
// supplies a stable permutation of the complete upper triangle.
extern "C" __global__ void small_h1(const int* order, const int* lengths,
                                    long long* pairs, int* counts, int n,
                                    Extra* high) {
    __shared__ unsigned short rank[64*64], edge[2016];
    __shared__ Bits lune[2016], rho[2016], pivot[192], events[32];
    __shared__ Extra upper[128];  // pivots below bit 64 have no upper part
    __shared__ int parent[64], last, births;
    const int b = blockIdx.x, t = threadIdx.x, m = n*(n-1)/2, end = lengths[b];
    if (t < 32) events[t] = 0;
    if (t == 0) last = -1;
    if (t < n) {
        rank[t*65] = m;
        parent[t] = t;
    }
    for (int k=t; k<192; k+=blockDim.x) pivot[k] = 0;
    upper[t] = {};  // exactly 128 threads
    for (int r=t; r<m; r+=blockDim.x) {
        int e = order[(long long)b*m+r];
        edge[r] = e;
        rank[e] = rank[(e%64)*64+e/64] = r;
    }
    __syncthreads();
    // Only an empty lune can create a component merge or a cycle.
    for (int r=t; r<end; r+=blockDim.x) {
        int e = edge[r], u = e/64, v = e%64;
        Bits mask = 0;
        for (int w=0; w<n; ++w)
            if (rank[64*u+w]<r && rank[64*v+w]<r) mask |= 1ULL<<w;
        // A witness adjacent to the chosen witness adds no relation.
        // In the four-vertex clique their two triangles differ by the
        // two faces already present before rank r (over F2).
        rho[r] = 0;
        if (!mask) {
            atomicOr(events + r/64, 1ULL<<(r%64));
        } else {
            int a = __ffsll(mask)-1;
            for (Bits rest = mask & (mask-1); rest; rest &= rest-1) {
                int w = __ffsll(rest)-1;
                if (rank[64*a+w]<r) mask ^= 1ULL<<w;
            }
            if (mask & (mask-1)) atomicMax(&last, r);
        }
        lune[r] = mask;
    }
    __syncthreads();
    pairs += (long long)b*192*4;
    high += (long long)b*m;
    // Kruskal sees just the empty lunes. Every skipped edge has an
    // earlier two-edge path. Assign one bit to each non-tree edge.
    if (t == 0) {
        int k = 0;
        for (int i=0; i*64<end && k<=192; ++i) {
            for (Bits set = events[i]; set; set &= set-1) {
                int r = i*64+__ffsll(set)-1;
                int e = edge[r], u = e/64, v = e%64, a = u, c = v;
                while (parent[a]!=a) a = parent[a];
                while (parent[c]!=c) c = parent[c];
                if (a!=c) parent[a] = c;
                else {
                    if (k == 192) { ++k; break; }
                    pairs[4*k] = u;
                    pairs[4*k+1] = v;
                    if (k < 64) rho[r] = 1ULL<<k;
                    ++k;
                }
            }
        }
        counts[b] = births = k;
    }
    __syncthreads();
    if (!births || births>192 || last<0) return;
    if (t < 32) events[t] = 0;

    const bool wide = births>64;
    if (wide) {
        for (int r=t; r<=last; r+=blockDim.x) high[r] = {};
        __syncthreads();
        int k = t+64;
        if (k<births) {
            int r = rank[64*pairs[4*k]+pairs[4*k+1]];
            high[r] = k<128 ? Extra{1ULL<<t, 0} : Extra{0, 1ULL<<(t-64)};
        }
        __syncthreads();
    }

    // Each retraction depends only on smaller ranks. Solve a tile in
    // parallel until no label changes. Each round fixes at least the
    // earliest unresolved rank, so the fixed point is unique.
    for (int start=0; start<=last; start+=blockDim.x) {
        int r = start+t;
        Bits mask = r<=last ? lune[r] : 0;
        int e = mask ? edge[r] : 0;
        int w = __ffsll(mask)-1;
        int a = mask ? rank[64*(e/64)+w] : 0, c = mask ? rank[64*(e%64)+w] : 0;
        Bits label = 0;
        Extra hi = {};
        do {
            Bits next = mask ? rho[a] ^ rho[c] : 0;
            Extra next_hi = wide && mask ? high[a] ^ high[c] : Extra{};
            __syncthreads();
            bool changed = next != label || (next_hi ^ hi);
            if (next != label) rho[r] = label = next;
            if ((next_hi ^ hi)) high[r] = hi = next_hi;
            if (!__syncthreads_or(changed)) break;
        } while (true);
    }
    // Keep only nonzero relations. The remaining ordered reduction
    // records the same death edge for every relation of a rank.
    for (int r=t; r<=last; r+=blockDim.x) {
        int e = edge[r], u = e/64, v = e%64;
        Bits mask = lune[r], keep = 0;
        while ((mask &= mask-1)) {
            int w = __ffsll(mask)-1;
            int a = rank[u*64+w], c = rank[v*64+w];
            if ((rho[r] ^ rho[a] ^ rho[c]) || (wide && (high[r] ^ high[a] ^ high[c])))
                keep |= 1ULL<<w;
        }
        lune[r] = keep;
        if (keep) atomicOr(events + r/64, 1ULL<<(r%64));
    }
    __syncthreads();
    if (t != 0) return;
    int live = births;
    for (int i=0; i*64<=last; ++i) {
        for (Bits set = events[i]; set; set &= set-1) {
            int r = i*64+__ffsll(set)-1;
            int e = edge[r], u = e/64, v = e%64;
            for (Bits mask = lune[r]; mask; mask &= mask-1) {
                int w = __ffsll(mask)-1;
                int a = rank[u*64+w], c = rank[v*64+w];
                Bits g = rho[r] ^ rho[a] ^ rho[c];
                Extra h = wide ? high[r] ^ high[a] ^ high[c] : Extra{};
                while (g || h) {
                    int k = h ? h.highest() : 63-__clzll(g);
                    if (h ? bool(upper[k-64]) : bool(pivot[k])) {
                        g ^= pivot[k];
                        if (h) h = h ^ upper[k-64];
                    } else {
                        if (h) upper[k-64] = h;
                        pivot[k] = g;
                        pairs[4*k+2] = u;
                        pairs[4*k+3] = v;
                        if (!--live) return;
                        break;
                    }
                }
            }
        }
    }
}
'''

_SOFT_LUNE = r'''
// One block computes a 16 x 16 tile of detached weights. Store two
// sets of rows, with an infinite diagonal to exclude the endpoints.
// The odd stride avoids shared-memory bank conflicts at a fixed witness.
extern "C" __global__ void soft_lune(const float* D, float* W, int n, float width) {
    __shared__ float rows[32][129];
    const int tiles = (n+15)/16;
    int b = blockIdx.x/(tiles*tiles);
    int left = (blockIdx.x/tiles)%tiles, right = blockIdx.x%tiles;
    if (left > right) return;
    long long offset = (long long)b*n*n;
    int t = threadIdx.x;
    for (int k=t; k<32*n; k+=256) {
        int s = k/n, w = k%n;
        int i = (s<16 ? left : right)*16 + s%16;
        rows[s][w] = (i>=n || i==w) ? __int_as_float(0x7f800000) : D[offset+i*n+w];
    }
    __syncthreads();
    int i = 16*left+t/16, j = 16*right+t%16;
    if (i>=n || j>=n || i>j) return;
    if (i==j) { W[offset+i*n+j] = 0; return; }
    float first = __int_as_float(0x7f800000);
    #pragma unroll 8
    for (int w=0; w<n; ++w)
        first = fminf(first, fmaxf(rows[t/16][w], rows[16+t%16][w]));
    float weight = 1.f/(1.f+expf((D[offset+i*n+j]-first)/width));
    W[offset+i*n+j] = W[offset+j*n+i] = weight;
}
'''


# the modules of the fatbins: name -> (source, compiler options)
MODULES = {
    "kruskal": (_KRUSKAL, ()),
    "grid": (_GRID, ()),
    "paths": (_PATHS, ()),
    "mst32": (_MST, ("-DWEIGHT=float", "-DKEY=unsigned int")),
    "mst64": (_MST, ("-DWEIGHT=double", "-DKEY=unsigned long long", "-DDOUBLE")),
    "reduce": (_REDUCE, ()),
    "elder": (_ELDER, ()),
    "sparse": (_SPARSE, ()),
    "lunes": (_LUNES, ()),
    "small_h1": (_SMALL_H1, ()),
    "histogram": ((Path(__file__).parents[1] / "cuda/h1_counts.cu").read_text(),
                  ("-std=c++17", "-DFLASHTDA_FATBIN")),
    "histogram2": ((Path(__file__).parents[1] / "cuda/h2_counts.cu").read_text(),
                   ("-std=c++17", "-DFLASHTDA_FATBIN")),
    "soft_lune": (_SOFT_LUNE, ()),
}
_kernel = _driver.Function


def available(device: torch.device, edges: int = 0):
    '''Whether the compiled kernels are to be used; for `kruskal`, with graphs of at most `edges` edges each: it walks
    the edges of a graph one after the other in one thread, which beats the launches of the tensor kernels on small
    graphs only. The kernels with one thread per pixel (`basins`, `between`) are for every size.'''
    return (device.type == "cuda" and torch.version.cuda is not None
            and _tuning.COMPILED and edges <= _tuning.COMPILED_MAX_EDGES and _driver.loadable()
            and torch.cuda.get_device_capability(device) >= (7, 5))


def soft_lune(D: torch.Tensor, width: float):
    """Symmetric, normalized float32 squared distances, no gradient."""
    import ctypes
    require(D.is_cuda and D.dtype == torch.float32 and D.ndim == 3
            and 3 <= D.shape[1] == D.shape[2] <= 128, "expected CUDA float32 (B,n,n), 3 <= n <= 128")
    B, n, _ = D.shape
    out = torch.empty(D.shape, dtype=D.dtype, device=D.device)
    tiles = (n + 15) // 16
    _kernel("soft_lune", "soft_lune")((B*tiles*tiles,), (256,), (D.contiguous(), out, i32(n), ctypes.c_float(width)))
    return out


def small_h1(D: torch.Tensor, threshold: float | None):
    """Return exact H1 pairs, or None if a cloud needs more than three words of labels."""
    require(D.is_cuda and D.ndim == 3 and D.shape[0] > 0 and 3 <= D.shape[1] == D.shape[2] <= 64,
            "small_h1 requires CUDA matrices (B, n, n), 3 <= n <= 64")
    B, n, _ = D.shape
    u, v = torch.triu_indices(n, n, offset=1, device=D.device)
    length = D[:, u, v]
    order = (64 * u + v).int()[length.argsort(dim=1, stable=True)]
    present = length < float("inf")
    if threshold is not None:
        present &= length <= threshold
    lengths = present.sum(dim=1, dtype=torch.int32)
    pairs = torch.zeros((B, 192, 4), dtype=torch.long, device=D.device)
    counts = torch.empty(B, dtype=torch.int32, device=D.device)
    high = torch.empty((*order.shape, 2), dtype=torch.long, device=D.device)
    _kernel("small_h1", "small_h1")((B,), (128,), (order.contiguous(), lengths, pairs, counts, i32(n), high))
    size = int(counts.max())
    if size > 192:
        return None
    birth, death = pairs[:, :size].split(2, dim=-1)
    return birth, death, death[..., 1] != 0


def kruskal(start: torch.Tensor, u: torch.Tensor, v: torch.Tensor, age: torch.Tensor, nodes: int):
    '''
    Kruskal's algorithm with the elder rule on a batch of graphs, sequential within a graph and one thread per graph.

    Args:
    start: (G + 1,) the edges of graph g are start[g] .. start[g + 1], in the order of the filtration
    u, v: (E,) the ends of every edge: nodes of its graph, numbered from 0 in every graph (`nodes` per graph), or
        over all graphs (`nodes` = 0)
    age: (all nodes,) the place of every node in the order in which nodes enter (the older node has the smaller age)

    Returns dies (E,): the node that an edge retires (the oldest node of the younger of the two components it joins),
    -1 for an edge inside a component. The edges with dies >= 0 are the minimum spanning forest.
    '''
    dev = age.device
    G = start.shape[0] - 1
    parent = torch.arange(age.shape[0], device=dev)
    dies = torch.empty(u.shape[0], dtype=torch.long, device=dev)
    args = [t.contiguous() for t in (start, u, v, age, parent, dies)]
    _kernel("kruskal", "kruskal")(((G + 127) // 128,), (128,), (*args, i64(nodes), i32(G)))
    return dies


def _grid(name, total, *args):
    _kernel("grid", name)(((total + 255) // 256,), (256,), args)


def _dims(shape, corners, total):
    X, Y, Z = (1,) * (3 - len(shape)) + tuple(shape)
    return i32(X), i32(Y), i32(Z), i32(corners), i64(total)


def basins(rank: torch.Tensor, shape, corners: bool):
    '''The minimum that every pixel of the flat images rank (B, n) (ranks of the values) descends to, going to the
    pixel of least rank among itself and its neighbours each time: (B, n) pixels. One thread per pixel; the chains by
    pointer jumping.'''
    B, n = rank.shape
    lowest = torch.empty_like(rank)
    open_ = torch.ones(1, dtype=torch.long, device=rank.device)
    _grid("descend", B * n, rank, lowest, *_dims(shape, corners, B * n))
    while int(open_):
        open_.zero_()
        _grid("follow", B * n, lowest, i64(n), i64(B * n), open_)
    return lowest


def between(rank: torch.Tensor, basin: torch.Tensor, shape, corners: bool):
    '''The edges of the grid between two basins of the flat images rank and basin (B, n): volume, later pixel, earlier
    pixel of every edge, the edges of a volume in a row, in pieces of at most `_tuning.CHUNK` edges (whole pixels; at
    least one piece) for the caller to thin as they come: a rough volume has 1.65 such edges per voxel (V; 2.8 for T)
    and 0.8 pairs of basins (0.3), a smooth one 0.9 (2.0) and 0.14 (0.15), and all of them at once with their sort set
    the memory of degree 0 (264 bytes per voxel, rough 128^3 V, 2026-12-09).'''
    B, n = rank.shape
    dev = rank.device
    count = torch.empty(B * n, dtype=torch.long, device=dev)
    none = count
    _grid("between", B * n, rank, basin, none, none, none, none, *_dims(shape, corners, B * n),
          i32(0), i64(0), i64(0))
    offset = torch.cumsum(count, 0) - count
    E = int(offset[-1] + count[-1]) if B * n else 0
    starts = torch.unique_consecutive(torch.searchsorted(offset, torch.arange(0, max(E, 1), _tuning.CHUNK, device=dev)))
    cuts = starts.tolist() + [B * n]
    bases = offset[starts].tolist() + [E]
    for start, stop, base, end in zip(cuts, cuts[1:], bases, bases[1:]):
        later, earlier = torch.empty(end - base, dtype=torch.long, device=dev), torch.empty(end - base, dtype=torch.long, device=dev)
        if end > base:
            _grid("between", stop - start, rank, basin, offset, none, later,
                  earlier, *_dims(shape, corners, stop), i32(1), i64(start), i64(base))
        volume = torch.repeat_interleave(torch.div(torch.arange(start, stop, device=dev), n, rounding_mode="floor"), count[start:stop])
        yield volume, later, earlier


def paths(front: torch.Tensor, nxt: torch.Tensor, critical: torch.Tensor, span: int):
    '''
    The ends of the gradient paths modulo 2 (`morse.h1_pairs`, step 4): from the entries `front` (column * span + edge),
    with the next edges of every edge `nxt` (edges, 3; int32, -1: none) and the critical edges `critical` (edges,; bool),
    the keys column * span + critical edge reached by an odd number of paths. Two launches per step of the paths (the
    arrivals, then the next front out of the table) in place of a sort, and one look at the host for the sizes. Only the
    paths still on their way are carried from step to step (sixteen rough 32^3 volumes: 300,000 at first, 10 after
    sixteen steps, with 530,000 ends by then). The buffers are made once and grow by doubling: a step with fresh
    buffers and a compaction on the host cost 100 microseconds before any work, and a smooth volume has 60 steps.
    '''
    dev = front.device
    advance, collect, walk = _kernel("paths", "advance"), _kernel("paths", "collect"), _kernel("paths", "walk")
    blocks = walk.resident(256, dev)                               # 0: no cooperative launch, the host loop to the end
    at_end = critical[front % span]
    first, front = front[at_end], front[~at_end]
    F = front.shape[0]
    reached = int(first.shape[0])
    nxt, critical = nxt.contiguous(), critical.contiguous()
    counts = torch.zeros(2, dtype=torch.long, device=dev)
    counts[0] = reached

    def room(old, size, fill=None, keep=0):
        '''A buffer of `size` entries with the first `keep` of the old one.'''
        new = torch.empty(size, dtype=old.dtype, device=dev) if fill is None else torch.full((size,), fill, dtype=old.dtype, device=dev)
        new[:keep] = old[:keep]
        return new

    # first the sizes of the first step, then twice what a step asks when it outgrows a buffer (the fronts shrink:
    # growing is rare). Twice the first sizes as well was 128 of 402 bytes per voxel (degree 1 of a rough 384^3, T)
    ends = room(first, reached + 3 * F, keep=reached)
    here = front.contiguous()                                      # the first front; then the one `collect` left in `there`
    there = room(front, 3 * F)
    del front
    slots = 1 << max(10, (4 * F - 1).bit_length())                 # more than the 3 F arrivals there can be; about 1.2 F in practice
    keys = room(counts, slots, fill=-1)
    parity = room(torch.zeros(0, dtype=torch.int32, device=dev), slots, fill=0)
    def ends_room(ends, reached, F):
        '''Room for the ends of a step of F: first the ends that cancel in pairs, when they could make the room (not while
        the fronts grow: a smooth 64^3 sorted its few hundred ends 12 times, 1.5 ms), then the step's need with the ends
        doubled: compactions and growths a logarithmic number of times (to the need: a sort of all ends every step where
        they grow by the front, 0.26 ms a step); not the 3 F of the first steps doubled (3.6 against 1.8 B/voxel).'''
        if reached + 3 * F > ends.shape[0] and reached >= 3 * F:
            odd = _odd(ends[:reached])
            reached = odd.shape[0]
            ends[:reached] = odd
            counts[0] = reached
        if reached + 3 * F > ends.shape[0]:
            ends = room(ends, 2 * reached + 3 * F, keep=reached)
        return ends, reached

    while F:
        slots = 1 << max(10, (4 * F - 1).bit_length())
        ends, reached = ends_room(ends, reached, F)
        if slots > keys.shape[0]:
            keys = room(keys, 2 * slots, fill=-1)
            parity = room(parity, 2 * slots, fill=0)
        advance(((F + 255) // 256,), (256,), (here, i64(F), nxt, critical, i64(span), keys, parity, u64(slots - 1), ends, counts))
        collect(((slots + 255) // 256,), (256,), (keys, parity, i64(slots), there, counts))
        reached, F = counts.tolist()
        counts[1] = 0
        if here is not there:                                      # the next front is read where `collect` wrote it: the next
            here = there                                           # `advance` reads it before the next `collect` overwrites it
        if 3 * F > there.shape[0]:                                 # (one stream); no second buffer, no copy (swapped buffers
            here = there = room(there, 6 * F, keep=F)              # had to grow to the arrivals: rough 256^3 4.3 against 1.9 B/voxel)
        if F and blocks and 1 << max(10, (4 * F - 1).bit_length()) <= keys.shape[0] // 2:
            # The rest on the GPU, one cooperative launch (`walk`): a look at the host per step was most of the walk (205
            # steps of a smooth 64^3: 10.9 ms, the kernels 1.2). Once the step's table fits in half the table held, two
            # tables of half its slots take its memory; the walk stops short, nothing of that step done, when a step's
            # table or its ends would not fit, and the host loop goes on from its front.
            # A stop for the ends: room made for them and the walk on again from its table.
            capacity = keys.shape[0] // 2
            del keys, parity
            tables = [t for _ in range(2) for t in (room(counts, capacity, fill=-1), room(counts.int(), capacity, fill=0))]
            state = torch.zeros(11, dtype=torch.long, device=dev)
            held = which = 0
            while True:
                state.zero_()
                state[6], state[8], state[9] = reached, held, which
                walk((blocks,), (256,), (*tables, i64(capacity), here, i64(F), nxt, critical, i64(span), ends,
                                         i64(ends.shape[0]), state), cooperative=True)
                reached, F, held, which, stopped = state[6:].tolist()
                counts[0] = reached
                if not (stopped and 1 << max(10, (4 * F - 1).bit_length()) <= capacity):
                    break
                ends, reached = ends_room(ends, reached, F)
            keys, parity = tables[2 * which], tables[2 * which + 1]
            del tables
            if held:                                               # the front out of its table as `collect` leaves it
                if 3 * F > there.shape[0]:
                    there = room(there, 3 * F)
                collect(((held + 255) // 256,), (256,), (keys, parity, i64(held), there, counts))
                counts[1] = 0
                here = there
    del here, there, keys, parity
    return _odd(ends[:reached])


def _odd(key: torch.Tensor):
    '''The keys that occur an odd number of times.'''
    key, times = torch.unique(key, return_counts=True)
    return key[times % 2 == 1]


def mst(D: torch.Tensor):
    '''
    Minimum spanning trees of a batch (B, n, n) of weight matrices (float32 or float64) by Boruvka's algorithm:
    (child, parent) of shape (B, n - 1), the same edges in the same order as `mst._mst_boruvka`. Five launches per
    round, and a round at least halves the components.
    '''
    require(D.ndim == 3 and D.shape[1] == D.shape[2] and D.shape[1] > 0 and D.dtype in (torch.float32, torch.float64),
            "mst requires a batch of square float32 or float64 matrices")
    return _boruvka(D.shape[0], D.shape[-1], D.device, D.dtype == torch.float64, "lightest", (D.contiguous(),))


def mst_points(x: torch.Tensor, absent: torch.Tensor | None = None):
    '''
    `mst` of the Euclidean distances of a batch (B, n, d) of clouds (float32 or float64), computed where the rounds need
    them: memory O(B n d), no distance matrix. Points with a NaN coordinate, or marked in `absent` (B, n), are absent
    (their edges come last, in the order of their ends). The distances are those of `distances.pairwise_distances` up to
    the order in which the squares of the coordinates are added (here the order of the coordinates, without fused
    multiply-adds); so the trees are the same unless two candidate edges are within that rounding of each other.
    '''
    require(x.ndim == 3 and x.shape[1] > 0 and x.dtype in (torch.float32, torch.float64),
            "mst_points requires a batch of float32 or float64 points")
    require(absent is None or (absent.shape == x.shape[:2] and absent.dtype == torch.bool and absent.device == x.device),
            "absent must be a boolean mask over the points on the same device")
    absent = x.isnan().any(dim=-1) | (False if absent is None else absent)
    return _boruvka(x.shape[0], x.shape[1], x.device, x.dtype == torch.float64, "lightest_points",
                    (x.detach().contiguous(), absent), x.shape[-1])


def _boruvka(B: int, n: int, dev: torch.device, wide: bool, lightest: str, inputs, d: int | None = None):
    '''The rounds of `mst` with the lightest edges found by the kernel `lightest` from the tensors `inputs`.'''
    require(dev.type == "cuda" and B > 0, "compiled MST requires a nonempty CUDA batch")
    module = "mst64" if wide else "mst32"
    total = B * n
    grid, block = ((total + 127) // 128,), (128,)
    tiles = (B * ((n + 63) // 64),)                                # `lightest_points`: 64 vertices of a cloud per block
    warps = ((total + 7) // 8,)                                    # `lightest`: a warp per vertex, 8 per block
    size = (i64(n), i64(total))
    comp = torch.arange(n, device=dev).repeat(B)
    weight = torch.empty(total, dtype=torch.long if wide else torch.int32, device=dev)
    code, pointer, root, nxt = (torch.empty(total, dtype=torch.long, device=dev) for _ in range(4))
    rounds = max(1, (n - 1).bit_length())
    kept = torch.empty((rounds, total), dtype=torch.long, device=dev)
    found = torch.zeros(1, dtype=torch.long, device=dev)
    done = 0
    low = torch.empty(total, dtype=weight.dtype, device=dev)
    pick = torch.empty(total, dtype=torch.long, device=dev)
    extra = () if d is None else (i32(d),)
    f = {name: _kernel(module, name) for name in (lightest, "choose", "hook", "settle", "relabel")}
    for r in range(rounds):
        low.fill_(-1)                                              # all bits set: above every weight
        pick.fill_(-1)
        f[lightest](tiles if d is not None else warps, (256,), (*inputs, comp, weight, code, low, *size, *extra))
        f["choose"](grid, block, (comp, weight, code, low, pick, *size))
        f["hook"](grid, block, (comp, pick, pointer, *size))
        f["settle"](grid, block, (pick, pointer, root, kept[r], found, *size))
        f["relabel"](grid, block, (root, comp, nxt, *size))
        comp, nxt = nxt, comp
        done = r + 1
        if int(found) == B * (n - 1):
            break
    # the edges in the order in which they were found: cloud, round, label
    kept = kept[:done].view(done, B, n).transpose(0, 1).reshape(B, done * n)
    edges = kept[kept >= 0].view(B, n - 1)
    return torch.div(edges, n, rounding_mode="floor"), edges % n


def reduce(vecs: torch.Tensor, cloud: torch.Tensor, B: int, K: int, bits: int):
    '''
    `_f2.reduce` (same arguments, the columns reduced in place, the same owner): its rounds as two launches each, with a
    look at the host every `_tuning.ROUNDS_CHECK` rounds. The number of rounds is the longest chain of additions
    (61 to 119 for sixteen rough 32^3 volumes), which as tensor operations were about fifteen launches each.
    '''
    G, W = vecs.shape
    dev = vecs.device
    claim, add = _kernel("reduce", "claim"), _kernel("reduce", "add")
    owner = torch.full((B * K,), G, dtype=torch.long, device=dev)
    pivot = torch.empty(G, dtype=torch.long, device=dev)
    changed = torch.zeros(1, dtype=torch.long, device=dev)
    grid, block = ((G + 127) // 128,), (128,)
    v, c, p, o, n = vecs, cloud.contiguous(), pivot, owner, changed
    size = (i64(G), i32(W), i32(bits), i64(K))
    first = 1
    while True:
        changed.zero_()
        for _ in range(_tuning.ROUNDS_CHECK):
            claim(grid, block, (v, c, p, o, *size, i32(first)))
            add(grid, block, (v, c, p, o, *size, n))
            first = 0
        if int(changed) == 0:
            return owner


def elder(start: torch.Tensor, u: torch.Tensor, v: torch.Tensor, age: torch.Tensor, nodes: int):
    '''
    `kruskal` (same arguments, same result) for graphs of any size: rounds of four launches in which every node that
    has an older node up its chain of lowest edges dies and joins it, at most 4 log2(nodes) of them, then `kruskal` on
    what is left (nothing on random graphs; a chain of nodes each older than all above it loses one node per round).
    '''
    dev = age.device
    def f(name):
        return _kernel("elder", name)
    E, N = u.shape[0], age.shape[0]
    if nodes:                                                      # nodes numbered over all graphs
        base = (torch.searchsorted(start, torch.arange(E, device=dev), right=True) - 1) * nodes
        u, v = u + base, v + base
    else:
        u, v = u.clone(), v.clone()
    dies = torch.full((E,), -1, dtype=torch.long, device=dev)
    parent = torch.empty(N, dtype=torch.long, device=dev)
    dead = torch.empty(N, dtype=torch.bool, device=dev)
    left = torch.zeros(1, dtype=torch.long, device=dev)
    low = torch.empty(N, dtype=torch.long, device=dev)
    edges, per_node = ((E + 255) // 256,), ((N + 255) // 256,)
    remaining = E
    age = age.contiguous()
    # Random graphs lose half of their nodes per round (two rough 1,024^2 images: 420,000 basins, 147 after 12 rounds
    # of 0.1 ms; the edges go slower, parallel ones stay), so the rounds run until no edge is left, with a look at the
    # host every fourth. The bound on the rounds is for the chains that lose one node per round.
    for _ in range(N.bit_length()):
        for _ in range(4):
            low.fill_(torch.iinfo(torch.long).max)
            left.zero_()
            f("lowest")(edges, (256,), (u, v, low, i64(E)))
            f("point")(per_node, (256,), (u, v, low, age, parent, i64(N)))
            f("judge")(per_node, (256,), (parent, age, low, dies, dead, i64(nodes), i64(N)))
            f("join")(edges, (256,), (u, v, parent, dead, i64(E), left))
        remaining = int(left)
        if remaining == 0:
            break
    if remaining:                                                  # the edges still between two nodes, in their order, by `kruskal`
        rest = torch.nonzero(u != v)[:, 0]
        graph = torch.searchsorted(start, rest, right=True) - 1
        first = torch.searchsorted(graph, torch.arange(start.shape[0], device=dev))
        offset = (graph * nodes) if nodes else 0
        dies[rest] = kruskal(first, u[rest] - offset, v[rest] - offset, age, nodes)
    return dies


def _reduction(column: torch.Tensor, coordinate: torch.Tensor, cloud: torch.Tensor, B: int, K: int):
    '''
    One reduction of `reduce_sparse`, as `step` (work until the arena is full or the end: True at the end) and `result`
    (the owner; with `columns` also the reduced columns as entries): the rounds of `_f2.reduce_rows` on
    sorted runs in one arena. In one cooperative launch (`rounds`) on the columns that can change: one rough 256^3 volume
    has 3,508 rounds and 3.1 M columns, fewer than 40 changing after round 700 and one after 2,800; over all columns
    every round (two launches, `claim` and `add`, a look at the host every `_tuning.ROUNDS_CHECK` rounds: without a
    cooperative launch) that was 1.6 s. When the arena is full (or, in the launches over all columns, mostly dead) the
    live runs are put in a row in a second arena of the same size, and the two take turns (`rebuild`).
    '''
    from ._f2 import xor_rows
    G, dev = cloud.shape[0], cloud.device
    claim, add, rounds = _kernel("sparse", "claim"), _kernel("sparse", "add"), _kernel("sparse", "rounds")
    blocks = rounds.resident(256, dev)
    length, coords = xor_rows(G, K, [(column, coordinate)])       # sorted within every column, duplicates cancelled
    start = torch.cumsum(length, 0) - length
    owner = torch.full((B * K,), G, dtype=torch.long, device=dev)
    pivot = torch.empty(G, dtype=torch.long, device=dev)
    state = torch.zeros(12, dtype=torch.long, device=dev)         # [0, 3) for `add`, all of it for `rounds`
    grid, block = ((G + 127) // 128,), (128,)

    def rebuild():
        '''The live runs in a row in the other arena, of the same size (twice the size while they fill more than a third
        of it). Two arenas in turn are two blocks of the allocator whatever the number of rebuilds; an arena of 3 times
        the live entries was a new size at every rebuild, which no freed block fits (96^3 near a binary label, 228
        rebuilds: 26.5 GB reserved for a peak of 0.8 GB allocated, 0.99 of 1.11 s in the rebuilds; 2026-12-13). The
        place every entry comes from is computed in the free room of the new arena (ones, with the step of the runs'
        shifts at the start of every run, summed): no temporary of the entries' size.'''
        nonlocal arena, spare
        n = int(length.sum())
        size = arena.shape[0]
        while size < 3 * n + 1024:
            size *= 2
        if spare is None or spare.shape[0] != size:
            spare = None                                           # (freed before the larger one is taken)
            spare = torch.empty(size, dtype=torch.long, device=dev)
        new_start = torch.cumsum(length, 0) - length
        source = spare[n:2 * n + 1].fill_(1)                       # (an empty last column starts at n: one place more)
        source[0] = 0
        source.index_add_(0, new_start, torch.diff(start - new_start, prepend=start.new_zeros(1)))
        source.cumsum_(0)
        torch.index_select(arena, 0, source[:n], out=spare[:n])
        arena, spare = spare, arena
        start.copy_(new_start)
        state[0] = n

    def result(columns):
        if not columns:
            return owner
        seg = torch.repeat_interleave(torch.arange(G, device=dev), length)
        within = torch.arange(seg.shape[0], device=dev) - (torch.cumsum(length, 0) - length)[seg]
        return owner, seg, arena[start[seg] + within]

    arena = torch.empty(4 * coords.shape[0] + 1024, dtype=torch.long, device=dev)   # the entries, 3 times as much room
    arena[:coords.shape[0]] = coords
    state[0] = coords.shape[0]
    spare = None                                                   # the arena before the last rebuild, the next one's
    cloud = cloud.contiguous()
    full = False
    if blocks:
        lists = torch.empty(3 * G, dtype=torch.long, device=dev)
        lists[:G] = torch.arange(G, device=dev)                    # the first round: every column
        stamp = torch.zeros(G, dtype=torch.long, device=dev)
        state[3] = G

    def step():
        nonlocal full
        if blocks:
            if full:
                rebuild()                                          # room made, the same list goes on
            state[2] = 0
            rounds((blocks,), (256,), (arena, start, length, cloud, pivot, owner, i64(G), i64(K), i64(arena.shape[0]), lists,
                                       stamp, state), cooperative=True)
            full = bool(state[2].item())
            return not full
        while True:
            state[1:3] = 0
            for _ in range(_tuning.ROUNDS_CHECK):
                claim(grid, block, (arena, start, length, cloud, pivot, owner, i64(G), i64(K)))
                add(grid, block, (arena, start, length, cloud, pivot, owner, i64(G), i64(K), i64(arena.shape[0]), state))
            end, changed, filled = state[:3].tolist()
            if not changed:
                return True
            if filled or 2 * end > arena.shape[0]:
                rebuild()
    return step, result


def _anti_transpose(column: torch.Tensor, coordinate: torch.Tensor, cloud: torch.Tensor, B: int, K: int):
    '''The entries, clouds, B and K of the anti-transpose of a matrix of `reduce_sparse` (rows and columns exchanged,
    both from the last to the first, cloud by cloud), and the place of every column of the matrix within its cloud.'''
    G, dev = cloud.shape[0], cloud.device
    order = torch.argsort(cloud, stable=True)
    count = torch.bincount(cloud, minlength=B)
    local = torch.empty(G, dtype=torch.long, device=dev)
    local[order] = torch.arange(G, device=dev) - (torch.cumsum(count, 0) - count)[cloud[order]]
    KT = int(count.max()) if G else 0
    return (cloud[column] * K + (K - 1 - coordinate), KT - 1 - local[column], torch.arange(B, device=dev).repeat_interleave(K), B, KT), local


def reduce_sparse(column: torch.Tensor, coordinate: torch.Tensor, cloud: torch.Tensor, B: int, K: int, columns: bool = False,
                  race: bool = False):
    '''
    `_f2.reduce_rows` (same arguments, same owner; with `columns` also the reduced columns as entries), by `_reduction`.

    `race` (owners only): when the first arena is full the anti-transpose is built and the two reductions take turns, a
    launch each, until one ends. The pairs are the same (a pair is a condition on the ranks of the lower left
    submatrices, which the exchange keeps: homology against cohomology, de Silva, Morozov, Vejdemo-Johansson 2011), the
    work is not: on the squares of a last level of equal values against edges of earlier levels the matrix adds 30 to
    80 times the entries of its anti-transpose (96^3 near a binary label, a constant against noise, binary noise), on
    the image barcode of a fresh prediction 12 times fewer. No side can be chosen beforehand (no count of cells within
    10 % of the better side on 354 structural cells), and the turns cost at most about twice the better side, with
    no threshold; a matrix that ends in its first arena never builds the other.
    '''
    step, result = _reduction(column, coordinate, cloud, B, K)
    done = step()
    if race and not columns and not done:
        other, local = _anti_transpose(column, coordinate, cloud, B, K)
        step_t, result_t = _reduction(*other)
        while True:
            if step_t():                                           # the owners of the matrix from those of the other side
                G, KT = cloud.shape[0], other[4]
                t = result_t(False)[cloud * KT + (KT - 1 - local)] # the column of the other side paired with every column
                owner = torch.full((B * K,), G, dtype=torch.long, device=cloud.device)
                hit = t < B * K
                owner[cloud[hit] * K + (K - 1 - t[hit] % K)] = torch.nonzero(hit)[:, 0]
                return owner
            if step():
                return result(False)
    while not done:
        done = step()
    return result(columns)


def lunes(R: torch.Tensor, nearest: torch.Tensor, nearest_rank: torch.Tensor, place: torch.Tensor, eu: torch.Tensor,
          ev: torch.Tensor, lo: int, hi: int, count: torch.Tensor, done: torch.Tensor):
    '''
    The table step of `h1.rips_h1_pairs` for the edges of ranks lo + 1 .. hi of all clouds, two launches with a warp per
    edge instead of blocks of the (edge, vertex) table: the least X of every edge (B, hi - lo) (int32; the rank itself for
    an empty lune), its vertex w0 (B, hi - lo), and the candidates as (cloud, edge index, vertex) in pieces, edge after
    edge and within an edge in the order of the nearest list. Only live edges (rank <= count, cloud not done) have candidates.
    A warp scans min(place) + 1 entries of a nearest list, where the tensor blocks scanned the widest lune of the block
    (2.1 to 3 times more on Gaussian clouds of 4,096 and 8,192 points).
    '''
    B, n, m, span = R.shape[0], R.shape[-1], eu.shape[1], hi - lo
    dev = R.device
    small = torch.empty((B, span), dtype=torch.int32, device=dev)
    witness = torch.empty((B, span), dtype=torch.long, device=dev)
    found = torch.empty(B * span, dtype=torch.long, device=dev)
    grid, block = ((B * span * 32 + 127) // 128,), (128,)
    size = (i64(m), i64(lo), i64(span), i32(n), i32(B))
    tables = (R, nearest, nearest_rank, place, eu.contiguous(), ev.contiguous())
    _kernel("lunes", "lune_min")(grid, block, (*tables, count.contiguous(), done.contiguous(), *size, small, witness, found))
    end = torch.cumsum(found, 0)

    def pieces():
        '''The candidates as (cloud, edge index, vertex) in pieces of whole edges, about `_tuning.CHUNK` at a time: the
        caller filters a piece before the next is listed (all at once, 225 M candidates of an attention head took 5 of
        its 9.4 GB, 2026-12-09). The edges outside a piece have no candidates for `lune_list` (found 0).'''
        total = int(end[-1]) if end.numel() else 0
        at = list(range(_tuning.CHUNK, total, _tuning.CHUNK))
        cuts = torch.searchsorted(end, torch.tensor(at, dtype=end.dtype, device=dev), right=True).tolist() if at else []
        for t0, t1 in zip([0] + cuts, cuts + [B * span]):
            if t0 == t1:
                continue
            start = int(end[t0 - 1]) if t0 else 0
            mine = torch.zeros_like(found)
            mine[t0:t1] = found[t0:t1]
            candidate = torch.empty(int(end[t1 - 1]) - start, dtype=torch.long, device=dev)
            if candidate.numel():
                _kernel("lunes", "lune_list")(grid, block, (*tables, mine, end - found - start, witness, *size, candidate))
            t = t0 + torch.repeat_interleave(torch.arange(t1 - t0, device=dev), found[t0:t1])
            yield t // span, lo + t % span, candidate
    return small, witness, pieces()


def lune_keep(R: torch.Tensor, nearest: torch.Tensor, nearest_rank: torch.Tensor, place: torch.Tensor, eu: torch.Tensor,
              ev: torch.Tensor, b: torch.Tensor, e: torch.Tensor, w: torch.Tensor, w0: torch.Tensor):
    '''
    The component rule of `h1.rips_h1_pairs` for the candidates (cloud b, edge index e, vertex w) of edges with witnesses
    w0: whether each stays. A warp per candidate compares it with the lune of its edge only (the nearest list that
    `lunes` scans), where the tensor kernel compares it with all n vertices; the same vertices are in the lune, so the
    same candidates stay.
    '''
    total, n, m = b.shape[0], R.shape[-1], eu.shape[1]
    dev = R.device
    keep = torch.empty(total, dtype=torch.bool, device=dev)
    if total == 0:
        return keep
    _kernel("lunes", "lune_keep")(((total * 32 + 127) // 128,), (128,), (
        R, nearest, nearest_rank, place, eu.contiguous(), ev.contiguous(), b.contiguous(),
        e.contiguous(), w.contiguous(), w0.contiguous(), i64(m), i32(n), i64(total), keep))
    return keep
