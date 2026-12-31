# Algorithms: properties and decisions

What every kernel costs and why it is built the way it is: work, depth (sequential steps),
peak memory, operations and host synchronisations (PyTorch) or static bounds (JAX), integer
limits, and the decisions that set these, with the alternatives that were measured or
rejected. The last sections list what limits each kernel as the input grows and the known
weaknesses with the proposed fixes. Layers and invariants: `docs/architecture.md`; interface:
`docs/contract.md`; proofs: `notes/correctness.pdf`; measurements are historical unless revalidated in [the review](review.md).

## Notation and cost model

B clouds (or graphs, images) of n points; m = n (n - 1) / 2 edges; M <= m the ranks a kernel
covers (radius cut and early stop); K births (critical edges or triangles); G candidate
generators; W words of a label (K / 53 in PyTorch, K / 32 in JAX); E edges of a sparse graph;
Delta the longest chain of additions in a reduction.

- **GPU, PyTorch.** Every tensor operation is a kernel launch of about 10 microseconds; the
  general H1 and H2 solvers use hundreds of operations. Small CUDA clouds have a specialized H1 path.
  Each `int(...)`, `bool(...)` or `torch.nonzero` waits for the device (a host
  synchronisation): the queue drains and the next launches cannot overlap. Shapes that depend
  on data (nonzero, cat of lists) need such a wait. Large problems are bandwidth bound: a pass
  over an n x n float matrix at 8192 points is 268 MB, about 0.1 ms on an H100.
- **GPU, JAX.** One compiled program per set of static shapes; XLA fuses elementwise work
  into the reductions that follow, so a pass costs one read. Data-dependent sizes become
  static bounds plus an `overflow` flag (kernels) or eager stages that measure the sizes first
  (wrappers). Every `while_loop` iteration is at least one launch and a device-side check;
  its body always works on the full static shape, so the work of a loop is iterations x full
  shape, not iterations x the part that changes.
- **CPU.** The cost is the work; smaller steps that skip work win, which is why many tuning
  values are (cuda, other) pairs (`_tuning.py`).

## Decisions that hold everywhere

| Decision | Why | Effect on memory and work | Alternative and why not |
|---|---|---|---|
| Kernels see ranks, never values (edges sorted once, stable) | Ties ordered the same way everywhere; integer kernels; no rule uses the triangle inequality, so any symmetric dissimilarity works | One argsort of B m keys, O(m log m); R is int32 (n <= 65536 in PyTorch and JAX) | Values in the kernels: ties break differently in every step |
| Kernels return pairs (indices), bars are read from D or the points | No gradient through the kernels; bars and gradients are two gathers; `kernel="jax"` can feed PyTorch | The kernels keep no autograd state | Differentiable kernels: no benefit, pairs are piecewise constant |
| Edges addressed by rank, triples (u, w, v) as (r, w) | Half of the n^3 table, candidates come out in rank order (the order of the reduction) | Tables over (r, w) are M n entries | |
| Labels as packed bits: int64 words of 53 bits (PyTorch, `frexp` of a float64 gives the top bit; 24 bits on MPS) and uint32 words (JAX, `clz`) | xor adds, the pivot is a max over words | W = K / 53 or K / 32 words per row | Sparse index lists: variable length, no batched xor |
| Tables formed in blocks of ranks (`CHUNK`, `H1_TABLE_BLOCK`, `H2_PIECE`) | Memory independent of n^3 | Temporaries of 2^25-2^27 entries; on CUDA larger blocks are fewer operations | |
| Early stop at the last death (Corollary 3 and the stopping rule after Corollary 4; H1 only, H2 uses the radius cut) and radius cut (Corollary 4) | Most edges come after the last death (Gaussian 8192: last death at 12.8% of the edges) | M instead of m in every table | |
| Labels only for the rows the generators reach (PyTorch H1, H2, clique; JAX clique) | 10-25% of the edges are reached in H1, 15-45% of the tails in H2, 11-52% of a top-k graph's edges | Label memory: reached rows x W instead of M x W | JAX H1 and H2 still hold full tables (weakness 2 and 3) |
| PyTorch: dynamic shapes, host checks; JAX: static bounds with `overflow`, eager wrappers | PyTorch users expect eager tensors of the exact size; JAX needs static shapes for `jit` | PyTorch pays syncs, JAX pays bounds (padding) and compilations | |
| Masked scatters drop the masked entries (an index past the end with `mode="drop"`), never send them to a spare place such as index 0 | Many writes to one address serialise on a GPU: 8.4M updates of which 97% go to index 0 take 13 ms, dropped 0.17 ms (H100, 2026-11-19); with every update live both take 0.66 ms | Applies to the reach closures, row maps, the reduction's owners (zero columns), Boruvka's picks (edges inside a component) and the elder rule. PyTorch has no drop mode; its plain `scatter_` into a spare place is fast (0.6 ms) but `scatter_reduce` is not (17 ms against 1.5 ms), so there the masked entries write the reduction's neutral value at their own index | A spare slot: simpler indexing, up to 70 times slower |
| Matrix products state their precision: distances at full float32 (`Precision.HIGHEST`, JAX), 0/1 products in bf16 with float32 accumulation | On GPUs JAX defaults float32 products to TF32: Gram distances were off by 2.7e-3 at 64 points (2026-11-19) | n^2 d for distances, negligible | The default precision: 1000 times larger errors on GPUs than on CPUs |
| PyTorch scans along long rows avoid `cummin` and row-wise `cumsum` (`sparse._prefix_min` doubles, `sparse._row_cumsum` scans the flattened tensor) | `torch.cummin` took 12.6 ms for 2 x 4M entries; `cumsum` along dim 1 parallelises over rows only (2 rows of 1M: 3.97 ms against 0.16 ms flattened) | log2 E elementwise passes | The built-in scans: cubical H0 of 2 x 1024^2 864 -> 252 ms (shared H100) |
| JAX glue between eager stages is jitted and cached (`lru_cache` factories); never `jax.jit` of a fresh lambda per call, never an eager `vmap` of a function with a `scan` | The clique wrapper's spanning forest ran eagerly in 428 ms against 3 ms compiled, and its base stage recompiled on every call | one compilation per shape | Eager JAX: 832 -> 163 ms at 4096 tokens |
| Compiled shapes rounded to j 2^k, j in 4..7 (`round_bounds`, `round_rank`, `_up`) | Close sizes share one compiled program | At most 25% padding | Exact sizes: a compilation per call |

## H0 of a complete graph (`mst.py`)

Deaths are the minimum spanning tree edges in rank order.

| Method | Work | Depth | Memory | Syncs | Used |
|---|---|---|---|---|---|
| Min-max squaring | B n^3 log n | log n squarings (chunked) | B n^2 + chunk | 0 | CUDA while B n^3 <= 2^26 (`MINIMAX_MAX_WORK`); JAX up to 32 points |
| Boruvka, fixed rounds | B n^2 log n (every round reads the whole matrix) | ceil(log2 n) rounds, each ~25 operations + log n pointer jumps | B n^2 floats (masked copy) + B n | 0 below B n^2 = 2^24, one per round above (`BORUVKA_CHECK_WORK`) | CUDA above; JAX on GPU above 32 points |
| Prim | n^2 | n sequential steps | n | n (runs on the CPU) | PyTorch CPU above 32 points; JAX CPU |
| Boruvka on coordinates (`_compiled.mst_points`, 2026-12-08) | B n^2 d per round: every distance computed where a round needs it, as the tiles of a matrix product (64 vertices x 64 partners per block, 4 x 4 per thread, coordinates in shared memory) | as the compiled Boruvka | B n d: no distance matrix | one per round | PyTorch CUDA with CuPy: `cloud_bars` in degree 0, exact order, up to `DIFFERENCES_MAX_COORDINATES` coordinates |

Decisions:
- **Fixed rounds instead of an early exit** (2026-11-19): a host check per round costs more
  than the empty rounds below 2^24 entries (256 x 128 points: 5.8 against 10.7 ms); above it
  the check pays (8192 points: 42 -> 18 ms).
- **Total order (weight, smaller end, larger end)**: chosen edges form no cycle except an
  edge chosen from both sides, which is detected (`twice`).
- **Pointer jumping with a fixed number of steps** (log n): no data-dependent loop.

Properties to know:
- Boruvka reads the full n x n matrix in every round although the number of components at
  least halves. PyTorch makes about four unfused passes per round, JAX one fused pass, which
  is most of the measured difference at 8192 points (PyTorch 18 ms, JAX 5.3 ms).
- JAX breaks ties between a component's lightest edges by two minima (smaller end, then
  larger end); a product code `min * n + max` overflowed int32 from 46341 points.

## H1 of a complete graph (`h1.py`)

### Small CUDA clouds

For 3–64 points `torch.bars.rips_pairs` stably sorts upper-triangle edges and
launches a block of 128 threads per cloud. A cutoff or missing edges restrict
the computation to a prefix. The following steps all run in that block.

1. Represent each lune by a 64-bit set. Kruskal visits only ranks with empty
   lunes. Each skipped edge already has a two-edge path at an earlier rank.
2. For a nonempty lune of edge uv, choose its smallest-index witness a. Drop
   any other witness w if aw precedes uv. Over F₂ the sum of the boundaries
   of uva and uvw equals the sum for uaw and vaw. Both latter triangles
   precede uv, so the dropped relation cannot change a pivot, even at a tie
   in the original distances. This is a partial application of the component rule.
3. No generator is needed after the last rank with a surviving alternative.
   Compute labels up to that rank in tiles of 128. Each synchronous round
   reads the previous labels and uses the two earlier edges through a.
   A fixed point is unique by rank induction. Every round fixes at least the
   first unsettled rank, even if some labels become zero again.
4. Threads flag only nonzero relations. A single thread visits their ranks
   in order, using the latest set bit as pivot. Death coordinates are always
   the endpoints of uv. Stop after every birth has a death. Any remaining
   unpaired births are essential at the cutoff.

The low word stays in shared memory. A block with 65–192 births accesses
two extra words per edge in global scratch. That buffer reserves 16 B m bytes
for the batch. The host reads the maximum count once for output sizing.
Above 192 births in any cloud, the whole chunk is recomputed by the general
solver. `batch_size` can bound the chunk. The rank and witness tables require
O(n²) storage. The worst-case witness scan is still O(n³). The
[paired evaluation](bf16-kernels.md) measures the effect on a training loss.

### General solver

Steps: ranks; births (empty lune, outside the tree); lune tables in blocks with the minimax
witness w0 and the candidate witnesses; one generator per lune-graph component; labels
rho(uv) = rho(u w0) + rho(w0 v); generators rho(uv) + rho(uw) + rho(wv); reduction.

| Step | Work | Memory | PyTorch syncs | JAX |
|---|---|---|---|---|
| Ranks | B m log m | eu, ev int64 and the sort order: 24 B m bytes; R 4 B n^2 | 0 | same, int32 |
| Tree on the ranks | as H0 | 8 B n^2 (R as float64) | as H0 | Boruvka on int32 ranks |
| Births | 16 tests of B n^2, then the survivors (about 8 B n) against all n | B n^2 bool | one per 4 tests | 16 tests (`BIRTH_NEAR`), then the latest survivors against all n, 64 at a time (`BIRTH_EXACT`), until one is a birth: only the last birth is computed here |
| Sorted neighbours (nearest, place) | B n^2 log n | 16 B n^2 bytes (nearest int64, place int32) | 0 | not built |
| Lune tables | sum over covered ranks of the width of the table: at most M n, columns restricted to the nearest vertices of the end with fewer (`place`). With the compiled kernels (`_compiled.lunes`, 2026-12-08): a warp per edge scans exactly min(place) + 1 entries, two launches per segment (the blocks scanned the widest lune of a block: 2.1 to 3 times more on Gaussian clouds of 4,096 and 8,192 points, about ten launches per block) | one block, `H1_TABLE_BLOCK` entries; compiled: the candidates | one per block (nonzero of candidates); compiled: one per segment | M n always (all columns), scan over blocks of `CHUNK / n` ranks |
| Component rule | 16 tests per candidate before storing, then n per survivor. Compiled (`_compiled.lune_keep`): a warp per candidate over the lune of its edge only, stopping at the first vertex that drops it, no 16 tests (the same candidates stay; 0.31 of 0.46 s at 4,096 points in 64-D went to the n comparisons) | CHUNK | per chunk | `H1_NEAR` = 2 tests in the table (each a pass over it), then n per listed candidate (`jax.lax.map`) from 256 points; wrappers form vectors for the kept ones only |
| Labels | reached rows x W per pass; passes = longest dependency chain inside a block | reached rows x W x 8 bytes | one per closure level and per pass | wrappers: reached rows x W x 4 bytes (closure as a while_loop over M + 1); inside `jit`: a row for every rank |
| Reduction | see below | | | |

JAX stages (wrappers in `bounds.py`, 2026-11-19): `h1_tables` (lune tables, the list, the
component rule, the reached ranks, and their numbers) and `h1_pairs_from_tables` (labels and
vectors sized by those numbers, reduction), each jitted. Memory of the compiled programs
(`memory_analysis`, temporaries): 4096 points 0.39 and 1.20 GB against 9.34 GB for the one-stage
kernel, 8192 points 1.46 and 6.34 GB against 114.8 GB. Inside `jit` (`rips_h1_pairs`, `static.py`)
the sizes are not known and the one-stage form remains, the same functions with every rank and
every listed candidate.

Listing (JAX): a block's candidates are taken from its prefix sums in pieces of `LIST_PIECE`
(`_f2.prefix`, `_f2.select`), a binary search per listed entry. With one `nonzero` of the
whole list's size per block, every block of 4096 ranks ran 7.3M binary searches for ~4,600
candidates (8192 points: 5.3 s of the 5.4 s stage). The same holds for any `nonzero` whose
size is much larger than what it finds.

Segments (PyTorch): the ranks are covered in segments; the first ends at the last birth, the
next adds 1 / 16 of that and doubles (`EXTEND`; 12288 points 16.0 -> 12.2 s against adding one
half). JAX gets the same through `max_rank`: the wrapper measures the extent, runs with
extent + 1/16 and doubles on overflow (`bounds._h1_batch`); every new `max_rank` is a new
compiled program unless it rounds to one seen before.

Decisions:
- **Births before the tables**, by nearest-neighbour tests: the births decide where the first
  segment ends, and their test is O(n^2) per neighbour, far below the tables. The survivors
  need the exact test: on a noisy sphere near-antipodal edges pass 16 neighbour tests without
  being births (2048 points: the last survivor at 97% of the edges, the last birth at 1.3%,
  8 survivors after it). JAX had only the neighbour test until 2026-11-19, so its early stop
  covered all edges on the sphere.
- **Columns of one end only** (PyTorch): the lune of uv lies among the vertices nearer to u
  than v; the end with fewer such vertices gives the table width. Early ranks have narrow
  tables. JAX does not do this (weakness 4).
- **Candidates kept with repetitions**: the reduction zeroes repeats; `unique` over rows cost
  more than it saved.
- **No resting while no class is alive** (2026-11-18): exact, but on Gaussian clouds some
  class is always alive; 30 lines for no gain.

Measured (idle H100, one cloud, 2026-11-19): PyTorch 24 / 93 / 443 / 2485 ms at 1024 / 2048 /
4096 / 8192 Gaussian points in 16 dimensions, sphere 31 / 41 / 104 ms at 2048 / 4096 / 8192;
peak memory 3.0 GB (4096) and 6.3 GB (8192). JAX before the fixes of 2026-11-19: 27 / 215 /
4762 ms at 1024 / 2048 / 4096 Gaussian, sphere 4096: 2138 ms. After the exact last birth, the
dense reduction, the stages, listing in pieces and 2 table tests (idle H100, second call,
stage 1 + stage 2; PyTorch on the same clouds): Gaussian 1024 5 + 4 ms (24 ms), 2048 30 + 16 ms
(107-122 ms), 4096 201 + 24 ms (632 ms), 8192 1915 + 95 ms (3.0 s); sphere 4096 16 + 2 ms
(42 ms), 8192 103 + 4 ms (104 ms). The first stage is the cost: lune tables over all columns
for M ranks (weakness 4). Number of table tests, 8192 / 4096 Gaussian points: 2 tests
1666 / 181 ms, 4 tests 1885 / 210 ms, 8 tests 2189 / 283 ms (tables, list and component rule). The cost is the data: the last death sits at 16.0%, 12.8%,
20.5%, 21.9% of the edges for 4096, 8192, 10240, 12288 Gaussian points, and late edges have
large lunes.

## H2 of a complete graph (`h2.py`)

Steps: lunes and apex test; lune graphs (only where there is no apex) and their spanning
forests; critical triangles (roots outside the first component); compression (critical
triangles that kill H1 classes get no coordinate, Lemma 10); tetrahedra on the forest-free
edges of the lune graphs that pass the lune rule (Lemma 7) and are not covered; labels of the
reached tails; relations; reduction.

| Quantity | PyTorch | JAX |
|---|---|---|
| Tables over (rank, vertex) kept | lune bool, label int32, parent int32, root/crit/tail bool, slot int32, inside bool: about 17 bytes per entry, m n entries (n = 320: 16M entries, measured peak 1.0 GB with int64) | lune, root, crit bool, parent int32, the row map int32; labels: wrappers the needed rows x W x 4 bytes, inside `jit` (m + 1) x n x W |
| Lune graphs | sum over edges without apex of |lune|^2, in pieces of `H2_PIECE` entries, on the lune's own vertices | apex tried on the `APEX` deepest vertices first (tables over (rank, vertex)); (step, n, n) graphs only for the edges left within the enclosing radius, in blocks of their listed ranks (Gaussian 256 points: 15% of the edges, sphere 25%) |
| Forests | label propagation, passes = diameter of the lune graph, a sync per pass | while_loop, same passes, on the full block |
| Deep vertices of every edge wx | B n^3 work, (B, n, n, 4) int16 | (n, n, 4) |
| Labels | blocks of whole ranks (a row may need its parent of the same rank: blocks end between ranks), 4 blocks on CUDA, 32 on the CPU | windows of whole ranks over the needed rows, sorted by (rank, vertex); a window ends at the first row of the rank it would cut (searchsorted), and has more than n rows so it always advances |
| Reduction | nonzero relations only | the listed tetrahedra (`max_generators`), zero relations are zero columns |

JAX stages (wrappers, 2026-11-19): `h2_tables` lists the tetrahedra that may give a relation
(no labels needed: the lune rule and the covered test read only ranks and lunes) and the label
rows they need (closure through rho(uvw) = rho(uvp) + rho(uwp) + rho(vwp)); `h2_pairs_from_tables`
forms those rows only and reduces. `h2_sizes` therefore needs no `max_pairs`. The window
boundary is guarded by `test_h2_jax.py::test_staged_wrapper_equals_pytorch` on clouds where
windows that end inside ranks give wrong pairs (most lune graphs have an apex, whose star forest
hides the error below about 120 points). CPU, 120 Gaussian points in 16 dimensions, second call:
4.5 s; the one-stage version did not finish within 900 s.

Measured: PyTorch 41 / 72 ms at 256 / 320 Gaussian points, sphere 41 / 79 ms; JAX 161 ms at
256, above its former limit at 320.

## Reduction over F2 (`_f2.py`)

| Variant | Rounds | Work per round | Memory | Used |
|---|---|---|---|---|
| Compiled rounds (PyTorch, CUDA: `_compiled.reduce`) | Delta | two launches (claim, add), one thread per column; a host check every `ROUNDS_CHECK` rounds | the columns (packed bits) | every packed reduction on CUDA when the compiled kernels are there (ahead of the dense table in all 19 cases tried, idle H100, 2026-11-30); the variants below are the fallback |
| Compiled rows (PyTorch, CUDA: `_compiled.reduce_sparse`) | Delta | two launches on sorted runs in one arena | the entries | the middle degree of volumes at every size |
| Compacting rounds (PyTorch) | Delta (up to 438: sphere, 4096 points) | colliding columns x W; ~15 operations and two syncs | the columns | CPU; CUDA without the compiled kernels for tables above `ROUNDS_TABLE` (2^24 words) |
| Rounds with rare syncs (PyTorch, CUDA) | Delta, rounded up to a multiple of `ROUNDS_CHECK` | all live columns x W, no sync; one sync per 8 rounds, compaction when half the columns are zero | the columns | CUDA for tables up to 2^24 words, above the dense limit. On a shared H100 the compacting rounds took 2.9 of 4.3 s at 4096 points (syncs wait behind other jobs), 0.5 s with rare syncs; on an idle H100 they are within 3% there, and 13 times faster on a clique table of 130K births (0.70 against 9.0 s), where every round of this form passes over gigabytes |
| Rounds (JAX) | Delta | the whole (shrinking) array: G_j x W, arrays shrink to a quarter when 3/4 of the columns are zero | static | CPU, GPU above the dense limit |
| Rows modulo the dead (`_f2.Alive`, PyTorch) | as the dense rounds: every owned coordinate of a column is cleared at once; per segment of 32,768 generators | the entries of the changing columns: one sort | rows of sorted coordinates of any length, live classes only | clique H1 always; dense H1 from 8,192 births in a cloud |
| Dense (both) | at most 16 measured on H1 generators (all segments of 4096 points); not bounded in general (random dense tables of bits: 308 and 1531 rounds) | a 0/1 product (columns x K) @ (K x K) mod 2: 2 columns K^2 flops | bit table columns x K, float copies | PyTorch CUDA while B max(columns, K) K <= 2^26; JAX GPU while G K <= 2^26 (2026-11-19) |

Decisions:
- **Stop at distinct pivots** (Lemma 9): distinct pivots are the pivots of the left-to-right
  reduction, so coordinates below the pivots need not be cleared.
- **Exactness of the dense product**: inputs are 0 and 1 (exact in fp32, tf32, bf16) and the
  sums are below 2^24 when the accumulation is in fp32, so TF32 or bf16 inputs with fp32
  accumulation are also exact. JAX multiplies bf16 operands with float32 accumulation
  (`preferred_element_type`): a round of 20000 x 3000 bits 2.9 ms against 21 ms at
  `Precision.HIGHEST`, the same result. PyTorch multiplies in float32; with TF32 off (its
  default) that is full precision. A bf16 product in PyTorch returns bf16, which cannot hold
  sums above 256, and TF32 is only a global switch, so PyTorch keeps float32 (weakness 10).
- **Dense only below a size**: above it the rounds pass over less data (4096 Gaussian points
  76 against 220 ms, 8192 points 192 against 1944 ms on CUDA, PyTorch).

## Graphs: spanning forests and elder-rule H0 (`sparse.py`)

| Step | Work | Depth | Memory |
|---|---|---|---|
| Boruvka on edge lists | R = ceil(log2 n) rounds of O(E) scatter-min + R pointer jumps of O(n) | O(log^2 n) | E + recorded components and picks: 2 R n |
| Chains and the Kruskal reconstruction tree | R passes over E, one sort of E | O(R + log E) | E |
| Oldest vertex below every tree node | R + 1 passes of scatter + segmented minimum scan over E | O(R log E) | E |

Every loop has a fixed length, so the whole H0 is one static program in JAX (vmap over
graphs, images). No host sync in PyTorch. The construction follows PANDORA (Sao et al. 2024)
with Boruvka rounds as contraction levels; tested against sequential Kruskal.

### Radius graph (`sparse.radius_graph`, PyTorch)

The edges of one cloud up to a distance r, the input of the graph route with a cutoff. Both forms
select candidates and then measure them exactly with the formula of `distances.pair_distances`, so
the graph is exact whatever precision the products run in.

| Form | When | Work | Memory |
|---|---|---|---|
| Grid of cells of side r over the coordinates (d <= `RADIUS_GRID_MAX_DIM` = 5) or, only with `RADIUS_PRINCIPAL` (off: the guard does not price a candidate by d, and anisotropic embeddings separate only partly in 5 directions), over 5 principal coordinates (an orthogonal projection does not increase distances, so no edge is lost); axes of one cell left out; the own cell and half of the 3^k - 1 around it | n >= `RADIUS_GRID_MIN_POINTS`, and the cells predict fewer candidates (3^k sum of squared cell counts) than n^2 / 4: data of low intrinsic dimension in any d (a plane in 10-D takes the grid, Gaussian 10-D the blocks). The projection only selects candidates; every edge and length is computed on all coordinates. Directions from 2^14 sampled points (subspace iteration), projection in pieces: no float64 copy or d x d matrix for wide inputs | candidates ~ 3^d / (ball volume) x edges, one sort of n | chunks of 2^25 candidates |
| Blocks of rows sorted along the coordinate of largest spread; a block meets only the rows within r along it (one searchsorted, one sync) | otherwise | (pairs within r along that coordinate) x (d + 2): one product of (y, h, 1) and (-y, 1, h) per block, a comparison, a nonzero | `RADIUS_BLOCK` entries (1 GB) |

Measured by hand on an H100 that was idle at the start (2026-11-20; pending confirmation by the guarded
queue step `radius`, `benchmarks/bench_radius.py`), edges equal to a float64 reference on Gaussian, clustered,
line-like (extent 1e4), Cauchy, integer-grid (ties at r, duplicates), sphere-surface and
plane-in-10/50-D clouds of 100K points. At 1M points the grid against the sorted blocks: Gaussian
4-D 35 / 1547 ms, clusters 4-D 31 / 1702, sphere surface 11 / 1547, Gaussian 2-D 5 / 1549, Gaussian
5-D 92 / 2097. At 100K points both are 10-40 ms on every kind. Before (unsorted blocks with an
addmm bias): 1M Gaussian points in 4-D 7.8 s, 500K in 10-D 1.9 s (now 0.69 s). In high dimension
with no dominant coordinate the sort skips little: the blocks are then n^2 / 2 pairs, and
flash-ph's fused Triton kernel is faster there.

## Images (`cubical.py`)

The pixel graph has E = 4n (8 neighbours, 2-D), 2n (4 neighbours), 13n (26 neighbours, 3-D)
or 3n (6 neighbours) edges; degree 0 is the elder rule on it, the top degree is degree 0 of the
negated image padded with a low border and the other adjacency (duality). Work O(E log n),
depth O(log^2 n), memory O(E + n log n). The middle degree of a volume (H1 in 3-D) needs a
reduction and is not provided.

## Clique complexes of sparse graphs (`clique.py`)

The Rips construction with the missing edges ordered last. Layout: present edges in both
directions as sorted keys `src * (n + 1) + dst` with their ranks; an edge is found by binary
search, O(E) memory and no table padded to the largest degree (hub tokens of attention maps
have degree close to n).

| Step | Work | Memory |
|---|---|---|
| Lunes | sum over edges of deg(smaller end) x log E (the triangle-listing order: at most O(arboricity x E)) | chunks of `CHUNK` entries, edges sorted by that degree so a chunk's width is close to its edges' degrees |
| Lune graphs | one lookup per lune vertex (is it joined to w0), then (candidates: the vertices not joined to w0, 2-3% of a lune on sparse Rips filtrations) x (their lune) x log E, as flat lists of pairs (until 2026-11-20: all pairs of every lune, in chunks sized by the square of the degree) | CHUNK pairs at a time |
| Births | empty lune outside the spanning forest (edge-list Boruvka) | E |
| Reach | closure of the generators' edges under (a, c): PyTorch one sync per level, JAX a while_loop over E + 1 | E |
| Labels | reached rows x reached births (a birth in no relation is never a pivot and stays alive) | reached rows x W |

JAX runs it in eager stages (lunes grouped by power-of-two degree, generators grouped by lune
size, reach, labels and reduction), each jitted with the measured, rounded sizes; one
compilation per new group shape, about 15 s for the first graph on the CPU (300 to 60,000
vertices alike; the second call of a 300-vertex graph takes 0.35 s). Loops inside a stage
must be `fori_loop`s, not unrolled: an unrolled binary search made the first call 134 s.

`top_k_graph` keeps the k smallest dissimilarities of every row and certifies the threshold
below which every edge is kept (bars dying below it are exact). It reads the dense matrix:
O(n^2) memory, so for very long sequences the top-k has to come from the attention blocks.

Measured (CPU): 32,000 tokens at k = 32 (1M edges, 900k births) in 3.6 s (PyTorch); a 6-nearest-
neighbour graph of 60,000 points in the plane (212k edges) in 0.7 s (PyTorch) and 13.6 s (JAX,
mostly compilation), the same pairs.

## Integer limits

| Where | Encoding | Valid while |
|---|---|---|
| R, ranks (both backends) | int32 | m < 2^31: n <= 65536 |
| Dense JAX H2, flattened rank and vertex | int32, including compressed label tables | (m + 1) n < 2^31, n <= 1625. Available memory can limit n further. |
| PyTorch H1 nearest-neighbour fill `n * n` | int32 | n <= 46340 (memory ends far below) |
| JAX Boruvka tie break | was a code `min * n + max` in int32 (n <= 46340); now two minima | n <= 65536 (the ranks) |
| JAX clique edge lookup | was a key `src * (n + 1) + dst` in int32 (an error from 46340 vertices); now a binary search in the row of the source | E < 2^30 |
| JAX `nonzero` | int32 prefix sums | mask < 2^31 entries |
| JAX elder rule, running minimum along chains | was an offset `chains * n` in int32, wrong from about 46k vertices (384 x 384 images); now a segmented scan | E < 2^31 |
| PyTorch | int64 everywhere else | |

## What limits each kernel as n grows

| Kernel | First limit | Where it is now (H100; "shared": other jobs on the GPU) |
|---|---|---|
| H0, dense | the n x n matrix itself (4 n^2 bytes) | 8192 points: 5.3 ms (JAX), 18 ms (PyTorch); 65k points fit an 80 GB GPU |
| H1, PyTorch | lune tables of late ranks (work M n, 400 blocks at 8192 points) and the host check per block | idle: 4096 points 632 ms, 8192 points 3.0 s, 12288 points 12.2 s (before the rare-sync reduction, which took 4096 points 4.1 -> 1.8 s on a shared GPU) |
| H1, JAX | lune tables over all columns (M n) in the first stage | idle: 1024 / 2048 / 4096 / 8192 Gaussian points 9 / 46 / 225 / 2010 ms, 8192 points at 9.2 GB peak |
| H2, PyTorch | about 17 bytes per (rank, vertex), and relations x K / 53 words | n = 320 at 1.2 GB; DiT-256 heads of 82-97% ties need 3.7 GB each |
| H2, JAX | the forests and the listing; relations x K / 32 words in the second stage (60% of K removed by compression) | shared: 256 / 320 Gaussian points 218 / 601 ms |
| Sparse H0, cubical | E log n memory, O(E) per round; PyTorch: unfused passes, launch-bound on large graphs (H0 of a 100K-vertex radius graph: 3168 kernels for 8.3 ms of GPU work, no host sync) | 2 x 1024^2 images: JAX 62 ms, PyTorch 252 ms (shared), Gudhi 3.7 s; 2 x 96^3: JAX 251 ms, Gudhi 7.3 s |
| Clique H1 | sum of |lune|^2 for hub edges; the reach and labels; JAX: about 15 s of compilation on the first call | top-k (k = 32) of synthetic attention, 4k / 16k / 32k tokens: PyTorch 148 / 277 / 466 ms; JAX 163 ms at 4k after jitting its glue |

## Known weaknesses and proposed fixes

In order of the value expected per line of code.

1. **JAX reduction depth** (fixed 2026-11-19). The JAX rounds pass over the whole array Delta
   times (sphere 4096: 438 rounds). Now the dense few-round reduction on the GPU, with bf16
   operands. Together with the exact last birth, the sphere of 4096 points went from 2138 to
   30 ms.
2. **JAX H1 formed vectors for every listed candidate and labels for every rank** (fixed in
   the wrappers 2026-11-19, see the stages above). Measured at
   2048 Gaussian points (CPU): 291,189 candidates are listed, 12,809 survive the component
   rule (23 times fewer), and 7.6% of the label rows are reached (closure depth 5); on the
   sphere 586 of 301,606 and 0.3%. The (G, W) generator matrix and the (M + 1) x W table grow
   with n^2 K; PyTorch filters the candidates before forming vectors and forms reached rows
   only. Fix: the same in JAX, in eager stages as the JAX clique kernel (lunes and list;
   component rule and compaction; reach; labels and reduction), each jitted with the measured
   sizes, so no bound is guessed. The static kernel inside `jit` stays as it is, the
   composition of the same functions with the bounds it is given. Compacting also brings the
   reduction under the dense limit (12,809 x 4132 against 291,189 x 4132 entries).
3. **JAX H2 held the full label table** (m + 1) x n x W (fixed in the wrappers 2026-11-19, two
   stages as in H1). Compression (Lemma 10) added the same night between the stages: the
   critical triangles that kill classes of H1 get no coordinate (Gaussian 200 points 331 -> 126,
   a DiT-256 head 903 -> 370), so the labels and the reduction of the second stage are about 2.5
   times narrower. The static kernel inside `jit` does not compress.
4. **JAX H1 lune tables use all n columns** (tried 2026-11-19, not kept). Narrow tables per block
   of ranks (a `lax.switch` over widths n / 2^k, 39% of the entries at 4096 Gaussian points)
   need random-column gathers per entry where full rows are contiguous reads: slower on the CPU
   and on a (shared) H100 (first stage at 8192 points 12.4 against 8.8 s). Commit d4641fa (the branch `narrow-tables`, removed 2026-11-23).
5. **Boruvka reads the full matrix every round** (both backends): n^2 log n reads where the
   components halve. Contracting the matrix to the components after each round costs about
   (4/3) n^2 in all; in JAX the contracted sizes n / 2^r are valid static bounds because a
   round at least halves the components. H0 at 8192 points is 5-18 ms, so this matters for
   large single clouds and batches of H0 losses, not for H1.
   **For clouds (PyTorch, 2026-12-08)** the matrix is gone instead: degree 0 of `cloud_bars`
   computes the distances in the rounds from the coordinates (`_compiled.mst_points`), with the
   formula of `pairwise_distances` (squares added in the order of the coordinates, no fused
   multiply-adds, a rounded square root), memory O(n d). For a hard threshold, the tiled kernel
   selects edges in float64 to reduce near-tie errors. The cutoff uses the reported lengths.
   Ordinary unthresholded BF16 training still selects edges in float32. Exploratory (GPU 3
   shared): 256 x 128 points 1.4 -> 1.2 ms, 16 x 1,024 3.3 -> 1.4, 4,096 5.0 -> 1.5, 16,384 in 8-D
   43.8 -> 6.0 ms (4.3 GB -> 3 MB), in 64-D 167.5 -> 14.9 ms, 4 x 8,192 38.9 -> 6.1 ms (the matrix
   formed and its compiled tree, against the tree of the coordinates); 100,000 / 200,000 points
   with the gradient 0.36 / 0.91 s in 25 / 51 MB. The trees of two routes could differ only where
   two candidate edges are within the rounding of the order of summation. Distance matrices given
   by the user (`rips_bars`, `h0_bars`), the Gram order and JAX keep the matrix and this weakness.
6. **PyTorch H2 memory** (reduced 2026-11-19): label and parent are int32 (int16 is not an
   index type in PyTorch): about 17 instead of 25 bytes per (rank, vertex); peak at 400 points
   2.45 -> 2.17 GB on the CPU, at 320 points 1.33 -> 1.22 GB on an H100 (79 against 83 ms,
   within noise). The temporaries of the lune graphs and the label blocks are the
   rest.
7. **PyTorch H1 neighbour tables** (reduced 2026-11-19): `place` (single lookups) is int32;
   `nearest` stays int64 because it indexes every table block and PyTorch converts int32 index
   tensors to int64 at each use (all int32: 8192 points 3.0 -> 3.2 s on an idle H100).
12. **PyTorch is bound by host synchronisations, not by its kernels** (found 2026-11-19 with a
    line trace on a shared H100). H1 at 4096 Gaussian points: 0.76 s of GPU kernel time in a 4.3 s
    call. Fixed: the reduction's rounds (two syncs per round, 540 rounds; now one per 8 rounds),
    the block widths (one sync per segment), the H2 forest passes (a check every 4 passes): 4.3 ->
    1.7 s there. Left: one `nonzero` per table block for the candidates and one for the filter
    (dynamic sizes; the time there is mostly the block's own work), the closure levels of the
    labels. Idle-GPU timings pending.
13. **Historical H2 early-stop measurements** (the current JAX eager wrapper extends its prefix until every birth is closed or the filtration ends) (JAX; PyTorch stops early from about 512 points since 2026-11-21; tried in the JAX wrapper 2026-11-19, not kept). With compression the
    critical triangles left are exactly the births of degree 2, so tetrahedra can be listed up to
    a max_rank after the last birth, doubling while a birth has no death. Last H2 death / radius
    cut: Gaussian 128 and 256 points 32% / 81% and 26% / 83%, uniform 200 points in 3-D 15% / 77%,
    a sphere 68% / 97%. Measured on the CPU (second call): Gaussian 200 points 507 -> 456 ms, but
    uniform 182 -> 1429 ms and sphere 1001 -> 10377 ms: every extension lists and reduces again,
    and new (bound, max_rank) pairs compile. The forests and the compression are most of H2, so
    even without those costs the gain is about 10%.
14. **JAX H2 reduces zero relations** (found 2026-11-19 on DiT maps; not worth a stage). The
    second stage forms a vector for every listed tetrahedron and reduces them all; PyTorch keeps
    only the nonzero relations. Measured: 37% of the listed relations are nonzero on 200 Gaussian
    points, 72% on a DiT-256 head, so compaction would save 1.4-2.7 times; the rest, (nonzero
    relations) x K / 32 words, is the size of the problem in both backends (DiT-256: 7 GB for one
    head in JAX, 7.4 GB for two in PyTorch). Compression (Lemma 10, about 40% of K) is the larger lever.
15. **Generator vectors of H1 on long, heavily tied maps** (found 2026-11-20, fixed in PyTorch the
    same day). PyTorch H1 formed the vectors of all candidates of a segment at once, (candidates) x
    (births / 53) words: one head of Qwen2.5-7B at 4096 tokens (99.9% ties, tens of thousands of
    births) asked for 17.6 GB next to the model. The candidates now enter the reduction in pieces of
    `H1_GENERATOR_WORDS` words, in rank order within every cloud as the segments do (the reduced
    owners of a prefix span the same spaces as all its columns, so the pairs are equal; tested with
    one candidate per piece). The label table (reached rows x W) is not split; JAX H1 still forms
    the kept candidates' vectors in one stage.
16. **Labels and generators of the clique kernel are dense over all births** (found 2026-11-20 on
    radius graphs). W = K / 53 words per vector, so memory and reduction work grow as (generators
    + reached rows) x K, quadratic in the births, although on a local graph every generator touches
    few of them. Radius graph of 200K Gaussian points in 4-D (1.7M edges, 134K births): the
    reduction is 370 of 746 ms; the JAX route on 500K points used 63 GB and 21 s (PyTorch 0.63 s,
    compacting rounds). Measured (correctness only, shared GPUs): generators have 1-8 set coordinates
    on average (p99 15-64, at most 185-249) of 20K-190K births on attention heads, radius graphs and
    dense clouds. PyTorch now has lists of coordinates (`_f2.vectors`, `Lists`): packed bits stay the
    default, lists are used when packed bits would exceed a memory budget (a quarter of the free
    device memory), with an overflow flag that repeats wider. Same pairs as packed bits (tests,
    Ripser validation on CUDA); timings and memory pending on an exclusive GPU
    (`benchmarks/bench_vectors.py`). JAX has no lists yet.
17. **Vectors in the coordinates of all births, reduced one pivot per addition** (found 2026-11-20;
    fixed for the clique kernel on filtrations with vertex limits). On filtrations over many scales
    a late column holds long-dead births and is reduced through them one by one: 2,131 additions in
    a row on a sparse Rips filtration of 20,000 points of a torus, 29 with vectors kept modulo the
    dead classes (`clique._deaths_alive`, same pairs). With segments of 32,768 generators this form
    is also as fast as packed bits on graphs of one scale, at a fraction of the memory, and is the
    only algebra of the clique kernel (the former one, `clique._deaths_packed`, serves calls with at most `_tuning.CLIQUE_ALIVE_MIN_GENERATORS` generators since 2026-11-21; guarded table in the review note).
    The dense H1 kernel has the same chains (438 rounds on a sphere of 4096 points) and hides them
    with the few-round product below 2^26 entries.
18. **Chunks of the clique kernel were sized by the square of the degree** (found and fixed
    2026-11-20). 19,801 chunks for 2.9M edges of a sparse filtration in 3-D (launch-bound: a flat line
    profile), and the lune graphs looked up all pairs of every lune (5.5 x 10^10 against 1.1 x 10^9
    for the lunes): 25.3 s (guarded). Now only the lune vertices not joined to w0 are compared with
    their lune, as flat lists: 22 times fewer lookups on uniform points in 3-D, 117 times fewer
    calls, the same output tensor for tensor. Guarded: 25.3 to
    0.60 s there, 38.6 to 0.64 s on 20,000 points of a torus at eps = 0.2; with a quarter of CHUNK
    for the 8-byte temporaries of the lune search the peaks are 1.0-1.7 GB (982b40a, guarded).
19. **The reduction and the representation are chosen by size thresholds** measured on Gaussian
    clouds and spheres (`DENSE_MAX_SIZE`, `ROUNDS_TABLE`, `PACKED_MAX_BYTES`): on the torus graph of
    weakness 17 the rule took the slower variant by a factor 2, and packed bits take 6 to 10 GB on
    graphs of 10^5 to 10^6 points where lists take 2.5 GB. What decides is the length of the chains
    and the number of set coordinates, which the size does not tell. **State (2026-12-08):** the
    representation is one rule: packed bits while the births (dense H1) or generators (clique) are
    few, the speed rules of weakness 20, and the vectors fit in a fixed `PACKED_MAX_BYTES` (1 GB, no
    longer a quarter of the free memory); rows of sorted coordinates of any length above, modulo the
    dead classes in H1 (`_f2.packed_fits`; the same bound as the Morse matrix). Lists of one width
    are gone from PyTorch. The graphs of this weakness now take the rows: a radius graph of 100,000
    uniform points in 3-D 0.59 GB (was 6.3), 1M points of a torus surface 1.09 GB (was 9.7; GPU 3
    shared, exploratory). Below the speed rules the packed vectors of the benchmark cells take at
    most 83 MB, so the bound changes none of them. The reduction: with the compiled kernels
    every packed reduction on CUDA is one path, the compiled rounds, whose work follows the chains
    (a thread per column, two launches a round), and the torus graph is on rows. The size thresholds
    are left in the tensor fallback, which since the kernels ship pre-built (2026-12-09) serves the
    CPU, MPS, GPUs before sm_75 and builds without the kernels.
20. **Weaknesses 15 and 16 after 2026-11-20** (PyTorch). The clique kernel no longer forms vectors
    over all births: rows of coordinates modulo the dead classes (`_f2.Alive`) for every graph, under
    1.3 GB where packed bits took up to 47 GB.
    The dense H1 kernel uses the same object from 8,192 births in a cloud on
    (`_tuning.H1_ALIVE_MIN_BIRTHS`): the head of Qwen2.5-7B that asked for 17.6 GB (weakness 15)
    takes 13.7 s and 5.4 GB instead of 58.3 s and 11.2 GB with lists. Lists of coordinates
    were no longer chosen by default in PyTorch and were removed on 2026-12-08 (weakness 19); the JAX kernels still use packed bits
    and lists (JAX reaches the PyTorch graph kernels through `flashtda.jax.sparse_rips`).
8. **PyTorch floor on small batches** (about 9 ms of launches and syncs): `kernel="jax"`
   already removes it for users with JAX; a static CUDA-graph copy of every kernel is not
   planned (a third implementation to maintain).
9. **int32 limits in JAX** (fixed 2026-11-19): clique keys and Boruvka codes stopped at 46k
   vertices, the elder rule's chain offsets were wrong from about 46k pixels. Now a binary
   search inside the row of the source vertex, two minima for ties, a segmented scan.
10. **PyTorch dense product at full float32 precision** (measured 2026-11-19, no change needed).
    TF32 would be exact and faster per round, but with TF32 on, H1 takes the same time on an
    idle H100 (2048 points 122 / 107 ms, 4096 points 632 / 632 ms, 8192 points 3025 / 3022 ms,
    sphere 4096 42 / 42 ms): the dense product is not where the time goes at these sizes.
11. **The JAX static kernel inside `jit`** (fixed 2026-11-19). It sized the generator vectors by
    the listed candidates and the labels by all ranks: compiled temporaries 43 GB at 4096 points
    and 688 GB at 8192 with 2 table tests. It now takes the keyword bounds `max_kept` and
    `max_rows` (H2: `max_rows`), measured by `bounds.calibrate_limits` like the other bounds:
    0.80 and 3.31 GB. Without them it keeps the worst-case sizes, so the bounds are what makes
    a large cloud fit inside `jit`; as for `max_pairs`, a cloud above them sets `overflow`.
