# Changelog

## 0.2.1 · 2027-01-01

- Added an Ascend 910C quick start to the PyPI description, with installation and a smoke test
  that checks both Triton-Ascend kernel launches.

## 0.2.0 · 2027-01-01

- Added PyTorch Vietoris–Rips kernels for Ascend with Triton-Ascend. The main wheel includes
  the kernel sources for just-in-time compilation. See the [Ascend installation and benchmarks](docs/ascend.md).

## 0.1.0 · 2026-12-31

- Added `geometry.h1_loss` and `geometry.h2_loss` for PyTorch and JAX, with BF16 inputs, a frozen reference,
  and optional experimental gradient projection. The specialized CUDA solvers
  now retry large label sets in parallel on device, with a full-capacity fallback for H2. [Usage and benchmarks](docs/endpoint-kernels.md).

- JAX distances by differences sum the squares in a fixed order of elementwise additions (`distances._sum_squares`),
  shared by `pairwise_distances` and `pair_distances`. Fixed: the two differed in the last bit (2,308 of 19,900 pairs
  of 200 points in 3-D on a GPU), so an edge was ordered by one length and reported with another. XLA's autotuner no
  longer compiles a reduction for 20 to 37 s at 64 to 128 coordinates (1,024 to 8,192 points): under 0.6 s on every
  shape tried. Without `jax_enable_x64`, clouds of more than 128 float32 coordinates now take the differences, exact
  to float32, instead of the float32 Gram matrix (off by up to 17 times the length of the short pairs on clusters
  of radius 1e-3 in 768 coordinates); `gram_distances` stays available, 5 to 8 times faster.
- JAX H2 inside `jit`: the relations are formed and reduced a block at a time (`_f2.reduce_blocks`) instead of all
  at once. One Gaussian cloud of 1,024 points in 16 dimensions (51 million relations) ran out of memory; it now
  compiles to 21.6 GB of temporaries instead of 53 GB and runs; the blocks stop once every class has died (the
  critical triangles less the killers of H1, Lemma 10: the last death came at 2 to 29% of the relations on four
  kinds of clouds). Under `vmap` the clouds go as many at a time as fit
  in `_tuning.BATCH_BYTES`, as in the eager wrappers (`static._by_memory`): `vmap`'s own rule made every step of the
  while loops select over the label tables of the whole batch, 15 to 20 times slower on one cloud of 1,024 points.
- NaN is +inf in every entry point of both backends (`docs/contract.md`, "Infinite values and NaN"). Before, the
  result was undefined and wrong in places: H1 of an image with NaN pixels had 122 bars in PyTorch, 100 in JAX, 101
  in Gudhi; a NaN coordinate gave distances 0 (`pos = sq > 0`), so the point coincided with every other one and H1
  of its cloud was empty; NaN gradients reached the other points through masked rows; `sparse_rips_graph` never
  returned on a cloud with a NaN point (its NaN distance was taken as the farthest one). A point with a NaN coordinate
  is now left out, with finite gradients elsewhere; RTD-Lite's spanning-tree weights and quantile skip absent entries.
- Tests of inputs the suite did not cover: pixels at -inf (Gudhi's bars), bf16 and fp16 images and volumes (the
  pairs of their values, bars in their dtype), both backends. `benchmarks/sweep.py coverage`: images to 8,192^2 and
  rough volumes to 256^3 in both constructions, -inf, half precision, clouds to 4,096 points with and without a
  cutoff, JAX's default routes against PyTorch's.
- JAX to the PyTorch kernels (`flashtda.jax._bridge`): arrays cross by DLPack in both directions without a copy, on
  the device where they are (the pairs came back through the host; `sparse_rips` copied the cloud to the host and
  computed on the first GPU whatever the input's device). New: `kernel="torch"` in JAX `sparse.h0_pairs` and
  `clique.h1_pairs`, the graph routes that the review of 2026-11-20 measured far behind PyTorch in JAX. Out of memory
  next to JAX's preallocation says how to leave PyTorch room. `docs/contract.md` describes both crossings.
- Fixed: JAX's DLPack export does not wait for a transfer in flight, so PyTorch read an array just moved by
  `device_put` to another GPU before it arrived (22 of 40 hand-overs); `to_torch` waits for it.
- The compiled kernels use `cupy.cuda.Stream.from_external` on CuPy 14 (`ExternalStream` warned at every call).
- Fixed: the compiled kernels (`_compiled`, with CuPy) ran on CuPy's stream instead of PyTorch's current one, so
  under `torch.cuda.stream(...)` they raced the operations around them (wrong spanning trees, illegal memory
  accesses). They now run on the caller's current stream (`tests/test_compiled.py::test_on_the_current_stream_of_the_caller`).
- Fixed: on a GPU other than CuPy's current one, two tensors were handed to CuPy outside the device context and became
  copies there, so the kernels' writes were lost: no pairs in degree 1 of volumes, an edge count of 10^19 in
  `between`, on the second GPU after the first (`tests/test_compiled.py::test_on_every_gpu`).
- Mixed precision: `distances.gram_distances` of bf16 / fp16 clouds is one product of the half-precision
  values with float32 accumulation (exact products), not centred, the squared norms from its diagonal, a
  float32 result, no copy of the cloud (PyTorch on CUDA with its own derivative rule, JAX with
  `preferred_element_type`). `cloud_bars` (both backends, and JAX `static.cloud_bars`) takes `order="auto"`
  by default: this route for half-precision input, the exact one otherwise. 8 clouds of 4,096 x 1,024 in
  bf16: 2.6 ms against 9.7 (the float64 Gram), distances within 3e-6 of the exact ones. The benchmark
  matrix has bf16 cells (`HALF_KINDS`).
- JAX `distances.pairwise_distances` as in PyTorch: differences of coordinates up to 128 coordinates
  (`_tuning.DIFFERENCES_MAX_COORDINATES`), in blocks of rows, with a derivative rule of two matrix products
  (forward and reverse mode, O(n^2) memory); above, the centred Gram matrix (float64 with x64, float32
  otherwise; float64 input keeps the differences). XLA's fusion of the whole (n, n, d) reduction had taken
  its autotuner from seconds to more than ten minutes on wide clouds. (A Pallas kernel for wide differences
  was tried the same day and removed: the Gram matrix was 10 to 25 times faster on the clouds of interest,
  and the Pallas Triton backend is deprecated.)
- JAX cubical: the index tables of grids (neighbours, edges, the border of the dual) are computed in
  the program, not stored as NumPy constants of the size of the image, which XLA folded at compile
  time: the compiled middle degree of a volume compiles in 3.4 s at 32^3 and 64^3 (10.5 and 13.2 s).
- `benchmarks/compile_budget.py` (queue step `compile`): compile times of the JAX entry points over a
  grid of shapes against a budget of 60 s.

- Fixed: `clique.h1_pairs` (both backends) counted a repeated vertex pair of an edge list, e.g. both
  (i, j) and (j, i) of a nearest-neighbour list, as a cycle (wrong pairs, spurious classes that never
  die); loops and repeats are now absent. Empty edge lists no longer raise (`sparse`, `clique`).
- New (PyTorch): `sparse_rips` - sparse Rips filtrations: degrees 0 and 1 of one large cloud at every
  scale within the factor 1 / (1 - eps), on O(n) edges for low intrinsic dimension, differentiable.
  `clique.h1_pairs(..., limit)` (both backends): vertices that leave the filtration.
- PyTorch clique H1 on filtrations over many scales: vectors modulo the dead classes
  (`clique._deaths_alive`, same pairs); offset keys formed once per call.
- `sparse_rips`: a cap on the edges per point (`NotSparse`, with the routes to use instead) and
  `edges_per_point`, which measures on a subset whether a cloud is sparse; the README has the table
  of which function serves which input.
- PyTorch clique H1: the component rule only on the lune vertices not joined to the first witness,
  as flat lists of pairs (22 times fewer edge lookups on a sparse Rips filtration in 3-D, the same
  output); chunks of the lune search no longer shrink with the square of the degree.
- PyTorch dense H1: from 8,192 births in a cloud on, labels and pairing by the algebra of the clique
  kernel (`_f2.Alive`): attention heads of 4,096 tokens 8.8 to 1.1 s and 58 to 14 s, half the memory.
- JAX: `flashtda.jax.sparse_rips`, sparse Rips filtrations and the cutoff route with the pairs from
  the PyTorch kernels and values and gradients in JAX (a bridge: the JAX graph kernels are far behind).
- PyTorch clique H1: the former algebra (all births as coordinates, packed bits or lists) is removed
  from the kernel and kept as a test reference (`tests/prototypes/clique_packed.py`).
- PyTorch clique H1: vectors modulo the dead classes are the default for every graph, in segments
  of 32,768 generators (200K points in 4-D: 0.21 s and 0.85 GB where packed bits take 0.64 s and
  19 GB); `clique.radius_bars`, the cutoff route in one call.
- `sparse_rips`: `rounds=` keeps the rounds of an earlier call and computes only the radii anew (same
  guarantee): the bars of a moving cloud then have no jumps between the steps at which the rounds
  are chosen anew. Clique lune search: a quarter of the chunk (8-byte entries).
- PyTorch clique H1: with at most 8,192 generators in a call the deaths are found in the coordinates
  of all births as packed bits again (`clique._deaths_packed`, in the kernel, no longer a test
  reference): the rows modulo the dead cost 15 to 25 ms more on every small graph. Same pairs.
- PyTorch H2 stops early on large clouds (from about 512 points): the edges with a critical triangle
  are found first, the kernel runs up to a limit behind the last of them and doubles it while a class
  has not died. Same pairs; 1,024 points take 2 to 15 times less memory, and low-dimensional clouds of
  2,048 points fit.
- JAX H2 on batches: the stage that lists the tetrahedra shares its chunk among the clouds taken at
  a time (256 clouds of 16 points 112 -> 5 ms, of 64 points 142 -> 55 to 80 ms).
- JAX: `bounds.calibrate(D, dim)` returns every static bound of `flashtda.jax.static` in one dict,
  with the early stop of dimension 1 (`max_rank`) and the batch chunk of dimension 2.
- New (both backends): the middle degree of volumes, `cubical.cubical_pairs(volumes, 1)` and `cubical_bars`,
  both constructions, as degree 1 of the clique complex of the 26-neighbour voxel graph (the nerve of
  the closed voxels) and by duality; equal to Gudhi and Cubical Ripser. `clique.h1_pairs(..., segment=)`.
- Interface (2026-11-22): `bars.persistence(x, dim, dist=False)` in both backends, the first call to
  make; JAX `bars.*(kernel="torch")` takes the pairs of the PyTorch kernels, as PyTorch takes those of
  JAX; JAX `clique.h1_pairs` (was `h1_pairs_batch`, kept as an alias) and `clique.radius_bars` (also
  still in `sparse_rips`); `sparse_rips.edge_values(..., anchors, ...)` (was `pairs`).
- JAX: the middle degree of volumes as one compiled program, `static.volume_h1_bars` with
  `bounds.calibrate_volumes` (2 to 8 times faster than PyTorch on smooth volumes up to 32^3, 2 to 2.7 times
  slower on real CT scans of 28^3); `cubical.*(kernel="torch")`
  for larger volumes. Both backends: a voxel's edges are ordered so that the births found are the bars.
- New (both backends): `subsample.ph_dimension`, the persistent-homology dimension of a cloud or of a
  distance matrix in degree 0, 1 or 2 (the slope of the bar-length sums of random subsets against
  their size), differentiable; `distances.block_distances`, the distance matrix of K points whose
  coordinates come in blocks, e.g. K snapshots of the weights of a network, accurate at the scale of
  their differences (a float32 Gram matrix of real iterates is wrong by hundreds of times the
  smallest distance).
- `sparse_rips` takes the distance matrix of a metric space (`dist=True`: builder, probe, values,
  bars, and the JAX bridge). `subsample`: the memory estimate of degree 0 counts the distance matrix.
- `sparse_rips`: the radius in the value of an edge is the length of a pair of points and is
  returned with the edge (`pairs`), so the gradient is the derivative of the bars (as a constant it
  gave -1.08 for -1.95); the bars jump when the choice of points changes, measured and documented.
- `notes/review-2026-11-20.md`: what limits the kernels and what each assumption buys.
- PyTorch: `batch_size` in `rips_pairs`, `rips_bars`, `cloud_bars`; rare-sync reduction on CUDA;
  faster scans (cubical H0 3.4 times); H0 ties broken in the stable order by every method (Prim on ranks).
- JAX: clique wrapper glue jitted (5 times faster); H2 apex first; full-precision Gram products.
- JAX: candidates, tetrahedra and generators listed in pieces (H1 at 8192 points 5.4 -> 1.9 s);
  2 lune-table tests in H1; masked scatters drop their masked entries; static kernels take
  `max_kept` / `max_rows` from `bounds.calibrate_limits` (8192 points inside `jit` in 3.3 GB).
- PyTorch: scatter reductions write neutral values at spread places.
- `summaries.diagrams` in both backends; RTD `order="exact" | "gram"` in both backends.
- JAX: elder-rule H0 (graphs, images) correct beyond about 46k vertices (a segmented scan
  instead of int32 offsets); clique H1 and Boruvka without int32 product keys (clique graphs of
  more than 46339 vertices raised an OverflowError).
- JAX H1: the last birth is found exactly (early stop on spheres: 2138 -> 30 ms at 4096 points);
  the wrappers run the kernel in two stages with labels for reached ranks and vectors for kept
  candidates only (8192 Gaussian points run, 9.2 GB); the dense few-round reduction on GPUs with
  bf16 operands.
- PyTorch: int32 neighbour tables in H1 and forest tables in H2 (less memory, same pairs).
- `docs/algorithms.md`: properties and decisions of every kernel.
- PyTorch H0: `mst_edges(method="boruvka")`, log n rounds on the device, the default above
  small inputs instead of Prim on the CPU (8192 points: 673 -> 96 ms).
- PyTorch H1: a first test of the component filter on 16 near vertices and labels updated in
  place. Same pairs; 4096 points: 16.9 s -> 2.0 s and 49 GB -> 17 GB (Gaussian), 52.5 s -> 2.2 s
  (sphere). `components` is now a bool, on by default on every device.
- JAX `bars`: pairs and bars are assembled by jitted functions (256 clouds of 32 points, H1:
  17.8 -> 2.2 ms).
- JAX H1 kernel: the lune table in blocks, a first test of the witnesses and the component
  rule, labels updated in place. `max_generators` now bounds the candidates after the first
  test (30 to 60 times fewer at 2048 points), and 4096 points run (before: an error).
- JAX H2 kernel: the same test of the tetrahedra before their relations are formed and star
  forests at apex vertices (`max_generators` 40 to 130 times smaller), and `OverflowError`
  above its limit of 256 points. JAX H1: `OverflowError` above 5792 points.
- PyTorch H1 and H2: edges longer than the enclosing radius are left out (as in Ripser), same
  pairs, 7 to 23% fewer edges on the benchmark data.
- PyTorch H2: relations only for the edges of a lune graph whose own lune does not meet the
  lune (Corollary 2 of `notes/correctness.pdf`). Same pairs, 10 to 400 times fewer relations,
  40 GB -> 4 GB for one cloud of 320 Gaussian points, about half the time on the CPU.
- `benchmark.py` and `autoresearch/`: a workload on real data (scikit-learn digits) with a
  check against Ripser; log of kept and discarded changes in `autoresearch/results.tsv`.
- PyTorch H2: labels updated in place in blocks of rank, and lune graphs formed on the vertices
  of each lune (CPU, real data: 64 subsets of 64 points 1476 -> 704 ms, one cloud of 192
  points 1951 -> 621 ms). PyTorch H1: the table has columns for the nearest vertices of one end
  where these are few (one cloud of 1024 points 881 -> 715 ms).
- PyTorch `clique.h1_pairs`: degree 1 of the clique complex of a sparse weighted graph from its
  edge list, with the classes that never die: edges by binary search in sorted keys, lunes from
  the end with fewer neighbours and on their own vertices, labels only for reached edges and
  coordinates only for reached births. Top-k graphs of random attention maps (k = 32): 32,000
  tokens (1M edges, 900k births, 879k never die) in 3.6 s on the CPU.
  JAX `clique.h1_pairs_batch`: the same construction in stages outside `jit` (each stage jitted
  with the shapes the stage before measured; edges grouped by the degree of their smaller end and
  by lune size), same pairs as PyTorch. CPU, attention top-k with k = 32: 16,000 tokens in 9.5 s
  after compilation (PyTorch 2.3 s); GPU timings pending. Same rules and proofs as the Rips kernel (a sparse
  graph is a prefix of the complete filtration). Equal to Gudhi over F2 on 240 graphs (random,
  k-nearest-neighbour, grids, complete graphs with random values, ties, absent edges).
- `clique.top_k_graph` (both backends): the top-k graph of a dense dissimilarity (an attention map)
  with a certified threshold below which its bars are exactly those of the full matrix. On BERT
  attention heads at 512 tokens the bottleneck distance to the full map is 0.000-0.001 at k = 32.
- Tests: every Gudhi reference computes over F2 (`homology_coeff_field=2`). Gudhi's default Z/11
  gives other diagrams on complexes with torsion, which random filtrations have (1 of 40 complete
  graphs on 20-60 vertices); our kernels and Ripser work over F2.
- Graphs and images, both backends. `sparse`: minimum spanning forests of batched edge lists and
  H0 with the elder rule for vertex and edge filtrations, in O(log^2 n) depth with every loop of
  fixed length (Kruskal reconstruction tree read off the recorded Boruvka rounds, after PANDORA).
  `cubical`: images and volumes in degree 0 and the top degree (by duality), in Gudhi's T and V
  constructions, differentiable through two pixel reads per bar. Equal to Gudhi on 900 graphs and
  180 image cases; JAX equals PyTorch.
- JAX H2, in blocks as in PyTorch: one scan over blocks of ranks forms the lune graphs and
  their forests, a second one the labels of each block and the relations of its tetrahedra,
  which are tested exactly (Lemma 7) and kept only when nonzero. The table over (edge, vertex,
  vertex) is gone, and with it the limit of 256 points; edges beyond the enclosing radius give
  no relations; `max_generators` now bounds the nonzero relations only (the factor `ROOM` is
  gone). Same pairs as before and as Ripser in 24 comparisons; 296 instead of 920 relations on
  a noisy sphere of 64 points.
- JAX H1, ported from PyTorch: edges beyond the enclosing radius are left out, the spanning
  tree takes the integer ranks (the cap of 5792 points is gone), and the kernel takes a static
  `max_rank` and covers the ranks up to it only (early stop); births beyond it are excluded by
  a nearest-neighbour test, otherwise the `overflow` flag is set. `bars` and `bounds` choose
  `max_rank` from that test and enlarge it on overflow; `max_rank=None` keeps the previous
  behaviour. The batch wrapper maps one large cloud sequentially (4096 points: 4392 -> 1627 ms).
- Maintenance: every speed or memory constant of a backend is in `flashtda/torch/_tuning.py`
  and `flashtda/jax/_tuning.py` with the measurement behind it (no behaviour change, outputs
  bitwise equal); `docs/architecture.md` for contributors (layers, layout, rules with their
  lemmas, invariants with their tests); `benchmarks/README.md`.
- Tests against Ripser on attention-map dissimilarities (not metrics, mostly ties with bf16
  weights): both backends agree in all 128 cases tried.
- PyTorch `rips_pairs`, `rips_bars`, `cloud_bars`: `kernel="jax"` finds the pairs with the JAX
  kernels and keeps values and gradients in PyTorch (data shared through DLPack). With the
  gradient on an H100: 256 clouds of 32 points in H1 10.2 -> 4.1 ms, of 16 points in H2
  11.5 -> 4.5 ms, H0 of 256 clouds of 128 points 6.1 -> 2.3 ms; a compile of 2 to 5 s for every
  new cloud size. Same bars and gradients. Off by default.
- JAX: `mst_edges(method="boruvka")`, log n rounds of n^2 work, the default above 32 points
  on a GPU. H0 of 256 clouds of 256 points: 62 -> 1.7 ms; of one cloud of 8192 points:
  68 -> 5.3 ms. H1 of 256 clouds of 128 points: 27 -> 16 ms.
- PyTorch, CUDA: distances of clouds from written-out differences instead of `torch.cdist`,
  which is slow there (same values and gradients). H0 of 256 clouds of 256 points with the
  gradient: 27.9 -> 10.2 ms; of one cloud of 8192 points: 97 -> 27 ms.
- Tests against Ripser at 80 to 400 points on the CPU and on CUDA (`ripser` joins the test
  dependencies).
- **Fixed: wrong H2 pairs in PyTorch**, present since the labels were updated in blocks
  (2026-11-17, never released): a block of label rows could end inside a rank and leave rows
  with a wrong value. On the CPU 11 of 108 random inputs of 48 to 128 points gave other bars
  than Ripser's. Blocks now end between ranks; tests at 96 and 128 points added.
- PyTorch H2: labels only for the triangles that the relations reach. 512 Gaussian points:
  487 -> 312 ms and 10.4 -> 3.3 GB; 256 clouds of 96 points: 211 -> 142 ms and 8.5 -> 4.0 GB.
- PyTorch H2: critical triangles that kill classes of H1 get no coordinate (31 to 43% of the
  coordinates remain on Gaussian points), from 512 critical triangles on and with a threshold.
  400 Gaussian points: 267 -> 202 ms and 6.0 -> 4.1 GB. With a threshold the H1 kernel is no
  longer called. Pieces of lune graphs are larger on CUDA (sphere, 256 points: 50 -> 41 ms).
- PyTorch H1: after the last birth the segments grow from 1 / 16 (12288 points: 16 -> 12 s).
- Benchmarks re-measured on an idle H100 (`NOTES.md`, "Baselines on an idle GPU"): one cloud
  in dimension 1 is 10 to 13 times faster than giotto-ph on Gaussian points up to 8192 and 32
  to 144 times on the sphere; batches of 256 clouds are 13 to 136 times faster than
  torch-topological with the gradient.
- PyTorch, CUDA, small batches: fewer operations (whole product in the reduction, no search of
  label rows, one label block in H2). 256 clouds of 16 points: H1 11.1 -> 8.9 ms, H2
  12.0 -> 10.4 ms.
- `benchmarks/sampling_checks.py`: matroid sampling of the reduction tested on the GPU; it is
  slower than the direct reduction in every case.
- PyTorch H1: labels are computed for the edges that the generators reach only (10 to 25% of
  them). Same pairs; peak memory for one Gaussian cloud: 6144 points 23.4 -> 5.9 GB, 8192
  points 48 -> 7.5 GB; 12288 points run in 15 GB. CPU, real data: 5 to 11% faster.
- PyTorch, CUDA: the F2 reduction in 4 to 14 rounds of matrix products instead of 12 to 190
  rounds of single additions (`_f2.reduce_dense`), same pairs, used while its table has at
  most 2^26 entries. Idle H100: the reduction of one cloud of 1024 points 35 -> 4.5 ms.
- PyTorch H1: births found first by a nearest-neighbour test, and the kernel stops when every
  birth has its death. Same pairs; one cloud of 4096 points: 1.8 s -> 0.7 s and 16 -> 6 GB
  (Gaussian), 2.1 s -> 0.2 s (sphere); 8192 points run.
- PyTorch H2: lune graphs with an apex (a vertex joined to all others, 81 to 93% of them) need
  no forest propagation and give no relations (Lemma 8 of `notes/correctness.pdf`). Same pairs;
  256 clouds of 64 points: 343 -> 89 ms, one cloud of 320 points: 1512 -> 230 ms.
- `notes/literature.md`: ideas from the literature for the open problems, with what was read.
- `benchmarks/bench_kernels.py`: method `gph-collapse`, giotto-ph with edge collapse.
- `scripts/bench_when_idle.sh`: runs the benchmark when a GPU is idle.
- `benchmarks/bench_kernels.py`: method `ripser-pool`, Ripser on the clouds in 8 processes.
- One interface for both backends, `docs/contract.md`, tested by `tests/test_contract.py`.
  `flashtda.jax.bars` and the functions `subset_bars`, `mean_landscape`,
  `mean_total_persistence` of `flashtda.jax.subsample` now take batches and no bounds, as in
  PyTorch. **Breaking:** their former versions (one cloud, `max_pairs`, `max_generators`,
  `overflow`) are in `flashtda.jax.static`.
- `bars.rips_pairs` returns the named tuple `Pairs(birth, death, mask, essential)` in both
  backends.
- Absent edges: `threshold` in `rips_pairs`, `rips_bars`, `cloud_bars`, and infinite
  distances. Classes that never die are marked `essential`, and `essential=value` returns
  them as bars. The PyTorch H1 and H2 kernels take `threshold` and build their tables for the
  present edges only.
- The PyTorch H1 and H2 kernels form the lune tables in blocks of edges: same pairs, peak
  memory 49 GB -> 5.6 GB for H1 of 2048 points and 13.4 GB -> 4.1 GB for H2 of 192 points.
- `subsample.landmark_subsets`: subsets by farthest-point sampling, both backends.
- `notes/correctness.pdf`: proofs that the H1 and H2 kernels are correct, with equal distances
  and a threshold.
- `benchmarks/bench_kernels.py`: times against Ripser, giotto-ph and torch-topological, results
  in `benchmarks/results/kernels.json`.
- Fixed: `mst_edges` returned wrong edges for infinite weights (Prim, both backends).
- `flashtda.torch.h1.rips_h1_pairs(D, components=True)`: candidate generators in one component
  of a lune graph are dropped before the reduction, same pairs.
- Equal distances and repeated points are tested in dimensions 0 and 2.
- `benchmarks/gradient_checks.py`: where the gradients of the two backends differ.
- Rips H2: kernels `flashtda.torch.h2` (batched) and `flashtda.jax.h2`, dimension 2 in `bars`,
  `bounds` and `subsample`. The prototype is `tests/prototypes/h2_morse.py`.
- The reduction of packed bit vectors is shared by the kernels (`_f2`).
- `bounds.rips_pairs_batch`, `bounds.sizes` and `bounds.calibrate_bounds` take the dimension.

### Initial implementation

- Two backends with the same layout, `flashtda.torch` and `flashtda.jax`: kernels (`mst`, `h1`),
  `distances`, `bars`, `summaries`, losses (`rtd`, `subsample`), and `bounds` in JAX.
- Bars of clouds given by coordinates take their values from the coordinates of the paired
  points (`bars.cloud_bars`), without a distance matrix in the differentiated part.
- `subsample` finds the pairs through the Gram matrix by default (`values="hybrid"`), the
  exact order is `values="points"`.
- Subsample averaging of landscapes and total persistence.
- Calibrated static bounds for the JAX H1 kernel.
- The prototypes `h1_morse`, `h1_dense`, `h1_cohomology` moved to `tests/prototypes`.

## 0.0.1

- Minimum spanning trees, RTD-Lite family, H1 prototypes.
