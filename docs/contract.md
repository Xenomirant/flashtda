# The interface shared by the two backends

`flashtda.torch` and `flashtda.jax` share an interface. Some JAX routes use PyTorch for pairing. The differences are listed below, and `tests/test_contract.py` runs the same tests on
both. For portable code, check the batch axis and the tracing restrictions of each operation.

Pairs carry no gradient, so they may come from the other backend; values and gradients stay with
the caller. The PyTorch functions `rips_pairs`, `rips_bars` and `cloud_bars` take `kernel="jax"`
to find the pairs with the JAX kernels (JAX installed). It is meant for training loops on batches
of small clouds, where it is 2 to 2.7 times faster on a GPU; each new cloud size costs a compile
of a few seconds. In the other direction the JAX functions `bars.rips_pairs` (and `rips_bars`,
`cloud_bars`), `cubical.cubical_pairs` (and `cubical_bars`), `sparse.h0_pairs` and
`clique.h1_pairs` take `kernel="torch"`, and `sparse_rips` always uses the PyTorch kernels
(PyTorch installed): the routes whose work follows the data, which exist once, in PyTorch. They
run on concrete arrays outside `jit` and `grad`. `kernel="auto"` takes them whenever they can run
(PyTorch installed, arrays concrete) and the JAX kernels otherwise; it is the default of the
cubical, sparse-graph and clique functions (the JAX middle degree of a rough 128^3 volume asked for
80 GB where PyTorch needs 0.8 GB). Clouds keep `kernel="jax"` as their default, for the speed on
batches of small clouds above. Arrays cross by DLPack without a copy, on the
device where they are (`flashtda.jax._bridge`); JAX takes 75 % of the GPU memory when it starts,
so set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (or `XLA_PYTHON_CLIENT_MEM_FRACTION`) to leave
PyTorch room.

Homology has coefficients in F2 (the integers mod 2), as in Ripser. Gudhi computes over Z/11 by
default; on complexes with torsion (random filtrations can have it) the diagrams then differ, so
references use `homology_coeff_field=2`.

**Infinite values and NaN.** +inf is absent where something can be absent (distances and edge
values: an absent edge; a vertex value or limit: a vertex that is never there) and enters last
where everything is present (pixels). NaN is taken as +inf everywhere (decided 2026-12-07; before,
the backends disagreed and Gudhi's result is undefined): the same pairs and bars as with +inf in
its place, no gradient at it. A point with a NaN coordinate is left out (its distances are +inf):
`cloud_bars`, the subset functions, `landmark_subsets` (never chosen but as the random first
point), `sparse_rips` and RTD-Lite (left out of both representations) give the result of the
cloud without it, with finite gradients for the other points. With `dist=True`, `sparse_rips`
leaves out a point whose distances are all NaN and raises `ValueError` for a NaN between two
other points (not a metric). The distance functions return NaN for NaN coordinates. -inf pixels
enter first, as in Gudhi (bars of infinite length). +inf pixels enter last: a class that dies when
they enter has the bar [b, +inf), as in Gudhi, in every degree of both constructions, and degree 0
has one essential class (since 2026-12-08; before, degree 0 put such classes among the essential
pixels and the middle degree of T lost some).

Arrays are tensors in PyTorch and `jax.Array` in JAX. Index arrays are int64 in PyTorch and
int32 in JAX. B is the number of clouds, n the number of points of every cloud.

## `bars`

| Function | Input | Result |
|---|---|---|
| `rips_pairs(D, dim=1, threshold=None)` | D: (B, n, n) distance matrices | `Pairs(birth, death, mask, essential)` |
| `bars_from_distances(D, birth, death, mask)` | D: (B, n, n) | bars (B, P, 2) |
| `bars_from_points(x, birth, death, mask)` | x: (B, n, d) | bars (B, P, 2) |
| `rips_bars(D, dim=1, threshold=None, essential=None)` | D: (B, n, n) | (bars, mask) |
| `persistence(x, dim=1, dist=False, **options)` | x: (B, n, d), or (B, n, n) with dist=True | (bars, mask): `cloud_bars` or `rips_bars`, the first call to make |
| `cloud_bars(x, dim=1, order="auto", threshold=None, essential=None, kernel=...)` | x: (B, n, d), order "auto" (same as "exact" for all input dtypes), "exact", "differences" or "gram" | (bars, mask) |
| `h0_bars(D)`, `h1_bars(D)`, `h2_bars(D)` | D: (B, n, n) | (bars, mask) |

- `dim` is 0, 1 or 2. `Pairs` is a named tuple: `birth` and `death` are (B, P, 2) arrays of
  edges, `mask` is (B, P) and True on the pairs. On the padding `birth`, `death` and the bars
  are zero. P is at least the largest number of pairs of a cloud; its value is not part of the
  interface (PyTorch pads to the largest number, JAX to a rounded bound).
- A bar is [length of the birth edge, length of the death edge]. In dimension 0 the birth is
  (v, v), the deaths are the n - 1 edges of the minimum spanning tree, and the infinite bar is
  omitted. In dimensions 1 and 2 an edge stands for the simplex whose longest edge it is.
- **Absent edges.** Edges longer than `threshold` and edges of infinite length are not in the
  complexes. This gives a distance threshold, clique complexes of graphs (infinite distance
  for a missing edge) and clouds of different sizes in one batch (infinite distances to the
  padding points). A class that is born and never dies is essential: `essential` (B, P) is
  True on its row, which has the birth, a zero death and `mask` False. In dimension 0 one of
  the components that never die is omitted, and every padding point is such a component.
  `rips_bars` and `cloud_bars` leave the essential classes out, or with `essential=value`
  return them as bars [birth, value].
- **JAX static calls** return finite deaths only. A missing death has a false mask
  and zero endpoints, even when NaN coordinates were replaced for differentiation.
  Use the eager interface for essential births or capped deaths. In H1 and H2 supply
  positive capacities and discard the result and gradient if `overflow` is true.
  Dense JAX H2 supports at most 1,625 vertices with the current row indices.
- **CUDA H0 on points** uses tiled distance calculations. With a threshold, PyTorch
  selects the tree in float64 and applies the inclusive cutoff to the reported
  lengths in the working dtype. Without a threshold, BF16 inputs use float32 for
  both. Close edges can change order with rounding or a different summation order.
- **Memory of a batch.** The PyTorch kernels treat a batch jointly, so memory grows with the
  number of clouds; `batch_size=` in `rips_pairs`, `rips_bars` and `cloud_bars` runs them on
  pieces of the batch, with the same pairs. The JAX functions map over the batch in pieces
  chosen from the cloud size.
- Pairs carry no gradient. Bars are differentiable with respect to D or x through the lengths
  of the paired edges.
- Ties in the computed weights follow upper-triangle order, as if a small increasing
  perturbation had been applied to the edge weights. The bars of positive length do not depend on the
  order; bars of zero length may be present. Tested in H0-H2 on integer grids
  (`tests/test_cross.py::test_ties_are_broken_as_by_a_small_perturbation`).

### Gradients

What the gradient of a bar is, and what is known about optimising with it (Carriere et al. 2021, Leygonie et al. 2021):
- A bar's gradient is that of the lengths of its two paired edges, the pairing held fixed.
  This is the gradient these papers analyse.
- This derivative is exact where edge lengths are differentiable and the pairing and
  cutoff decisions are locally constant. At ties, the selected gradient follows one
  ordering in distance space. A perturbation of the coordinates may be unable to
  realize that ordering. Similar diagrams can have very different gradients.
- **Convergence** depends on the complete training objective and optimizer.
  [Carrière et al., Theorem 4.2](https://proceedings.mlr.press/v139/carriere21a/carriere21a.pdf)
  requires a definable, locally Lipschitz objective, bounded iterates and assumptions
  on the step sizes and noise. Dropping essential bars at a hard threshold can break
  continuity. For two points at distance d and cutoff r, finite H0 length is d for
  d ≤ r and zero above r. Passing `essential=r` gives min(d, r) in this example.
  This alone gives no general guarantee for BF16 training or Adam.
- Losses that move many bars at once profit from momentum (0.9 in Nigmetov and Morozov 2022, who
  call it a surrogate for their "critical set" big steps; those need the reduction matrices,
  which these kernels do not keep).
- `values="hybrid"` and `order="gram"` take the pairs from the Gram matrix and the values from
  the coordinates: if the Gram distances are within eps of the exact ones, the bars are within
  2 eps in bottleneck distance of the exact bars [derived from the stability of the barcode, not
  stated in the papers].

### Equal distances in attention maps

Attention maps in low precision have very few distinct values: 98-99.9% of the dissimilarities
d = 1 - max(W, W^T) of Qwen2.5-3B are tied (512-2048 tokens, bf16), 82-97% for DiT and 55-80% for
BERT (attention probes of 2026-11-20), spread over many levels (the maximum d = 1 holds only 2-9%
of the edges). The kernels handle ties exactly and order them by the stable order of the edges
(see above), so the bars of positive length are those of the map, and the pairing among tied
edges is that order. If the weights that round to zero (d = 1) should not count, pass a
`threshold` below 1. For long sequences use `clique.top_k_graph` and `clique.h1_pairs`.

## `sparse` and `cubical`: graphs and images

The batch layout differs on purpose: PyTorch takes batches, JAX takes one graph or image per call
(vmap for batches; jit and grad work).

| Function | PyTorch input | Result |
|---|---|---|
| `sparse.msf_edges(edges, values, n)` | edges (B, E, 2), values (B, E), inf for absent edges and padding | forest edge indices (B, n - 1), -1 beyond their number; number (B,) |
| `sparse.h0_pairs(edges, edge_values, vertex_values)` | as above, vertex_values (B, n), edge values >= the values of their ends | birth vertex (B, n - 1), death edge (B, n - 1), mask (B, n - 1), essential (B, n) |
| `cubical.cubical_pairs(images, dim, construction="T")` | images (B, *S), S 2-D or 3-D; dim 0 to len(S) - 1 (JAX: the middle degree 1 of a volume for a concrete volume, outside `jit` and `vmap`) | birth pixel, death pixel (B, P) flat indices, mask (B, P), essential (B, n) |
| `cubical.cubical_bars(images, dim, construction="T")` | as above | bars (B, P, 2) differentiable, mask (B, P) |

| `sparse.radius_graph(x, r)` (PyTorch) | one cloud x (n, d) | edges (E, 2) with u < v, lengths (E,): the edges of length at most r |
| `clique.h1_pairs(edges, values, n, limit=None)` | edges (B, E, 2), values (B, E), inf for absent edges; limit (B, n) or None | birth edge, death edge (B, K) indices into the edge list, mask (B, K), essential (B, K): degree 1 of the clique complex |
| `clique.h2_pairs(edges, values, n, limit=None)` | as for H1, JAX requires PyTorch | same fields for degree 2 |
| `clique.top_k_graph(D, k)` | D (B, n, n) (JAX: one matrix) | edges, values, certified threshold: bars that die below it are those of D |
| `sparse_rips.sparse_rips_graph(x, eps=0.5)` (PyTorch) | one cloud x (n, d), or the distance matrix (n, n) of a metric space with `dist=True` (also in the two rows below and in the JAX bridge) | edges, values, limit, scale, anchors: a filtration within the factor 1 / (1 - eps) of Rips at every scale; `edge_values(x, edges, scale, anchors, eps)` gives the values with their gradient |
| `sparse_rips.sparse_rips_bars(x, dim, eps=0.5)` (PyTorch) | one cloud x (n, d), dim 0, 1 or 2 | bars (P, 2), differentiable |
| `sparse_rips.edges_per_point(x, eps=0.5, sample=4096)` (PyTorch) | one cloud x (n, d) | (edges per point of the filtration of a random subset, edges per point of the complete graph on it) |

| `clique.radius_bars(x, r, dim)` (PyTorch) | one cloud x (n, d), dim 0, 1 or 2 | bars (P, 2), differentiable: the Rips bars that end by r, without the n x n matrix |
| `flashtda.jax.sparse_rips`: `sparse_rips_pairs`, `radius_pairs`, `bars_from_pairs`, `sparse_rips_bars`; `flashtda.jax.clique.radius_bars` | one cloud x (n, d) | the two rows above for JAX: the pairs come from the PyTorch kernels (PyTorch installed), values and gradients are computed in JAX; pairs outside `jit` and `grad`, `bars_from_pairs` inside |

- Edge lists may be empty, and may hold loops and repeated vertex pairs (a nearest-neighbour list
  has both (i, j) and (j, i)): loops and all entries of a pair but the first in the order (value,
  index) are absent. Until 2026-11-20 `clique` counted a repeat as a cycle (wrong pairs).
- `limit`: a simplex is in the complex while its value is at most the limits of its vertices
  (vertices that leave the filtration, as in sparse Rips filtrations).
- [Choose a filtration](api-guide.md#choosing-a-filtration) according to the task. The dense functions are exact, a cutoff
  graph is exact below its cutoff, sparse Rips is within a factor at every scale. Nothing switches
  between them silently. `sparse_rips_graph` and `sparse_rips_bars` raise `sparse_rips.NotSparse`
  when the filtration has more than `max_edges_per_point` (512) edges per point on average: a cap,
  never reached by clouds of up to 1025 points, by surfaces (about 25) or 3-dimensional sets (about
  140), reached by high-dimensional noise after about sqrt(2 x 512 n) points.
- Sparse Rips bars have the gradient of their values with the choices of the construction held
  fixed (checked against finite differences), but they are not continuous in the points as Rips bars
  are: when the choice of the points that leave changes, the bars jump, within the guarantee (a moving
  noisy circle: rare jumps of 8% of the longest bar at eps = 0.5, 1.5% at eps = 0.2). A smaller eps
  costs edges and buys smaller jumps. `rounds=limit` (the limit of an earlier call) keeps the choice:
  the bars then moved as the exact ones on that path, with the same guarantee, and the jumps are
  confined to the steps at which the rounds are chosen anew (the filtration grows in between).
- Sparse Rips needs a metric and pays off for low intrinsic dimension only (about 25 edges per point
  on surfaces at eps = 0.5, the complete graph on high-dimensional noise and on token embeddings).
- Order: vertices by (value, index), edges by (value, index). Equal values may pair other
  vertices or pixels than Gudhi does; the bars are the same.
- `h0_pairs` returns every pair of the elder rule, zero length included; `cubical_pairs` masks
  the bars of zero length. Dense Rips outputs can include zero-length bars at ties.
- Constructions: "T" = Gudhi `CubicalComplex(top_dimensional_cells=...)`, 8 / 26 neighbours;
  "V" = Gudhi `CubicalComplex(vertices=...)`, 4 / 6 neighbours. For H1 of a 3-D volume use the eager API or the bounded JAX functions below.
- Tests: `tests/test_sparse_*.py` (SciPy, Gudhi simplex trees), `tests/test_cubical_*.py`
  (Gudhi cubical complexes). Compare valid pairs after masking and sorting. Padding and order can differ.

## `distances`

| Function | Result |
|---|---|
| `pairwise_distances(x)`, `gram_distances(x)`, `pair_distances(x, pairs)` | distance matrices from differences of coordinates or from the Gram matrix; distances of selected pairs |
| `block_distances(blocks, max_bytes=2**30)` | (K, K): the distances of K points whose coordinates come as an iterable of blocks (K, ...), e.g. K snapshots of a network parameter by parameter; centred per block and accumulated in float64 (JAX: with `jax_enable_x64`), symmetric with a zero diagonal, differentiable |

## Volumes inside `jit` (JAX)

| Function | Result |
|---|---|
| `bounds.calibrate_volumes(volumes, construction="T")` | the bounds `max_pairs`, `max_generators`, `max_rows` (and the construction) as a dict, from a batch (N, *S) of volumes like those to come |
| `static.volume_h1_bars(volume, **limits)`, `static.volume_h1_pairs` | the middle degree of one volume with static shapes: bars (max_pairs, 2), mask, overflow; `jit`, `grad` and `vmap` compatible. Ahead of PyTorch on smooth volumes up to about 32^3 and behind on real scans (MedMNIST 28^3: 2 to 2.7 times slower, many classes); there and above, `cubical.cubical_bars(volume, 1, kernel="torch")` |

## `summaries`

| Function | Result |
|---|---|
| `landscapes(bars, mask, grid, levels=3)` | (..., levels, T) for bars (..., P, 2) and grid (T,) |
| `total_persistence(bars, mask, p=1.0, *, positive_only=False)` | (...) · Set `positive_only=True` to exclude lengths ≤ 0 and their gradients. The default keeps the chosen pair at an exact tie. |
| `diagrams(bars, mask)` | a list of NumPy arrays (k, 2), one per cloud (one array for one cloud): the format of ripser's `dgms`, persim, Gudhi, giotto-tda; essential classes have death inf with `essential=float("inf")` |

## `subsample`

| Function | Result |
|---|---|
| `subset_bars(x, idx, dim=1, dist=False, values="hybrid")` | (bars, mask) of the subsets idx (count, size) |
| `mean_landscape(x, idx, grid, levels=3, dim=1, dist=False, values="hybrid")` | (levels, T) |
| `mean_total_persistence(x, idx, p=1.0, dim=1, dist=False, values="hybrid")` | scalar |
| `subset_distances(x, idx, dist=False)` | (count, size, size) |
| `ph_dimension(x, dim=0, alpha=1.0, sizes=None, subsets=7, dist=False, values="hybrid")` (JAX: `key` first) | (dimension, sizes (S,), E (S, subsets)): alpha / (1 - slope of log E against log n), E the sum of (death - birth)^alpha of n points; infinite or negative when the slope reaches 1 |

x is a cloud (n, d), or a distance matrix (n, n) with `dist=True`. `values` is "hybrid",
"points" or "gram", see the docstrings.

## `rtd`

`lite_scores`, `rtd_lite`, `srtd_lite`, `max_rtd_lite`, `mst_weights`, `normalize_by_quantile`
with the arguments `(x, y, dist=False, q=0.9, pairs_only=False, method="auto")`.

For full RTD use `rtd.rtd(x, y)`, which returns the two directed values and their mean.
The default `transfer=True` uses RTD-AE’s training convention at ties. To measure the sum
of all positive bar lengths, set `transfer=False, card=None`.

## `betti_matching`

`betti_matching_loss(prediction, label, filtration="superlevel", relative=True, pairs=None)`
returns one loss per image or volume. Both arrays have shape (B,H,W) or (B,D,H,W).
The default adds a frame. The essential H0 class contributes to the loss. The 2-D implementation
uses the 2023 Python reference ordering at ties. The 3-D C++ implementation can give different
2-D matchings. Match the frame, filtration direction, essential term and tie convention when
comparing tools.

In JAX, call `betti_matching_pairs(prediction, label)` outside transformations, with PyTorch installed.
Pass those pairs to the loss inside `grad` or `jit`. Recompute them for every changed prediction
and use the same filtration and frame options for both calls.

## `balance`

| Function | Result |
|---|---|
| `balanced_loss(base, term, output, norms=None, ratio=1.0, decay=0.9)` | (loss, weight, norms): base + weight * term, the weight making the gradient of the term at `output` (the network's output) `ratio` times that of base, from moving averages of the two gradient norms; weight 0 while the term has had no gradient there |

`base` and `term` are scalar losses computed from `output` in PyTorch, functions of `output` in JAX
(their gradients there are taken with `jax.grad`); `norms` (2,) come back for the next step. The
weight carries no gradient. `output` in float16 is refused: a loss over many pixels has gradients
per pixel that round to zero there (pass it in float32). Why: on CREMI the Betti matching loss at
its paper's weight pushed the output about 2,000 times harder than Dice and cost Dice; matched
pushes with a ratio chosen on validation (3 there, 30 on TopoMortar) gave the best results of both
studies.

## What differs between the backends

`tests/test_parity.py` lists every public name and argument that one backend has and the other
has not, with the reason; it fails when a difference appears or disappears.

- **Subsets.** `sample_subsets(n, size, count, generator=None, device=None)` (uniform) and
  `landmark_subsets(x, size, count, dist=False, generator=None)` (farthest-point sampling) in
  PyTorch, `sample_subsets(key, n, size, count)` and `landmark_subsets(key, x, size, count,
  dist=False)` in JAX. Both return indices (count, size) for the functions above.
- **Memory.** PyTorch `subsample` functions take `max_bytes`; JAX chooses the chunks itself.
- **`jit`.** In JAX the functions of `bars` and `subsample` above find the static bounds of the
  kernels from the data, so they run eagerly and under `jax.grad`, not inside `jit` or `vmap`.
  Inside `jit` use `flashtda.jax.static` (one cloud, bounds `max_pairs` and `max_generators`, an
  `overflow` flag), or find the pairs outside (`rips_pairs`, `subsample.subset_pairs`) and
  compute the bars inside (`bars_from_points`, `subsample.mean_landscape_from_pairs`). For
  clouds of more than a few hundred points also pass the keyword bounds of
  `bounds.calibrate_limits` (`max_kept`, `max_rows`): without them the static kernel keeps a
  label row for every edge and a vector for every candidate (43 GB at 4096 points against
  0.8 GB).
- **Largest cloud.** Both H1 kernels work in blocks. PyTorch stops when all deaths are found
  (measured on one H100, Gaussian points in 16 dimensions: 8192 points in 2.5 s and 6.3 GB,
  12288 points in 12 s and 15 GB); JAX stops at the last death too, through a static bound on
  the ranks that `bars` and `bounds` find and enlarge, and has no fixed size limit (8192 points
  in 2.0 s and 9.2 GB). Both H2 kernels form the lune graphs in blocks and keep labels only
  where they are needed (JAX: in the eager functions, or inside `jit` with `max_rows`); PyTorch H2 (512 points in 0.3 s and 3.3 GB, 640 points in 1.3 s and 11
  GB).
- **Cost of a threshold.** In PyTorch the H1 and H2 kernels build their tables for the present
  edges only, so memory and work fall with their share, and they always leave out the edges
  longer than the enclosing radius (no pair changes). In JAX the whole filtration is
  computed and then cut.
- **`distances`** is not part of the interface: PyTorch functions take batches, JAX functions
  one cloud.
- **Adaptive JAX H1.** `adaptive.calibrate(sample)` builds a plan outside JIT.
  `adaptive.cloud_bars(x, plan)` and `adaptive.rips_bars(D, plan)` return finite bars, a mask
  and one overflow flag per cloud. Calibrate on distance matrices with `dist=True`.
  The plan fixes the number of points. A failed cloud is masked after its second attempt.
  Reject the update if any flag remains true. See the [worked example](bf16-kernels.md).
- **Mixed precision.** Coordinates in bf16 or fp16 (as mixed-precision training hands over
  activations) are computed in float32: reported values use float32, and the gradient returns in the input dtype (both backends, tests in
  `test_bars_*.py`). Birth and death gradients are added in float32 before casting back.
  The default uses the same ordering as for float32 coordinates. This can cost more time
  and memory than the previous half-precision default. Explicit `order="gram"` retains
  the approximate product with float32 accumulation. JAX widens both operands before
  that CUDA product to avoid a compiler crash. Cancellation can change near ties and gradients. Use `order="differences"` for explicit differences.
  In bf16 itself the distances would fall on a few hundred levels, nearly all
  tied, and the kernels gain nothing from it (their cost is integer and bit work on ranks). A
  distance matrix given in bf16 is taken as it is: the filtration of those values, with many ties.
- **Precision of the Gram route.** `values="gram"` forms the Gram matrix in float64 in PyTorch
  and in the precision of the input in JAX (at full float32 precision since 2026-11-19). Errors of
  Gram distances are absolute, about eps |x|^2 (the size of the cloud), not relative to the
  distance: by stability the bars move by at most that much, which is harmless for features large
  against the cloud and not for small ones. Measured on 1000 points (H1): Gaussian in 16 dimensions,
  TF32 errors 0.002 against bars of 0.7 (bottleneck 0.0015); a noisy unit sphere, TF32 errors 0.023
  and bf16 errors 0.09 against bars of 0.2 (bottleneck 0.004 and 0.014). PyTorch in NVIDIA containers
  runs float32 products in TF32 whatever the code asks (`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`), so a
  float32 Gram route there has TF32 errors; the default float64 Gram matrix and the differences of
  coordinates do not.
- **Distances in `rtd`.** Both backends take `order="exact"` (the default), `order="differences"` or
  `order="gram"` (one matrix product, O(n^2) memory in the backward pass) for point clouds, as
  `cloud_bars`; until 2026-11-19 JAX always used the Gram matrix.
- **`order="exact"` and `order="differences"`** (`cloud_bars`, `rtd`). Up to 128 coordinates both are
  differences of coordinates, the values of `pair_distances` to the bit. Above, "exact" takes the Gram
  matrix of the centred cloud in float64 (`_tuning.WIDE_GRAM`: PyTorch; JAX for finding the pairs of
  `cloud_bars` and the static functions, with or without `jax_enable_x64`, which it switches on inside that
  step only). On older JAX versions without `jax.enable_x64` the default with x64 disabled
  keeps coordinate differences. The float64 Gram route is accurate to float32 precision
  while points are not far closer than the spread. JAX `rtd`
  without x64 keeps the differences (its values are the distances, and a gradient through the switch would
  be traced in float32). "differences" keeps differences at every width (5 to 30 times the time there): the
  choice where structure far below the spread matters. With "exact", nearly equal distances may be ordered
  differently from their values in `pair_distances`.
- **Wide BF16 feature clouds.** For the default H1 ordering above 128 coordinates, the
  float64 Gram path translates by the point in the coordinate bounding box closest to
  zero. It casts back after taking square roots. Selected lengths use rescaled float32
  differences. This preserves tiny representable lengths whose squares underflow.
  A Gram matrix can still lose a small separation between large points. Explicit
  `order="differences"` uses unscaled differences for ordering, so its squares can
  underflow on extreme inputs. The selected lengths may differ by rounding.

## Experimental feature regularization

Both backends expose [`geometry.lune_loss(x, y, *, width=0.02)`](soft-lune.md).
It takes finite, aligned floating arrays shaped `(B, n, d)` and `(B, n, e)`
on the same device, with `n >= 3`. Filter missing points beforehand. The scalar
loss uses a static width representable as a positive normal float32. Backward differentiates the normalized
squared distances in both clouds while treating relative neighbourhood
weights as constants. This operation produces no persistence pairs.


## Aligned feature matching

`geometry.h1_loss(x, y, *, projection=0., kernel="auto")` uses complete, finite
clouds with 3–64 aligned points. `geometry.h2_loss` accepts the same arguments
for 4–32 aligned points. Exclude missing points beforehand. The general
missing-edge and padding conventions for persistence diagrams do not apply here.
Only y receives a first-order gradient. A positive projection strength changes
the update rule while preserving the scalar value. Both keywords must be static
under JIT. Here `kernel` selects the optional CUDA histogram or the backend's
own solver. See [the training guide](endpoint-kernels.md) for shapes and precision.

PyTorch provides `geometry.H1Loss(cuda_graph=False, projection=0.)` and
`geometry.H2Loss` with the same options. Set `cuda_graph=True` to capture the
first eligible training call for [CUDA Graph replay](prepared.md). Use
`capture(x, y)` for explicit setup, `has_graph` to check whether the module
holds a graph and `clear_graph()` to release it. Calls that do not match
the captured inputs run eagerly.
