# Architecture

For contributors: how the package is organised, where each rule comes from, which invariants
the kernels rely on and which tests guard them, and how to add a kernel. The public interface
is in `docs/contract.md`; the proofs are in `notes/correctness.pdf` (cited below as Lemma,
Theorem, Corollary); see [the engineering review](review.md) for assessment results.
What every kernel costs (work, depth, memory, syncs, integer limits) and the known weaknesses are in
`docs/algorithms.md`.

## Layers

The table describes the main flow of data. Pairing can cross backend boundaries through DLPack.

| Layer | PyTorch | JAX | Gradient |
|---|---|---|---|
| Distances | `distances.py` | `distances.py` | yes |
| Pairs: H0 | `mst.py` (min-max squaring, Boruvka, Prim) | `mst.py` | no |
| Pairs: H1, H2 | `_compiled.small_h1` for small CUDA clouds, `h1.py`, `h2.py`, reduction in `_f2.py` | `h1.py`, `h2.py`, `_f2.py`; static bounds in `bounds.py` | no |
| Pairs: graphs, images | `sparse.py` (spanning forests, elder-rule H0), `cubical.py` (grid edges, duality) | the same, one graph or image per call | no |
| Pairs on selected edges | `clique.py`, `sparse_rips.py` | Native clique H1, PyTorch for clique H2, radius graphs and sparse Rips | no |
| Betti matching | `betti_matching.py` | PyTorch pairs passed to a JAX loss | loss only |
| Bars | `bars.py` (`rips_pairs`, `rips_bars`, `cloud_bars`) | `bars.py` (eager, batched), `static.py` (inside `jit`), `adaptive.py` (batched H1 retries) | yes |
| [H1 and H2 feature losses](endpoint-kernels.md) | `geometry.py` with CUDA fatbins or native pairing | `geometry.py` with XLA FFI or native pairing | first-order student gradient in `_endpoint.py` |
| [CUDA Graph replay](prepared.md) | `_prepared.py` caches one loss-only CUDA Graph per module | use `jax.jit` | scales the saved FP32 derivative before casting |
| Summaries, losses | `summaries.py`, `subsample.py`, `rtd.py` | the same | yes |
| Tuning | `_tuning.py` | `_tuning.py` | - |

The pairs carry no gradient. A bar is [d(birth edge), d(death edge)], so values and gradients
are read from the distances (or the coordinates) of the paired edges in the `bars` layer. This
is why the kernels can be integer and bit programs, and why `kernel="jax"` in the PyTorch
`bars` can take its pairs from the other backend.

## Data layout

- **Ranks.** The edges of a cloud are sorted by length with a stable sort; the edge of rank r
  (1..m) has ends `eu[r - 1]`, `ev[r - 1]`, and `R[u, v]` is the rank of uv. Every kernel works
  on ranks only, so equal distances are ordered the same way everywhere (Section 5 of the note),
  and no rule uses the values or the triangle inequality: any symmetric dissimilarity works.
- **Lune.** The lune of uv is the set of w with `R[u, w] < R[u, v]` and `R[w, v] < R[u, v]`.
  Tables over (edge, vertex) are formed in blocks of ranks (`_tuning.CHUNK`, `H1_TABLE_BLOCK`).
- **Labels.** A label is a vector over F2 of the critical simplices, packed in words (53 bits
  per int64 in PyTorch, 24 on MPS; 32 per uint32 in JAX). Addition is xor.
- **Batches.** PyTorch kernels take (B, n, n) and pad results to the largest number of pairs.
  JAX kernels take one (n, n) cloud with static bounds and an `overflow` flag; `bounds.py`
  maps them over a batch and enlarges the bounds when they were too small.

## The kernels and the rules they use

**H0** (`mst.py`): the deaths are the edges of the minimum spanning tree in rank order.

**H1** (`h1.py`), in order:
1. Births: edges of the relative neighbourhood graph (empty lune) outside the spanning tree
   (Theorem 1, Lemma 3). Found first, by a nearest-neighbour test and an exact test of the
   survivors (PyTorch).
2. Labels: rho(uv) = rho(u w0) + rho(w0 v) for an edge with a lune, w0 its first lune vertex.
3. Generators: one witness per component of the lune graph (Lemma 4, Corollary 1).
4. Reduction (`_f2.py`, Lemma 1; on CUDA the few-round form, Lemma 9).
5. Shortcuts that keep the result exact: early stop at the last death (Corollary 3 and the stopping rule after Corollary 4), no edge
   beyond the enclosing radius (Corollary 4).

**H2** (`h2.py`): lune graphs and their spanning forests give the matching (Lemma 5), labels of
triangles (Lemma 6), relations of the tetrahedra on the forest-free edges (Theorem 2), only for
edges of a lune graph whose own lune avoids the lune (Lemma 7, Corollary 2), none for a lune
graph with an apex (Lemma 8), and no coordinates for triangles that kill H1 classes (Lemma 10).

## Invariants and the tests that guard them

| Invariant | Where | Test |
|---|---|---|
| Label rows are computed after the rows they need: in H1 rows of smaller rank, in H2 also the parent of the same rank, so H2 label blocks end between ranks | `torch/h1.py`, `torch/h2.py` label loops | `test_h2_torch.py::test_label_blocks_end_between_ranks` |
| A prefix of the ranks gives the pairs whose death lies in it (segments, early stop) | `torch/h1.py` segment loop | `test_h1_batched_torch.py::test_segments_give_the_same_pairs` |
| The dense reduction gives the owners of the one-addition reduction | `torch/_f2.py` | `test_h1_batched_torch.py::test_dense_reduction_matches_the_rounds`, `test_cuda_torch.py` |
| Compression changes no pair | `torch/h2.py` | `test_h2_torch.py::test_compression_gives_the_same_pairs` |
| CUDA paths (dense reduction, block sizes, written-out distances) give the CPU result | all | `test_cuda_torch.py` |
| Static bounds: a too small bound sets `overflow`, the wrapper then enlarges it | `jax/h1.py`, `jax/h2.py`, `jax/bounds.py` | `test_h1_jax.py`, `test_h2_jax.py` |
| Both backends, and Ripser, give the same bars, ties and non-metric dissimilarities included | all | `test_contract.py`, `test_against_ripser.py`, `test_jax_kernel_torch.py`, `test_cross.py` |
| Values in `_tuning.py` change speed, never pairs | `_tuning.py` | the tests above patch them to their extremes |
| The Kruskal reconstruction tree read off the Boruvka rounds equals sequential Kruskal (chains of a round are paths of the tree) | `sparse.h0_pairs` | `test_sparse_torch.py` (deep trees: paths with narrowing values), against Gudhi |

Size-dependent code needs tests at sizes where its loops take several blocks: the H2
label-block bug of 2026-11-17 passed every test below 26 points.

## Adding something

- **A tuning value**: put it in `_tuning.py` with its meaning and the measurement behind it;
  read it as `_tuning.NAME` at call time.
- **A shortcut in a kernel**: state the rule as a lemma in `notes/correctness.tex` first; add a
  test that compares with the shortcut on and off, and `benchmarks/validate_against_ripser.py`
  on CPU and CUDA; port it to the other backend or document the backend restriction.
- **A new input type or kernel** (sparse graphs, images): a new module next to `h1.py`, `h2.py`,
  returning the same `Pairs`; reuse `_f2.py` for the reduction; extend `docs/contract.md` and
  `tests/test_contract.py` so both backends are held to it.
- **A dimension**: the rank layout and the lune (common lower neighbourhood of an edge) carry
  over; the rules of degree 2 are the model.

## Checks before a commit

`pytest tests` with a GPU visible (CUDA tests skip otherwise), `python
benchmarks/validate_against_ripser.py cpu` and `cuda`, and for speed changes the benchmark matrix
(`benchmarks/matrix.py`) on an idle GPU, judged with `benchmarks/compare.py --strict`. Benchmark scripts are listed in `benchmarks/README.md`.
