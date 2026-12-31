# Independent review of a persistence endpoint loss

I assume complete Rips filtrations, aligned vertices, coefficients in GF(2), equal weight per selected endpoint occurrence, and strictly positive intervals. The normalization below is an explicit example. Verify scalar normalization, tie ordering, reductions, and detached variables before implementing. These are analytical proposals, with no runtime measurements.

## 1. Get the exact piecewise gradient and diagnose its failures first

For one cloud pair, compress all occurrences to distinct undirected edges with incidence rows b_e = e_i − e_j, matrix B, and diagonal W of counts divided by total count. Sum separate W matrices if directions are averaged separately. Use the specified convention on empty inputs, for example zero loss and gradient. Write q_X = diag(BXXᵀBᵀ), u_X = q_X/s_X, r = u_X − u_Y and L = rᵀWr. On any fixed selection,

    h = Wr
    ∇_X L = (4/s_X) Bᵀ diag(h) BX − (2 hᵀ q_X / s_X²) ∇_X s_X.

For Y interchange variables and negate h. Detached scales omit the second term. For arbitrary vector-valued distance normalization u(q), use 4 B_allᵀ diag((Du)ᵀ h) B_all X after scattering h to all edges. Never materialize a full Jacobian. The signed Laplacian here can be indefinite, so using it directly as an SPD preconditioner is unsafe. Center X before applying it to reduce cancellation. Benchmark one dense batched matmul per cloud against a segmented sum of edge differences. Both produce an n by d gradient, and the faster path depends on occupancy, k = number of distinct selected edges, and device. If a differentiable Gram path already gives a fused matmul, the extra benefit may be small.

Two different sources of instability matter. First, the numerical error in the filtration may reorder edges. Center in FP32, compute the small Gram and scales with verified accumulation and output precision. Check close distances by direct differences, including competitors outside the selected set. Compare against FP64 direct differences on the same BF16 values, and separately against pre-quantization samples. Casting cannot recover lost input bits. A gap above twice a uniform absolute error bound certifies a comparison. An observed empirical discrepancy alone supplies no guarantee. See [Blanchard et al., mixed precision error analysis](https://epubs.siam.org/doi/10.1137/19M1289546).

Second, an exact arithmetic jump can remain. Take X = ((0,0),(1,0),(1+t,1),(0,0.9)) and vary t across the value solving (1+t)² + 1 = 1 + 0.9², namely −0.1. The diagonals exchange order at squared length 1.81. The longest boundary side is 2–3 with squared length 1.01 there, so the sole positive interval retains its birth as the death edge switches. Let Y consist of collinear coordinates (0,1,2,4) in the same index order. It has no positive interval and its squared diagonal lengths are 4 and 9. Even normalizing each cloud by its own mean squared distance, the death residual squares have different limits, so the scalar loss jumps. [Stability of persistence diagrams](https://pub.ista.ac.at/~edels/Papers/2007-01-StabilityPersistenceDiagrams.pdf) bounds value movement and allows short bars to disappear. It gives no control of the selected indices. Check hypotheses before importing convergence results for [persistence-based functions](https://proceedings.mlr.press/v139/carriere21a.html) into a [topological signature loss](https://proceedings.mlr.press/v119/moor20a.html).

## 2. If the selector dominates, accelerate exact finite-field algebra

A concrete specialization motivated by [reduced Rips](https://arxiv.org/abs/2307.16333), [annotations](https://arxiv.org/abs/1304.6813), and [Ripser](https://arxiv.org/abs/1908.02518) follows. Under distinct edge weights, the loss needs only marginals, so changes in which birth is matched to which death are immaterial. A death can occur repeatedly. For e = ij in edge order let C be the earlier common neighbors.

* A Kruskal tree edge receives label z_e = 0. A non-tree edge with empty C gets a new unit bit and contributes one birth.
* Otherwise choose k in C. Set z_e = z_ik XOR z_kj. Each other l in C yields a relation z_e XOR z_il XOR z_lj. Incremental rank gains of these bit rows in edge order are the death counts at e.
* If k and l are adjacent in the earlier graph, their equations differ by two earlier triangle boundaries. One representative per connected component of C is sufficient. Benchmark this pruning against trying all neighbors. Connected components are an upper bound on possible deaths after subtracting one, and need not give the true counts.

Proof sketch. Project graph cycles onto coordinates of non-tree edges, an isomorphism at every prefix because Kruskal maintains a spanning forest. The first triangle for e eliminates its new coordinate with a unit pivot using strictly earlier coordinates. Recursing gives exactly the labels above. Remaining relations quotient the old cycle space, and their independent rank gains kill old classes. Thus label substitution is a sparse triangular solve over GF(2) independent of incremental rank tests. It can be staged by dependency levels or performed in order. Packed words suffice and rank work can end once the known total births have all died. For ties, choose a compatible edge refinement with triangles at their maximum refined edge. Pivot on latest births, then discard equal-value pairs. If the reference uses a different tie convention for triangle order or endpoint identity, use its tie path and verify equality of counts.

At n = 64 an adjacency mask needs one 64-bit word, but the birth basis can be wider. The empty-lune graph is triangle-free since the last edge of any triangle has an earlier common neighbor. Thus at most floor(n²/4) − n + 1 = 961 bits suffice for births, by Mantel's theorem. A one-word fast path requires checked overflow handling. Compare packed small-batch kernels to [Ripser++](https://arxiv.org/abs/2003.07989) ideas, without extrapolating large single-cloud timings. An all-triangle matrix would have 41,664 columns and 2,016 rows. A floating-point low-rank sketch or real SVD can silently change GF(2) ranks.

## 3. If smooth-region curvature is the problem, use the edge-space kernel

For a worked normalization, let P = I − 11ᵀ/n and s_X = a ||PX||²_F > 0, for example a = 2/(n−1) for mean squared distance over all unordered pairs. Define G = XXᵀ and K_X = (D_X u_X)(D_X u_X)ᵀ. Direct differentiation gives

    K_X = (4/s_X²) [ (BBᵀ) ∘ (BGBᵀ) − (a/s_X) q_X q_Xᵀ ].

The Hadamard product arises because each unnormalized Jacobian row is the vectorization of 2 b_eᵀ (b_e X). The rank-one subtraction accounts for the scale derivative. A detached scale omits it. A floor, a smoothed scale or rowwise normalization requires its own chain rule. BGBᵀ entries cost four Gram lookups each, and the first term vanishes for disjoint edges. With independent trainable feature tensors define t = W^(1/2)r and J = Dt. Then

    K = JJᵀ = W^(1/2) (K_X + K_Y) W^(1/2)
    p = Jᵀ (K + λI)⁻¹ t.

Omit frozen branches. For the half-squared loss, −p is the damped feature Gauss–Newton direction. This follows by minimizing ||t + JΔ||² + λ||Δ||². Compute Jᵀ times the solved vector with the same Laplacian routine. Solve with FP32 Cholesky, symmetry restoration, damping relative to mean diagonal and a positive floor, and residual checks. Positive damping bounds amplification by max_σ σ/(σ²+λ) ≤ 1/(2√λ). Near-null directions reflect geometric invariances and redundant edges. Conditioning of the full feature Hessian, which includes residual curvature, is a different question. See [Roulet and Blondel](https://arxiv.org/abs/2308.08886) for the general dual viewpoint.

This is an optimizer experiment. Passing p through a neural network with feature derivative A produces Aᵀp, while parameter GN uses JA and the kernel JAAᵀJᵀ. Even descent of the original loss in parameter space is not automatic. Check alignment with the ordinary parameter gradient and main task, and compare at matched update norm against scalar clipping and edge Jacobi scaling. A solve costs O(k³) plus O(k²) memory. Start by logging spectra offline. Form no explicit Jacobian in training.

### A testable preconditioner with a bound

For v in edge coordinates, define M(v) = Bᵀdiag(v)B. The scale correction has a useful variational form

    (s_X²/4) vᵀK_Xv = min_c ||(M(v) − cP) X||²_F.

Indeed the minimizing c is vᵀq_X / ||PX||²_F. If (1−δ)γP ≼ PGP ≼ (1+δ)γP for δ < 1, taking the minimum preserves these bounds with the same factors around the proxy

    K̃_X = (4γ/s_X²) [ 2I + UUᵀ − 4/(n−1) 11ᵀ ],   U = |B|.

This uses (BBᵀ)∘(BBᵀ) = 2I + UUᵀ for unique edges. It holds for arbitrary selected graphs, even when the graph is data dependent. The exact scale s_X is retained. Weighting, adding trainable branches and damping both systems preserve the bound using the larger δ. Thus the symmetrically preconditioned damped system has condition number at most (1+δ)/(1−δ). Evaluate δ using the centered Gram spectrum with γ the midpoint of its extreme eigenvalues on the centered subspace. High d alone is insufficient for isotropy.

The bracket is also 2I + UPUᵀ − 4/[n(n−1)] 11ᵀ. Dropping the last term gives an SPD upper approximation with unweighted operator error 4k/[n(n−1)]. A diagonal plus rank-n solve then uses Woodbury, or restore the last term with a checked rank-one downdate. This matters only when k is large enough. When k ≲ n, compare directly to exact dual Cholesky. Applied inside converged CG it only changes solve cost. Used alone it changes the search direction. Neither controls edge identities. If δ is near one and few CG iterations are saved, abandon it.

## 4. If selection jumps dominate, change the objective explicitly

A low-cost biased control mixes the hard endpoint distribution with a small uniform mass over every edge. This adds a smooth aligned distance loss already available from the Gram matrix. With fixed mixture fraction ρ the scalar jump and the jump in branch gradients shrink by 1−ρ wherever normalization is smooth. That does not restore continuity for ρ below one. Test ρ = 0, 0.1, 0.5, 1. Weighting by persistence with a fixed denominator can suppress vanishing bars, but leaves switches of long-lived endpoints.

A smoother alternative puts Gaussian noise on the upper-triangular selector scores z of both clouds, evaluating clean squared residuals on the perturbed selection. Define F(z) = E[L(z, S(z+σε))] where z also determines the clean residuals. For a fixed nonzero σ and integrable smooth clean branch the full gradient is

    E[∂₁ L(z, S(z+σε)) + (L(z, S(z+σε)) − b) ε / σ],

where b is independent of ε. This follows by differentiating the Gaussian density after changing variables to the noisy scores. Antithetic samples and a baseline reduce some variance. Using only the first term is biased for F. See [Berthet et al.](https://arxiv.org/abs/2002.08676) for perturbation-based differentiation. At 4,032 score coordinates this is a variance and cost risk. Try it first at the controlled diagonal switch. A frozen teacher-only selector removes student-induced switches cheaply when there is a fixed teacher, but discards student-specific topology and only permits caching when the teacher inputs and order truly repeat.

## Ranked implementation and falsification plan

1. Establish a replay suite with identical fixed edge ranks, FP64 direct-difference distances and BF16 snapshots. Include squares under shear, duplicate points, trees, anisotropic and random clouds, and multiple deaths at one edge. A complete bipartite K_{2,3} before any within-part edges has two cycles. Adding the edge within the size-two part cones off both. Compare exact endpoint histograms, loss, and gradient, including tie and empty cases. Check permutation equivariance away from ties, translation invariance and infinitesimal scale invariance for the scale example. Finite differences must keep the selector fixed for a branch check. Report weighted histogram total variation separately from loss jumps, gradient cosine, norm tails and upstream update alignment. Raw pair flips can exaggerate the problem.
2. Time ordinary autodiff and the exact Laplacian VJP. Use a detached batched selector returning fixed-shape integer counts per upper triangle. Keep the differentiable computation in native ops first. A shared device implementation can use [PyTorch custom operators](https://docs.pytorch.org/docs/stable/library.html) with fake registration and [JAX FFI](https://docs.jax.dev/en/latest/ffi.html) with explicit batching. Test eager and compiled PyTorch, JAX jit and gradients, then compare identical-device outputs at matched matmul precision. Avoid a host callback per cloud. Profile cold compile separately, synchronize warm measurements at boundaries, include communications, fallback frequency, memory and step-time tails, and sweep actual batch sizes and d. Compare whole training to auxiliary disabled and to a replayed selector. If a fraction f of serialized step time is accelerated S-fold, speedup is 1/(1−f+f/S). Even infinite acceleration needs f ≥ 0.9 for 10×. With overlap measure the critical path directly.
3. If selector cost is material, benchmark the exact finite-field path. Require identical multiplicities against a full reduction at identical filtration and tie rules, with zero unexplained differences. Measure basis width, dependency depth and row rank work before specializing. If selector time is small, stop investing there.
4. Compare natural activation perturbations, arithmetic-only replay and frozen selections. If support jumps explain spikes, test the smoothing controls before any solver. If branch curvature explains spikes, compare damping, Jacobi, exact edge GN and the isotropy proxy. Measure predicted versus actual reduction with and without reselection. Reject any added machinery failing to improve wall time to a common held-out main-task target across seeds, with independent topology quality checks. A smaller auxiliary gradient alone is easily obtained by reducing its coefficient.

The endpoint algebra supports exact local acceleration. Only timing and training experiments can establish a large end-to-end gain.
