# FlashTDA engineering review

Runs from 2026-12-28 through 2026-12-30. The starting revision was `1eedd2f`. The candidate includes the JAX
distance changes and assessment tools in this checkout. This is an engineering assessment
of the tested routes. It does not certify all devices, datasets or training regimes.

## BF16 kernel follow-up, 2026-12-30

The [dedicated H100 comparison](bf16-performance.md) supersedes the shared-device timings
below. It includes fresh batches, parallel CPU pairing and the cost of overflow handling.

The new [missing-edge tests](../tests/test_missing_edges.py) reproduced ten
failures before the fixes. All 24 cases passed with PyTorch 2.16.0 and JAX
0.12.2 on a CUDA host with Python 3.12.3. All 18 CPU cases also passed on
Python 3.13.15, 3.14.7 and 3.15.3, with six CUDA cases skipped per interpreter.
These tests check masks, values and input gradients for missing
H0–H2 deaths, translated padding and disconnected graphs at extreme FP16 and
BF16 scales. JAX static calls now test the selected deaths before reading
coordinates. Both tensor spanning-tree implementations handle absent edges
without computing a larger finite weight. Invalid matrix shapes are rejected
before the CUDA launch. Only the thresholded tiled CUDA H0 path widens edge
selection to float64. See the [numerical contract](contract.md#gradients).

The [feature comparison](../benchmarks/results/assessment/bf16-training.json)
used one batch of 128 MNIST activation clouds, each with 64 points in 200
dimensions. Float64 GUDHI found 1,721 H1 bars and no tied edge weights on the
BF16 inputs. The table shows absolute errors in per-cloud total persistence and
relative L2 error over all feature gradients after BF16 rounding.

| Route | Maximum loss error | Relative gradient error | Median step, shared H100 |
|---|---:|---:|---:|
| PyTorch | 3.61e-6 | 1.84e-5 | 99.1 ms |
| JAX eager | 4.58e-6 | 2.55e-5 | 94.9 ms |
| JAX JIT | 4.58e-6 | 2.54e-5 | 31.6 ms |
| torch-topological, direct distances | 2.85e-6 | 1.08e-5 | 1334.3 ms |
| giotto-ph, batched transfers and direct distances | 3.81e-6 | 1.08e-5 | 233.0 ms |

Default matrix-based distances under the host's TF32 override gave about 14.6%
relative gradient error in both comparison pipelines. The table uses direct
distances to compare similar accuracy. Five timed steps per route on a busy host
cannot establish a minimum speedup. JAX JIT ranged from 2.3 to 61.2 ms.
In a separate check alternating 40 pairs of compiled steps, the medians before
and after the fix were 12.50 and 12.52 ms. XLA temporary storage increased by
256 bytes. Losses matched exactly. One of 1,638,400 gradient coordinates changed
by 0.0001221, also seen when repeating the previous build. Repeat the
[feature benchmark](assessment.md#bf16-feature-loss) on an idle machine before
making throughput claims.

## Decision for collaborators

**Proceed with a bounded research preview.** Use the [stress test guide](assessment.md)
to establish a known result on each machine before trying new datasets. Ask testers to
report the execution route and first failing size. A crash, memory error, silent wrong
diagram or accepted static overflow blocks that route (P0). A reproducible discrepancy
with the requested reference, an unsupported configuration or an unbounded resource
requirement blocks the affected application (P1). Performance and maintainability
follow-ups are P2 unless they prevent the intended workload.

| Workload | Recommendation | Boundary |
|---|---|---|
| Paired embeddings and dense Rips | Try PyTorch, eager JAX or native JAX JIT | Use static bounds inside JIT. Discard an overflowed result including its gradient. Keep the same row correspondence for RTD. |
| Geometry and sparse Rips | Try PyTorch or JAX with PyTorch installed | Requires a metric for the approximation guarantee. Record eps, rounds, graph density and any capacity exception. |
| Attention graphs | Try top-k H1 on both backends | Restrict dense claims to deaths strictly below the certificate. Clique H2 uses PyTorch. Ties can give different valid gradient locations. |
| Segmentation | Try the documented 2-D and 3-D matching conventions | Hold claims of exact 2-D parity with Betti-Matching-3D on noisy predictions. JAX needs PyTorch pairs. |
| Scalar fields and volumes | Try both grid constructions at measured sizes | Match the vertex or top-cell convention. Calibrate native JIT H1 separately. Start with small rough volumes and measure memory before scaling. |
| Untested GPU families, concurrent workers or large training jobs | Qualify on the target system first | The GPU evidence is from H100. A wheel containing machine code for a device does not establish correctness or speed there. |

## P0 resolved for the tested cases — JAX CUDA compiler crash

Six cells on the starting revision terminated with SIGSEGV, including when each degree
ran in its own process. A standalone `jax.jit(jax.vmap(...))` of `x @ x.T` with float32
accumulation reproduced the fault during compilation without importing FlashTDA.
The input was 128 clouds of 64 points in 3,072 coordinates. Both bfloat16 and float16
failed on JAX 0.12.0.1 and 0.12.2. Bfloat16 also failed on 0.12.1. With 0.12.0.1
we reproduced it at widths 768 and 2,048. Batches of 32 and 64 passed at width 3,072.
These observations do not define a safe size threshold.

On 0.12.0.1 disabling Triton GEMM or disabling GPU autotuning separately avoided the fault.
This implicates the XLA GPU compilation path. Pinpointing an instruction inside the
compiler would require further upstream debugging. The package now widens half operands
to float32 for the CUDA Gram product and requests highest precision. It leaves XLA flags
untouched. This workaround remains active for explicit `order="gram"`.
This can increase temporary storage and change the order of near ties. Use
`order="differences"` for sensitivity checks. Run `benchmarks/check_wide_jax.py` to exercise
the new default or add `--order gram` to exercise the workaround, with `--worker product` reserved for deliberately reproducing the raw crash.

The [original CIFAR input](../benchmarks/results/assessment/cifar-latest.json) now
completes on PyTorch 2.16.0+cu132 and JAX 0.12.2. These measurements predate the mixed precision correction below. The table gives warm medians in milliseconds
for 20 synchronized steps after a first call, in separate processes on GPU 2. These
timings are diagnostic. All gradients were finite. All JIT overflow flags were false.
Counts agree and the largest relative difference in total length was below 0.000003.
The [project environment](../benchmarks/results/assessment/cifar.json) passed as well.

| Degree | Positive bars | PyTorch | Eager JAX | JAX JIT | JIT first call in seconds | Calibration in seconds |
|---|---:|---:|---:|---:|---:|---:|
| H0 | 8,064 | 4.52 | 11.50 | 3.04 | 5.19 | 0 |
| H1 | 1,266 | 8.59 | 15.12 | 4.77 | 8.12 | 7.67 |
| H2 | 126 | 20.81 | 40.89 | 17.43 | 14.07 | 6.25 |

## Mixed precision correction on 2026-12-29

On H100 with PyTorch 2.16.0+cu132 and JAX 0.12.2, the previous default gave
2,847 positive H1 bars in both JAX routes and 2,848 in PyTorch on 4,096 MNIST
activations in 200 coordinates. The uncentred float32 Gram calculation in JAX
reversed the order of edges (877, 1415) and (1415, 3635). Their distances on the
same bfloat16 coordinates were 3.049391765 and 3.049393499 in float64.
Other pairings also changed. The difference in total length was under 0.000007,
yet seven points had at least one gradient component off by more than 0.03.

Both backends now use the existing exact ordering route by default for bfloat16
and float16. Explicit `order="gram"` still trades accuracy for potential speed.
Both backends now add birth and death gradient contributions in float32 before
rounding to the input dtype. This also improves the PyTorch gradient when the
selected edges were already correct.

| Route | Positive bars after fix | Maximum absolute gradient error before | After |
|---|---:|---:|---:|
| PyTorch | 2,848 | 0.0078125 | 0.0004883 |
| Eager JAX | 2,848 | 0.310669 | 0.0009766 |
| JAX JIT | 2,848 | Unmeasured | 0.0009766 |

Run `python benchmarks/check_bf16.py` with the matrix MNIST data or cache.
The reference uses direct float64 distances, the PyTorch pairing kernel and
float64 differentiation of the sum of interval lengths, rounded once to bfloat16.
This checks numerical precision and shares the PyTorch topology implementation.
The [measured errors](../benchmarks/results/assessment/bf16.json) compare sorted
lengths and every input gradient component. The largest length error was below
0.0000006. A separate four-point test in both bar suites uses an analytic cycle
and gradient, including a common offset that cancels in coordinate differences.

The CIFAR batch also passed all nine new default runs across H0–H2 with the
same counts as above, finite gradients and no JIT overflow. These follow-up
runs used a shared GPU. The performance cost of changing the default remains
unmeasured on an idle device.

## Landmark sampling correction

In a separate JAX path, farthest-point sampling could repeatedly choose index
zero on a cloud of 64 distinct points in 768 coordinates. The float16 squared
norms overflowed. With bfloat16 the Gram subtraction lost the separation
between points. The sampler now widens half coordinates before computing
norms and products. Supplied distance matrices keep their original values.
The regression checks eight distinct landmarks in each of four subsets and
agreement with the same quantized coordinates converted to float32.
The JAX bar and subsampling suites passed 53 tests after the change.

## Independent correctness checks

The current-stack CPU run used PyTorch 2.16.0 and JAX 0.12.2 on Python 3.12.3.
The full suite passed 1,153 tests and skipped 49, including skips for device-only
coverage, optional CuPy and process precision. The 3 × 3 matching regression
added after that run also passed separately. Both current backends passed a
repeat of the 320-cloud CPU Ripser check.

CI targets Python 3.12 through 3.15 for the source suite and both distribution
formats in PyTorch-only, JAX-only and combined environments.

Local checks after the landmark fix used PyTorch 2.16.0 and JAX 0.12.2 together
on Python 3.12.3, 3.13.15, 3.14.7 and 3.15.3. All four interpreters passed the
installed wheel check, the wheel rebuilt from the sdist, 12 targeted tests and
[six CPU workflows per framework](../benchmarks/results/assessment/python-cpu.json).
The full suite above ran on 3.12 only. On 3.15 an expanded check of both bar and
subsampling implementations passed 92 tests, skipped four and excluded one
SciPy-dependent test. Separate JAX-only runs checked native RTD-Lite with 50 input
updates and top-k H1 on [3.13](../benchmarks/results/assessment/python313-native.json),
[3.14](../benchmarks/results/assessment/python314-native.json) and
[3.15](../benchmarks/results/assessment/python315-native.json).

The project environment used Python 3.12.3, PyTorch 2.15.0+cu132, JAX and jaxlib
0.12.0.1, and H100 80 GB GPUs with driver 580.95.05. The CUDA modules were rebuilt with
CUDA 12.9 for packaging. We checked the source manifest and the launch of all nine modules.

| Check | Evidence | Scope |
|---|---|---|
| All four-vertex filtrations | 729 assignments of six edge weights in {1, 2, absent}, H0–H2 on both backends | GUDHI flag complexes over F2, positive intervals including essential classes, reduced H0. Four vertices give a negative control for H2. |
| Larger Rips inputs | 320 of 320 clouds per backend and device, four runs, zero differences against Ripser | CPU and CUDA, H1 up to 600 points and H2 up to 160. Ties, duplicate points, finite cutoffs and infinite deaths. JAX explicitly native. The reference and both backends receive the same distances. |
| Packed reduction and graphs | 32 seeds with CPU and CUDA paths, another 512 CPU seeds starting at 101 | Sequential Python set reduction at 13 bit boundaries, empty and repeated columns, interleaved batches. GUDHI on hubs, disconnected graphs, thresholds and certified top-k prefixes. |
| Cubical persistence | Seed 17, 6,632 CPU and 5,428 CUDA comparisons, zero mismatches | Tensor and compiled PyTorch against Cubical Ripser or GUDHI, both constructions, 2-D and 3-D, ties, holes, infinities, thin axes and mixed batches. |
| CUDA safety | Compute Sanitizer memcheck, racecheck, initcheck and synccheck each clean | Bounded smoke covering all modules and cooperative fallback. Further stress is needed for unsampled schedules, streams and shapes. |
| Integration | 160 CUDA tests passed plus 30 targeted JAX and bridge tests | Includes two-GPU transfers and manifest checks. These counts cover overlapping functionality. |
| Supplemental benchmarks | 42 cubical cells agree on counts with both CPU references. 31 sparse benchmark cells completed, all reported equality checks passed | CPU concurrency caused the runner to discard some reference timings. No CPU speedup claims use these runs. |

The checks compare identifiable mathematical quantities. At ties the same diagram can have
multiple valid generators. Full diagram comparisons and finite differences away from ties
carry more weight than aggregate lengths. JAX tests default to native kernels via
`tests/conftest.py`. Explicit bridge tests and the workflow runner exercise production routing.

## Training and analysis benchmarks

Times below are warm median milliseconds over 20 calls, with seed 17. Each
column pair compares the same inputs on that device. Sizes differ between
the H100 and CPU groups. The GPU runs used the project environment with three
OpenMP threads, eight pinned CPU cores and an exclusive H100. The CPU runs used
PyTorch 2.16.0 and JAX 0.12.2 on a shared host with four pinned cores and one
OpenMP thread, so their timings are diagnostic.

| Task | Large H100 input | PyTorch | JAX | Small CPU input | PyTorch | JAX | JAX route |
|---|---|---:|---:|---|---:|---:|---|
| RTD-Lite | 512 × 128 and 512 × 6 | 2.34 | 0.63 | 24 × 8 and 24 × 6 | 1.10 | 0.16 | Native JIT |
| Sparse ring H1 | 1,024 × 2 | 52.07 | 52.14 | 24 × 2 | 10.66 | 5.84 | PyTorch pairs |
| Top-8 attention H1 | 512 × 512 | 8.81 | 23.47 | 32 × 32 | 3.08 | 13.52 | Native eager |
| Image matching | 4 × 128 × 128 | 9.74 | 9.52 | 2 × 12 × 12 | 23.54 | 12.86 | PyTorch pairs |
| Volume matching | 1 × 24 × 64 × 64 | 42.50 | 41.70 | 1 × 4 × 7 × 8 | 28.81 | 28.40 | PyTorch pairs |
| V-construction H1 | 64³ | 13.60 | 14.29 | 10³ | 5.33 | 5.79 | PyTorch pairs |

The training steps include pairing, loss and gradient. The graph example checks
a certificate and count without differentiation. The four JAX bridges time
recomputed PyTorch pairs and a JIT-compiled JAX loss and gradient. They share the
pairing implementation, so similar results there are limited evidence of
algorithmic correctness. First calls matter for interactive work. For example,
the large JAX attention case took about 12 seconds on first use.

Initial values and gradients agreed within rtol 0.0002 and atol 0.00002. The
GPU cases completed one input update. The small current-stack CPU workloads
completed 50 updates with finite values and gradients. The runner checks
each subsequent trajectory independently. See the raw first, median and p95
measurements for [large GPU](../benchmarks/results/assessment/baseline-large.json),
[small GPU](../benchmarks/results/assessment/baseline-small.json) and
[small CPU](../benchmarks/results/assessment/cpu-small.json).

On the newer PyTorch 2.16.0 and JAX 0.12.2 builds, the [large H100 stress
run](../benchmarks/results/assessment/gpu-steps.json) completed all six workloads.
All five differentiable cases passed 50 updates per backend. Live bytes sampled
from each framework allocator were approximately flat from step 10 to 50.
This short check cannot exclude long-term growth or measure combined bridge
memory. Another process entered the GPU during this run, so we excluded its
timings.

The [large CPU run](../benchmarks/results/assessment/cpu-large.json) also passed
50 updates for each training case on both current backends. Capacity matters
even on small volumes. At 24 × 64 × 64 the matching step took a median 10.77 s
in PyTorch and 11.08 s through the JAX bridge on this CPU configuration.
Use a small crop for initial CPU tests.

### Repeatability of the starting revision

Both passes attempted 291 cells each, covering 97 input and degree combinations
across PyTorch, eager JAX and JAX JIT. The two passes gave identical recorded
outcomes. Each completed 285 cells with finite gradients and no reported bound
overflow. The six failures were the same bfloat16 compilation crashes. Counts and
total lengths for completed cells agreed with each other and the stored
`fa0c210` reference within the aggregate check. The strict gate correctly fails
these runs because the six inherited failures still matter.

Other processes entered both GPUs during measurement. We excluded overlapping
times, retaining 185 measurements on GPU 0 and 119 on GPU 1. None of the retained
warm minima exceeded the regression threshold against `fa0c210`. On the 119 cells
with two clean measurements the median ratio of slower to faster was 1.015 for
PyTorch, 1.011 for eager JAX and 1.008 for JIT. The uncontended subset is skewed
toward clouds. This does not establish performance across the whole matrix.

The [baseline record](../benchmarks/results/assessment/baseline-matrix.json)
uses GPU order 0, 1. Null timings indicate missing or rejected samples. The
GPU 1 worker could not read its Git label. A separate check verified the frozen
checkout at `1eedd2f` and an unchanged library tree. Both passes used the
instrumented harness. The nine post-fix CIFAR cases above are separate measurements.
They cannot replace cells in a strict full-candidate run.

### P1 — CPU size and compilation limits

The [CPU compilation budget](../benchmarks/results/assessment/compile-cpu.json)
on JAX 0.12.2 initially passed 55 of 58 cases. It includes cold eager estimates
(first call minus second) and direct lower-and-compile measurements. The following
cases deserve separate treatment.

- A cloud of 1,024 points in 16 coordinates in H2 exceeded the 600-second
  deadline for the whole case, which includes calibration. This does not
  isolate a compiler timeout. Start with smaller clouds.
- The next case, 128 clouds of 64 points in 16 coordinates in H2, inherited
  the terminated worker's exit signal. The runner now starts a new worker
  unconditionally after a timeout. The affected case compiled in 10.23 s
  on replay. All six 128 × 64 × 16 replays finished within budget.
- For 4,096 points in 16 coordinates in eager H1 the estimated startup cost
  was 60.01 s and 59.63 s on replay. Treat this as borderline against the
  60-second budget. Budget for calibration too. It took 112.15 s for compiled
  H1 on that cloud and 110.38 s for H1 on a rough 128³ volume.

The full current-stack GPU matrix and the GPU compilation budget still need
uncontended devices. Reproduce the matrix with the [assessment guide](assessment.md)
and the compilation check with `python benchmarks/compile_budget.py` using a
fresh `COMPILE_NAME`. Hold broader performance claims until both pass.

## P1 — Betti matching reference choice

The 2-D implementation follows the image algorithm's pixel ownership order. The 3-D
implementation follows the volume code's cube order. Both include an essential H0 term.
To compare with the C++ reference we used sublevel sets, float64, no relative frame and
removed the essential term. Of twelve batches, ten have stored C++ results in
`betti_matching_6394a20.json`. Six 3-D and two trained-like 2-D batches agree at
absolute and relative tolerances of 1e-9. On fresh 2-D predictions eight of 80 patches
and ten of ten whole images differed. Maximum absolute differences were 0.533 and 1.648.
The reference timed out for the two largest fresh 3-D batches. See the
[per-batch comparison](../benchmarks/results/assessment/betti.json).

We reran all 80 fresh patches with the local C++ module. The same eight differences
recurred. FlashTDA's CPU, CUDA and sequential image reference agreed on all 80.
`tests/test_betti_matching_torch.py::test_image_matching_order` fixes a 3 × 3
example with distinct prediction values. Without the essential term its loss
is 0.7722 in the image reference and 0.8667 in Betti-Matching-3D. The C++ 2-D
comparator orders cells of equal value by cube index. FlashTDA follows the
image reference's pixel ownership rule. Multiple cells can share a pixel's
value even when all pixels differ.

All 31 PyTorch cases finished. The largest allocated and reserved peaks across
those cases were 5.314 GiB and 10.309 GiB respectively, on different inputs.
Reference timings from a CPU-contended rerun were discarded. Do not transfer the
loss agreement of one convention to a different matching implementation or frame.

## Library design and remaining risks

- **Pairing and differentiation.** Integer pairing and differentiable gathers form a
  useful boundary. A JAX trace can consume fixed pairs from PyTorch. Recompute those
  pairs on every changed input outside the trace. The gradient is conditional on that
  selection. Holding pairs indefinitely can change the training objective.
- **Capacity (P1).** PyTorch `cloud_bars` can create a complete distance matrix before
  `rips_pairs` chunks its work. The direct point H0 path also has its own allocation
  strategy. `batch_size` is not a bound on all live memory. For a hard budget split
  inputs at the caller, measure each step, then increase one dimension at a time.
  JAX eager bounds are cached by point count and degree. A large prior call can alter
  subsequent resource use. Check new distributions and multiple concurrent clients
  before using the cache in a shared service.
- **CUDA boundary (P2).** The driver validates source hashes, contiguity and scalar
  argument types. Device selection follows a tensor argument and stream lookup uses
  a private PyTorch API. Review same-device and dtype assumptions at each call site
  when adding kernels. Exercise the packaged wheel on each supported GPU and CUDA
  driver combination before expanding support claims.
- **Contract (P2).** The suite now checks common argument order, kinds and defaults,
  detects duplicate test names and restores a previously shadowed H1 case. The JAX
  batching test checks the compiler's local memory estimate and actual pairs. The
  previous assertion assumed a GPU estimate on CPU. Backend exceptions and tracing
  restrictions remain documented in the [contract](contract.md).
- **Release gates.** Reject a candidate with a crash, nonfinite result on finite test
  data, unexpected overflow, missing cell or unexplained diagram change. Investigate
  repeatable timing regressions over 15% in the 1 ms to 1 s range or 30% outside it.
  Retest without competing jobs before attributing a slowdown to a code change.
  Keep timing, correctness and reference compatibility decisions separate.

The assessment does not establish behaviour under distributed training, prolonged
allocator pressure, data outside the declared contract, or arbitrary near-degenerate
inputs. The overnight profile and collaborator hardware runs remain separate exercises.

## Distribution checks

The CUDA build produced all nine fatbins. Installed tests check their source digests,
the lower-star table, typing marker, version, package location, square H1, gradients,
wide H0, cubical pairing and the optional bridge where available. The PyTorch extra
now includes NumPy, which the volume code imports. CI installs the declared extras
without adding NumPy separately. Local wheel and sdist-derived wheel checks passed
on Python 3.12.3 with PyTorch 2.16.0+cpu, JAX 0.12.1 and both together. The current
PyTorch 2.16.0 and JAX 0.12.2 pair also passed a wheel check on CPU.

The primary qualification target is current stable releases. A secondary check found
that JAX 0.5.3 lacks the public local x64 context. With global x64 disabled, those
versions now use coordinate differences for wide-cloud pairing. A Python 3.10.21
smoke check with PyTorch 2.5.1+cpu and JAX 0.5.3 passed after this change. Other
version combinations require their own checks.
