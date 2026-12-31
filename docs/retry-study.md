# Parallel CUDA recovery for H1 and H2

**PyTorch and JAX now retry difficult matrices in parallel by default.** No API or training loop changes are required. The fast path keeps its original word counts. Adaptive word counts showed no consistent benefit.

## Current library versus the serial solver

Each row measures the feature loss and BF16 student gradient for 16 groups on shared NVIDIA H100s. A stressed group triggers recovery for both the reference and the student. Speedup is the serial median divided by the library median over 20 paired batches after four warmups.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/recovery-speedups-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/recovery-speedups.svg">
  <img alt="Parallel versus serial GPU recovery. Speedups range from 1.2–1.7× with one stressed group to 12.6–18.5× with all 16 stressed." src="figures/recovery-speedups.svg">
</picture>

| Backend | 1 stressed group | 4 stressed groups | 16 stressed groups | All stressed, serial → library |
|---|---:|---:|---:|---:|
| PyTorch H1 | 1.70× | 3.51× | 13.63× | 25.30 → 1.86 ms |
| JAX H1 | 1.17× | 3.60× | 18.46× | 56.17 → 3.04 ms |
| PyTorch H2 | 1.55× | 3.45× | 12.60× | 20.68 → 1.64 ms |
| JAX H2 | 1.56× | 3.52× | 12.84× | 20.67 → 1.61 ms |

On ordinary MNIST and CIFAR-10 features, the median across 16 cases was **1.004×** (range 0.876–1.069×). None needed retries. Shared GPU load varied, particularly for JAX H1. The timings exclude model execution and compilation. A gain above 16× in a noisy measurement does not imply superlinear scaling.

All **560 paired loss and gradient checks** matched exactly within each backend. The selector checks also matched strict-rank giotto-ph. PyTorch used the packaged kernels and CUDA Graph replay, and JAX used a local build of the same CUDA source via JIT and FFI. Both prebuilt JAX add-ons were checked separately with installed-wheel tests.

[Serial and parallel wall times for every stress case](timings.md#overflow-stress-test) · [Library measurements](../benchmarks/results/assessment/parallel-replay.csv) · [Raw samples and widths](../benchmarks/results/assessment/parallel-replay.json)

### Memory cost

Each call launches one retry block per input matrix up to 16 blocks. Workers rotate across successive tiles. H1 reserves 380 KiB per worker, up to 5.94 MiB. H2 reserves the larger of 975 KiB per worker and 5.90 MiB for serial fallback, up to 15.23 MiB. The serial solver previously reserved 0.98 MiB for H1 and 5.90 MiB for H2. The per-matrix storage of 15.75 KiB for H1 and 38.75 KiB for H2 is unchanged. Recovery space is reserved even on ordinary batches. H2 can still process matrices larger than the parallel capacity by rebuilding them from the inputs in a final device launch.

## Earlier experiments

The following tables compare isolated prototypes. Their fixed allocations include alignment to the study harness’s scratch rows. The library sizes its allocation to the actual batch.

## 1. Adaptive word counts

H1 currently uses two 64-bit words per label on the fast path. The experiment used just the low word for propagation and elimination when there were at most 64 births. The shared allocation stayed fixed so that a block could still take the two-word path. The H2 experiment added a two-word-per-lane reduction for labels of 33–64 words in total. The current implementation jumps from one to three words per lane at 33 words.

In the first sweep, **46,080 matrix evaluations** across both frameworks, dimensions, datasets and group sizes needed at most 54 H1 and 29 H2 coordinates. The diagnostic replay counted no overflows. These are repeated shuffled evaluations, including the reference and student. The largest H2 selector stress case used 1,100 coordinates, or 18 words. It still fit in a single 32-lane pass.

| Median speedup on MNIST and CIFAR-10, four cases per row | Adaptive | Compact parallel recovery |
|---|---:|---:|
| PyTorch H1 | 0.986× | 1.010× |
| JAX H1 | 1.012× | 1.040× |
| PyTorch H2 | 0.988× | 1.036× |
| JAX H2 | 0.999× | 1.018× |

The first adaptive sweep had a median of **1.000×** across 16 cases. The repeat had 0.998×. For H2, an additional control inserted 2,048 unused low bits below the live coordinates during recovery. This forced the new branch while preserving the labels' relative ordering and the resulting endpoints. Comparing equally padded solvers, the two-stripe version gave 1.15× for PyTorch and 1.08× for JAX with all 16 groups stressed. The control tests the branch in isolation. No unpadded workload reached it.

## 2. Parallel overflow recovery

A retry runs when a distance matrix exceeds the fast solver's capacity of 128 H1 births or 64 H2 critical triangles with reduction work. The baseline shares one workspace and retries these matrices in sequence. The prototypes launch 4, 8 or 16 CUDA blocks, each with private storage. Rotating the block assignment on successive tiles helps keep reference and student work from landing on the same block. Static assignment can still be imbalanced.

| Retry blocks | Median speedup with 16 stressed groups | H1 workspace | H2 workspace |
|---|---:|---:|---:|
| 1, baseline | 1.00× | 0.98 MiB | 5.90 MiB |
| 4 | 3.78× | 3.94 MiB | 23.61 MiB |
| 8 | 7.09× | 7.88 MiB | 47.23 MiB |
| 16 | 14.04× | 15.75 MiB | 94.45 MiB |
| 16, compact, follow-up sweep | 15.18× | 5.95 MiB | 15.25 MiB |

The compact variant traded some throughput for lower memory. In the **same follow-up sweep**, the full-size 16-block version measured 17.57×. Workspace figures cover the fixed retry allocation per invocation, even for a batch that never retries. They exclude unchanged per-matrix storage and framework allocations.

### Compact recovery, complete feature loss and BF16 student gradient

Each batch contains 16 groups. A stressed group has both a hard reference and a hard student matrix. These cases therefore contain 2, 8 or 32 retries. Each speedup compares median wall times with the serial solver in the same sweep.

| Backend | 1 stressed group | 4 stressed groups | 16 stressed groups | All stressed, serial → compact |
|---|---:|---:|---:|---:|
| PyTorch H1 | 1.48× | 5.07× | 17.86× | 42.41 → 2.37 ms |
| JAX H1 | 1.48× | 5.41× | 16.10× | 40.20 → 2.50 ms |
| PyTorch H2 | 1.38× | 3.88× | 13.69× | 32.65 → 2.38 ms |
| JAX H2 | 1.48× | 4.20× | 14.27× | 32.47 → 2.28 ms |

With just **one** hard matrix in the selector-only benchmark there is no second job to overlap. The CSV separates those timings from the BF16 experiment. The ordinary feature cases ranged from 0.92× to 1.08× for compact recovery, with a median of 1.02×. Shared GPU load makes small differences inconclusive. Speedups exceeding the worker count in some medians should not be read as a scaling law.

### Why the storage can shrink

* **H1** keeps only edges that have no earlier common neighbour when counting candidate births. Any triangle would contradict this condition for its last edge. The graph is therefore triangle-free. If it has m edges, summing endpoint degrees over edges gives the sum of squared degrees, at most 64m because adjacent vertices have disjoint neighbourhoods. Cauchy–Schwarz gives a lower bound of (2m)²/64. Hence m ≤ 1,024. Sixteen words suffice per label and 1,024 pivot rows suffice. The prototype uses half a warp with an explicit 16-lane mask.
* **H2** allocates 20 words per label per worker and up to 1,280 pivot rows. A further serial launch reuses that storage for any larger case at the original 78-word capacity. A separate build lowered the cap to 12 words to force this path. The 20-word threshold is a tuning choice.

## Validation and timing

Two shared H100s ran PyTorch 2.16.0+cu132 with CUDA Graph replay and JAX 0.12.2 with JIT. The kernels were compiled with CUDA 12.9 for sm_90. Both backends used the same CUDA source and identical normalization and backward operations within each comparison. The baseline was rebuilt through the study harness. The PyTorch graph includes input copies. The selector-only timings use the PyTorch stream launch or a jitted JAX call. All measurements synchronize. They exclude compilation, classifier execution and input generation.

The experiment rotated variant order for identical batches after four warmups. The adaptive and worker-count sweeps used 20 batches each, the padded control 12 and the compact sweep 24. Each ratio divides the baseline median by the variant median. Shared workloads varied, including an additional JAX repeat during the first sweep. The follow-up sweep repeated the adaptive test independently. Each ordinary case used 16 or 128 groups from plain MNIST or CIFAR-10 classifier features. Stress inputs used orthogonal regular simplices with permuted student vertices. The extremes exercise recovery and do not estimate its frequency in deployment.

* Every measured loss and BF16 student gradient matched the baseline exactly within its framework. Diagnostics used separate calls, outside timing.
* All selector variants matched the strict-rank giotto-ph oracle with zero residual status on the 128-matrix suite per dimension, including ties, multipartite graphs and unstructured dissimilarities.
* Additional tests covered 1, 17 and 33 matrices in both orders, the H1 two-word path, forced H2 spills and repeated regular → wide → mixed → regular calls. NVIDIA Compute Sanitizer memcheck reported zero errors on the targeted PyTorch kernel runs.

[Case medians and speedups](../benchmarks/results/assessment/retry-study.csv) · [Raw samples and widths](../benchmarks/results/assessment/retry-study.json)

## Reproduce

Start in the project root with PyTorch, JAX, giotto-ph, pytest, NumPy, GNU patch, nvcc and a C++17 compiler. Use the [plain classifier features](promotion.md#reproduction) in results/mnist.npz and results/cifar10.npz. The [builder](../benchmarks/build_retry_study.py) applies a [reverse diff](../benchmarks/retry_serial.patch) to temporary copies of the shipping solvers to recover the previous serial baseline. It does not modify the library or its cached kernels.

```bash
export PYTHONPATH=.:tests:benchmarks XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=build/retry-study
python benchmarks/build_retry_study.py "$d" base width adaptive pad2 pad3 p4 p8 p16 compact force
study() { python benchmarks/bench_retry_study.py "$d" "$@"; }
features=(--features results/mnist.npz results/cifar10.npz)
for dim in 1 2; do
  study --dims "$dim" --versions base adaptive "${features[@]}" --out "$d/first$dim.json"
done
study --dims 2 --versions base pad3 pad2 --runs 12 --out "$d/pad.json"
for dim in 1 2; do
  study --dims "$dim" --versions base p4 p8 p16 "${features[@]}" --out "$d/second$dim.json"
  study --dims "$dim" --versions base adaptive p16 compact "${features[@]}" --runs 24 --out "$d/compact$dim.json"
done
python benchmarks/check_retry_study.py "$d"
python benchmarks/summarize_retry_study.py "$d" "$d/summary"
```

For just the current comparison, use the same environment, feature files and shell variables. Build the library kernels in the checkout, then compare against the serial and diagnostic builds.

```bash
python scripts/build_kernels.py
python -m flashtda.build_histogram
python benchmarks/build_retry_study.py "$d" base width
for dim in 1 2; do
  study --dims "$dim" --versions base library "${features[@]}" --runs 20 --out "$d/replay$dim.json"
done
python benchmarks/summarize_retry_study.py "$d" "$d/parallel-replay" --replay
```
