# H1 and H2 losses for BF16 features

Use these losses when corresponding points in a fixed reference and a trainable feature representation should preserve local geometry. The loss compares distances on H1 or H2 birth and death edges selected in both spaces. Computing their multiplicities directly avoids constructing padded persistence diagrams. The existing general diagram functions remain available for losses that depend on specific pairings.

## Using the losses

For repeated shapes in an eager PyTorch model, the [CUDA Graph modules](prepared.md)
can capture the loss and student gradient once and replay them with new features.

| Function in either backend | Aligned points per cloud | CUDA specialization |
|---|---:|---:|
| `geometry.h1_loss` | 3–64 | 64 |
| `geometry.h2_loss` | 4–32 | 32 |

```python
from flashtda.torch.geometry import h2_loss

# The same examples appear in the same order in both matrices.
x = reference.reshape(-1, 32, reference.shape[-1])
y = hidden.reshape(-1, 32, hidden.shape[-1])
loss = task_loss + weight * h2_loss(x, y)
loss.backward()
```

```python
import jax
from flashtda.jax.geometry import h2_loss

@jax.jit
def penalty(x, y):
    return h2_loss(x, y, kernel="cuda")

value, grad = jax.value_and_grad(penalty, argnums=1)(x, y)
```

Inputs have shape (batch, points, features). Feature widths may differ. Use complete, finite clouds. Each squared distance matrix is divided by twice the mean squared centered norm plus 1e-8. The scalar is the mean squared discrepancy over selected endpoints, counting repeats. No selected endpoints gives zero. Ties use a stable lexicographic refinement and can produce observations with zero lifetime on the original scale. Changing the point order or floating-point matrix precision near ties can affect gradients.

Only the student y receives a first-order gradient. The standard update uses the derivative for fixed selections. The optional `projection` keyword defaults to zero. Positive values damp the gradient component orthogonal to the reference-edge gradient. The [projection study](promotion.md) tested H1. H2 projection has numerical tests only.

The wheel includes PyTorch CUDA fatbins. JAX users on NVIDIA can install the [Linux add-on](deployment.md) or build the local accelerator with `python -m flashtda.build_histogram` after installing JAX, nvcc and a C++17 compiler. Rebuild when changing GPU architecture, kernel sources or jaxlib. Half and BF16 inputs use FP32 working precision. Use `kernel="cuda"` to require acceleration, `kernel="native"` to force the general solver or `kernel="auto"` for automatic selection. Both keyword arguments are static in JIT. Native JAX uses conservative static bounds, which can cost substantial memory for H2. Warm up before capturing a PyTorch graph.

## What changed

* **[H1](../flashtda/cuda/h1_counts.cu)** builds 64-bit neighbour masks at the boundaries of groups of 64 edge ranks. Exact comparisons resolve neighbours entering inside a group. Connectivity certified by earlier groups lets the solver prune redundant witnesses. A path using a newer edge can leave extra work but cannot cause a missing relation. The edge that first connects a vertex to every other vertex completes a cone. No later edge is needed.
* **[H2](../flashtda/cuda/h2_counts.cu)** builds a spanning forest in the common-neighbour graph of each edge. It records each triangle as a root or an XOR of three earlier labels. A block solves rank-ordered groups of these instructions until the labels stop changing, then compacts nonzero tetrahedron relations into the same storage. This parallelizes most of the [forest algorithm](../flashtda/torch/h2.py) while preserving the order needed for elimination.
* **Recovery on device** runs above 128 H1 births or 64 H2 critical triangles when reduction is needed. Up to 16 blocks handle different matrices concurrently. H1 fits in 16 words per label. H2 uses 20 words in parallel, then reuses the same scratch space for serial recovery at up to 78 words. Both paths preserve the original ordering. See [recovery timings and storage bounds](retry-study.md).
* **Scratch memory** scales with the number of matrices submitted together, including both reference and student. H1 reserves 15.75 KiB per matrix plus up to 5.94 MiB per call. H2 reserves 38.75 KiB per matrix plus 5.90–15.23 MiB per call. These allocations apply even when every matrix fits the fast solver.

## Historical comparison before parallel recovery

The [paired benchmark](../benchmarks/bench_endpoint_change.py) alternated the previous preview's selectors and the serial recovery kernels with identical geometry operations, shuffled inputs and gradient computation. It used PyTorch CUDA Graphs and JAX JIT, with 32 measured batches per case after four warmups. **Every paired scalar and BF16 gradient matched exactly within its backend** on these batches. The previous H2 implementation could process all selected feature batches. Previously rejected adversarial clouds are checked separately.

Median latency reductions for the complete feature loss and gradient, relative to the previous preview, are shown below. Each range spans MNIST and CIFAR-10.

| Clouds | H1 Torch | H1 JAX | H2 Torch | H2 JAX |
|---:|---:|---:|---:|---:|
| 8 | 22.7–24.2% | 7.7–16.1% | 26.4–36.9% | 20.5–21.9% |
| 16 | 23.0–25.4% | 17.2–18.7% | 28.9–31.0% | 9.9–14.5% |
| 128 | 20.4–28.3% | 12.1–12.7% | 20.5–33.6% | 12.2–16.7% |

## Comparison with prior software

[Compare measured milliseconds, time saved and throughput gains for all 36 feature cases](timings.md).

The baseline is a resident 12-process giotto-ph 0.2.4 pool with one thread per worker. Both routes use GPU normalization and a matrix backward pass. The pool includes distance transfers and returns endpoint indices. Measurements use shared H100s, PyTorch 2.16.0+cu132 and JAX 0.12.2. Each case has 20 shuffled measured batches after four warmups, rotating method order. Times include synchronization and graph staging. This compares feature loss and gradient cost only. The H1 classifier experiments are in the [previous report](promotion.md). H2 training quality remains unmeasured.

The table uses the repeat with our other tests off the timed GPU. Other workloads still shared the devices. The raw files also include the first pass, when our own checks could contend for a GPU. The CSV labels those passes `isolated` and `final` respectively. No idle-GPU extrapolation is intended.

| Dimension and dataset | Clouds | Pool ms | Torch eager ms | Torch graph ms | JAX JIT ms | Graph / JIT speedup |
|---|---:|---:|---:|---:|---:|---:|
| H1 MNIST | 8 | 4.68 | 1.76 | 0.59 | 0.55 | 7.9× / 8.5× |
| H1 MNIST | 16 | 6.50 | 1.79 | 0.59 | 0.55 | 11.0× / 11.9× |
| H1 MNIST | 128 | 34.09 | 3.26 | 0.65 | 0.66 | 52.4× / 51.5× |
| H1 CIFAR-10 | 8 | 4.48 | 1.61 | 0.41 | 0.39 | 10.8× / 11.6× |
| H1 CIFAR-10 | 16 | 6.31 | 1.75 | 0.46 | 0.44 | 13.7× / 14.3× |
| H1 CIFAR-10 | 128 | 30.77 | 2.50 | 0.89 | 0.84 | 34.5× / 36.8× |
| H2 MNIST | 8 | 4.96 | 1.74 | 0.63 | 0.58 | 7.9× / 8.5× |
| H2 MNIST | 16 | 6.62 | 1.80 | 0.65 | 0.61 | 10.2× / 10.9× |
| H2 MNIST | 128 | 32.93 | 3.20 | 0.79 | 0.79 | 41.8× / 41.5× |
| H2 CIFAR-10 | 8 | 4.81 | 1.54 | 0.59 | 0.48 | 8.2× / 10.0× |
| H2 CIFAR-10 | 16 | 6.15 | 1.62 | 0.63 | 0.50 | 9.8× / 12.2× |
| H2 CIFAR-10 | 128 | 29.33 | 3.30 | 0.83 | 0.80 | 35.5× / 36.8× |

At 16 clouds the compiled routes reached 9.8–14.3×, with seven of eight cases above 10×. At eight clouds they reached 7.9–11.6×. At 128 clouds the range was 34.5–52.4×. The first pass with other tests running ranged from 5.7–15.6× at 16 and 11.5–42.2× at 128. These are ratios of medians. Neither run establishes a guaranteed speedup, particularly for eager execution.

### One near tie changed a gradient

PyTorch's compiled results matched the PyTorch-based giotto-ph comparison exactly in the repeat. The largest relative JAX gradient difference was 0.0101% for H1 and 3.91% for H2. The latter came from a single MNIST batch of 128 clouds (shuffle seed 1425). The absolute loss difference was 0.000051. Both the previous and current JAX implementations produced the same gradient in paired tests.

The 70th student cloud contained two near-equal edges. For zero-based pairs (3,30) and (22,27), FP64 normalized squared distances from the BF16 coordinates were 0.8371644078 and 0.8371644435. PyTorch rounded both to 0.83716446. In the affected JAX run the second rounded to 0.83716440, switching one selected endpoint. A separate compilation also produced the tie. The behavior depends on floating-point reduction order. The [one-step rounding regression](../tests/test_h2_counts.py) covers both choices on a synthetic octahedron.

In the [JAX replay](../benchmarks/bench_matrix_jax_pool.py) giotto-ph used the same JAX distance matrices as the CUDA selectors. There were **zero histogram mismatches across 24,320 matrices**, including 12,160 each for H1 and H2. The largest relative BF16 gradient difference was 0.0168%. Comparing Torch and JAX histograms on separately computed distances found one difference in H2 and none in H1. No artificial rounding tolerance was added. Near-tie gradient agreement across backends remains a limitation.

## Recovery and verification

The original H2 stress fixture includes a complete tripartite case with 900 bars and 32 unstructured dissimilarities. The earlier prototype rejected those 33 clouds. Both backends now match strict-rank giotto-ph on all 128 clouds. The additional stress sweep checked 128 clouds per dimension with ties, random dissimilarities and multipartite graphs. BF16 tests check values and gradients on regular simplices in orthogonal subspaces that require the wide path. Small square and octahedron tests independently check the projected and ordinary updates.

The [retry benchmark](../benchmarks/bench_endpoint_stress.py) times just the endpoint histogram on 16 matrices. It replaces 0, 1, 4 or 16 ordinary clouds with a complete bipartite H1 case or a tripartite H2 case. A separate preliminary H1 PyTorch run of the previous serial retry took 108 ms for one such cloud and 4.08 seconds for 16. The table below records nine-call medians for the serial baseline. See [the latest measurements](retry-study.md) for parallel recovery. Shared-load noise is visible, particularly in short timings. Expect adversarial batches to be much slower than ordinary features.

| Wide clouds | H1 Torch ms | H1 JAX ms | H2 Torch ms | H2 JAX ms |
|---:|---:|---:|---:|---:|
| 0 | 0.84 | 0.82 | 0.86 | 2.20 |
| 1 | 2.10 | 2.48 | 2.57 | 1.05 |
| 4 | 3.80 | 8.39 | 4.62 | 8.30 |
| 16 | 25.91 | 24.54 | 25.72 | 29.96 |

The targeted two-GPU suite passed 178 tests. NVIDIA Compute Sanitizer reported zero memory errors, synchronization errors or race hazards on a mixed ordinary and wide stress batch. Fifteen CPU endpoint and matrix tests passed on each of Python 3.12, 3.13, 3.14 and 3.15. A clean wheel installation replayed ordinary, wide, then ordinary BF16 inputs with a single CUDA graph and a single JIT per dimension. The largest cross-framework gradient difference in that replay was 2.91e-11.

## Reproduction

See the [summary CSV](../benchmarks/results/assessment/endpoints.csv) and [raw results](../benchmarks/results/assessment/endpoints.json). Reuse plain classifier features from [the previous experiment](promotion.md#reproduction). Run from a source checkout with the test, JAX and PyTorch dependencies, CUDA toolkit and giotto-ph installed. For the paired run, OLD_H1 and OLD_H2 point to the previous preview's two JAX-enabled shared libraries in that order. Only the paired run needs these. Use the original H2 ABI from that preview.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:tests
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
python scripts/build_kernels.py
python -m flashtda.build_histogram
python -m pytest -q tests/test_endpoint*.py tests/test_h1_counts.py tests/test_h2_counts.py
python benchmarks/bench_endpoint_stress.py --out results/str.json
python benchmarks/bench_endpoint_change.py results/mnist.npz results/cifar10.npz \
  --previous "$OLD_H1" "$OLD_H2" --out results/paired.json
for dim in 1 2; do
  python benchmarks/bench_matrix_pool.py results/mnist.npz results/cifar10.npz \
    --dim "$dim" --clouds 8 16 128 --out "results/isolated$dim.json"
  python benchmarks/bench_matrix_jax_pool.py results/mnist.npz results/cifar10.npz \
    --dim "$dim" --clouds 8 16 128 --out "results/jax$dim.json"
done
python benchmarks/summarize_endpoints.py results --out results/endpoints
```
