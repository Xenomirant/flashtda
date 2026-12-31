# BF16 topology loss on four dedicated H100s

> This dedicated run predates the new CUDA H1 kernel, adaptive JAX API and wide BF16 fixes. See the [follow-up](bf16-kernels.md) for separate shared-GPU diagnostics.

**The 10× target holds against both serial CPU pairing approaches for all four FlashTDA routes on fresh MNIST feature batches.** With 15 CPU processes sharing the pairing work, the fastest valid JAX experiment reached 8.89×. At that baseline's 40.79 ms median, the target requires 4.08 ms or less. PyTorch with JAX pairing needs to shed about 2.89 ms, native PyTorch 7.52 ms and the JAX retry experiment 0.51 ms.

[Raw timings, bounds, reference errors and reruns](../benchmarks/results/assessment/bf16-idle.json) are available for all cases. These are single-device timings for adding the topology loss, with no model or optimizer. Geometry preservation, training stability and interpretability still need downstream experiments.

## H1 on 105 fresh batches

Each step uses 512 clouds of 64 points in 200 dimensions. Each cloud samples MNIST test-set activations without replacement. Clouds and batches can share source points. One calibration batch uses seed 117. The 105 timed batches use a separate random stream with seed 118. Each timed batch is used once per method. Speedups divide the baseline median by the route median.

| Method | Median ms | p95 ms | vs torch-topological | vs batched giotto-ph | vs 15 workers |
|---|---:|---:|---:|---:|---:|
| JAX JIT with 25% extra capacity and retry | 4.59 | 6.19 | 150.8× | 84.9× | 8.89× |
| JAX JIT with calibrated capacity and retry | 5.35 | 5.79 | 129.3× | 72.8× | 7.62× |
| JAX JIT with doubled capacity | 6.37 | 6.63 | 108.7× | 61.2× | 6.41× |
| PyTorch with JAX pairing | 6.97 | 7.31 | 99.3× | 55.9× | 5.86× |
| Native PyTorch | 11.60 | 14.86 | 59.7× | 33.6× | 3.52× |
| Eager JAX | 15.09 | 16.08 | 45.9× | 25.8× | 2.70× |
| giotto-ph with 15 workers | 40.79 | 44.39 | | | |
| giotto-ph with batched transfers | 389.67 | 415.61 | | | |
| torch-topological | 692.04 | 716.36 | | | |

### Why the capacity matters

Calibrating on one batch gave 32 pairs and 1,280 each for generators, kept candidates, ranks and rows. Three of ten rotating test batches overflowed. Adding 25% passed those ten, then overflowed on five of 53,760 clouds in the fresh run. Discard a result and its gradient if any overflow remains.

The [retry experiment](../benchmarks/bench_bf16_retry.py) uses existing JAX functions. It recomputes up to 16 failed clouds on-device with doubled capacities and all 2,016 edge ranks. The branch replaces both the per-cloud loss and its derivative. It assumes independent cloud losses. This benchmark example leaves the library API unchanged.

* The original bounds triggered 103 retries across 67 of 105 batches. All succeeded. Compared with expanded JAX on every fresh batch, maximum relative gradient L2 error was 1.41e-5 and maximum absolute loss difference per cloud was 1.91e-6.
* Adding 25% required five retries. None remained invalid. The 4.59 ms median includes retries. XLA estimated 259 MB of temporary storage and compilation took 9.94 s. Doubling capacity throughout used 545 MB and compiled in 4.69 s. Both exclude calibration.
* Increasing only the rank limit left 31 invalid clouds even after retries. Exclude that configuration. Neither 25% nor doubling is a general guarantee for new data.

### Fixed inputs and scaling

Fixed cases reuse one batch, including for JAX calibration. The results below show why fixed-input speedups can overstate training performance. Each row contains medians in milliseconds and the speedup against the 15-worker implementation.

| H1 clouds × points | PyTorch | PyTorch + JAX | Eager JAX | JAX JIT | torch-topological | Batched giotto-ph | 15 workers | JIT vs 15 workers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 × 64 | 8.88 | 5.65 | 13.18 | 2.03 | 171.56 | 96.51 | 11.72 | 5.79× |
| 512 × 64 | 13.28 | 6.89 | 14.90 | 3.55 | 703.76 | 406.63 | 40.60 | 11.43× |
| 1,024 × 32 | 8.77 | 6.05 | 14.07 | 2.57 | 881.17 | 286.25 | 36.71 | 14.30× |
| 256 × 128 | 12.92 | 10.44 | 17.36 | 5.31 | 908.56 | 742.19 | 65.49 | 12.33× |

At 8 × 64, JAX JIT took 1.34 ms vs 11.25 ms for torch-topological. Native PyTorch took 7.97 ms vs 6.82 ms for batched giotto-ph. The raw data also include H0 at 128 × 64 and H2 at 32 × 32. JAX JIT reached 17.2× and 2.4× respectively against 12 workers. Avoid extrapolating H1 results across degrees.

A separate 100-pair alternating comparison used the same finite 128 × 64 batch and the local snapshot before the missing-edge fixes. JAX JIT went from 2.033 to 2.023 ms, eager JAX from 13.879 to 13.879 ms and native PyTorch from 9.10 to 8.30 ms. There was no observed material slowdown on this workload. Close timings should be treated as equivalent.

## Accuracy and scope

GUDHI 3.13.0 built float64 complexes over F2 on the same BF16 coordinates. Analytical edge gradients were accumulated in float64 and rounded once to BF16. Across the fixed MNIST cases with direct-distance baselines, the largest per-cloud absolute loss error was 6.09e-5. The largest relative gradient L2 error was 2.55e-5. For changing batches, the independent reference covers the last saved batch of each stream. The retry comparison above covers every fresh batch against expanded JAX. The 25% retry trial was checked for finite results and residual overflow on every batch. Its saved numerical comparison uses the last rotating batch.

Two additional tests used Qwen2.5-7B-Instruct token embeddings with 3,584 coordinates. Treat these as diagnostics.

* Contiguous token IDs starting at zero gave 5.86% and 3.99% relative gradient error for 32 and 128 clouds of 64 points across all methods. One cloud caused the discrepancy. Some distances around 1e-35 square to zero in float32. Replacing the near-zero rows by zero in the float64 reference reproduced the direct giotto-ph gradient on that cloud. Values alone missed this issue.
* A random draw of 8,192 distinct IDs from the first 150,000 with seed 117 produced no positive H1 bars on the raw batch. Normalizing each row by the larger of its float32 norm and 1e-8 gave 6,627 positive H1 bars. FlashTDA relative gradient errors were below 0.003%. The direct CPU pairing pipelines differed by about 1.5%. Timings from those pipelines cannot establish matched-accuracy speedups for that case.

## Protocol and reproduction

Python 3.12.3, PyTorch 2.16.0+cu132, JAX and jaxlib 0.12.2, NVIDIA driver 580.95.05, four H100 80GB HBM3 devices and Xeon Platinum 8468V CPUs with a 16-core-equivalent quota. All cards started idle. Concurrent trials used separate GPUs and disjoint CPU affinities local to each GPU. Sampled GPU process lists showed at most one compute process per card. The parallel CPU baselines ran separately with one giotto-ph thread per worker.

The loss sums finite H1 lifetimes and differentiates through resident BF16 inputs. Wall time includes required host transfers and synchronization. Initial data placement, imports, compilation, calibration and five warmups are excluded. The primary fixed 128 × 64 case ran 30 steps per GPU per method in rotated order, reporting the median of device medians for the five original routes. The bridge and CPU pool ran separately. Other fixed cases used 30 steps each. The three largest fixed JIT cases repeated on another GPU within 1% of the first median. Repeated series are recorded separately.

The torch-topological 0.1.9 layer and giotto-ph 0.2.4 baseline receive batched direct float32 distances. The latter transfers distance matrices together and gathers endpoints in one backward graph. The stronger CPU implementation shares host buffers between worker processes and differentiates only the selected edge lengths on the GPU. Default distance variants on two cases are in the raw data. The PyTorch bridge uses the public `kernel="jax"` option.

Use the [installation and single-batch guide](assessment.md#bf16-feature-loss). Run each command on an idle card. Set `source_file` to the matrix cache's 10,000 × 200 activation array. The following commands use the same samples and bounds as the fresh-batch comparison. The last two commands require sufficient CPU cores and shared memory.

```bash
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
export NVIDIA_TF32_OVERRIDE=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
source_file="$FLASHTDA_CACHE/mnist-activations.npy"
out=$(mktemp -d)
for route in torch torch-jax jax giotto-ph torch-topological; do
  python benchmarks/bench_bf16_stream.py "$source_file" --holdout --route "$route" \
    --save "$out/$route.npz" > "$out/$route.json" || exit 1
done
for mode in retry retry-125 expanded; do
  python benchmarks/bench_bf16_retry.py "$source_file" --mode "$mode" \
    > "$out/$mode.json" || exit 1
done
python benchmarks/bench_bf16_stream.py "$source_file" --holdout --export "$out/fresh.npy"
python benchmarks/bench_giotto_pool.py --workers 15 --runs 105 --out "$out" "1=$out/fresh.npy"
```

Omit `--holdout` for the ten rotating batches and use 30 pool steps. To check calibration on those batches, run `--route jax-jit` with `--factor 1`, `1.25` or `2`. The runner exits on nonfinite losses or gradients. For the three largest fixed cases, sample one batch from the activation matrix with NumPy's `default_rng(117)`, independently drawing each cloud with `choice(len(x), size=n, replace=False)`. Smaller fixed MNIST cases reshape the first B × n rows. Raw features and model weights are not included.
