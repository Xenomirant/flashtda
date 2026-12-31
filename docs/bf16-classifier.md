# BF16 training, gradient sensitivity and speed
> **Precision update.** These historical JAX classifier measurements used the default dot precision for the shared distance helper. The [matrix study](matrix-study.md) found changes in H1 endpoint selection and reran its comparisons with explicit highest precision. The benchmark helper now requests that precision. The archived numbers below have been retained.

**Opposite perturbations reduced gradient sensitivity on all six seeds.** At width
0.0005, the relative gradient change fell from 14.67% to 11.80%, while the
gradient differed from GUDHI by 10.04%. This is a useful research option.
The experiments do not establish a training stability or accuracy advantage.
The package keeps the original derivative. All surrogate rules live in
[the benchmark](../benchmarks/gradient_surrogates.py).

## Stability versus reference agreement

We sampled 128 clouds of 64 points in 200 dimensions from cached MNIST activations
per seed, using seeds 519–524. We computed the gradient of summed finite H1
lifetimes, perturbed each coordinate by independent multiplicative Gaussian
noise of standard deviation 0.002, rounded to BF16 again, and recomputed the gradient.
The actual input change was about 0.22% in relative L2. Each table entry is a
mean of six batch measurements on PyTorch. JAX replicated the seed-519 sweep,
including the three additional edge-swap cases.

* **Sensitivity** divides the L2 change of the input gradient by its original L2
  norm under the same backward rule. Shrinking every gradient by a constant
  leaves this measure unchanged.
* **Deviation** divides the distance from the unperturbed float64 GUDHI gradient
  by the norm of that reference. The chain rule uses float64 Euclidean lengths.
  Both feature gradients are rounded to BF16. The pairing inputs are distances
  rounded to float32. Separate training measurements use actual mixed-precision
  forward and backward computations.
* **Norm ratio** compares the unperturbed gradient norm to the GUDHI norm.
  Width is a fraction of each cloud's RMS pairwise distance. All backward rules
  use the default loss value. The largest observed change in this value was
  below 2e-6, including JIT reduction rounding.

| Backward rule | Width | Sensitivity | Deviation | Norm ratio |
|---|---:|---:|---:|---:|
| Selected pairs | 0 | 14.67% | 0.00% | 1.000 |
| Dampen near ties | 0.0005 | 22.47% | 20.59% | 0.972 |
| Spread across adjacent edges | 0.0005 | 18.31% | 16.41% | 0.984 |
| Opposite perturbations | 0.00001 | 14.45% | 1.33% | 1.000 |
| Opposite perturbations | 0.0005 | 11.80% | 10.04% | 0.995 |
| Opposite perturbations | 0.002 | 11.44% | 20.24% | 0.980 |
| Opposite perturbations | 0.005 | 11.87% | 32.07% | 0.953 |

Damping multiplies an edge gradient by its nearest incident gap divided by
width, capped at one. Spreading averages the selected edge and incident
alternatives with triangular weights. Both can overlook disjoint competitors.
The third rule computes pairings at D + εU and D − εU and averages the two
derivatives evaluated at the original lengths. U is a fixed symmetric matrix of
uniform random numbers between −1 and 1 with zero diagonal. The unperturbed
pairing supplies the forward pass. The implementation batches all three solves.

A fixed U keeps successive measurements comparable but ties its entries to
point indices. Permuting points can therefore change the surrogate gradient.
There is additional memory cost for three solves. These are biased backward
rules. Finite differences of the original objective need not match them.

### Rare gradient differences

A separate seed-118 scan compared direct float32 giotto-ph and native PyTorch
on 53,760 clouds. Three had a maximum coordinate gradient difference above 0.005.
In two cases the direct distances rounded distinct edges together. In the third,
both orders contained a tie, and the native tie break disagreed with the
unrounded reference. The largest component difference was 0.3574.
Reversing the two edges by a single float32 ULP changed the default gradient
by 0.2803, 0.2949 and 0.3574 respectively. Opposite perturbations eliminated
all three jumps at every tested width and noise seed. These are deliberately
selected cases. The result does not give a guarantee for arbitrary ties.

## Training experiment

The classifier uses 784 → 256 → 128 → 10 units, ReLU, BF16 matrix products
with float32 master weights, momentum SGD (0.9, learning rate 0.04), 320 steps
of 1,024 images and seeds 11, 29 and 47. The last 4,096 MNIST training examples
are held out. Each method sees the same initialization and minibatches for a
given seed. A batch consists of 16 independent blocks of 64 images for the loss.
The geometry penalty has weight 0.5. It compares squared distances divided
by the cloud mean squared distance, in the input and last hidden layer. Dense
uses every entry. H1 averages squared errors on both endpoint edges of each
finite bar, picked in both spaces. Every eighth step uses the same weight on
active steps and therefore a smaller total regularization budget.

The table averages three seeds. Overlap is the fraction of input top-five
neighbors recovered within a validation cloud. H1 error is RMSE on the eight
longest sorted lifetimes, zero padded, evaluated independently by giotto-ph
on RMS-normalized Euclidean distances. Lower H1 error is better.

| Method | Accuracy | Overlap | Distance correlation | H1 error | p95 parameter gradient norm |
|---|---:|---:|---:|---:|---:|
| PyTorch plain | 96.92% | 63.10% | 0.793 | 0.02786 | 0.869 |
| PyTorch dense | 97.04% | 70.37% | 0.893 | 0.02864 | 0.805 |
| PyTorch H1 | 96.97% | 70.27% | 0.887 | 0.02686 | 0.824 |
| PyTorch H1 every eighth step | 96.93% | 64.49% | 0.813 | 0.02811 | 0.868 |
| JAX plain | 96.90% | 63.09% | 0.792 | 0.02783 | 0.872 |
| JAX dense | 97.00% | 70.37% | 0.893 | 0.02857 | 0.803 |
| JAX H1 | 96.97% | 70.29% | 0.887 | 0.02676 | 0.824 |
| JAX H1 every eighth step | 96.92% | 64.46% | 0.813 | 0.02806 | 0.870 |

Full H1 reduced average lifetime error by about 6% versus dense, with
improvements on all three seeds in each framework. Dense matched or exceeded
its neighborhood overlap at lower cost. Caching input-only H1 edges reached
68.9% overlap versus 70.4% with as many uniformly sampled edges with replacement.
The cached modes used PyTorch CUDA preprocessing for both trainers and
still computed the dense distance errors. They test edge selection, without
claiming an optimized sparse implementation.

### Cost inside the optimizer step

Methods rotate in windows of eight updates on a shared H100, with a
synchronization per window. Times include forward, backward, parameter
gradient norm and optimizer update, excluding warmup, compilation, initial
placement and validation. Numbers are means of per-seed median milliseconds
per step. Compare methods within a run. PyTorch is eager and JAX compiles
the step. The small model makes the overhead conspicuous.

| Run | Framework | Plain | Dense | H1 | H1 every eighth |
|---|---|---:|---:|---:|---:|
| Online | PyTorch | 1.13 | 2.34 | 4.65 | 1.58 |
| Online | JAX | 0.18 | 0.20 | 11.32 | 1.58 |

A second run held the forward objective fixed and varied the gradient.
Width 0.002 here is in normalized **squared** distance units. The sensitivity
study above uses Euclidean distances, so the widths have different meanings.

| Framework | H1 | Damping | Spreading | Opposite perturbations |
|---|---:|---:|---:|---:|
| PyTorch | 4.51 | 5.16 | 5.73 | 4.85 |
| JAX | 4.33 | 4.36 | 4.32 | 4.97 |

The change in JAX baseline between runs illustrates the uncertainty under load.
Opposite perturbations essentially preserved validation geometry and accuracy.
The p95 parameter gradient norm moved from 0.824 to 0.821 in PyTorch and
0.823 to 0.822 in JAX. Damping reduced overlap by about 0.8 percentage points
and increased the p95 norm. Three short runs on one dataset cannot establish
a general effect on training stability.

### Width sweep inside training

A separate set of training runs compared perturbation widths directly, again
using normalized squared distances. Results are means over the three seeds.

| Framework | Width | Accuracy | Overlap | H1 error | p95 gradient norm | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | 0 | 96.97% | 70.27% | 0.02686 | 0.824 | 4.45 |
| PyTorch | 0.00001 | 96.97% | 70.25% | 0.02699 | 0.821 | 4.89 |
| PyTorch | 0.0005 | 96.96% | 70.27% | 0.02691 | 0.826 | 4.90 |
| PyTorch | 0.002 | 96.97% | 70.26% | 0.02684 | 0.821 | 4.90 |
| JAX | 0 | 96.96% | 70.31% | 0.02682 | 0.820 | 1.75 |
| JAX | 0.00001 | 96.99% | 70.30% | 0.02699 | 0.823 | 2.27 |
| JAX | 0.0005 | 96.99% | 70.29% | 0.02693 | 0.828 | 2.29 |
| JAX | 0.002 | 96.97% | 70.25% | 0.02683 | 0.823 | 2.29 |

At 0.0005, whole-step time rose by about 10% in PyTorch and 31% in JAX
versus the corresponding H1 training baseline. Parameter gradient norms
were slightly higher on both backends. This distinguishes local robustness
of the topology derivative from stability of the optimization process.

## Changing-batch comparison

The following is a separate forward-and-backward benchmark of summed H1
lifetimes on resident BF16 activations with 200 features. PyTorch 2.16,
JAX 0.12.2 and giotto-ph 0.2.4 rotate order on 105 identical fresh batches
per shape. The pool uses 15 persistent single-threaded workers with batched
transfers. Reported milliseconds include synchronization and required transfers.
All runs used one occupied H100. Ratios near 10× should be rechecked on an
idle card. See the [dedicated study](bf16-performance.md) for earlier results.

| Clouds × points | PyTorch | Adaptive JAX | CPU pool | Pool / PyTorch | Pool / JAX |
|---|---:|---:|---:|---:|---:|
| 16 × 64 | 2.70 | 12.04 | 4.09 | 1.51× | 0.34× |
| 128 × 64 | 3.01 | 14.44 | 12.23 | 4.07× | 0.85× |
| 512 × 64 | 4.25 | 20.42 | 42.56 | 10.03× | 2.08× |
| 1024 × 32 | 3.67 | 16.11 | 36.78 | 10.01× | 2.28× |
| 32 × 128 | 8.67 | 2.41 | 11.90 | 1.37× | 4.94× |

In separate consecutive 512 × 64 runs, PyTorch took 3.48 ms, adaptive JAX
4.65 ms and eager JAX with native PyTorch pairing 11.22 ms. The gap from
interleaved timing could reflect contention or scheduling. The runs do not
isolate the cause. The last-batch relative gradient errors versus GUDHI were
below 0.0034% for these three consecutive runs.

The first sweep stopped at 128 points because JAX explicitly flagged
insufficient capacity. Extending the rank limit to all edges needed 6,140
candidates on the calibration data, but the retry reserved only 3,072.
The [calibration code](../flashtda/jax/adaptive.py) now recounts candidates
at each expanded rank limit. All five shapes completed after the correction.
Future data can still overflow. Always check the flag.

## Reproduction

See the [kernel guide](bf16-kernels.md) for installation and the feature cache.
Use the same single-threaded environment. Set `mnist` to the directory with
the gzipped MNIST training images and labels and `source_file` to the cached
activation matrix. The near-tie cases require the same cache as the study.

```bash
python benchmarks/bench_bf16_paired.py "$source_file" --shape 32x128 512x64 128x64 16x64 1024x32 --out paired.json
python benchmarks/check_bf16_stream.py "$source_file" > flags.json
for route in jax-adaptive jax-torch torch; do
  python benchmarks/bench_bf16_stream.py "$source_file" --holdout --route "$route" > "solo-$route.json"
done
for backend in torch jax; do
  python benchmarks/bench_bf16_sensitivity.py "$source_file" --backend "$backend" > "sensitivity-$backend.json"
  for mode in online cached regularize jitter-sweep; do
    option=()
    if [ "$mode" != online ]; then option=("--$mode"); fi
    python benchmarks/bench_bf16_classifier.py "$mnist" --backend "$backend" "${option[@]}" --out "$backend-$mode.json"
  done
done
for seed in 520 521 522 523 524; do
  python benchmarks/bench_bf16_sensitivity.py "$source_file" --backend torch --seed "$seed" > "sensitivity-$seed.json"
done
```

[Raw timings, validation metrics, training histories and sensitivity sweeps](../benchmarks/results/assessment/bf16-classifier.json)
