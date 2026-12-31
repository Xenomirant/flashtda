# Can a cheaper geometry loss make BF16 feature gradients more stable?
> **Precision update.** These historical JAX classifier measurements used the default dot precision for the shared distance helper. The [matrix study](matrix-study.md) found changes in H1 endpoint selection and reran its comparisons with explicit highest precision. The benchmark helper now requests that precision. The archived numbers below have been retained.

The experimental `lune_loss` made the auxiliary gradient roughly **10–14 times less sensitive** to a small feature perturbation and reduced step time on both backends. It changes what the model learns. The held-out H1 lifetime error dropped on MNIST and rose on CIFAR-10. We saw no consistent improvement in classifier accuracy or reduction in large parameter gradients.

Keep exact H1 when a barcode, global loop or particular death edge matters. Try this loss for local geometry preservation between aligned representations. A simpler soft nearest-neighbour penalty is a serious competitor. The [full measurements](../benchmarks/results/assessment/soft-lune.json) include both controls and raw training histories.

## A local test for whether to preserve an edge

[Moor et al.](https://proceedings.mlr.press/v119/moor20a.html) use topological information to select distances to preserve between representations. For Vietoris–Rips with distinct distances, the relative neighbourhood graph contains the spanning tree and the positive-persistence H1 birth edges. See [Koyama et al.](https://arxiv.org/abs/2307.16333) and the [local H1 implementation](../flashtda/torch/h1.py). That suggests a cheap local question. Could a third point already connect the two endpoints with two shorter edges?

For each cloud, divide its squared Euclidean distances by their mean (including the diagonal) plus `1e-8`. Call the two normalized matrices A and B. For each off-diagonal edge define

$$r_{ij}(D)=\min_{k\ne i,j}\max(D_{ik},D_{jk}),\qquad
q_{ij}(D)=\sigma((r_{ij}(D)-D_{ij})/\tau).$$

Set the diagonal of q to zero. If both legs through some witness k are shorter than the direct edge, the weight is below one half. At equality it is one half. Wide margins get nearly binary decisions. With W = q(A) + q(B), use

$$L=\frac{\sum_{b,i,j} W_{bij}(A_{bij}-B_{bij})^2}{\sum_{b,i,j} W_{bij}}.$$

Weights refresh on every forward pass. Backward holds them fixed and differentiates both normalized distances. This is an iteratively reweighted least squares update. Finite differences of the entire recomputed forward function include extra terms and need not match. [Tests](../tests/test_geometry.py) use a direct NumPy witness search and finite differences with frozen weights.

The loss includes tree edges, omits death pairing and can be positive even for clouds with no loops. A tree can flex while preserving its edge lengths. The loss also gives no point correspondence when the rows are unaligned.

### A bound for one update

Hold A fixed and change B by at most δ per entry **after normalization**. Min and max are nonexpansive in the sup norm. The witness radius therefore changes by at most δ and the margin by at most 2δ. Since the sigmoid slope is at most 1/4, the change of any weight is bounded by δ/(2τ), including when the nearest witness changes.

For m clouds with n points, each point's nearest neighbour has weight at least 1/2 in each graph. Counting directed entries, the total mass of W is at least mn. By the triangle inequality the L1 distance between the two normalized weight arrays is at most min(2, (n−1)δ/τ). For the frozen-weight gradient with respect to the entries of B, this gives

$$\|g'-g\|_1\le 2\delta + 2\|B-A\|_\infty\min(2,(n-1)\delta/\tau).$$

This loose bound concerns normalized distances in real arithmetic. It does not control the normalization Jacobian for nearly collapsed clouds, BF16 rounding, downstream network gradients or convergence. The temperature trades sensitivity for specificity. As it grows, the weights approach uniform off-diagonal matching. We tested one value, 0.02.

### Use in a training step

Supply finite floating-point clouds with shapes `(batch, n, d)` and `(batch, n, e)`, with the same point order and n at least 3. Keep the width static in JAX. Here the reference is frozen.

```python
# PyTorch
from flashtda.torch.geometry import lune_loss
loss = task_loss + 0.5 * lune_loss(reference.detach(), features, width=0.02)
```

```python
# JAX, inside the objective passed to value_and_grad
import jax
from flashtda.jax.geometry import lune_loss
loss = task_loss + 0.5 * lune_loss(jax.lax.stop_gradient(reference), features, width=0.02)
```

The coefficient 0.5 is the experimental setting. Calibrate it against the task gradient on your data. BF16 and FP16 operands widen to float32 for geometry. Input gradients return in the input dtype. The witness search costs O(m n³) work, with no edge sort, matrix reduction for persistence or overflow retries. For float32 through 128 points the PyTorch CUDA kernel tiles both sets of rows in shared memory and writes O(m n²) weights. PyTorch also has a chunked tensor path. JAX uses a broadcast and reduction under XLA. Its logical temporary is cubic and peak allocation depends on fusion. Prefer small clouds and profile before increasing n.

## What we compared

* **H1** averages squared errors of normalized squared distances on all positive H1 birth and death edges from both spaces, counting repeated selections. It uses FlashTDA's exact pairing for the supplied distances. It is a feature matching objective, distinct from summing lifetimes.
* **Jitter** keeps that forward loss, then averages backward selections for opposite perturbations of width 0.0005. It requires three pairing problems. See the [previous gradient study](bf16-classifier.md).
* **Lune** uses the soft graph above. **Cycles** takes the same graph and weights sides and diagonals of simple four-cycles by products of the four edge weights. Each cycle contributes once per side and twice per diagonal. The [matrix implementation](../benchmarks/soft_cycles.py) removes retracing walks. Chords are allowed, so a filled square can still receive weight.
* **Dense** matches every matrix entry. **Soft NN** uses a row-wise softmax of negative distances divided by 0.02 with the diagonal masked out, then adds the two detached graphs. **Plain** uses cross entropy alone.

## Matched feature perturbations

One plain PyTorch model per dataset (seed 11) supplied the same held-out features for both backends. Each of 60 shuffled batches of 1,024 examples formed 16 clouds of 64 points. Multiply the hidden features by independent N(1, 0.002²) noise and round again to BF16. For the auxiliary gradient g with respect to these features, sensitivity is ‖g′−g‖₂ / ‖g‖₂. Constant rescaling cancels. Values below are medians. Every paired batch had lower sensitivity with Lune than H1. Batches overlap and the two backends use identical inputs.

| Data and backend | H1 | Jitter | Dense | Soft NN | Lune | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| MNIST PyTorch | 9.52% | 7.56% | 0.62% | 0.96% | 0.93% | 1.13% |
| MNIST JAX | 9.51% | 7.92% | 0.62% | 0.96% | 0.93% | 1.13% |
| CIFAR-10 PyTorch | 8.50% | 6.91% | 0.44% | 0.59% | 0.61% | 0.69% |
| CIFAR-10 JAX | 8.43% | 6.97% | 0.44% | 0.59% | 0.61% | 0.71% |

The Lune gradient had about 56% of the H1 norm on MNIST and 49% on CIFAR-10. Cosine alignment with H1 was 0.596 and 0.369 respectively, compared with 0.174 and 0.168 for Soft NN and 0.394 and 0.178 for Dense. Cycles reached 0.563 and 0.404. Jitter retained at least 0.997 on both datasets. Use Jitter if gradient agreement matters more than cost. These compare to the H1 feature penalty, with no claim of GUDHI equivalence.

## Whole training steps on a shared H100

PyTorch 2.16.0+cu132 and JAX 0.12.2 ran BF16 classifiers with float32 master weights, two ReLU hidden layers of 256 and 128 units, cross entropy and auxiliary coefficient 0.5. SGD used learning rate 0.04 and momentum 0.9. Each seed (11, 29, 47) shared initialization and batch order across methods in its backend. Each run took 320 updates of 1,024 examples. The last 4,096 examples of each training split were held out. In total there were 60 runs in the main experiment and 48 in the control.

The table shows H1 → Lune. Each step includes forward, all gradients, norm and update. Methods rotate order over 40 synchronized eight-step windows. Timings are means of per-seed median milliseconds per step, after warmup and excluding data preparation, JIT compilation and validation. Ratios divide the two reported means before rounding. The p95 column is the mean of each run's 95th percentile total parameter gradient norm.

| Data and backend | ms/step | Ratio | p95 gradient | Accuracy | Top-8 H1 RMSE |
|---|---:|---:|---:|---:|---:|
| MNIST PyTorch | 4.722 → 2.587 | 1.83× | 0.824 → 0.830 | 96.96 → 97.05% | 0.02686 → 0.02533 |
| MNIST JAX | 9.543 → 0.180 | 52.94× | 0.820 → 0.832 | 96.96 → 97.05% | 0.02691 → 0.02530 |
| CIFAR-10 PyTorch | 3.895 → 2.480 | 1.57× | 1.578 → 1.614 | 51.46 → 51.87% | 0.01980 → 0.02092 |
| CIFAR-10 JAX | 7.711 → 0.213 | 36.15× | 1.584 → 1.615 | 51.61 → 51.27% | 0.01855 → 0.02017 |

The timings compare two objectives inside FlashTDA. They do not measure acceleration of the same persistence calculation or establish the 10–100× target against prior CPU libraries. PyTorch uses eager execution and JAX compiles a whole step, with adaptive pairing for H1. Contention was substantial. JAX CIFAR-10 H1 had a mean per-seed p95 of 20.18 ms. Lune ran at 0.213 ms in the main experiment and 0.309 ms in the control. Avoid comparing these numbers with idle runs or ranking backends.

For validation, giotto-ph computes H1 independently on RMS-normalized Euclidean distances for 64 held-out clouds. RMSE compares the eight largest sorted lifetimes in the input and hidden layers, padding with zeros. This statistic ignores where loops occur. Lune improved it relative to H1 for every MNIST seed and worsened it for every CIFAR-10 seed. The cycle weighting brought CIFAR-10 RMSE closer to H1 (0.01966 PyTorch and 0.01894 JAX) and did worse on MNIST (0.02785 and 0.02775).

### Does the witness test add value?

In the separate control study each cell shows **top-8 H1 RMSE / 5-neighbour overlap**. Lower error and higher overlap are desirable.

| Data and backend | Plain | Dense | Soft NN | Lune |
|---|---:|---:|---:|---:|
| MNIST PyTorch | 0.02786 / 63.1% | 0.02864 / 70.4% | 0.02412 / 69.0% | 0.02533 / 69.7% |
| MNIST JAX | 0.02790 / 63.1% | 0.02874 / 70.4% | 0.02429 / 69.0% | 0.02535 / 69.7% |
| CIFAR-10 PyTorch | 0.01959 / 46.5% | 0.02100 / 64.3% | 0.02093 / 59.2% | 0.02092 / 59.9% |
| CIFAR-10 JAX | 0.01970 / 46.4% | 0.02100 / 64.6% | 0.02005 / 59.2% | 0.02058 / 59.8% |

Lune retained slightly more neighbours and substantially more gradient alignment with H1 than Soft NN. Soft NN had the lowest lifetime error on MNIST. Plain had the lowest error in the CIFAR-10 control and Dense retained the most neighbours everywhere. The main and control runs repeat two methods, with some numerical variation in JAX. The evidence supports a choice of tradeoffs. It does not establish that witness selection is necessary for stability.

For the next test, match auxiliary gradient norms on a separate calibration split, then compare against Soft NN and Dense on larger encoders and a domain with known loops. Measure time to a fixed task score, clipping frequency and failure rates across longer runs. A hybrid worth testing is a local update most steps with periodic exact H1 corrections for long-lived loops. Its correction interval and performance remain untested.

## Reproduce

Use a CUDA build with both backends, NumPy, SciPy and giotto-ph. In a source checkout build the fatbins with `python scripts/build_kernels.py`. Set `DATA` to a directory containing `mnist/train-images-idx3-ubyte.gz`, `mnist/train-labels-idx1-ubyte.gz`, `cifar10/train_x.npy` (uint8 NHWC training images) and `cifar10/train_y.npy` (integer labels). The private intermediate NPZs contain images and features. They are excluded from the results.

```bash
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=build/lune
mkdir -p "$out"
for d in mnist cifar10; do
  python benchmarks/bench_lune.py "$DATA/$d" --prepare "$d" --out "$out/$d.npz"
  for b in torch jax; do
    python benchmarks/bench_bf16_classifier.py "$DATA/$d" --dataset "$d" --backend "$b" --cycles --out "$out/$d-$b.json"
    python benchmarks/bench_bf16_classifier.py "$DATA/$d" --dataset "$d" --backend "$b" --local --out "$out/control-$d-$b.json"
    python benchmarks/bench_lune.py "$out/$d.npz" --backend "$b" --out "$out/sens-$d-$b.json"
  done
done
python benchmarks/summarize_lune.py "$out" "$out/soft-lune.json"
python -m pytest -q tests/test_geometry.py tests/test_assessment.py tests/test_cuda_smoke.py
```
