# H1 feature matching in BF16 training

**Historical measurements.** The [updated H1 and H2 guide](endpoint-kernels.md)
covers the current implementations, including H2 recovery. The timings and
capacity limits below apply to the earlier promotion preview.

Use `geometry.h1_loss` to match the geometry of a frozen reference batch and trainable features. It selects the birth and death edges of finite H1 bars from **both** clouds and measures disagreement on those edges. The CUDA path targets groups of 64 examples. A projection experiment and a separate H2 prototype are described below.

## Using the loss

```python
from flashtda.torch.geometry import h1_loss

# reference and hidden have corresponding examples in the same order.
x = reference.reshape(-1, 64, reference.shape[-1])
z = hidden.reshape(-1, 64, hidden.shape[-1])
aux = h1_loss(x, z)
loss = task_loss + weight * aux
loss.backward()
```

```python
import jax
from flashtda.jax.geometry import h1_loss

@jax.jit
def penalty(reference, hidden):
    return h1_loss(reference, hidden, kernel="cuda")

value, gradient = jax.value_and_grad(penalty, argnums=1)(x, z)
```

Pass finite aligned (batch, points, features) floating arrays with 3–64 points. Widths can differ. The reference is frozen. Only first derivatives in the student are supported. Pass `projection=0.25` to opt into a surrogate update. Leave it at zero for the ordinary derivative with fixed endpoint selections. Keep both keyword arguments static under JAX JIT.

* The PyTorch wheel carries the [CUDA implementation](../flashtda/cuda/h1_counts.cu) as a fatbin. From source, `python scripts/build_kernels.py` builds all PyTorch kernels. For CUDA graph replay, warm up on the target stream and capture fixed shapes.
* For JAX on NVIDIA, use a [matching add-on](deployment.md) or install JAX and run `python -m flashtda.build_histogram` with nvcc and a C++17 compiler. This builds a local shared object for the visible GPU architecture and installed jaxlib. Rerun after changing GPU architecture, JAX environments or kernel source. The build supports NVCC, CXX and ARCH overrides. It also builds a standalone PyTorch version for source checkouts.
* `kernel="auto"` selects the accelerator on 64-point FP32 working matrices, including BF16 and FP16 inputs, when built and available. `kernel="cuda"` requires it. `kernel="native"` uses the backend's general pairing solver. This is also the fallback for CPU, other supported sizes and FP64. The JAX fallback uses conservative static bounds and can be memory intensive. The general diagram APIs remain unchanged.

## What is exact

Center the clouds independently. Divide each squared distance matrix by twice the mean squared centered norm plus 1e-8, giving A and B. Let W count each birth and death edge selected in either space, including repeated endpoints. The loss is the sum of W times (B − A)² divided by the total count. Empty selections give zero. Ties follow the library's stable lexicographic refinement. This can include observations with zero lifetime at the unrefined scale. A different tie convention or floating-point edge order can change the selected gradient.

The [first-order derivative](../flashtda/_endpoint.py) uses a signed Laplacian product and the derivative of the normalization. The [original study](matrix-study.md) details the component pruning and matrix derivation. The new solver retries clouds with more than 128 independent births on device. A separate block reuses about 1 MiB across all retries in a batch and reduces up to 2,016 bits per label. This keeps the common path free of a host synchronization. A batch full of overflows can serialize. An inconsistent unresolved result propagates NaN. Neither the direct histogram nor its derivative provides a general persistence diagram.

## Measured speedups

Times below are medians in milliseconds for the **feature loss and BF16 feature gradient**. Each baseline normalizes the same GPU features, transfers the distance matrices to a resident 12-process giotto-ph pool, and uses the selected edges for a GPU matrix backward pass. Each method saw the same 20 shuffled batches after four warmups. Timings include synchronization and graph input staging. All runs used shared H100s, PyTorch 2.16.0+cu132 and JAX 0.12.2. Contention varied. These ratios do not measure full model training throughput.

| Dimension and dataset | Clouds | CPU pool | Torch eager | Torch graph | JAX JIT | Graph / JIT speedup |
|---|---:|---:|---:|---:|---:|---:|
| H1 MNIST | 16 | 5.83 | 1.65 | 0.78 | 0.69 | 7.5× / 8.5× |
| H1 CIFAR-10 | 16 | 4.97 | 1.70 | 0.62 | 0.58 | 8.0× / 8.5× |
| H1 MNIST | 128 | 29.25 | 2.35 | 0.84 | 0.77 | 35.0× / 37.9× |
| H1 CIFAR-10 | 128 | 23.56 | 2.72 | 1.60 | 1.14 | 14.7× / 20.6× |
| H2 MNIST | 16 | 6.53 | 1.26 | 0.82 | 0.89 | 8.0× / 7.3× |
| H2 CIFAR-10 | 16 | 6.30 | 1.39 | 0.84 | 0.92 | 7.5× / 6.8× |
| H2 MNIST | 128 | 32.79 | 1.64 | 1.37 | 2.35 | 23.9× / 13.9× |
| H2 CIFAR-10 | 128 | 30.22 | 2.22 | 1.22 | 1.30 | 24.7× / 23.3× |

H1 uses 64 points and H2 uses 32. At 128 clouds the compiled paths cleared 10× for both datasets. At 16 clouds none did. Eager PyTorch H1 reached 8.7× on CIFAR-10 at 128 clouds. The PyTorch feature values and BF16 gradients agreed exactly with the pool on these samples. JAX's largest absolute loss discrepancies were 2.24e-8 for H1 and 3.58e-7 for H2. Maximum relative gradient discrepancies were 9.79e-5 and 1.48e-4. The CPU comparison uses PyTorch distances. Backends can differ slightly in FP32 arithmetic.

### H2 feasibility

The original prototype, since [updated and promoted](../flashtda/cuda/h2_counts.cu), follows the [H2 forest construction](../flashtda/torch/h2.py). It stores one 64-bit label per triangle in shared memory, addresses triangles by combinatorial rank, identifies cone vertices in parallel and reduces non-tree tetrahedron relations in filtration order. H1 deaths consume label capacity too. The current limit is 64 critical triangles. Every nonzero status invalidates that result.

No feature benchmark exceeded this bound. On the 128-cloud stress set, both backends matched strict-rank giotto-ph on all 95 accepted clouds, including an octahedron. One tripartite graph and all 32 unstructured dissimilarity matrices overflowed. The new implementation recovers those cases on device. The feature benchmark checks H2's loss and gradient only. The classifier experiments use H1.

## How much projection helps

For each cloud, let G be the full gradient and P its projection onto the gradient obtained from reference edges alone. The experimental rule returns P + (G − P)/(1 + strength). A zero reference gradient leaves G unchanged. It preserves the forward value. It changes the training direction, so finite differences of that value only check the unregularized derivative.

We perturbed held-out hidden features with independent multiplicative Gaussian noise of standard deviation 0.002 and rounded to BF16 again. The table shows median relative gradient change over 60 shuffles and cosine with unperturbed ordinary H1. PyTorch and JAX agreed to the displayed precision within 0.01 percentage point.

| Strength | MNIST change | MNIST cosine | CIFAR-10 change | CIFAR-10 cosine |
|---|---:|---:|---:|---:|
| 0 | 9.52% | 1.000 | 8.50% | 1.000 |
| 0.1 | 9.02% | .999 | 7.91% | .999 |
| 0.25 | 8.35% | .994 | 7.15% | .995 |
| 0.5 | 7.40% | .981 | 6.20% | .984 |
| 1 | 6.00% | .952 | 4.94% | .961 |

Strength 0.25 retained 91.5% and 93.5% of the original feature-gradient norm. It lowered sensitivity by about 12% and 16% respectively. The training results below give reasons to keep it opt-in. Total parameter gradient norms and classification accuracy showed no consistent improvement.

## Training and refresh

The two classifier studies comprise 192 runs with matched initialization and batches, three seeds, 320 momentum SGD steps per run, a 1,024-example batch and geometry weight 0.5. We held out the last 4,096 training examples. Validation compares the eight longest H1 lifetimes using giotto-ph and measures five-neighbour overlap. Smaller lifetime RMSE and larger overlap are better. These are short experiments on two image datasets. Small differences between seed means can change across compilations, particularly in JAX.

The reference is the fixed input. With known batches we can precompute its endpoint counts once per batch. The refresh decision is **when to add student endpoints**. Every step still recomputes current feature distances. These experiments do not address a moving teacher or changing augmentations. A cache must match the exact reference values and point groups. It holds 80 MiB of FP32 counts for the 320-step schedule. Timing includes one preprocessing pass amortized over those steps.

* **Full** recomputes both spaces online. **Fixed** uses cached reference endpoints only. **Periodic** adds all 16 student clouds every eighth step. **Uniform** adds the first two clouds from each randomly shuffled batch.
* **Adaptive** adds the two clouds with greatest mean squared disagreement on reference endpoints. This costs one student solve launch each step. The same number of clouds in the periodic schedule required one launch every eight steps. The sparse schedules include selected endpoints with their original multiplicity, so they change the objective.
* **Drift** uses the previous two windows of eight steps. It compares the mean reference-only error of the last three steps of each. A relative change of at least 5% requests two refreshes in the next window, otherwise zero. A running budget keeps it within one refresh of periodic and closes at exactly 40 full launches. No future student features are inspected. Decisions use the existing synchronized window statistics.

### Projection and cloud selection

Entries give mean H1 lifetime RMSE across seeds. The forward and gradient timing above is independent of these complete training runs.

| Dataset and backend | Full | Projection 0.25 | Fixed | Periodic | Uniform | Adaptive |
|---|---:|---:|---:|---:|---:|---:|
| MNIST Torch | .02676 | .02733 | .02767 | .02766 | .02766 | .02770 |
| MNIST JAX | .02675 | .02734 | .02777 | .02771 | .02758 | .02766 |
| CIFAR-10 Torch | .02003 | .01953 | .01923 | .01888 | .01943 | .01991 |
| CIFAR-10 JAX | .01997 | .01937 | .01953 | .01946 | .01990 | .01980 |

On MNIST full H1 preserved the longest lifetimes best. On CIFAR-10 periodic refresh improved on full H1 and scored about 61% five-neighbour overlap, compared with 59% for full H1 and 46% for the plain classifier. In this study, full H1 cost 0.61–1.09 ms per training step versus 0.18–0.33 ms for plain training. Periodic refresh including preparation cost 0.33–1.01 ms. Distortion-based selection cost 0.72–1.35 ms. Sharing the same cloud budget did not make the methods equally fast.

### Whole-step drift control

This second experiment reran the controls with the same seeds. Times are arithmetic means in ms per complete optimizer step, including reference preparation where used. JAX used JIT and PyTorch used CUDA Graph replay.

| Dataset and backend | Full ms | Periodic ms | Drift ms | Periodic RMSE | Drift RMSE |
|---|---:|---:|---:|---:|---:|
| MNIST Torch | .934 | .651 | .655 | .02766 | .02765 |
| MNIST JAX | .575 | .271 | .279 | .02767 | .02765 |
| CIFAR-10 Torch | .982 | .894 | .865 | .01888 | .01850 |
| CIFAR-10 JAX | .450 | .278 | .276 | .01862 | .01944 |

Drift moved refreshes between windows but showed no consistent advantage over periodic. The CIFAR-10 RMSE result even changed direction between backends. For fixed batches on a limited budget, start with periodic refresh. For a fully symmetric edge selection use full H1. Scheduling remains in the benchmark harness.

## Reproduction

[All timings, metrics and histories](../benchmarks/results/assessment/promotion.json) and the [summary CSV](../benchmarks/results/assessment/promotion.csv) accompany the code. The two training studies and the CPU comparisons ran separately. Within each study the order rotates. Keep CPU BLAS libraries at one thread per worker. The H2 build uses the CUDA toolkit, C++17 and JAX headers.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 PYTHONPATH=.
python scripts/build_kernels.py
python -m flashtda.build_histogram
python -m pytest -q tests/test_endpoint*.py tests/test_h1_counts.py tests/test_h2_counts.py
mkdir -p results
for data in mnist cifar10; do
  python benchmarks/bench_lune.py "$DATA/$data" --prepare "$data" --out "results/$data.npz"
  for backend in torch jax; do
    key="$data-$backend"
    python benchmarks/bench_lune.py "results/$data.npz" --promotion --backend "$backend" --out "results/noise-$key.json"
    for study in promotion window; do
      prefix=""
      if [ "$study" = window ]; then prefix=window-; fi
      python benchmarks/bench_bf16_classifier.py "$DATA/$data" --dataset "$data" --backend "$backend" \
        --matrix "$study" --out "results/$prefix$key.json"
    done
  done
done
python benchmarks/bench_matrix_pool.py results/mnist.npz results/cifar10.npz --dim 1 --out results/shipped.json
python benchmarks/bench_matrix_pool.py results/mnist.npz results/cifar10.npz --dim 2 --out results/pool2.json
python benchmarks/summarize_promotion.py results --out results/promotion
```

Set DATA to a directory containing the MNIST and CIFAR-10 training files expected by [the classifier](../benchmarks/bench_bf16_classifier.py). The supplied runs reuse the saved plain-classifier features from the [earlier study](matrix-study.md). Recreating these features can introduce run-to-run variation.
