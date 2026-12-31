# H1 feature matching in BF16 training

**The largest reliable algorithmic gain came from computing the H1 endpoint counts directly.** A separate matrix projection reduced the response to small perturbations while preserving much of the original gradient direction. Training quality depended on the dataset and metric. This report records the original benchmark prototype. The [library implementation and follow-up](promotion.md) add an on-device retry, a public H1 loss, weaker projection and refresh experiments.

The [earlier matrix derivation](matrix-gradient.md) gives the gradient formulas. This experiment tests them during training and adds a new GPU implementation of the discrete computation. The [raw measurements](../benchmarks/results/assessment/matrix-study.json) include every window and step. Compare methods within the same study, backend and dataset. All GPUs were shared.

## 1. Exact matrix backward pass and the discrete solver

The baseline uses both input and hidden H1 birth and death edges, with multiplicity. It averages squared disagreement of normalized squared distances over those observations. The input is frozen. Only the edge counts matter for this objective. A general persistence diagram, a loss on paired lifetimes or an objective that needs a specific cycle representative would require more information.

We tested four implementations in the same rotation. Entries are milliseconds per **whole training step**, including the classifier, gradient norm and momentum update. The ratio divides the first time by the fourth. The range covers the three individual seed ratios.

| Dataset and backend | Autodiff H1 | Matrix backward | Direct counts | Component pruning | Ratio and range |
|---|---:|---:|---:|---:|---:|
| MNIST PyTorch | 4.400 | 3.900 | 2.311 | 2.269 | 1.94× (1.91–1.99) |
| CIFAR-10 PyTorch | 4.334 | 3.751 | 2.495 | 2.340 | 1.85× (1.81–1.90) |
| MNIST JAX | 10.556 | 8.221 | 1.988 | 0.579 | 18.23× (15.44–23.13) |
| CIFAR-10 JAX | 8.828 | 8.727 | 0.879 | 0.567 | 15.57× (15.50–15.61) |

* **Matrix backward** scatters the library's selected edges into a histogram. A signed Laplacian multiplication and scale derivative give the first-order feature gradient. Ordinary PyTorch and JAX still differentiate the classifier.
* **Direct counts** uses a [single CUDA block per cloud](../flashtda/cuda/h1_counts.cu). It sorts the 2,016 edges by stable radix sort, builds earlier-neighbour masks, assigns binary labels to non-tree births and substitutes earlier labels using XOR. A binary elimination pivot increments two counts directly. The solver avoids padded pair arrays, a device-to-host size query and a separate scatter. PyTorch calls the shared object on its current stream. JAX calls the same implementation via [XLA FFI](../flashtda/cuda/h1_counts_ffi.cc).
* **Component pruning** keeps one witness per connected component of the earlier common neighbours. Adjacent witnesses give relations differing by earlier triangle boundaries. Following a path extends this argument to their entire component. The pivot step still checks independence between components. The direct-count control only prunes neighbours adjacent to the first witness.

The matrix and both direct-count paths produced identical recorded losses, gradient norms and failure counters at all 320 steps for each of 12 matched runs. They differ slightly from ordinary autodiff because summation and rounding change. The JAX baseline uses native adaptive H1 in JIT, while the new route uses a specialized CUDA kernel. Baseline JAX MNIST time ranged from 4.89 to 10.56 ms across different studies. Contention and implementation both matter. Avoid comparing across studies or extrapolating these ratios to idle systems.

**Limits in this study.** The original CUDA prototype accepts finite float32 distance matrices for exactly 64 points and complete filtrations. It retains the existing solver's lexicographic refinement of ties, including any zero-duration endpoint observations left by that convention. It supports 128 independent birth labels. Status 1 indicates capacity overflow and 2 indicates unresolved classes. Discard the result on any nonzero status. The training harness rejects the entire affected window. The [new implementation](promotion.md) retries on device. The original measurements predate this change.

## 2. Which update stabilizes the gradient?

We evaluated 60 different shuffled batches per dataset and backend on the same saved BF16 features. The unperturbed and noisy gradients use the same rule. We multiply hidden features by independent Gaussian factors of mean 1 and standard deviation 0.002 and round to BF16 again. Sensitivity is the median relative Frobenius change. A constant multiplier cancels. Cosine measures agreement with unperturbed ordinary H1. The table uses PyTorch. The CSV includes both backends.

| Update | MNIST change | Cosine | CIFAR-10 change | Cosine |
|---|---:|---:|---:|---:|
| H1 and exact matrix | 9.52% | 1.000 | 8.50% | 1.000 |
| Damped Gauss–Newton | 10.24% | .935 | 10.78% | .943 |
| Graph smoothing | 8.85% | .840 | 6.48% | .738 |
| Whitening | 9.78% | .912 | 10.39% | .850 |
| Spectral shrinkage | 10.68% | .901 | 5.87% | .901 |
| Projection, strength 1 | 6.00% | .952 | 4.94% | .961 |
| Projection, strength 10 | 1.55% | .793 | 1.24% | .845 |
| Equal blend | 5.09% | .930 | 3.02% | .911 |
| Reference edges only | 0.67% | .739 | 0.45% | .805 |

The [conditioning controls](../benchmarks/matrix_condition.py) use the earlier pilot settings. Gauss–Newton solves the damped residual-space system with λ equal to mean diagonal and a 192-edge capacity. Whitening uses unit relative damping. Graph smoothing and spectral shrinkage use strength 10. The [projection](../benchmarks/matrix_updates.py) preserves the component of each feature-gradient matrix parallel to the reference-edge gradient and divides the orthogonal part by 1 + strength. With zero reference direction it preserves the full gradient. Blend simply averages both gradients. The reference-only control drops hidden-space selections and changes the reported loss. Other modified directions are first-order training surrogates with the H1 forward value.

Projection at strength 1 kept about 81% and 86% of the original gradient norm. Blend kept 95% and 143%. Reference-only reached 199% on CIFAR-10. Small relative changes alone cannot establish the stability of parameter updates.

## 3. Training quality and caching

The following entries are held-out top-eight H1 lifetime RMSE, lower is better. Each column averages three seeds. We show both H1 controls because the filters and projections were run in separate rotations.

| Method | MNIST PyTorch | MNIST JAX | CIFAR-10 PyTorch | CIFAR-10 JAX |
|---|---:|---:|---:|---:|
| H1, conditioning study | 0.02686 | 0.02681 | 0.01980 | 0.01967 |
| Damped Gauss–Newton | 0.02819 | 0.02803 | 0.02150 | 0.02039 |
| Graph smoothing | 0.02816 | 0.02797 | 0.02045 | 0.02106 |
| Whitening | 0.02793 | 0.02794 | 0.02219 | 0.02118 |
| Shrinkage | 0.02921 | 0.02917 | 0.01834 | 0.01933 |
| Plain classifier | 0.02786 | 0.02777 | 0.01959 | 0.01978 |
| H1, reference study | 0.02686 | 0.02677 | 0.01980 | 0.01907 |
| Projection 1 | 0.02767 | 0.02757 | 0.01964 | 0.01927 |
| Projection 10 | 0.02805 | 0.02810 | 0.01951 | 0.01997 |
| Blend | 0.02730 | 0.02746 | 0.01935 | 0.01912 |
| Reference online | 0.02767 | 0.02792 | 0.01923 | 0.01972 |
| Reference cached | 0.02771 | 0.02774 | 0.01956 | 0.02003 |
| Full H1 every eighth step, cached otherwise | 0.02768 | 0.02776 | 0.01898 | 0.01799 |

On CIFAR-10 shrinkage reduced PyTorch lifetime RMSE but cut 5-neighbour overlap from 59.5% to 51.7%. On MNIST all four conditioning controls increased lifetime error. Projection 1 worsened MNIST lifetime error and gave mixed results on CIFAR-10. The cached schedule with full H1 every eighth step had the lowest CIFAR-10 lifetime error in both reference rotations. It remained worse than full H1 on MNIST. There is no consistent decrease in p95 total parameter gradient norms or evidence of a general accuracy gain.

**Cache cost.** The exact input batches are known ahead of time. A batched PyTorch CUDA preprocessor prepares their endpoint histograms for either trainer. Caching 320 steps uses 80 MiB of float32 counts per seed for the reference table. The harness also builds a separate random control in this setup. We charge the measured reference preprocessing once over the sequence. The refresh variant pays for the whole cache and recomputes both sides every eighth step. These are means including timing tails, in ms per step.

| Setting | Online H1 | Preprocessing | Cached including prep | Refresh including prep |
|---|---:|---:|---:|---:|
| MNIST PyTorch | 5.05 | 0.20 | 2.86 | 3.15 |
| CIFAR-10 PyTorch | 4.83 | 0.24 | 3.02 | 3.29 |
| MNIST JAX | 9.41 | 0.28 | 1.40 | 5.44 |
| CIFAR-10 JAX | 9.19 | 0.27 | 1.55 | 5.97 |

This works with fixed reference data and known cloud membership. Changing augmentation, feature extraction or sample membership invalidates the prepared weights.

## 4. Combining speed and regularization

These are full step times with the component kernel, including fresh input batches and momentum updates. PyTorch uses CUDA Graph replay with explicit staging copies for all rows, including the plain control. JAX uses JIT. This is a separate run from the eager PyTorch measurements. The projection and blend reuse the reference counts. The table reports ms per step.

| Method | MNIST PyTorch | MNIST JAX | CIFAR-10 PyTorch | CIFAR-10 JAX |
|---|---:|---:|---:|---:|
| Plain classifier | 0.483 | 0.160 | 0.513 | 0.135 |
| Full H1 | 1.578 | 0.585 | 1.621 | 0.439 |
| Projection 1 | 1.643 | 0.595 | 2.008 | 0.453 |
| Equal blend | 1.621 | 0.588 | 1.926 | 0.447 |
| Reference alone | 1.575 | 0.583 | 1.596 | 0.427 |

On PyTorch, the maximum absolute loss difference between the component method and autodiff was 1.49e-08. The largest relative BF16 gradient difference was 0.0090%. Projection reduced sensitivity in 120 of 120 paired batches. On JAX, the maximum absolute loss difference between the component method and autodiff was 2.24e-08. The largest relative BF16 gradient difference was 0.0082%. Projection reduced sensitivity in 120 of 120 paired batches. These batches overlap. Neither method consistently improves the training objective across datasets.

## 5. Cost against prior CPU implementations

Each measurement covers one H1 feature loss and gradient on GPU-resident BF16 inputs, with transfers, host work and synchronization included. There are two sets of 64-point clouds to process per step. A 128-cloud row means 256 filtrations and 8,192 aligned observations. The model, its optimizer, and initial placement are outside this timing. We rotate methods over 20 fresh batches after warmup. giotto-ph uses one thread per worker and a resident process pool with a shared host buffer. It returns generators to a GPU matrix pullback. PyTorch CUDA Graph timing includes copies into static buffers.

| Dataset and clouds | Serial ms | 12 workers ms | Original PyTorch ms | New eager ms | Graph ms | JIT ms | Pool / Graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| mnist 16 | 34.065 | 6.212 | 4.583 | 1.894 | 0.829 | 0.772 | 7.49× |
| mnist 128 | 226.385 | 28.729 | 5.712 | 1.809 | 1.075 | 0.973 | 26.73× |
| cifar10 16 | 23.066 | 5.029 | 3.271 | 1.580 | 0.875 | 0.786 | 5.75× |
| cifar10 128 | 176.085 | 24.753 | 5.085 | 2.274 | 1.390 | 1.087 | 17.80× |

The first CPU comparison uses PyTorch for normalized distances. For the direct JAX comparison below, giotto-ph receives the distances computed in JAX. This second rotation also checks every single histogram for equality and reports the maximum relative gradient difference. Distinct edge rankings can produce different valid answers even for very similar floating-point inputs.

| Dataset and clouds | JAX + 12 workers ms | JAX kernel ms | Ratio | Different histograms | Max gradient difference |
|---|---:|---:|---:|---:|---:|
| mnist 16 | 5.786 | 0.693 | 8.35× | 0 | 2.09e-05 |
| mnist 128 | 34.943 | 0.919 | 38.02× | 0 | 0 |
| cifar10 16 | 5.683 | 0.666 | 8.54× | 0 | 7.65e-06 |
| cifar10 128 | 28.291 | 1.009 | 28.05× | 0 | 0 |

## Numerical checks and scope

In the diagnostic with default JAX matrix precision, 243 out of 11,520 cloud histograms differed between PyTorch and JAX despite identical BF16 coordinates. When giotto-ph used the same JAX distances as the kernel, every histogram agreed. The largest cross-framework absolute distance difference was 0.00146. The training and replay scripts now explicitly request the highest JAX dot precision for the FP32 geometry products. The classifier still uses BF16 multiplies. Main results in this report use that change. The [original precision diagnostic](../benchmarks/results/assessment/matrix-precision.json) is kept separately. After the change, 0 of 11,520 cross-framework histograms differed. The largest distance discrepancy was 7.17e-06. The JAX kernel and giotto-ph disagreed on 0 histograms at identical distances. The maximum relative BF16 gradient error of either new PyTorch path against the pool was 0.

XLA logged a GPU timer warning during compilation of the final MNIST sensitivity replay. Treat that replay as a numerical check. Training and the CPU comparisons use separate synchronized clocks. On the corrected benchmark, 24 GPU-enabled tests passed, including the direct kernel against a strict-rank giotto-ph oracle, BF16 gradients, both backends' explicit small Jacobians and a capacity failure. The seven matrix tests passed on CPU on Python 3.12–3.15. Separate NVIDIA Compute Sanitizer runs on the two pruning variants reported zero memory errors, synchronization errors and races on a small stress batch. The final PyTorch graph and eager runs had identical recorded step metrics across all 24 corresponding trials for the four H1 variants.

The pilot covers only two image datasets and one small architecture. Different methods share a coefficient of 0.5 and can produce different gradient magnitudes. A matched-norm training study and a larger encoder would be needed to establish a general optimization benefit. Measured latency ratios are sensitive to contention. In particular, the CPU comparisons include a fixed amount of host coordination, so larger point counts or a different CPU implementation could move the crossover.

## Reproduce

Python 3.12, PyTorch 2.16.0+cu132, JAX 0.12.2, CUDA toolkit 12.9, giotto-ph 0.2.4, NumPy and SciPy. The H100s were shared. See [data preparation](soft-lune.md#reproduce) for the input layout. The optional benchmark shared object requires JAX headers, a CUDA toolkit and a C++17 compiler. It is built locally for the target GPU. Neither raw images nor cached representations are included.

```bash
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/build_kernels.py
ARCH=sm_90 bash benchmarks/build_h1_counts.sh
python -m pytest -q tests/test_h1_counts.py tests/test_matrix_gradient.py tests/test_assessment.py
out=build/matrix-study
mkdir -p "$out"
for d in mnist cifar10; do
  python benchmarks/bench_lune.py "$DATA/$d" --prepare "$d" --out "$out/$d.npz"
  for backend in torch jax; do
    for group in reference condition packed fast; do
      python benchmarks/bench_bf16_classifier.py "$DATA/$d" --dataset "$d" --backend "$backend" \
        --matrix "$group" --out "$out/$group-$d-$backend.json"
    done
    python benchmarks/bench_lune.py "$out/$d.npz" --backend "$backend" --matrix --out "$out/sens-$d-$backend.json"
  done
done
python benchmarks/bench_matrix_pool.py "$out/mnist.npz" "$out/cifar10.npz" --out "$out/pool.json"
python benchmarks/bench_matrix_jax_pool.py "$out/mnist.npz" "$out/cifar10.npz" --out "$out/jaxpool.json"
python benchmarks/summarize_matrix_study.py "$out" "$out/matrix-study"
```

Training used seeds 11, 29 and 47 with matched minibatches and initialization within each experiment. Each seed ran 320 steps of 1,024 examples with a 256–128 ReLU classifier, cross entropy, master FP32 weights and momentum SGD (0.04 learning rate, 0.9 momentum). Each group rotated method order across synchronized eight-step windows. Reported step medians are averages of per-seed medians, after warmup, excluding compilation, validation and initial data placement. The 312 trials include repeated controls and total 99,840 optimizer updates. The last 4,096 examples of each training split were held out. Independent giotto-ph validation compares the eight longest H1 lifetimes, sorted and zero-padded, on RMS-normalized Euclidean distances. Five-neighbour overlap measures preservation of the input neighbourhood. These are complementary summaries of geometry.
