# Research preview and stress test guide

Start with a small input on the device and backend you plan to use. For BF16 feature
matching, run the [quick start](../README.md#quick-start) and compare your timings with
the [H1 and H2 benchmarks](endpoint-kernels.md). The [engineering review](review.md)
covers measured configurations, exceptions and outstanding checks across the library.

## Install and identify your execution path

Use a clean environment. From a checkout of this revision, install both backends for the
full assessment. In a PyTorch-only or JAX-only environment, select the corresponding extra
and run the native examples below. For an NVIDIA installation select GPU-enabled builds
of both frameworks compatible with the host driver.

Download the [release assets](deployment.md#install-from-github) into `dist/`, verify them and use the wheel. This local build shares the package version 0.1.0 with the checkout.
Record the wheel hash in reports. The isolated check verifies the installed copy.

```sh
(cd dist && sha256sum -c SHA256SUMS)
python -m pip install 'dist/flashtda-0.1.0-py3-none-any.whl[torch,jax,test]' cripser
python -I tests/check_install.py torch,jax
```

For development from source, use the editable installation.

```sh
python -m pip install -e '.[torch,jax,test]'
python -m pip install cripser
python -c 'import torch, jax; print(torch.__version__, torch.cuda.is_available(), jax.__version__, jax.devices())'
```

For PyTorch, the preview wheel contains compiled CUDA modules. To build them from
source with CUDA 12.9 and PyTorch installed, run `python scripts/build_kernels.py`
in the checkout. To check CUDA on a wheel, run
`python -I -m pytest -q -rs tests/test_cuda_smoke.py` from the checkout with the wheel
installed. Check that a test ran. A skip leaves the compiled path unverified.

For JAX, install a [matching Linux wheel](deployment.md) or build the H1 and H2 feature loss kernels with `nvcc` and a C++17 compiler.
Run `python -I -m flashtda.build_histogram` for the installed wheel or
`python -m flashtda.build_histogram` in a source checkout. Rebuild after changing
the GPU architecture, kernel sources or `jaxlib`. Use `kernel="cuda"` in the loss
to confirm the accelerator is active.

When using both frameworks, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before Python starts
to leave memory for PyTorch. If an import fails inside PyTorch before loading FlashTDA,
check whether LD_LIBRARY_PATH points to another installation of libtorch.

## First result

The four corners of a unit square have one positive H1 interval, from 1 to √2.
At ties, compare positive intervals after masking. Different zero-length intervals can be valid.

```python
import torch
from flashtda.torch import bars
x = torch.tensor([[[0., 0.], [0., 1.], [1., 1.], [1., 0.]]], requires_grad=True)
v, m = bars.cloud_bars(x)
length = (v[..., 1] - v[..., 0])[m].sum()
length.backward()
assert abs(length.item() - (2**0.5 - 1)) < 1e-6 and torch.isfinite(x.grad).all()
```

```python
import jax
import jax.numpy as jnp
from flashtda.jax import bounds, distances, static
x = jnp.array([[0., 0.], [0., 1.], [1., 1.], [1., 0.]])
limits = bounds.calibrate(distances.pairwise_distances(x)[None], dim=1)
def loss(c):
    v, m, overflow = static.cloud_bars(c, 1, **limits)
    return jnp.where(m, v[:, 1] - v[:, 0], 0.).sum(), overflow
(value, overflow), grad = jax.jit(jax.value_and_grad(loss, has_aux=True))(x)
if bool(overflow):
    raise RuntimeError("Discard the result and recalibrate on the current input")
assert abs(float(value) - (2**0.5 - 1)) < 1e-6 and jnp.isfinite(grad).all()
```

## Reproduce a workload

`python benchmarks/workflows.py --device cpu` runs six examples with both frameworks.
Select a single case with `--case`, increase its size with `--large` or run an individual
backend with `--backend torch` or `--backend jax`. The JAX embedding and attention cases
work without PyTorch. The four other JAX examples deliberately use PyTorch pairing.

| Case | Task | What to check |
|---|---|---|
| embedding | RTD-Lite on paired embeddings | Preserve row correspondence and avoid mixing normalization settings |
| geometry | Sparse Rips H1 on a noisy ring | Use a metric. Record eps and any reused rounds. Treat NotSparse as a capacity warning |
| attention | Top-8 graph of a symmetric dissimilarity | Compare the certificate and count of H1 pairs dying strictly below it. Analysis only |
| image | Betti matching of noisy labels | Verify the filtration, relative frame and essential term |
| volume | 3-D matching on an anisotropic batch | Track peak allocated and reserved memory separately |
| field | V-construction H1 of a toroidal scalar field | Check the tunnel interval and the vertex convention |

All training cases recompute pairs after each input update. The two-backend comparison
checks initial values and gradients at the same input. Repeated updates check finiteness
independently because trajectories can separate at ties. Warm timings include pairing
and differentiation. The update and validation are outside these timings.
GPU memory samples in the JSON are per framework allocator, so a bridge may use more memory
than the JAX value alone suggests. For a sustained run use a fresh process.

```sh
python benchmarks/workflows.py --device cuda --large --runs 20 --steps 100 --out workloads.json
```

## Automated checks

The Linux runner uses fresh subprocesses, time limits and a new output directory per run.
Both frameworks are required. Use a writable cache directory for any optional CuPy installation.
Run the profiles separately, with no other heavy workloads during resource measurements.

```sh
python benchmarks/assess.py smoke --out build/smoke
python benchmarks/assess.py extended --device cpu --out build/cpu
python benchmarks/assess.py extended --device cuda --out build/gpu
python benchmarks/assess.py overnight --device cuda --seed 101 --out build/soak
```

- Smoke checks the harness, exhaustive small graphs, reduction boundaries and workflows.
- Extended includes the full tests, 32 randomized seeds, both 320-cloud Ripser runs,
  and 90 seconds of cubical comparisons. GPU checks add Compute Sanitizer and the
  isolated wide-cloud reproducer. A failing compiler child makes the profile fail.
- Overnight uses 512 seeds, an hour of cubical comparisons and 500 large input updates.
- Inspect `report.json` and logs, especially skipped tests, exit signals and timeouts.
  A single GPU cannot exercise inter-device handoffs. Set `FLASH_SEED` and `FLASH_SEEDS=1`
  for a single adversarial seed. Replay a cubical failure with its seed and a long enough
  duration to reach its recorded batch number.

For performance, start with an empty run name per revision. Supply the datasets and
cache described in [the benchmark guide](../benchmarks/README.md). Record the revision,
driver, device, framework versions, CPU allocation, seed and any foreign processes.
Use an exclusive GPU with quiet CPUs. Repeat the complete run on equivalent hardware.

```sh
MATRIX_NAME=candidate python benchmarks/matrix.py
MATRIX_NAME=repeat python benchmarks/matrix.py
python benchmarks/compare.py --strict fa0c210 candidate
python benchmarks/compare.py --strict candidate repeat
```

The strict comparison checks coverage, flags invalid or copied cells, and tests aggregate
agreement. A passing aggregate check still needs the independent diagram tests. Use
`MATRIX_ISOLATE=1` and a new name to give each degree a separate process when investigating
failures. Run `python benchmarks/check_wide_jax.py` with the default bfloat16 and again
with `--dtype float16`. Each command checks eager and compiled native JAX in H0–H2.
Compare to `--order differences` if the Gram route fails. For compiler diagnosis only,
`--worker product` runs the original JAX-only product and can crash its Python process.

## BF16 feature loss

See the [dedicated H100 results and changing-batch commands](bf16-performance.md)
for the adoption target, parallel CPU comparison and JAX capacity tests.

Measure the cost of adding a topological loss at a feature layer. Save a batch
of finite features as a float32 NumPy array of shape (clouds, points, features).
Use the same file and GPU for each route. Start with small clouds so the GUDHI
reference can explicitly build triangles. The review used the matrix cache file
`cloud_mnist-activations_batch_128_x_64.npy`. The raw features are not distributed.

```sh
python -m pip install torch-topological giotto-ph gudhi scipy ml-dtypes
export XLA_PYTHON_CLIENT_PREALLOCATE=false
features=features.npy
out=$(mktemp -d)
for route in torch jax jax-jit giotto-ph torch-topological; do
  case "$route" in
    giotto-ph|torch-topological) set -- --direct ;;
    *) set -- ;;
  esac
  python benchmarks/bench_bf16_training.py --features "$features" --route "$route" \
    --runs 30 --save "$out/$route.npz" "$@" > "$out/$route.json" || exit 1
done
python benchmarks/check_bf16_training.py --features "$features" "$out"/*.npz
```

Each timed step starts with BF16 features on the device, sums H1 lifetimes and
differentiates through the features. Transfers needed for CPU pairing count.
Initial placement, compilation, calibration on this batch and one warmup are
excluded. For changing batches, calibrate on representative data and check overflow
on every step. The benchmark excludes the model and optimizer.

Both comparison routes use giotto-ph with one thread per cloud by default.
The torch-topological layer processes individual clouds. The giotto-ph route
batches the transfers and differentiable gathers. `--direct` gives both a batched
float32 distance calculation without a matrix product. Also run without that flag
to test default behavior, recording TF32 settings. Compare only routes with
acceptable per-cloud losses and gradients. The reference differentiates the
selected GUDHI edges in float64 and rounds the final gradient to BF16. Check for
ties before interpreting disagreement. Measure multiple batches on a quiet machine
and report medians and tails against each baseline separately. A speedup of the
loss alone does not establish improved model stability or geometry preservation.

## Reporting a failure

Share the smallest synthetic reproduction and sanitized logs. Include the installed
revision or wheel hash, Python and backend versions, driver and GPU, command and seed,
shape, dtype, device, route, degree, threshold, construction, static bounds, actual
overflow flag, expected result and observed result. For resource failures add the last
successful size, elapsed time and memory. Remove private inputs, access tokens, local
paths and machine identifiers. Do not attach model weights or patient data.
