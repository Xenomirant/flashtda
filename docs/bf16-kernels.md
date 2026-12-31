# BF16 H1 on changing feature batches

This run preceded a [follow-up with rotating baselines and classifier training](bf16-classifier.md).

These measurements used a **shared H100**. Other workloads were active, so use the paired
runs to evaluate the change. The [dedicated baseline study](bf16-performance.md) used
an earlier implementation. A new idle comparison against the CPU libraries is still needed
to establish the 10× target against the fastest multi-process baseline.

## Changing batches

Each step computed finite H1 persistence on 512 clouds of 64 points in 200 dimensions.
The loss summed the lifetimes and differentiated through resident BF16 features. Measurements
include synchronization. Compilation, initial placement, calibration and warmup were excluded.
All 105 batches came from the seed-118 MNIST activation stream described in the dedicated study.

| Run | Median ms | p95 ms |
|---|---:|---:|
| PyTorch general H1 solver | 15.04 | 18.41 |
| PyTorch block H1 solver | 3.12 | 3.59 |
| JAX adaptive JIT, measured separately | 4.28 | 5.11 |

Switching only the PyTorch solver gave **4.81×** by ratio of medians. Execution order
alternated between batches. Every loss and every BF16 input gradient matched exactly
between solvers. In another alternating run against a snapshot before the distance,
readout and kernel changes, medians were 11.53 and 2.70 ms. The spread between
runs illustrates the effect of sharing the machine.

JAX returned no residual overflow flags in 53,760 clouds. An independent GUDHI
check on the final batch used float64 lengths and rounded analytical gradients to
BF16. Maximum absolute errors in the per-cloud loss were 4.91e-6 for PyTorch and
6.08e-6 for JAX. Relative gradient L2 errors were 0.00294% and 0.00321%, respectively.

[Raw samples and error metrics](../benchmarks/results/assessment/bf16-shared.json)
include a kernel-only ablation. Starting with the same sorted edges, a serial
rank traversal within each block took 2.047 ms on a fixed 512-cloud batch. The
[parallel retraction and pruning algorithm](algorithms.md#small-cuda-clouds)
took 0.662 ms. The corresponding times for 32 clouds of Qwen embeddings were
2.668 and 1.178 ms. These measurements use CUDA events and exclude sorting,
distances and differentiation. The worst-case witness scan still scales cubically.
For 128 clouds of normalized Qwen features, 53 needed more than 64 births and
17 exceeded 128 after BF16 conversion. All fit the 192-birth capacity and
matched the general solver's endpoint indices.

## Using the kernels

PyTorch selects the block implementation automatically in `bars.cloud_bars(x, 1)`
and `bars.rips_bars(D, 1)` on CUDA for 3–64 points. A source checkout needs
`python scripts/build_kernels.py` with CUDA 12.8 or 12.9. The preview wheel
includes the kernels. The host reads the maximum number of births for output
sizing. If any cloud exceeds 192 births, the general solver recomputes that chunk.

For JAX, calibrate on representative clouds outside JIT and retain the plan for
the same point count. This example uses a batch mean.

```python
import jax
from flashtda.jax import adaptive, summaries

plan = adaptive.calibrate(sample)  # (batch, points, features)

def loss(x):
    bars, mask, failed = adaptive.cloud_bars(x, plan)
    return summaries.total_persistence(bars, mask).mean(), failed.any()

step = jax.jit(jax.value_and_grad(loss, has_aux=True))
(value, failed), gradient = step(features)
if bool(failed):
    raise RuntimeError("Reject the update and enlarge the retry bounds")
```

The first pass expands the early stopping rank by 25%. The second pass uses
all edge ranks. The current implementation counts candidates at each expanded
rank limit before applying the first and retry factors (1.25 and 2). Small clouds
reserve one label row per rank and one retained slot per candidate. Failed clouds run in groups of up to 16
with the final group padded. The number of groups is dynamic. Only indices
cross the retry loop. Differentiation reads the final endpoints once. Check
the flag even when the loss is finite, since unresolved clouds are masked.
For a compiled training loop, condition the optimizer update on that flag inside JIT.

## Wide embeddings and ties

The wide BF16 path preserves lengths around 1e-35 whose squares underflow in
float32. It also combines the gradients at both endpoints in float32 before
rounding back to BF16. With contiguous Qwen2.5-7B-Instruct token IDs, one zero-length
bar explains the remaining difference between two reference conventions.
The default includes the derivative of the selected pair at equal endpoints.
For a loss that ignores such bars, use
`summaries.total_persistence(bars, mask, positive_only=True)` in either framework.
This changes the derivative at the tie. It does not resolve all possible ambiguity
in a filtration with equal edge weights.

On 32 and 128 clouds of 64 tokens, relative gradient errors were below 0.0025%
on PyTorch, eager JAX and adaptive JAX when each convention was matched to its
reference. For the default this uses stable FP32 ranks in GUDHI. For positive
lifetimes this uses GUDHI on the float64 distances. Comparing the default
directly with the latter instead gave 2.71% and 1.85% respectively.
The [precision contract](contract.md) describes remaining cancellation and underflow risks.

## Reproduction

Use the environment and feature cache in the [dedicated study](bf16-performance.md).
The first command compares both PyTorch solvers and checks all outputs. The second
runs adaptive JAX with the same batches.

```bash
python benchmarks/bench_bf16_stream.py "$source_file" --holdout --route torch --compare-general
python benchmarks/bench_bf16_stream.py "$source_file" --holdout --route jax-adaptive
```

Check the CUDA implementation with `tests/test_compiled.py -k small_h1` under
pytest. The boundary tests cover one, two and three words and the fallback.
`tests/test_wide_scale.py` covers tiny lengths, gradients of scaled losses and
both tie conventions. `tests/test_adaptive_jax.py` forces multiple retry groups,
a partial last group and residual failure.
