# PyTorch on Ascend

FlashTDA ships Triton-Ascend source in its main wheel and source distribution. The compatible
Ascend runtime compiles the kernels on their first call. The verified ModelMate environment
uses an Ascend 910C on Atlas A3 (`Ascend910_9382`, listed as `ASCEND_910A3` by ModelMate),
Linux ARM64, CANN 8.3.RC1, Python 3.12, PyTorch 2.7.1,
`torch_npu` 2.7.1.post8 and Triton-Ascend 3.2.2.

Huawei identifies the Atlas 900 A3 platform with its 910C rollout, and the Triton-Ascend
hardware table identifies `Ascend910_9382` as Atlas A3. The first-generation 910A is a separate
target. ModelMate exposes Atlas A3 flavors, and upstream Triton-Ascend lists Atlas A2, A3
and Ascend 950 as supported families. First-generation 910A kernels are outside this release's
verified scope. [Huawei Atlas 900 A3 announcement](https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech) ·
[Triton-Ascend hardware identifiers](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/FAQ.md)

## Installation

Start with CANN and matching builds of PyTorch, `torch_npu` and Triton-Ascend. Follow the
[Triton-Ascend installation guide](https://github.com/Ascend/triton-ascend/blob/main/docs/en/installation_guide.md)
for your CANN version. Activate the Ascend environment and install the FlashTDA wheel without
re-resolving the vendor PyTorch stack.

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install --no-deps dist/flashtda-*.whl
```

```python
import torch
import torch_npu
from flashtda.torch import bars

points = torch.randn(8, 64, 16, device="npu", requires_grad=True)
diagram, valid = bars.cloud_bars(points, dim=1)
lifetime = ((diagram[..., 1] - diagram[..., 0]) * valid).sum()
lifetime.backward()
```

On Ascend with Triton-Ascend installed, FlashTDA uses a fused squared-difference reduction
for point-cloud ordering with 1–128 coordinates and a fused rank-table search for H1 lune
witnesses and candidate generators for 3–1,024 points. The distance kernel computes in FP32,
including when the input is FP16 or BF16. Explicit orders and hard cutoffs use ordinary
PyTorch distance ordering. Barcode values and gradients
are computed from the selected edges through PyTorch. H0 spanning trees, H1 reduction and H2
pairing still use PyTorch operations. Some operations in the tested `torch_npu` release fall back
to the host. The specialized CUDA loss kernels and the JAX backend are outside Ascend coverage.

## Verify and benchmark

Run from the source checkout with the same Ascend environment. The tests check the kernels
against tensor references and compare barcode values, masks and gradients with CPU.
The benchmark checks parity before comparing synchronized wall times against both kernels
disabled in FlashTDA on the same NPU. Compilation and warm-up are outside the timed samples.

```sh
python -m pytest -q tests/test_npu.py
python -m benchmarks.bench_npu --cann 8.3.RC1 --output /tmp/ascend-910c.json
```

For the independent library comparison, install Ripser and run the matched endpoint-loss benchmark.

```sh
python -m pip install ripser==0.7.1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmarks.bench_npu_libraries \
  --cann 8.3.RC1 --cpu "HiSilicon ARM64 host" --output /tmp/ascend-910c-library.json
```

The GitHub release attaches the measured JSON as `npu-benchmark.json` with its checksum.

## ModelMate results

Wholly synchronized median wall time over 10 samples after 3 warm-ups, on one 910C device.
Shapes are (batch, points, coordinates). Distance inputs are Gaussian FP32 clouds. H1 inputs
are noisy circles in FP32. The H1 measurement includes barcode construction and the gradient
of the total lifetime of its valid bars.

| Operation | Shape | PyTorch tensor path (ms) | With Triton-Ascend (ms) | Speedup |
|---|---|---:|---:|---:|
| Distance ordering | 32 × 32 × 16 | 0.312 | 0.144 | 2.17× |
| Distance ordering | 128 × 64 × 16 | 0.288 | 0.293 | 0.98× |
| Distance ordering | 32 × 128 × 16 | 0.297 | 0.192 | 1.55× |
| Distance ordering | 1 × 512 × 16 | 0.247 | 0.154 | 1.61× |
| Distance ordering | 1 × 1024 × 64 | 1.166 | 0.280 | 4.16× |
| H1 forward + backward | 8 × 32 × 3 | 39.677 | 28.045 | 1.41× |
| H1 forward + backward | 32 × 64 × 3 | 107.062 | 74.757 | 1.43× |
| H1 forward + backward | 1 × 128 × 3 | 278.652 | 264.384 | 1.05× |
| H1 forward + backward | 1 × 256 × 3 | 1224.049 | 1186.747 | 1.03× |

For 1,024 points in 64 dimensions, the distance kernel reduced peak additional PyTorch allocations
from 512 MiB to 4 MiB. For H1 on a single 256-point circle, the accelerated path used 461 MiB
against 293 MiB for the tensor path. These allocation counts exclude memory outside PyTorch’s allocator.

## Library comparison

Both paths compute the BF16 H1 endpoint loss and student gradient for paired synthetic clouds.
The Ripser 0.7.1 baseline computes persistence on the ModelMate HiSilicon ARM64 host with one
worker. Both paths use the 910C for the shared distance, loss, and gradient calculations. Ripser's
time includes copying the distances to the host, recovering the endpoints, and copying the
endpoint counts back. Each row is the median of 12 synchronized samples after four warm-ups,
with the execution order alternating. Loss and gradient agreed elementwise on all three inputs
before timing.

| Clouds | Points × coordinates | Ripser CPU pairing (ms) | FlashTDA 910C (ms) | Ripser time / FlashTDA time |
|---:|---:|---:|---:|---:|
| 8 | 64 × 16 | 23.63 | 65.96 | 0.36× |
| 32 | 64 × 16 | 88.58 | 91.98 | 0.96× |
| 128 | 64 × 16 | 349.89 | 156.94 | 2.23× |

Ripser is faster for the two smaller batches. At 128 clouds, FlashTDA is 2.23× faster. This
comparison uses synthetic inputs and one CPU worker. The H100 figures use BF16 MNIST features,
a different CPU baseline, and 12 workers. See the [H100 library benchmark](library-comparison.md#gpu-comparison)
for that setup.

[Raw benchmark measurements and runtime versions](../benchmarks/results/ascend-910c.json)
