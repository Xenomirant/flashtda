# Should we fuse the PyTorch feature loss?

For fixed shapes, the strongest candidate is loss-only CUDA Graph replay inside an eager model. For variable shapes, the staged CUDA implementation is worth investigating. This report describes the original [prototypes](../benchmarks/bench_endpoint_fusion.py). The [CUDA Graph modules](prepared.md) now ship in the preview wheel. Staged CUDA remains experimental.

## What was measured

Two shared H100s ran separate sweeps using PyTorch 2.16.0+cu132, BF16 features and FP32 working precision. Each sweep tested H1 at 64 points and H2 at 32 points on MNIST and CIFAR-10 features with 8, 16 and 128 groups. Each case used four warmup batches and 40 shuffled timed batches with rotating method order and CUDA synchronization. These are feature-loss and student-gradient timings. They exclude capture setup and the surrounding model. The 24 device and workload combinations yielded 960 measured batches.

| Comparison | Median speedup across cases | Range | Cases faster |
|---|---:|---:|---:|
| Staged CUDA vs public eager | 1.42× | 1.15–1.57× | 24/24 |
| Loss-only replay vs public eager | 1.96× | 1.27–4.33× | 24/24 |
| Staged CUDA vs public, both captured | 0.99× | 0.72–1.38× | 9/24 |

Each speedup divides the baseline median wall time by the candidate median for the same case. The replay wrapper also beat staged eager CUDA in all 24 cases. Contention varied during testing. These comparisons are independent of the [giotto-ph benchmarks](endpoint-kernels.md) and should not be multiplied into those ratios. [Raw timings and maximum errors](../benchmarks/results/assessment/endpoint-fusion.json) are available for both devices.

## Why split the work?

Both paths retain the existing H1 and H2 CUDA selectors, including retries. Preserving the reduction order in the distance calculation avoids changing edge ranks near ties. The scalar loss depends on total endpoint mass across all groups. Backward also receives an upstream multiplier from the training objective. These dependencies favor stages. A single kernel handling everything would have to coordinate between groups and still account for the later multiplier.

* **Staged CUDA** reuses centered features and the scale. A [CUDA kernel](../benchmarks/endpoint_fusion.cu) assembles symmetric residuals, row sums, radial corrections and loss statistics. A second kernel reduces the batch. Backward uses PyTorch batched matrix multiplication and a CUDA kernel for the remaining gradient terms and upstream scaling. Across the 960 batches the maximum absolute loss difference was 2.24e-8 and the largest relative L2 gradient difference was 0.00412% against public eager execution.
* **Loss-only replay** captures the public loss and its unit-weight FP32 student gradient. Each invocation copies the current features into fixed buffers and clones the outputs so a later replay cannot overwrite an outstanding gradient. Backward scales in FP32 before casting to BF16. Losses and BF16 gradients matched public eager execution exactly on every measured batch. The caller can run the rest of the model eagerly.

[Additional checks](../benchmarks/check_endpoint_fusion.py) covered delayed backward after two forwards, positive and negative upstream weights, a frozen reference, zero loss and wide retries. Compute Sanitizer memcheck reported zero errors for the three prototype kernels in this check.

## Scope and next steps

These prototypes assume a single device and stream, BF16 inputs, no projection and first-order derivatives. The replay wrapper requires a fixed shape and dedicated buffers. The [subsequent implementation](prepared.md) adds ownership and signature checks, eager fallback and measurements of setup time and retained memory. The benchmark does not assess JAX, higher derivatives, full training throughput or a fully fused distance and topology implementation.

## Reproduce

Use the same [classifier features and CUDA setup](endpoint-kernels.md#reproduction) as the endpoint comparison. Run from the project root on an H100 with nvcc available. The two input files should contain the x, y and dataset arrays.

```sh
mkdir -p build/fusion
export PYTHONPATH=.:benchmarks NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvcc -O3 -arch=sm_90 --fmad=false --shared -Xcompiler -fPIC \
  benchmarks/endpoint_fusion.cu -o build/fusion/kernels.so
python benchmarks/check_endpoint_fusion.py build/fusion/kernels.so
for gpu in 0 1; do
  CUDA_VISIBLE_DEVICES=$gpu python benchmarks/bench_endpoint_fusion.py \
    results/mnist.npz results/cifar10.npz --runs 40 \
    --library build/fusion/kernels.so --out build/fusion/device-$gpu.json
done
```
