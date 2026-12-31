# CUDA Graph replay for H1 and H2 in eager PyTorch training

Use `H1Loss(cuda_graph=True)` for repeated groups of 64 points or `H2Loss(cuda_graph=True)` for groups of 32. Only the loss runs in a CUDA Graph. The rest of the training loop can use ordinary PyTorch, autocast and the optimizer of your choice. The [preview wheel](../README.md#quick-start) supplies the CUDA kernels.

## Training example

Create the module once and reuse it. The reference and student features can change at every step. Their feature widths can differ.

```python
import torch
from flashtda.torch.geometry import H1Loss

student = torch.nn.Linear(768, 128, device="cuda")
optimizer = torch.optim.AdamW(student.parameters())
penalty = H1Loss(cuda_graph=True)

def train_step(reference, target, weight):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = student(reference)
        task = torch.nn.functional.mse_loss(hidden, target)
        geometry = penalty(reference, hidden)
        loss = task + weight * geometry
    loss.backward()
    optimizer.step()
    return task.detach(), geometry.detach()
```

The [feature loss](endpoint-kernels.md) freezes the reference and supports first-order student gradients. Graph replay keeps the derivative in FP32 until it receives the upstream gradient. This allows the loss weight to change every step. Each forward saves its own gradient, so another forward can run before backward. Multiple outstanding forwards each retain one extra FP32 tensor shaped like the student features.

## Choosing when to capture

* The module defaults to `cuda_graph=False`. With `cuda_graph=True`, the first eligible training call captures one graph. To make setup explicit, use `penalty.capture(example_reference, example_student)` before training. Match the shapes and dtypes the loss will see after autocast. Explicit capture raises a validation error for unsupported inputs.
* Capture uses contiguous FP16, BF16 or FP32 tensors on the current CUDA device and needs the compiled histogram accelerator. Call setup when other threads in the process are not launching CUDA work. PyTorch synchronizes the device during capture. Capture failures propagate to the caller.
* `penalty.has_graph` indicates a resident graph. A different shape, dtype, device, thread, CUDA stream or projection uses the eager implementation for that call. This includes short final batches. Unsupported inputs still follow the ordinary loss validation rules. Calling inside an outer graph capture or under `torch.compile` bypasses internal capture and replay.
* Each module retains a single graph. Use a separate instance for another frequently repeated shape, or call `penalty.clear_graph()` to release the graph before changing the workload. Checkpoints exclude the cached graph. Capture again after loading. For JAX, continue using [JIT and the XLA FFI kernels](../README.md#jax).

## Measured cost and benefit

On a shared H100 with PyTorch 2.16.0+cu132, both modules matched the eager scalar and weighted BF16 student gradient bit for bit across 480 measured batches. Each case alternated the two implementations for 40 batches after four warmups, synchronizing after every loss and gradient. The median of the 12 speedup ratios was **3.20×**. The table shows ranges across MNIST and CIFAR-10 features, with 128 student features and 784 or 3,072 reference features.

| Loss | Groups | Eager ms | Replay ms | Extra reserved MiB |
|---|---:|---:|---:|---:|
| H1 | 8 | 1.42–1.48 | 0.39–0.44 | 56 |
| H1 | 16 | 1.40–1.47 | 0.42–0.48 | 58–74 |
| H1 | 128 | 1.65–2.10 | 0.64–0.97 | 146–358 |
| H2 | 8 | 1.39–1.43 | 0.39–0.43 | 36–54 |
| H2 | 16 | 1.39–1.40 | 0.41–0.46 | 54 |
| H2 | 128 | 1.46–1.90 | 0.62–0.72 | 86–194 |

Capture took 7.52–17.83 ms after the first eager call. Dividing setup time by the median savings per call gives an estimated **8–18 repeated calls** to recover that cost. Reserved memory is the change in PyTorch allocator reservations after clearing unused blocks before and after capture. It includes pool rounding and can vary with allocator state.

These are timings for the loss and student gradient alone. The [earlier comparison with custom CUDA fusion](endpoint-fusion.md) used a prototype and different GPU contention. The [giotto-ph comparison](endpoint-kernels.md#comparison-with-prior-software) uses a separate baseline. Do not multiply the ratios together.

## Reproduction

Follow the [classifier feature setup](promotion.md#reproduction) and use a wheel or checkout with PyTorch CUDA kernels. Run the benchmark from the project root.

```sh
export PYTHONPATH=. NVIDIA_TF32_OVERRIDE=0
python -m pytest -q -rs tests/test_prepared.py
python benchmarks/bench_prepared.py results/mnist.npz results/cifar10.npz --out results/prepared.json
```

[Benchmark code](../benchmarks/bench_prepared.py) · [Raw timings](../benchmarks/results/assessment/prepared.json) · [Regression tests](../tests/test_prepared.py)

## Earlier preview

Training scripts using `execution="prepared"`, `prepare(x, y)`, `is_prepared` and
`clear()` still work. New code can use `cuda_graph=True`, `capture(x, y)`,
`has_graph` and `clear_graph()` respectively. The original benchmark data retains
the `prepared` label for graph replay.
