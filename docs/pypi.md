# FlashTDA

Differentiable persistent homology for PyTorch and JAX. Add a topological loss to BF16 training to preserve the geometry of embeddings across models with different feature dimensions.

```python
loss = task_loss + weight * h1_loss(teacher_features, student_features)
```

## Installation

Choose the extra for your framework. For GPU training, start with a CUDA-enabled build of PyTorch or JAX.

**PyTorch**

```sh
python -m pip install "flashtda[torch]"
```

The wheel includes precompiled PyTorch CUDA kernels and PyTorch kernel sources for Ascend.
For NPU setup and measured coverage, see the [Ascend guide](https://github.com/Xenomirant/flashtda/blob/main/docs/ascend.md).

**JAX**

```sh
python -m pip install "flashtda[jax]"
```

For the accelerated JAX losses on Linux x86-64, install the [CUDA add-on matching your jaxlib version](https://github.com/Xenomirant/flashtda/blob/main/docs/deployment.md#jax-cuda).

## Ascend 910C quick start

In an environment with matching CANN, PyTorch, `torch_npu`, and Triton-Ascend, activate CANN and install FlashTDA from PyPI.

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install --no-deps "flashtda==0.2.1"
```

Run this smoke test on the 910C. The square has one H1 bar, and the test checks that both Triton-Ascend kernels launch and complete on the NPU.

```python
from unittest.mock import patch

import torch
import torch_npu  # registers the NPU backend
from flashtda.torch import _npu_kernels, bars

assert torch.npu.is_available(), "No Ascend NPU is visible"
points = torch.tensor([[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]], device="npu:0")
with patch.object(_npu_kernels, "launch", wraps=_npu_kernels.launch) as launches:
    diagram, valid = bars.cloud_bars(points, dim=1)
    torch.npu.synchronize()

for kernel in (_npu_kernels.distance_tile, _npu_kernels.lune_tile):
    assert any(call.args[0] is kernel for call in launches.call_args_list), kernel
assert diagram.device == points.device and valid.sum().item() == 1
print(f"Both FlashTDA kernels ran on {torch.npu.get_device_name(0)}")
```

## Getting started

Use aligned point clouds with shape `(groups, points, features)`. The specialized CUDA losses use 64 points per cloud for loops (H1) or 32 for cavities (H2).

[PyTorch and JAX examples](https://github.com/Xenomirant/flashtda/blob/main/docs/quick-start.md) · [API guide](https://github.com/Xenomirant/flashtda/blob/main/docs/api-guide.md) · [Benchmarks](https://github.com/Xenomirant/flashtda/blob/main/docs/library-comparison.md)
