# Installation and inference

If FlashTDA only regularizes training, **the deployed model needs no FlashTDA installation**. Exclude the auxiliary loss when exporting the model. If the application computes topological features, diagrams or drift scores at inference time, install the corresponding backend and verify that path on the deployment machine.

## Support in this preview

| Environment | What ships and what was tested |
|---|---|
| Linux x86-64, NVIDIA H100 | PyTorch CUDA binaries in the main wheel and optional JAX CUDA wheels. Both ran BF16 inference and first-order gradient tests. |
| Linux x86-64, CPU | Installed package checks on Python 3.12–3.15. Both frameworks passed FP32 inference checks on Python 3.12–3.15. |
| Windows x86-64 | Both frameworks passed installed-wheel CPU inference on Python 3.12. PyTorch has an NVIDIA driver loader for Windows. Windows CUDA remains unverified. No Windows JAX CUDA wheel. |
| macOS, Apple Silicon | Both frameworks passed installed-wheel CPU inference on Python 3.12. PyTorch MPS has a separate probe and remains unverified. No custom Metal kernels. |
| Linux ARM64, Ascend 910C (Atlas A3) | PyTorch Vietoris–Rips kernels compiled on first use. See [Ascend setup and hardware results](ascend.md). |
| Linux ARM64 | Both frameworks passed installed-wheel CPU inference on Python 3.12. CUDA hardware has not been tested. The JAX binaries in this preview are x86-64 only. |
| AMD ROCm | Outside the scope of this preview. No HIP kernels or AMD hardware validation. |
| WSL2, Intel Macs, Intel GPUs, TPUs and embedded GPUs | Unverified. This distribution includes no dedicated accelerator binaries for these environments. |

The [v0.1.0 distribution jobs](https://github.com/Xenomirant/flashtda/actions/runs/52921202037) tested small H1 and H2 inputs using PyTorch 2.16.0 and JAX 0.12.2 on CPU. GPU coverage is listed separately. See the [JAX platform matrix](https://docs.jax.dev/en/latest/installation.html) for upstream availability, including experimental Windows CPU and WSL2 GPU support. Apple's [PyTorch Metal guide](https://developer.apple.com/metal/pytorch/) describes MPS. Framework availability alone does not establish that every FlashTDA operation runs on a device.

## Install from GitHub

Download the main wheel and any matching JAX add-on from [v0.1.0](https://github.com/Xenomirant/flashtda/releases/tag/v0.1.0) into `dist/`. To get the tests as well, extract the GitHub source archive and run these commands from its root. The automatic source archive excludes compiled kernels. With GitHub CLI, download and verify all release assets using

```sh
gh release download v0.1.0 -R Xenomirant/flashtda -D dist
(cd dist && sha256sum -c SHA256SUMS)
```

Use a fresh virtual environment for each configuration. Start with a working installation of your chosen framework for the target device. Run the following commands from the extracted directory. Use `python -I` for the included checks to avoid importing source files in the checkout. Run your application outside that directory.

**PyTorch** works with the main wheel alone.

```sh
python -m pip install "dist/flashtda-0.1.0-py3-none-any.whl[torch]"
python -I tests/check_inference.py torch --device cpu
```

**JAX** uses the same main wheel for CPU execution and general tensor algorithms.

```sh
python -m pip install "dist/flashtda-0.1.0-py3-none-any.whl[jax]"
python -I tests/check_inference.py jax --device cpu
```

## JAX CUDA

For precompiled H1 and H2 endpoint losses on Linux x86-64, use the JAX add-on matching the installed `jaxlib` (0.12.2 or 0.12.0.1). The optional wheels require a compatible NVIDIA driver, GPU-enabled JAX, glibc with GLIBC_2.34 and libstdc++ with GLIBCXX_3.4.32. The test host used glibc 2.39. These are Linux wheels with host dependencies. They carry no manylinux compatibility claim.

After installing the main wheel, install the add-on directly from GitHub.

```sh
version=$(python -c 'import jaxlib; print(jaxlib.__version__)')
python -m pip install "https://github.com/Xenomirant/flashtda/releases/download/v0.1.0/flashtda_jax_cuda-0.1.0%2Bjaxlib.${version}-py3-none-linux_x86_64.whl"
```

If you already downloaded the assets, use `python -m pip install "dist/flashtda_jax_cuda-0.1.0+jaxlib.${version}-py3-none-linux_x86_64.whl"` instead.

Install only the matching file. The two wheels are alternatives. For other compatible Linux JAX environments, use the main wheel and build once with `python -I -m flashtda.build_histogram` using nvcc and a C++17 compiler. Rebuild local kernels after changing GPU architecture, kernel sources or `jaxlib`. A matching local build takes precedence over the optional wheel. Restart the interpreter after installation.

## Upgrading a preview

The CUDA workspace layout changed while the preview version stayed at 0.1.0. Replace the main wheel and any installed JAX CUDA add-on together. In an environment with the dependencies already installed, run the first command for PyTorch or CPU use. For the JAX accelerator run all three.

```sh
python -m pip install --force-reinstall --no-deps dist/flashtda-0.1.0-py3-none-any.whl
version=$(python -c 'import jaxlib; print(jaxlib.__version__)')
python -m pip install --force-reinstall --no-deps "dist/flashtda_jax_cuda-0.1.0+jaxlib.${version}-py3-none-linux_x86_64.whl"
```

For local builds, rebuild the CUDA binaries from the same source revision as the Python package. Restart Python and recapture any graphs. The public loss API is unchanged.

## Check acceleration

Run the command for your target. The CUDA probes require accelerated execution. They check both endpoint dimensions, identity scores, changed features, finite gradients and repeated calls. The MPS probe compares small FP32 scores against CPU. Keep CPU as the fallback for unverified devices.

```sh
python -I tests/check_inference.py torch --device cuda
python -I tests/check_inference.py jax --device cuda --require-addon
python -I tests/check_inference.py torch --device mps
```

Omit `--require-addon` when testing a local JAX build. Set `kernel="cuda"` in the functional loss to require the fast path. Automatic selection can fall back to tensor operations. Use `kernel="native"` to request the general solver. The [CUDA Graph toggle](prepared.md) controls PyTorch replay independently. A training graph retains a gradient buffer, so start with the functional API for inference-only scoring.

```python
import torch
from flashtda.torch.geometry import h1_loss

@torch.inference_mode()
def score(reference, features):
    return h1_loss(reference, features, kernel="cuda")
```

```python
import jax
from flashtda.jax.geometry import h1_loss

@jax.jit
def score(reference, features):
    return h1_loss(reference, features, kernel="cuda")
```

Inputs are aligned groups of 64 points for accelerated H1 or 32 for accelerated H2. Widths may differ. Both calls return one scalar over all groups. JAX still compiles the surrounding computation at first use. The add-on removes the local CUDA C++ build. FlashTDA ships no ONNX, TensorRT, Core ML or mobile runtime operators.

## What was verified

| Python | PyTorch | JAX and jaxlib | Installed checks |
|---|---|---|---|
| 3.12.3 | 2.16.0+cu132 | 0.12.2 | CPU and H100 |
| 3.12.3 | 2.15.0+cu132 | 0.12.0.1 | CPU and H100 |
| 3.13.15, 3.14.7, 3.15.3 | 2.16.0 | 0.12.2 | CPU |

Each GPU environment passed 27 tests from `test_cuda_smoke.py`, `test_endpoint_cuda.py` and `test_prepared.py` in addition to the inference probes. These checks used driver 580.95.05 and fresh build caches. This is a tested subset of the package's declared version ranges. The other combinations have not been certified.

The main wheel contains 13 sets of NVIDIA device binaries. PyTorch loads them with the CUDA driver. They do not link against a Python or PyTorch C++ extension ABI. The JAX wheels each supply two shared libraries that register [XLA FFI handlers](https://docs.jax.dev/en/latest/ffi.html) for the H1 and H2 losses. They use the same CUDA sources with a different host interface. The add-on lookup checks the kernel and wrapper sources and exact `jaxlib` version.

Inspection with `cuobjdump` confirmed machine code for **sm_75, sm_80, sm_86, sm_89, sm_90, sm_100 and sm_120** and PTX for compute_120 in all three wheels. Only sm_90 was tested on hardware. A compatible framework, GPU and driver are still required. The preview archive includes `dist/cuda-inventory.json` and `dist/SHA256SUMS`.

## Building for another environment

The [kernel builder](../scripts/build_kernels.py) creates the PyTorch fatbins. The [JAX add-on builder](../scripts/build_jax_wheel.py) uses the installed jaxlib headers and a shared list of GPU targets. Run from a checkout on Linux with the CUDA 12.9 toolkit, a C++17 compiler, PyTorch, JAX, the Python build package and the wheel CLI.

```sh
python scripts/build_kernels.py
python -m build
python scripts/build_jax_wheel.py --out dist
```

The add-on is a separate preview artifact. The PyPI release workflow publishes the main package only. For reproducible reports, include the wheel hash, hardware, OS, driver, Python and framework versions, shapes and the result of the relevant probe. See the [stress test guide](assessment.md) for broader validation.
