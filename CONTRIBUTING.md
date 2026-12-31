# Contributing to FlashTDA

A small reproducible failure or a benchmark from a new domain is useful. Use the [issue forms](https://github.com/Xenomirant/flashtda/issues/new/choose) and include the execution path, shape, precision, and hardware. Please replace private data with synthetic examples. For sensitive reports, follow [SECURITY.md](SECURITY.md).

## Develop locally

Use Python 3.12 or later in a fresh environment. Select a single framework extra if appropriate. For GPUs, install a compatible build of the framework first.

```sh
python -m pip install -e '.[torch,jax,test]' ml-dtypes
python -m pytest -q tests
python scripts/plot_speedups.py --check
```

The [assessment guide](docs/assessment.md) covers building CUDA kernels, confirming the selected implementation and testing against independent references. Optional tests can skip when dependencies or hardware are missing. The GUDHI comparisons run on Python 3.12–3.14. Use `pytest -rs` to see skips.

Keep changes focused. For numerical changes, include a deterministic regression for values and gradients in each affected backend. For optimizations, give the baseline, warmup policy, synchronization, memory impact, and timing samples. Separate compilation or capture time from steady state. Document limitations that affect users. Regenerate performance figures with `python scripts/plot_speedups.py` if benchmark inputs change.

## Maintainers

Pull requests use hosted CPU jobs and build CUDA binaries without a GPU. The manual NVIDIA workflow on main requires `NVIDIA_RUNNER` to name an isolated, ephemeral Linux x86-64 runner with Python 3.12, venv, glibc 2.39, a CUDA 13 compatible driver and a BF16-capable NVIDIA GPU. Keep persistent development hosts disconnected from public pull requests.

Before release, review numerical and GPU results. Update the package, metadata, changelog, citation and example filenames together. The Release workflow on main reruns CI and defaults to a draft GitHub release with checksums. Check the files before publishing. The separate PyPI option requires a protected `pypi` environment and a configured trusted publisher. JAX binaries stay on GitHub.
