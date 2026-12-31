# Wall time and speedup

For the current release, see the [large-batch library comparison](library-comparison.md). The tables below cover earlier kernel benchmarks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/feature-speedups-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/feature-speedups.svg">
  <img alt="Feature loss and gradient speedups at 128 groups" src="figures/feature-speedups.svg">
</picture>

**One batch includes the BF16 feature loss and student gradient.** Times are synchronized wall-clock medians after four warmups, with 20 measured batches per case on shared NVIDIA H100s. Model training and compilation are excluded.

We divide baseline time by FlashTDA time for the speedup factor. **Time saved** is the percentage of baseline time removed. **Throughput gain** is the percentage increase in batches per second implied by the same timings. Halving the time saves 50% and increases throughput by 100%. We compute ratios before rounding.

[128 groups](#128-groups) · [16 groups](#16-groups) · [8 groups](#8-groups) · [Overflow stress test](#overflow-stress-test)

The [baseline](endpoint-kernels.md#comparison-with-prior-software) uses a resident pool of 12 giotto-ph workers for pairing, including transfers. Both routes use GPU normalization and backward computation. H1 uses 64 points per group and H2 uses 32. These measurements predate the parallel retry change. [Raw samples](../benchmarks/results/assessment/endpoints.json).

## 128 groups

### PyTorch CUDA Graph

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 34.088 | **0.650** | 98.1% | **52.4×** | +5,140% |
| H1 · CIFAR-10 | 30.772 | **0.892** | 97.1% | **34.5×** | +3,350% |
| H2 · MNIST | 32.928 | **0.788** | 97.6% | **41.8×** | +4,079% |
| H2 · CIFAR-10 | 29.332 | **0.825** | 97.2% | **35.5×** | +3,455% |

### JAX JIT

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 34.088 | **0.661** | 98.1% | **51.5×** | +5,053% |
| H1 · CIFAR-10 | 30.772 | **0.837** | 97.3% | **36.8×** | +3,578% |
| H2 · MNIST | 32.928 | **0.793** | 97.6% | **41.5×** | +4,055% |
| H2 · CIFAR-10 | 29.332 | **0.797** | 97.3% | **36.8×** | +3,580% |

### PyTorch eager

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 34.088 | **3.260** | 90.4% | **10.5×** | +946% |
| H1 · CIFAR-10 | 30.772 | **2.496** | 91.9% | **12.3×** | +1,133% |
| H2 · MNIST | 32.928 | **3.199** | 90.3% | **10.3×** | +929% |
| H2 · CIFAR-10 | 29.332 | **3.301** | 88.7% | **8.9×** | +789% |

## 16 groups

### PyTorch CUDA Graph

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 6.505 | **0.593** | 90.9% | **11.0×** | +997% |
| H1 · CIFAR-10 | 6.308 | **0.461** | 92.7% | **13.7×** | +1,268% |
| H2 · MNIST | 6.624 | **0.651** | 90.2% | **10.2×** | +918% |
| H2 · CIFAR-10 | 6.146 | **0.625** | 89.8% | **9.8×** | +883% |

### JAX JIT

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 6.505 | **0.548** | 91.6% | **11.9×** | +1,086% |
| H1 · CIFAR-10 | 6.308 | **0.442** | 93.0% | **14.3×** | +1,328% |
| H2 · MNIST | 6.624 | **0.608** | 90.8% | **10.9×** | +989% |
| H2 · CIFAR-10 | 6.146 | **0.502** | 91.8% | **12.2×** | +1,125% |

### PyTorch eager

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 6.505 | **1.790** | 72.5% | **3.6×** | +263% |
| H1 · CIFAR-10 | 6.308 | **1.755** | 72.2% | **3.6×** | +259% |
| H2 · MNIST | 6.624 | **1.796** | 72.9% | **3.7×** | +269% |
| H2 · CIFAR-10 | 6.146 | **1.623** | 73.6% | **3.8×** | +279% |

## 8 groups

### PyTorch CUDA Graph

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 4.684 | **0.592** | 87.4% | **7.9×** | +691% |
| H1 · CIFAR-10 | 4.478 | **0.413** | 90.8% | **10.8×** | +983% |
| H2 · MNIST | 4.964 | **0.627** | 87.4% | **7.9×** | +691% |
| H2 · CIFAR-10 | 4.809 | **0.585** | 87.8% | **8.2×** | +722% |

### JAX JIT

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 4.684 | **0.548** | 88.3% | **8.5×** | +754% |
| H1 · CIFAR-10 | 4.478 | **0.387** | 91.3% | **11.6×** | +1,056% |
| H2 · MNIST | 4.964 | **0.584** | 88.2% | **8.5×** | +750% |
| H2 · CIFAR-10 | 4.809 | **0.480** | 90.0% | **10.0×** | +902% |

### PyTorch eager

| Loss and features | giotto-ph (ms) | FlashTDA (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · MNIST | 4.684 | **1.758** | 62.5% | **2.7×** | +167% |
| H1 · CIFAR-10 | 4.478 | **1.612** | 64.0% | **2.8×** | +178% |
| H2 · MNIST | 4.964 | **1.740** | 65.0% | **2.9×** | +185% |
| H2 · CIFAR-10 | 4.809 | **1.537** | 68.0% | **3.1×** | +213% |

## Overflow stress test

The baseline changes here to the previous **serial GPU retry** on the same synthetic inputs. Each stressed group triggers two retries. These gains apply to [recovery-heavy batches](retry-study.md) and cannot be multiplied by the giotto-ph speedups. [Raw samples](../benchmarks/results/assessment/parallel-replay.json).

### PyTorch CUDA Graph

| Loss and stressed groups | Serial (ms) | Parallel (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · 1 of 16 | 1.941 | **1.140** | 41.2% | **1.7×** | +70% |
| H1 · 4 of 16 | 6.615 | **1.886** | 71.5% | **3.5×** | +251% |
| H1 · 16 of 16 | 25.302 | **1.856** | 92.7% | **13.6×** | +1,263% |
| H2 · 1 of 16 | 1.782 | **1.151** | 35.4% | **1.5×** | +55% |
| H2 · 4 of 16 | 5.583 | **1.617** | 71.0% | **3.5×** | +245% |
| H2 · 16 of 16 | 20.680 | **1.641** | 92.1% | **12.6×** | +1,160% |

### JAX JIT

| Loss and stressed groups | Serial (ms) | Parallel (ms) | Time saved | Speedup | Throughput gain |
|:--|--:|--:|--:|--:|--:|
| H1 · 1 of 16 | 2.458 | **2.103** | 14.4% | **1.2×** | +17% |
| H1 · 4 of 16 | 6.612 | **1.837** | 72.2% | **3.6×** | +260% |
| H1 · 16 of 16 | 56.171 | **3.043** | 94.6% | **18.5×** | +1,746% |
| H2 · 1 of 16 | 1.742 | **1.118** | 35.8% | **1.6×** | +56% |
| H2 · 4 of 16 | 5.541 | **1.574** | 71.6% | **3.5×** | +252% |
| H2 · 16 of 16 | 20.674 | **1.610** | 92.2% | **12.8×** | +1,184% |
