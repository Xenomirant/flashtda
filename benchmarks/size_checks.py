'''
Sizes of the H1 computation, K pairs and G candidate generators per cloud, which are the static
bounds `max_pairs` and `max_generators` of `flashtda.jax_h1`:

    python benchmarks/size_checks.py [NAME=PATH.npy[:unit] ...]

With the suffix :unit the cloud is centred and its points are scaled to unit norm.

1. Random order (independent uniform weights): the measured means against the exact formulas
       E K = M I - (n - 1),   E G = M ((n - 2) / 12 - 1 / 2 + I - 1 / (2 (n - 1))),
   M = n (n - 1) / 2, I = int_0^1 (1 - q^2)^(n - 2) dq = sqrt(pi) Gamma(n - 1) / (2 Gamma(n - 1 / 2)).
2. Uniform points on the sphere S^(d - 1): the means approach the random order values as d grows.
3. Subsets of the given clouds: mean and largest sizes against the random order means.
4. Calibrated bounds: the rate of overflow on fresh subsets against the stated delta.
5. Time of the jitted kernel with calibrated bounds.

QUICK=1 in the environment shrinks all sizes for a dry run.
'''
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from flashtda.jax import bounds as jax_h1, subsample as jax_subsample
from flashtda.jax.distances import gram_distances

QUICK = bool(os.environ.get("QUICK"))
key = iter(jax.random.split(jax.random.key(0), 100000))


def random_order_means(n):
    M = n * (n - 1) / 2
    I = math.sqrt(math.pi) / 2 * math.exp(math.lgamma(n - 1) - math.lgamma(n - 0.5))
    return M * I - (n - 1), M * ((n - 2) / 12 - 0.5 + I - 1 / (2 * (n - 1)))


def sizes(D):
    K, G = jax_h1._sizes(D)
    return np.asarray(K), np.asarray(G)


def sample(maker, count, rows=4096):
    parts = [sizes(maker(min(rows, count - i))) for i in range(0, count, rows)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def symmetric(n):
    def maker(count):
        w = jax.random.uniform(next(key), (count, n, n))
        w = jnp.triu(w, 1)
        return w + jnp.swapaxes(w, 1, 2)
    return maker


def sphere(n, d):
    def maker(count):
        x = jax.random.normal(next(key), (count, n, d))
        return jax.vmap(gram_distances)(x / jnp.linalg.norm(x, axis=-1, keepdims=True))
    return maker


def subsets(x, size):
    return lambda count: jax_subsample.subset_distances(x, jax_subsample.sample_subsets(next(key), len(x), size, count))


print("backend", jax.default_backend())
print("\n1. Random order: measured means against the formulas")
print(f"{'n':>5}{'clouds':>8}{'K':>10}{'E K':>10}{'G':>12}{'E G':>12}")
for n, count in ((8, 500), (16, 500)) if QUICK else ((8, 20000), (16, 20000), (32, 20000), (64, 8000), (128, 2000), (256, 256)):
    K, G = sample(symmetric(n), count)
    EK, EG = random_order_means(n)
    print(f"{n:>5}{count:>8}{K.mean():>10.2f}{EK:>10.2f}{G.mean():>12.1f}{EG:>12.1f}", flush=True)

n = 16 if QUICK else 64
EK, EG = random_order_means(n)
print(f"\n2. Uniform points on the sphere, n = {n}: means relative to the random order means ({EK:.1f}, {EG:.0f})")
print(f"{'d':>7}{'K':>9}{'K / E K':>9}{'G':>10}{'G / E G':>9}")
for d in (2, 8, 64) if QUICK else (2, 3, 4, 8, 16, 32, 64, 128, 512, 2048, 8192):
    K, G = sample(sphere(n, d), 256 if QUICK else 4096, rows=256 if d > 512 else 4096)
    print(f"{d:>7}{K.mean():>9.2f}{K.mean() / EK:>9.3f}{G.mean():>10.1f}{G.mean() / EG:>9.3f}", flush=True)

clouds = {}
for arg in sys.argv[1:]:
    name, path = arg.split("=")
    x = np.load(path.removesuffix(":unit"))
    if path.endswith(":unit"):
        x = x - x.mean(0)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    clouds[name] = jnp.asarray(x, jnp.float32)
m = 2000 if QUICK else 50000
clouds["gauss16"] = jax.random.normal(next(key), (m, 16))
t = jax.random.uniform(next(key), (m,), maxval=2 * np.pi)
clouds["circle"] = jnp.stack((jnp.cos(t), jnp.sin(t)), 1) + 0.1 * jax.random.normal(next(key), (m, 2))

print("\n3. Subsets of the clouds: sizes, their ratio to the random order means, and the largest possible sizes")
print(f"{'cloud':>12}{'size':>6}{'count':>7}{'K mean':>9}{'K max':>7}{'/ E K':>7}{'G mean':>10}{'G max':>9}{'/ E G':>7}{'K limit':>9}{'G limit':>10}")
for name, x in clouds.items():
    for size, count in ((16, 256), (32, 256)) if QUICK else ((32, 8192), (64, 8192), (128, 2048), (256, 256)):
        K, G = sample(subsets(x, size), count)
        EK, EG = random_order_means(size)
        M = size * (size - 1) // 2
        print(f"{name:>12}{size:>6}{count:>7}{K.mean():>9.1f}{K.max():>7}{K.mean() / EK:>7.3f}{G.mean():>10.1f}{G.max():>9}{G.mean() / EG:>7.3f}"
              f"{M - size + 1:>9}{M * (size - 2):>10}", flush=True)

size, delta = (16, 0.05) if QUICK else (64, 0.01)
N = int(np.ceil(2 / delta)) - 1
rounds, fresh = (3, 2000) if QUICK else (20, 20000)
print(f"\n4. Bounds calibrated on {N} subsets of {size} points for delta = {delta}: overflow among {fresh} fresh subsets, {rounds} calibrations")
print(f"{'cloud':>12}{'pairs':>13}{'generators':>17}{'mean rate':>11}{'max rate':>10}{'rate, not rounded':>19}")
for name, x in clouds.items():
    rates, raw, bounds = [], [], []
    for _ in range(rounds):
        K, G = sample(subsets(x, size), N)
        P, Q = jax_h1.quantile_bound(K, delta / 2), jax_h1.quantile_bound(G, delta / 2)
        b = jax_h1.round_bounds(P, Q)
        K, G = sample(subsets(x, size), fresh)
        rates.append(np.mean((K > b[0]) | (G > b[1])))
        raw.append(np.mean((K > P) | (G > Q)))
        bounds.append(b)
    bounds = np.array(bounds)
    print(f"{name:>12}{bounds[:, 0].min():>6}-{bounds[:, 0].max():<6}{bounds[:, 1].min():>8}-{bounds[:, 1].max():<8}"
          f"{np.mean(rates):>11.5f}{np.max(rates):>10.5f}{np.mean(raw):>19.5f}", flush=True)

print("\n5. Time of the jitted kernel `rips_h1_pairs_batch` with bounds calibrated on 256 subsets, ms per batch")
print(f"{'cloud':>12}{'size':>6}{'batch':>7}{'bounds':>18}{'ms':>9}{'enlarged':>10}")
for name, x in clouds.items():
    for size, batch in ((16, 16), (32, 16)) if QUICK else ((32, 256), (64, 256), (128, 64), (256, 16)):
        make = subsets(x, size)
        bounds = jax_h1.calibrate_bounds(make(64 if size > 128 else 256))
        D = make(batch)
        out = jax_h1.rips_h1_pairs_batch(D, bounds)
        out[0].block_until_ready()
        start = time.perf_counter()
        for _ in range(5):
            jax_h1.rips_h1_pairs_batch(D, out[3])[0].block_until_ready()
        ms = (time.perf_counter() - start) / 5 * 1e3
        print(f"{name:>12}{size:>6}{batch:>7}{str(out[3]):>18}{ms:>9.1f}{str(out[3] != bounds):>10}", flush=True)
print("DONE")
